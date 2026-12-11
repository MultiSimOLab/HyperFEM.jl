module HyperFEMKernelsExt

# Compiled backend (HyperFEMKernels) for HyperFEM's drivers: `StaticNonlinearModel(...; backend = :compiled)` and
# `StaticLinearModel(...; backend = :compiled)` (and `HarmonicModel`, through the hooks of the linear drivers).
# The first load step builds a `KernelOperator` (tables, sparsity pattern, colouring); later
# steps only re-capture the weak form for the new load factor with `update`.

using HyperFEM
using HyperFEM.Backends: CompiledBackend
using HyperFEM.PhysicalModels: PhysicalModel, initial_state, build_state
import HyperFEMKernels
using HyperFEMKernels: KernelOperator, update, KernelState, MatrixFreeJacobian, MatrixFreeSolver, sparsity_pattern
using HyperFEMKernels: KernelFunctional
using Gridap.FESpaces: FEFunction, get_dirichlet_dof_values, num_dirichlet_dofs, UnconstrainedFESpace
using Gridap.MultiField: MultiFieldFESpace
using Gridap: ∫, ∇
using Gridap.Algebra: residual!, jacobian!, zero_initial_guess, SymbolicSetup, NumericalSetup
using Gridap.Algebra: allocate_residual, allocate_jacobian

# options of the backend for a new operator (`jacobian` only where the Newton may use the matrix-free tangent)
_options(b::CompiledBackend) = (nthreads=b.nthreads, linear_maps=b.linear_maps)

function HyperFEM.ComputationalModels.build_operator(b::CompiledBackend, res, jac, U, V, assem, previous)
    previous isa KernelOperator ? update(previous, res, jac) :
        KernelOperator(res, jac, U, V; jacobian=b.jacobian, _options(b)...)
end

# Dirichlet projection (`solve!(...; ProjectDirichlet=true)`): the linearised problem
# jac(uh, du, v) = -res(uh, v) on ∆U is the operator r(du, v) = jac(uh, du, v) + res(uh, v),
# j(du, ddu, v) = jac(uh, ddu, v), evaluated at du = 0: the residual there is res(uh, v) plus the
# contribution of the Dirichlet increment stored in ∆U, and the Jacobian is the tangent. The
# operator of the previous step is reused (`update`): same spaces, pattern and colouring. The system
# is assembled into the tangent and the residual of the Newton cache, whose pattern (that of the
# model's operator on U, V) is the one of this operator (∆U shares the free dofs of U).
function HyperFEM.ComputationalModels.dirichlet_projection!(bk::CompiledBackend, A, b, res, jac, uh, ∆U, V, assem, previous)
    r(du, v) = jac(uh, du, v) + res(uh, v)
    j(du, ddu, v) = jac(uh, ddu, v)
    op = previous isa KernelOperator ? update(previous, r, j) :
        KernelOperator(r, j, ∆U, V; jacobian=bk.jacobian, _options(bk)...)
    _check_pattern(A, op, previous)
    x0 = zero_initial_guess(op)
    residual!(b, op, x0)
    b .*= -1.0
    jacobian!(A, op, x0)
    op
end

# Linear problems (`StaticLinearModel(...; backend = :compiled)`): the affine problem K x = b of
# bf(u, v) = lf(v) is the operator r(u, v) = bf(u, v) - lf(v), j(u, du, v) = bf(du, v) at u = 0, so
# K = j and b = -r(0); r(0) carries the Dirichlet lift (the FE function of u = 0 holds the Dirichlet
# values of U, read by the kernels at every assembly). Re-assembly re-captures the forms with
# `update` (same tables, pattern and colouring), as the nonlinear driver does per load step. A
# linear form returning a number (`l(v) = 0.0`, no load) is accepted as in Gridap.
_linear_res(bf, lf) = (u, v) -> _minus(bf(u, v), lf(v))
_linear_res(bf, ::Nothing) = bf
_linear_jac(bf) = (u, du, v) -> bf(du, v)
_load_res(lf) = (u, v) -> -1.0 * _contribution(lf(v))
_minus(a, b) = a - b
_minus(a, b::Number) = iszero(b) ? a : error("HyperFEM: a linear form must return integrals (got $b)")
_contribution(c) = c
_contribution(c::Number) = iszero(c) ? error("HyperFEM: a linear form without integrals (got $c) cannot be assembled by the kernel backend") :
    error("HyperFEM: a linear form must return integrals (got $c)")

_kernel_operator(b, op, r, j, U, V) =
    op isa KernelOperator ? update(op, r, j) : KernelOperator(r, j, U, V; _options(b)...)

function _linear_assemble!(K, b, op, x0)
    jacobian!(K, op, x0)
    if b !== nothing
        dvals = _complex_dirichlet_values(op.U)
        isempty(dvals) ? residual!(b, op, x0) : _residual_by_parts!(b, op, x0, dvals)
        b .*= -1.0
    end
end

# Complex Dirichlet values u_D: r(0) evaluates the form at u_D, where `∇(u)'` (adjoint) would conjugate them, while
# the lift of a bilinear form is linear in u_D (Gridap's `AffineFEOperator`). With r evaluated at real Dirichlet values
# only, r = r(Re u_D) + i (r(Im u_D) - r(0)). The Dirichlet values of the trial space are restored afterwards.
function _residual_by_parts!(b, op, x0, dvals)
    saved = map(copy, dvals)
    try
        foreach((d, s) -> d .= real.(s), dvals, saved)
        residual!(b, op, x0)
        rre = copy(b)
        foreach((d, s) -> d .= imag.(s), dvals, saved)
        residual!(b, op, x0)
        rim = copy(b)
        foreach(d -> fill!(d, zero(eltype(d))), dvals)
        residual!(b, op, x0)
        @. b = rre + im * (rim - b)
    finally
        foreach((d, s) -> copyto!(d, s), dvals, saved)
    end
    b
end

# the Dirichlet values (held by the trial spaces, read by the kernels at every assembly) with an imaginary part
function _complex_dirichlet_values(U)
    spaces = U isa MultiFieldFESpace ? U.spaces : (U,)
    vals = [get_dirichlet_dof_values(s) for s in spaces if !(s isa UnconstrainedFESpace) && num_dirichlet_dofs(s) > 0]
    filter(d -> eltype(d) <: Complex && any(!iszero ∘ imag, d), vals)
end

# `K` was allocated from the pattern of a previous operator (or of the model's operator, for the Dirichlet
# projection): `update` keeps it unless fallback terms (assembled by Gridap) changed the pattern, which the
# setup of the model could not follow.
function _check_pattern(K, op::KernelOperator, previous)
    HyperFEMKernels.same_pattern(op, previous) && return
    A0 = sparsity_pattern(op)
    (size(K) == size(A0) && K.colptr == A0.colptr && K.rowval == A0.rowval) ||
        error("HyperFEM: the sparsity pattern of the kernel operator does not match the matrix it assembles into")
end
_check_pattern(::MatrixFreeJacobian, ::KernelOperator, previous) = nothing   # the operator is prepared, not assembled

function HyperFEM.ComputationalModels.linear_system(bk::CompiledBackend, bf, lf, U, V, assem)
    op = KernelOperator(_linear_res(bf, lf), _linear_jac(bf), U, V; _options(bk)...)
    x0 = zero_initial_guess(op)
    K, b = allocate_jacobian(op, x0), allocate_residual(op, x0)
    _linear_assemble!(K, lf === nothing ? nothing : b, op, x0)
    K, b, op
end

# the operator and the arrays of `linear_system` without assembling (the first `linear_system!` rebinds the forms)
function HyperFEM.ComputationalModels.allocate_linear_system(bk::CompiledBackend, bf, lf, U, V, assem)
    op = KernelOperator(_linear_res(bf, lf), _linear_jac(bf), U, V; _options(bk)...)
    x0 = zero_initial_guess(op)
    K, b = allocate_jacobian(op, x0), allocate_residual(op, x0)
    fill!(b, zero(eltype(b)))
    K, b, op
end

function HyperFEM.ComputationalModels.linear_system!(bk::CompiledBackend, K, b, bf, lf, U, V, assem, previous)
    op = _kernel_operator(bk, previous, _linear_res(bf, lf), _linear_jac(bf), U, V)
    _check_pattern(K, op, previous)
    _linear_assemble!(K, lf === nothing ? nothing : b, op, zero_initial_guess(op))
    op
end

# right-hand side of an L2Projector: the operator is matrix-free (the mass is never assembled) and only its residual
# is evaluated; the next projections update the form (a new field x) without building new tables
function HyperFEM.ComputationalModels.projection_rhs!(bk::CompiledBackend, b, lf, jf, W, previous)
    r = (u, v) -> lf(v)
    op0, x0 = previous === nothing ? (nothing, nothing) : previous
    op = op0 isa KernelOperator ? update(op0, r, jf) :
        KernelOperator(r, jf, W, W; jacobian=:matrixfree, _options(bk)...)
    x0 === nothing && (x0 = zero_initial_guess(op))
    residual!(b, op, x0)
    (op, x0)
end

function HyperFEM.ComputationalModels.load_vector!(::CompiledBackend, b, lf, U, V, assem, previous)
    previous isa KernelOperator || error("HyperFEM: load_vector! with the kernel backend needs the operator of linear_system")
    op = update(previous, _load_res(lf), last(HyperFEMKernels.forms(previous)))
    residual!(b, op, zero_initial_guess(op))
    b .*= -1.0
    op
end

# Matrix-free tangent (`CompiledBackend(jacobian = :matrixfree)`, solver stage S3): the Newton's hooks for the
# setup of HyperFEMKernels' `MatrixFreeSolver`, and the state-aware setup of the solver inside its `LaggedAssembled`
# slot (HyperFEM's `PETScSolver` takes the rigid-body modes from the state).
const MFNS = HyperFEMKernels.MatrixFreeSolverNS
HyperFEM.linear_converged(ns::MFNS) = HyperFEMKernels.linear_converged(ns)
HyperFEM.linear_iterations(ns::MFNS) = HyperFEMKernels.linear_iterations(ns)
# `linear_indefinite` exists in HyperFEMKernels from the release after 0.2.2 (S5); with an older engine the matrix-free solver
# never reports an indefinite tangent (the default `false`)
@static if isdefined(HyperFEMKernels, :linear_indefinite)
  HyperFEM.linear_indefinite(ns::MFNS) = HyperFEMKernels.linear_indefinite(ns)
end
HyperFEM.set_tolerance!(ns::MFNS, rtol) = HyperFEMKernels.set_tolerance!(ns, rtol)
HyperFEM.tolerance(ns::MFNS) = HyperFEMKernels.tolerance(ns)
HyperFEM.preconditioner_builds(ns::MFNS) = HyperFEMKernels.preconditioner_builds(ns)
HyperFEM.linear_info(ns::MFNS) = " $(HyperFEMKernels.linear_iterations(ns))"
HyperFEM.Solvers._linear_name(s::MatrixFreeSolver) = "MF-" * uppercase(string(s.krylov))
HyperFEMKernels.numerical_setup_state(ss::SymbolicSetup, A, x) = HyperFEM.numerical_setup_state(ss, A, x)
HyperFEMKernels.numerical_setup_state!(ns::NumericalSetup, A, x) = HyperFEM.numerical_setup_state!(ns, A, x)

# Energy and injectivity step of the drivers' line searches with the kernels (`KernelFunctional`, solver stage S3):
# the functionals live in the step cache (`store`), the energy is re-captured with `update` at every load factor
# (new tables are not built), and the injectivity step reads the increment from an FE function over a buffer of the
# cache, so the pointwise function is compiled once (per β, jmin of the line search).
mutable struct KernelFunctionals
    energy::Any          # KernelFunctional (reduce = :sum) or nothing
    injectivity::Any     # KernelFunctional (reduce = :min) or nothing
    dx::Vector{Float64}  # increment buffer read by `dxh`
    dxh::Any             # FEFunction on V over `dx`
    β::Float64
    jmin::Float64
end
_functionals(store::Base.RefValue{Any}) = store[] === nothing ? (store[] = KernelFunctionals(nothing, nothing, Float64[], nothing, NaN, NaN)) : store[]::KernelFunctionals
_functionals(::Nothing) = KernelFunctionals(nothing, nothing, Float64[], nothing, NaN, NaN)

function HyperFEM.ComputationalModels.energy_function(b::CompiledBackend, e, U, store)
    st = _functionals(store)
    fun = st.energy === nothing ? KernelFunctional(e, U; nthreads=b.nthreads) : update(st.energy, e)
    st.energy = fun
    x -> fun(x)
end

function HyperFEM.ComputationalModels.injectivity_function(b::CompiledBackend, inj, U, V, store)
    st = _functionals(store)
    dΩ, field = inj
    _field = HyperFEM.ComputationalModels._field
    (x, dx, β, jmin) -> begin
        if st.injectivity === nothing || st.β != β || st.jmin != jmin || length(st.dx) != length(dx)
            st.dx = zeros(length(dx))
            st.dxh = FEFunction(V, st.dx)
            duh = st.dxh
            f(∇u, ∇du) = HyperFEM.Solvers.injectivity_step(∇u, ∇du, β, jmin)
            form(u) = ∫(f ∘ (∇(_field(u, field))', ∇(_field(duh, field))'))dΩ
            st.injectivity = KernelFunctional(form, U; reduce=:min, nthreads=b.nthreads)
            st.β, st.jmin = β, jmin
        end
        copyto!(st.dx, dx)
        min(1.0, st.injectivity(x))
    end
end

# State variables stored densely: `KernelState(model, dΩ)` and `KernelState(model, A0, dΩ)`. Their updates run
# with the engine through HyperFEMKernels' `update_state!(updater, ::KernelState, ...)`.
HyperFEMKernels.KernelState(model::PhysicalModel, points) = KernelState(model, initial_state(model), points)
HyperFEMKernels.KernelState(model::PhysicalModel, A0, points) = build_state(KernelState, model, A0, points)

end # module
