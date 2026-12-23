module HyperFEMKernelsExt

# Compiled backend (HyperFEMKernels) for HyperFEM's drivers: `StaticNonlinearModel(...; backend = :compiled)` and
# `StaticLinearModel(...; backend = :compiled)` (and `HarmonicModel`, through the hooks of the linear drivers).
# The first load step builds a `KernelOperator` (an `AffineKernelOperator` for the linear drivers: tables, sparsity
# pattern, colouring); later steps only re-capture the weak form for the new load factor with `update`.

using HyperFEM
using HyperFEM.Backends: CompiledBackend, ConstrainedBackend
using HyperFEM.PhysicalModels: PhysicalModel, initial_state, build_state
using HyperFEM.ComputationalModels: load_form
import HyperFEMKernels
using HyperFEMKernels: KernelOperator, update, KernelState, MatrixFreeSolver
using HyperFEMKernels: KernelFunctional, AffineKernelOperator
using HyperFEMKernels: AbstractKernelOperator, AbstractAffineKernelOperator
using HyperFEMKernels: allocate_matrix_and_vector, assemble_matrix_and_vector!, assemble_matrix!, assemble_vector!
using Gridap.FESpaces: FEFunction
using Gridap: ∫, ∇
using Gridap.Algebra: residual!, jacobian!, zero_initial_guess, SymbolicSetup, NumericalSetup

# options of the backend for a new operator (`jacobian` only where the Newton may use the matrix-free tangent)
_options(b::CompiledBackend) = (nthreads=b.nthreads, linear_maps=b.linear_maps)

# Constraints between dofs (hanging nodes, `constraints` of the static drivers): the kernel operators condense the
# system themselves (Cᵀ r, Cᵀ J C at a filled copy of the state) and the builders below take both backends.
const Compiled = Union{CompiledBackend,ConstrainedBackend{CompiledBackend}}
_options(b::ConstrainedBackend) = (; _options(b.backend)..., constraints=b.constraints)
_jacobian(b::CompiledBackend) = b.jacobian
_jacobian(b::ConstrainedBackend) = b.backend.jacobian

# The Newton fills the constrained dofs of every increment, so that the state stays conforming along the line search
HyperFEM.Solvers.fill_increment!(op::KernelOperator, dx) = HyperFEMKernels.fill_slaves!(dx, op; homogeneous=true)

function HyperFEM.ComputationalModels.build_operator(b::Compiled, res, jac, U, V, assem, previous)
    previous isa AbstractKernelOperator ? update(previous, res, jac) :
        KernelOperator(res, jac, U, V; jacobian=_jacobian(b), _options(b)...)
end

function HyperFEM.ComputationalModels.build_residual_operator(b::Compiled, res, jac, U, V, assem, previous)
    previous isa AbstractKernelOperator ? HyperFEMKernels.update_residual(previous, res) :
        HyperFEM.ComputationalModels.build_operator(b, res, jac, U, V, assem, previous)
end

# Dirichlet projection (`solve!(...; ProjectDirichlet=true)`): the linearised problem
# jac(uh, du, v) = -res(uh, v) on ∆U is the operator r(du, v) = jac(uh, du, v) + res(uh, v),
# j(du, ddu, v) = jac(uh, ddu, v), evaluated at du = 0: the residual there is res(uh, v) plus the
# contribution of the Dirichlet increment stored in ∆U, and the Jacobian is the tangent. The
# operator of the previous step is reused (`update`): same spaces, pattern and colouring. The system
# is assembled into the tangent and the residual of the Newton cache, whose pattern (that of the
# model's operator on U, V) is the one of this operator (∆U shares the free dofs of U).
function HyperFEM.ComputationalModels.dirichlet_projection!(bk::Compiled, A, b, res, jac, uh, ∆U, V, assem, previous)
    r(du, v) = jac(uh, du, v) + res(uh, v)
    j(du, ddu, v) = jac(uh, ddu, v)
    op = previous isa AbstractKernelOperator ? update(previous, r, j) :
        KernelOperator(r, j, ∆U, V; jacobian=_jacobian(bk), _options(bk)...)
    _check_pattern(A, op, previous)
    x0 = zero_initial_guess(op)
    residual!(b, op, x0)
    b .*= -1.0
    jacobian!(A, op, x0)
    op
end

# Linear problems (`StaticLinearModel`, `HarmonicModel`, the mass matrices of `TransientModel`): an
# `AffineKernelOperator`, which assembles K of bf(du, v) and b = lf - K_fD u_D (the Dirichlet lift, linear in the
# Dirichlet values of U read at every assembly) in one pass. Re-assembly re-captures the forms with `update` (same
# tables, pattern and colouring); a new load alone keeps the bilinear form (`update(op, lf)`). The load is
# `load_form(lf, V)`, shared with the lazy backend (a linear form returning zero is no load).

# `K` was allocated from the pattern of a previous operator (or of the model's operator, for the Dirichlet
# projection): `update` keeps it unless fallback terms (assembled by Gridap) changed the pattern, which the
# setup of the model could not follow. `matches_pattern` compares the structure (a matrix-free Jacobian always matches:
# it is prepared, not assembled).
function _check_pattern(K, op, previous)
    HyperFEMKernels.same_pattern(op, previous) || HyperFEMKernels.matches_pattern(K, op) ||
        error("HyperFEM: the sparsity pattern of the kernel operator does not match the matrix it assembles into")
end

# K and, with a linear form (even one returning zero: b = -K_fD u_D), b; without one `b` is not touched
_assemble!(K, b, op, ::Nothing) = assemble_matrix!(K, op)
_assemble!(K, b, op, lf) = assemble_matrix_and_vector!(K, b, op)

function HyperFEM.ComputationalModels.linear_system(bk::Compiled, bf, lf, U, V, assem)
    K, b, op = HyperFEM.ComputationalModels.allocate_linear_system(bk, bf, lf, U, V, assem)
    _assemble!(K, b, op, lf)
    K, b, op
end

# the operator and the arrays of `linear_system` without assembling (zeroed `b`)
function HyperFEM.ComputationalModels.allocate_linear_system(bk::Compiled, bf, lf, U, V, assem)
    op = AffineKernelOperator(bf, load_form(lf, V), U, V; _options(bk)...)
    K, b = allocate_matrix_and_vector(op)
    fill!(b, zero(eltype(b)))
    K, b, op
end

function HyperFEM.ComputationalModels.linear_system!(bk::Compiled, K, b, bf, lf, U, V, assem, previous)
    op = previous isa AbstractAffineKernelOperator ? update(previous, bf, load_form(lf, V)) :
        AffineKernelOperator(bf, load_form(lf, V), U, V; _options(bk)...)
    _check_pattern(K, op, previous)
    _assemble!(K, b, op, lf)
    op
end

# right-hand side of an L2Projector: a load-only operator (no mass form); the next projections change the load
# (a new field x) without building new tables
function HyperFEM.ComputationalModels.projection_rhs!(bk::CompiledBackend, b, lf, W, previous)
    op = previous === nothing ? AffineKernelOperator(nothing, lf, W, W; _options(bk)...) : update(previous, lf)
    assemble_vector!(b, op)
    op
end

function HyperFEM.ComputationalModels.load_vector!(::Compiled, b, lf, U, V, assem, previous)
    previous isa AbstractAffineKernelOperator ||
        throw(ArgumentError("HyperFEM: load_vector! with the compiled backend needs the operator of linear_system"))
    op = update(previous, load_form(lf, V))
    assemble_vector!(b, op)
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

# The geometry tables of the states, kept by triangulation, are dropped at every mesh change of an adaptive model
__init__() = push!(HyperFEM.ComputationalModels.MESH_CHANGE_HOOKS, HyperFEMKernels.empty_caches!)

# States after an adaptation: the gather of a QuadratureTransfer on the dense matrices
function HyperFEM.ComputationalModels.transfer!(new::KernelState, Q::HyperFEM.ComputationalModels.QuadratureTransfer,
                                                old::KernelState)
    HyperFEM.ComputationalModels._gather_states!(new.values, Q, old.values)
    new
end

end # module
