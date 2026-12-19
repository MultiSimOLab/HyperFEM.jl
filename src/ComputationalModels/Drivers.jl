

function midpoint_update!(v, x⁺, x⁻, Δt)
  v .*= -1.0
  v .-= (2.0 / Δt) * x⁻
  v .+= (2.0 / Δt) * x⁺
end


"""
    update_velocity!

Update the velocity field `vh` based on the current displacement field `xh⁺`
and the previous displacement `xh⁻` using a midpoint time-stepping scheme.
The velocity is updated in place.
"""
function update_velocity!(vh, xh⁺, xh⁻, Δt)
  midpoint_update!(get_free_dof_values(vh), get_free_dof_values(xh⁺), get_free_dof_values(xh⁻), Δt)
  midpoint_update!(get_dirichlet_dof_values(vh), get_dirichlet_dof_values(xh⁺), get_dirichlet_dof_values(xh⁻), Δt)
  return vh
end


"""
    update_displacements!

Update the old displacement field `xh⁻` with the new displacement field `xh⁺`.
The update is performed in place, modifying `xh⁻` to match both the free dof values
and the dirichlet dof values of `xh⁺`.
"""
function update_displacements!(xh⁻, xh⁺)
  x = get_free_dof_values(xh⁻)
  x .= get_free_dof_values(xh⁺)
  x_dir = get_dirichlet_dof_values(xh⁻)
  x_dir .= get_dirichlet_dof_values(xh⁺)
  return xh⁻
end


abstract type ComputationalModel end

get_state(::ComputationalModel) = @abstractmethod
get_measure(::ComputationalModel) = @abstractmethod
get_spaces(::ComputationalModel) = @abstractmethod
"Dirichlet applicators of the spaces a model updates (see `dirichlet_applicator`)."
get_applicators(::ComputationalModel) = @abstractmethod
get_trial_space(m::ComputationalModel) = get_spaces(m)[1]
get_test_space(m::ComputationalModel) = get_spaces(m)[2]

function solve!(::ComputationalModel, ::Float64)
    @abstractmethod
end

# Convergence, verbosity and step messages of the nonlinear solver of a model. HyperFEM's `NewtonRaphson`
# answers through its log; other solvers add their own methods.
nls_converged(nls::NewtonRaphson) = Solvers.converged(nls)
nls_message(nls::NewtonRaphson, msg) = Solvers.verbosity(nls) >= 1 && print(msg)
nls_verbosity(nls::NewtonRaphson) = Solvers.verbosity(nls)
nls_converged(nls::NonlinearSolver) = error("HyperFEM: the drivers cannot tell whether $(typeof(nls)) converged; " *
    "use NewtonRaphson or add a method of HyperFEM.ComputationalModels.nls_converged")
nls_message(::NonlinearSolver, msg) = nothing
nls_verbosity(::NonlinearSolver) = 0
nls_reset!(nls::NewtonRaphson) = Solvers.reset!(nls.log)
nls_reset!(::NonlinearSolver) = nothing
"Iterations of the last solve (the growth of the increment asks for it; unknown solvers never grow it)."
nls_iterations(nls::NewtonRaphson) = num_iterations(nls)
nls_iterations(::NonlinearSolver) = typemax(Int)

# Output of the incremental drivers: `verbose = 1` one line per attempt and a summary of the run;
# `verbose ≥ 2` a header per step before solving (the solver prints its iterations) and the summary.
function step_header(v::Int, n::Int, Λ, ΔΛ)
    v >= 2 || return
    printstyled(@sprintf("━━ Step %d ━━ Λ = %.4f  ΔΛ = %.4f ━━\n", n, Λ, ΔΛ); bold=true)
end
function step_line(v::Int, nls::NewtonRaphson, n::Int, Λ, ΔΛ, ok::Bool, t, grown::Bool=false)
    v == 1 || return
    r = residual_history(nls)[end]
    np = count(==(:projected), mode_history(nls))
    @printf("step %4d  Λ = %.4f  ΔΛ = %.4f  it = %3d  ‖R‖ = %.3e  ", n, Λ, ΔΛ, num_iterations(nls), r)
    printstyled(ok ? "✓" : "✗ → bisect"; color=ok ? :green : :yellow)
    np > 0 && print("  (projected $np)")
    grown && printstyled("  ↑ ΔΛ"; color=:cyan)
    @printf("  %.2f s\n", t)
end
step_line(v::Int, ::NonlinearSolver, n, Λ, ΔΛ, ok, t, grown=false) = nothing
function run_summary(v::Int, nls::NewtonRaphson, Λ, nsteps::Int, nbisect::Int, t)
    v >= 1 || return
    @printf("Λ = %.4f reached: %d steps, %d bisections, %.2f s\n", Λ, nsteps, nbisect, t)
    print_summary(nls.log)
end
run_summary(v::Int, ::NonlinearSolver, Λ, nsteps, nbisect, t) = nothing


#*******************************************************************************
#    					 Caches of the drivers
#*******************************************************************************

"""
    NonlinearStepCache(nls, nls_cache, x, x⁻, assem, backend, op)

Work data of the incremental nonlinear drivers, typed so that the hot path of the drivers has no
dynamic dispatch: the nonlinear solver `nls` and its cache, the free values `x` of the state and
`x⁻` of the last converged step, the assembler `assem` of the lazy backend (`nothing` for the
others), the `backend` and its operator `op` of the current step (rebuilt or updated by
`build_operator` at every step, hence a field of a fixed type), and the backend operator of
the Dirichlet projection, `projection` (`nothing` until the first projection and for the lazy
backend; the kernel operator on `∆U` of the compiled one, reused with `update`; its type depends on
the backend, so it is untyped — one dynamic dispatch per projected step). The projection system
itself lives in the tangent, residual and increment of `nls_cache` (`dirichlet_projection!`).
"""
mutable struct NonlinearStepCache{N<:NonlinearSolver,C,X<:AbstractVector,A,B<:AbstractBackend,O}
    const nls::N
    const nls_cache::C
    const x::X
    const x⁻::X
    const assem::A
    const backend::B
    op::O
    projection::Any
    const functionals::Base.RefValue{Any}   # the backend's energy / injectivity functionals (`nothing` for the lazy backend)
end

NonlinearStepCache(nls, nls_cache, x, x⁻, assem, backend, op, functionals=Ref{Any}(nothing)) =
    NonlinearStepCache{typeof(nls),typeof(nls_cache),typeof(x),typeof(assem),typeof(backend),typeof(op)}(
        nls, nls_cache, x, x⁻, assem, backend, op, nothing, functionals)

"""
    LinearSystemCache(ns, K, b, x, assem, backend, op)

Work data of [`StaticLinearModel`](@ref): the numerical setup `ns` of the linear solver, the matrix
`K`, the right-hand side `b`, the solution `x`, the assembler `assem` of the lazy backend, the
`backend` and its operator `op` (`nothing` for the lazy backend; the operator of the last assembly
for the others, whose form changes between the system, the matrix alone and the load vectors, hence
untyped). `stale` records that `K` was re-assembled since the last numerical setup: the solves update
the setup (the factorisation of a direct solver) only then (`numerical_setup!(cache)`); code that
changes `K` by other means sets it.

The model builds its cache without values (`assembled = false`: `K` not assembled; `ns === nothing`; the
symbolic setup `ss` kept): the first solve assembles and creates the numerical setup. `loaded` records that `b`
holds the vector of the model's own linear form (true for a model without one). This constructor, with a
numerical setup already built, gives an assembled cache.
"""
mutable struct LinearSystemCache{NS,TK,TB,TX,A,B<:AbstractBackend,SS}
    ns::Union{Nothing,NS}
    const K::TK
    const b::TB
    const x::TX
    const assem::A
    const backend::B
    op::Any
    stale::Bool
    assembled::Bool
    loaded::Bool
    const ss::SS
end

LinearSystemCache(ns, K, b, x, assem, backend, op) =
    LinearSystemCache{typeof(ns),typeof(K),typeof(b),typeof(x),typeof(assem),typeof(backend),Nothing}(
        ns, K, b, x, assem, backend, op, false, true, true, nothing)

# cache of a model that has assembled nothing yet: the numerical setup is created at the first solve
function _unassembled_cache(ss, K, b, x, assem, backend, op, loaded)
    NS = Base.promote_op(numerical_setup, typeof(ss), typeof(K))
    LinearSystemCache{NS,typeof(K),typeof(b),typeof(x),typeof(assem),typeof(backend),typeof(ss)}(
        nothing, K, b, x, assem, backend, op, false, false, loaded, ss)
end

"Numerical setup of the linear solver for `K`: created at the first call, then updated only if `K` changed."
function Algebra.numerical_setup!(c::LinearSystemCache{NS}) where {NS}
    c.assembled || error("HyperFEM: the linear system is not assembled yet: solve the model or call " *
                         "HyperFEM.ComputationalModels.ensure_assembled!(m) first")
    if c.ns === nothing
        c.ns = numerical_setup(c.ss, c.K)
        c.stale = false
    elseif c.stale
        numerical_setup!(c.ns, c.K)
        c.stale = false
    end
    return c.ns::NS
end



"""
    assembler(backend, assem, U, V)

Assembler of the drivers for `backend`: `LazyBackend` assembles with the Gridap assembler `assem`
(`SparseMatrixAssembler(U, V)` when `assem === nothing`, the default of the drivers); the other
backends assemble with their own kernels and accept no assembler (`assem_U` must be left to its
default), failing with a clear error otherwise.
"""
assembler(::LazyBackend, ::Nothing, U, V) = SparseMatrixAssembler(U, V)
assembler(::LazyBackend, assem, U, V) = assem
assembler(::AbstractBackend, ::Nothing, U, V) = nothing
assembler(b::AbstractBackend, assem, U, V) =
    error("HyperFEM: backend :$(Backends.backend_name(b)) assembles with its own kernels and takes no assembler " *
          "(got $(typeof(assem))); custom assemblers are only supported by backend = :lazy")

#*******************************************************************************	
#    					 StaticNonlinearModel
#*******************************************************************************	

"""
    build_operator(backend, res, jac, U, V, assem, previous)

Algebraic operator used by the drivers. `LazyBackend` (default) builds Gridap's `FEOperator`;
`CompiledBackend` is provided by the HyperFEMKernels extension (`using HyperFEMKernels`).
`previous` is the operator of the previous load step (or `nothing`), so that a backend can reuse
its structure.
"""
build_operator(::LazyBackend, res, jac, U, V, assem, previous) =
    get_algebraic_operator(FEOperator(res, jac, U, V, assem))
build_operator(b::AbstractBackend, res, jac, U, V, assem, previous) = Backends.not_available(b, "the drivers")

# the operator of a stage whose Jacobian is never evaluated (explicit stages of TransientModel): a backend may
# update only the residual of `previous` and keep its Jacobian; by default the full operator
build_residual_operator(b::AbstractBackend, res, jac, U, V, assem, previous) = build_operator(b, res, jac, U, V, assem, previous)

"""
    dirichlet_projection!(backend, A, b, res, jac, uh, ∆U, V, assem, previous) -> op

Linear system of the Dirichlet projection (`solve!` with `ProjectDirichlet=true`), assembled into
the tangent `A` and the residual `b` of the Newton cache: `A du = b` is `jac(uh, du, v) = -res(uh, v)`
for `du` in `∆U`, whose Dirichlet values hold the increment of the conditions of the step and are
lifted to `b`. `∆U` shares the free dofs of the trial space of the model, so `A` has the pattern of
the tangent (the backend must assemble into it; the system is then solved with the numerical setup
of the cache, no second matrix nor factorisation structure per step). Returns the operator used,
handed back as `previous` in the next step so that a backend can reuse its structure (`nothing` the
first time). `LazyBackend` assembles with the Gridap assembler `assem` of the model;
`CompiledBackend` is provided by the HyperFEMKernels extension.
"""
function dirichlet_projection!(::LazyBackend, A, b, res, jac, uh, ∆U, V, assem, previous)
    l(v) = -1.0 * res(uh, v)
    a(du, v) = jac(uh, du, v)
    du = get_trial_fe_basis(∆U)
    v = get_fe_basis(V)
    data = collect_cell_matrix_and_vector(∆U, V, a(du, v), l(v), zero(∆U))
    assemble_matrix_and_vector!(A, b, assem, data)
    nothing
end
dirichlet_projection!(bk::AbstractBackend, A, b, res, jac, uh, ∆U, V, assem, previous) = Backends.not_available(bk, "the Dirichlet projection")

# Tangent, residual and increment of a Newton cache for the projection, and its numerical setup
# (HyperFEM's `NewtonCache`; Gridap's `NewtonRaphsonCache` has the same fields)
projection_system(c) = (c.A, c.b, c.dx)
projection_setup!(c::NewtonCache, x) = numerical_setup!(c, x)
projection_setup!(c, x) = numerical_setup!(c.ns, c.A)

"""
    StaticNonlinearModel(res, jac, U, V, dirichlet; nls, xh, xh⁻, neumann=nothing, backend=:lazy,
                         injectivity=nothing, energy=nothing, tangent_switch=nothing, state_updater=nothing,
                         physics=nothing, t_end=nothing, constraints=nothing)

Incremental nonlinear model: `res(Λ)` and `jac(Λ)` are the forms at the stage Λ, `dirichlet` the
`BoundaryConditions` of `U` and `neumann` the [`NeumannConditions`](@ref) added at the load of every step.
`backend` (`:lazy`, `:compiled` or an [`AbstractBackend`](@ref)) evaluates and assembles the forms; `injectivity`,
`energy` and `tangent_switch` are hooks of the Newton solver; `state_updater(xh, xh⁻)` updates the physics after
every converged step. `physics` with `t_end` (the time the load takes, from t = 0) receives
`update_time_step!(physics, t_end ΔΛ)` before every attempt, bisections included. `constraints` are the
constraints between the dofs of `U` on a mesh with hanging nodes (`hanging_constraints(forest, V)`, a tuple per
field for a multi-field space): the state stays conforming (its slave dofs are the interpolation of their masters)
whenever it is read. See [The static model](@ref) and [Meshes with hanging nodes](@ref).
"""
struct StaticNonlinearModel{A,B,C,D,E,F,G,H} <: ComputationalModel
    res::A
    jac::B
    spaces::C
    dirichlet::D
    neumann::E
    applicators::F
    caches::G
    hooks::H

    function StaticNonlinearModel(
        res::Function, jac::Function, U, V, dirbc;
        neumann=nothing,
        assem_U=nothing,
        nls::NonlinearSolver=NewtonRaphson(LUSolver(); maxiter=10, rtol=1.e-8, verbose=1),
        xh::FEFunction=FEFunction(U, zero_free_values(U)),
        xh⁻::FEFunction=FEFunction(U, zero_free_values(U)),
        backend=:lazy,
        injectivity=nothing,
        energy=nothing,
        tangent_switch=nothing,
        state_updater=nothing,
        physics=nothing,
        t_end=nothing,
        constraints=nothing)

        t_end = _loading_time(physics, t_end)
        ∆U = TrialFESpace(U, dirbc, 0.0)
        Un = get_fe_space(xh⁻)
        state_updater === nothing || Un !== U || throw(ArgumentError("HyperFEM: `state_updater` needs `xh⁻` on a " *
            "trial space of its own: on the space of `xh` it would hold the Dirichlet values of the new step"))
        app_U = dirichlet_applicator(U, dirbc)
        applicators = (app_U, dirichlet_applicator(∆U, dirbc), Un === U ? app_U : dirichlet_applicator(Un, dirbc))
        TrialFESpace!(U, app_U, 0.0)
        spaces = (U, V, ∆U, Un)
        x = get_free_dof_values(xh)
        x⁻ = get_free_dof_values(xh⁻)
        hooks = (injectivity=_injectivity_hook(injectivity), energy=energy, tangent_switch=tangent_switch,
                 state_updater=state_updater, states=(xh, xh⁻), physics=physics, t_end=t_end)
        _res = with_neumann(res(1.0), neumann, 1.0)
        _jac = jac(1.0)
        bk = constrained(as_backend(backend), constraints, U, V)
        bk isa ConstrainedBackend && !(nls isa NewtonRaphson) && throw(ArgumentError(
            "HyperFEM: constraints between dofs need HyperFEM's NewtonRaphson (it fills the constrained dofs of every " *
            "increment); got $(typeof(nls))"))
        bk isa ConstrainedBackend &&
            check_skeleton(bk, V, _res(xh, get_fe_basis(V)), _jac(xh, get_trial_fe_basis(U), get_fe_basis(V)))
        assem = assembler(bk, assem_U, U, V)
        op = build_operator(bk, _res, _jac, U, V, assem, nothing)
        functionals = Ref{Any}(nothing)
        nls_cache = instantiate_caches(x, nls, model_operator(hooks, spaces, neumann, op, 1.0, 1.0; backend=bk, store=functionals))
        caches = NonlinearStepCache(nls, nls_cache, x, x⁻, assem, bk, op, functionals)

        A, B, C = typeof(res), typeof(jac), typeof(spaces)
        D, E, F, G, H = typeof(dirbc), typeof(neumann), typeof(applicators), typeof(caches), typeof(hooks)
        return new{A,B,C,D,E,F,G,H}(res, jac, spaces, dirbc, neumann, applicators, caches, hooks)
    end
end

_injectivity_hook(::Nothing) = nothing
_injectivity_hook(dΩ::Measure) = (dΩ, nothing)
_injectivity_hook(inj::Tuple{Measure,Int}) = inj
_injectivity_hook(inj) = error("HyperFEM: `injectivity` must be a Measure or a tuple (Measure, field index); got $(typeof(inj))")

# The load of the static driver takes the time t_end (from t = 0): a step of stage ΔΛ lasts t_end ΔΛ
_loading_time(::Nothing, ::Nothing) = nothing
_loading_time(physics, ::Nothing) = throw(ArgumentError(
  "HyperFEM: `physics` needs `t_end`, the time the load takes (Δt = t_end ΔΛ)"))
_loading_time(::Nothing, ::Any) = throw(ArgumentError("HyperFEM: `t_end` needs `physics`, the model of the time step"))
_loading_time(physics::PhysicalModel, t_end::Real) = 0 < t_end < Inf ? Float64(t_end) :
  throw(ArgumentError("HyperFEM: `t_end` must be positive and finite (got $t_end)"))
_loading_time(physics, t_end) = throw(ArgumentError("HyperFEM: `physics` is a PhysicalModel and `t_end` a number"))

_time_step!(::Nothing, ::Nothing, ΔΛ) = nothing
_time_step!(physics, t_end::Float64, ΔΛ) = (update_time_step!(physics, t_end * ΔΛ); nothing)

# A hook of the converged steps, called with the FE functions `(xh, xh⁻)` of the model (the same objects)
_converged_hook(::Nothing, states) = nothing
_converged_hook(f, states) = (f(states...); nothing)

_field(uh, ::Nothing) = uh
_field(uh, i::Int) = uh[i]

"""
    injectivity_step(m::StaticNonlinearModel, xh, dxh, β, jmin) -> α

Injectivity step of the model (`injectivity = …`) from the state `xh` along the increment `dxh`.
"""
function Solvers.injectivity_step(m::StaticNonlinearModel, xh, dxh, β, jmin)
    inj = m.hooks.injectivity
    inj === nothing && error("HyperFEM: the model has no `injectivity = …` measure for the injectivity step")
    injectivity_step(inj[1], _field(xh, inj[2]), _field(dxh, inj[2]), β, jmin)
end

# The operator handed to the Newton: the operator of the backend with the hooks of the model at the
# stage Λ and the load loadΛ of the step. The energy and the injectivity step are evaluated by the
# `backend` (`energy_function`, `injectivity_function`): Gridap's lazy evaluation by default, the
# kernels of the compiled backend (extension), which keep their functionals in `store` between steps.
function model_operator(hooks, spaces, neumann, op, Λ, loadΛ; backend::AbstractBackend=LazyBackend(), store=nothing)
    U, V = spaces[1], spaces[2]
    inj = hooks.injectivity
    ms = inj === nothing ? nothing : injectivity_function(backend, inj, U, V, store)
    en = hooks.energy === nothing ? nothing : energy_function(backend, with_neumann_energy(hooks.energy(Λ), neumann, loadΛ), U, store)
    ModelOperator(op; max_step=ms, energy=en, tangent_switch=hooks.tangent_switch)
end
model_operator(m::StaticNonlinearModel, op, Λ=1.0, loadΛ=1.0) =
    model_operator(m.hooks, m.spaces, m.neumann, op, Λ, loadΛ; backend=m.caches.backend, store=m.caches.functionals)

"""
    energy_function(backend, e, U, store) -> x -> Float64

Energy of the model at the free values `x` for the functional `e(uh)` (a `DomainContribution`):
Gridap's lazy `sum` for any backend without its own evaluation; the compiled backend evaluates it
with the kernels (`KernelFunctional`, kept in `store` and updated with the load factor).
"""
energy_function(::AbstractBackend, e, U, store) = x -> sum(e(FEFunction(U, x)))

"""
    injectivity_function(backend, inj, U, V, store) -> (x, dx, β, jmin) -> α

Injectivity step of the model (`inj = (dΩ, field)`) from the free values `x` along the increment
`dx` (numbered as `V`): Gridap's lazy minimum over the quadrature points by default; the compiled
backend takes the pointwise minimum with the kernels, the increment read from an FE function.
"""
injectivity_function(::AbstractBackend, inj, U, V, store) =
    (x, dx, β, jmin) -> injectivity_step(inj[1], _field(FEFunction(U, x), inj[2]), _field(FEFunction(V, dx), inj[2]), β, jmin)

# Getters
get_state(m::StaticNonlinearModel) = FEFunction(get_trial_space(m), m.caches.x)
get_measure(m::StaticNonlinearModel) = m.res.dΩ
get_spaces(m::StaticNonlinearModel) = m.spaces
get_applicators(m::StaticNonlinearModel) = m.applicators
get_assemblers(m::StaticNonlinearModel) = m.caches.assem



function dirichlet_preconditioning!(x::Vector{Float64}, m::StaticNonlinearModel, Λ::Float64, ∆Λ::Float64, nls::NewtonRaphson, load=identity)
    duh = get_dirichlet_preconditioner(m, Λ, ∆Λ, load)
    # safe load factor: the injectivity step of the line search along the Dirichlet increment
    α = dirichlet_step(nls.linesearch, m, get_state(m), duh)
    x .+= α .* get_free_dof_values(duh)
    return α
end

# Safe load factor of the Dirichlet projection for each line search
dirichlet_step(ls::Solvers.AbstractLineSearch, m, xh, dxh) = update_cellstate!(ls, xh, dxh)
dirichlet_step(ls::InjectivityLS, m, xh, dxh) = injectivity_step(m, xh, dxh, ls.β, ls.jmin)

function dirichlet_preconditioning!(x::Vector{Float64}, m::StaticNonlinearModel, Λ::Float64, ∆Λ::Float64, ::Any, load=identity)
    duh = get_dirichlet_preconditioner(m, Λ, ∆Λ, load)
    x .+= get_free_dof_values(duh)
    return 1.0
end


"""
    get_dirichlet_preconditioner(m, Λ, ∆Λ, load=identity) -> duh

Increment of the Dirichlet projection from the state of `m` at the stage `Λ - ∆Λ` to the stage `Λ`
(`dirichlet_projection!` on the Newton cache of the model). `duh` is an `FEFunction` of `∆U` over the
increment vector of the Newton cache: it is valid until the next Newton solve or projection.
"""
function get_dirichlet_preconditioner(m::StaticNonlinearModel, Λ::Float64, ∆Λ::Float64, load=identity)
    _, V, ∆U = m.spaces
    uh = get_state(m)
    # increment of the Dirichlet values between the stages Λ - ∆Λ and Λ (loads load(Λ - ∆Λ) and load(Λ))
    TrialFESpace!(∆U, m.applicators[2], load(Λ), load(Λ) - load(Λ - ∆Λ); stage=(Λ, ∆Λ))
    res = with_neumann(m.res(Λ - ∆Λ), m.neumann, load(Λ - ∆Λ))
    jac = m.jac(Λ - ∆Λ)
    c = m.caches
    A, b, dx = projection_system(c.nls_cache)
    c.projection = dirichlet_projection!(c.backend, A, b, res, jac, uh, ∆U, V, c.assem, c.projection)
    ns = projection_setup!(c.nls_cache, c.x)
    Algebra.solve!(dx, ns, b)
    fill_slaves!(dx, c.backend, ∆U)         # the increment of the constrained dofs, with the increment of the conditions
    return FEFunction(∆U, dx)
end
#*******************************************************************************
#    					 StaticLinearModel
#*******************************************************************************

"""
    load_form(lf, V) -> lf or nothing

The load of the linear drivers (both backends): `nothing` without a linear form or when `lf` returns zero
(`l(v) = 0.0`, no load: the vector is the Dirichlet lift alone), `lf` when it returns integrals; a nonzero number
is an `ArgumentError`, never ignored.
"""
function load_form(lf, V)
    lf === nothing && return nothing
    c = lf(get_fe_basis(V))
    c isa Number || return lf
    iszero(c) || throw(ArgumentError("HyperFEM: a linear form must return integrals or zero (got $c)"))
    nothing
end
_no_load(v) = DomainContribution()

"""
    linear_system(backend, bf, lf, U, V, assem) -> (K, b, op)

Matrix `K` of the bilinear form `bf` and vector `b` of the linear form `lf`, with the Dirichlet lift of
`U` (the Dirichlet values of `U` are moved to the right-hand side), as Gridap's `AffineFEOperator`.
With `lf === nothing` only `K` is assembled and `b` is allocated and zeroed. `op` is the operator
of the backend (`nothing` for `:lazy`), handed back to `linear_system!` and
`load_vector!` so that a backend can reuse its structure. `CompiledBackend` is provided by
the HyperFEMKernels extension (`using HyperFEMKernels`).
"""
function linear_system(::LazyBackend, bf, lf, U, V, assem)
    if lf === nothing
        K = assemble_matrix(bf, assem, U, V)
        b = allocate_in_range(K)
        fill!(b, zero(eltype(b)))
    else
        op = AffineFEOperator(bf, something(load_form(lf, V), _no_load), U, V, assem)
        K, b = get_matrix(op), get_vector(op)
    end
    K, b, nothing
end
linear_system(b::AbstractBackend, args...) = Backends.not_available(b, "the linear drivers")

"""
    allocate_linear_system(backend, bf, lf, U, V, assem) -> (K, b, op)

`K`, `b` and the operator of [`linear_system`](@ref) allocated without assembling their values (zeroed `b`):
`linear_system!` assembles them later.
"""
function allocate_linear_system(::LazyBackend, bf, lf, U, V, assem)
    u = get_trial_fe_basis(U)
    v = get_fe_basis(V)
    if lf === nothing
        K = allocate_matrix(assem, collect_cell_matrix(U, V, bf(u, v)))
        b = allocate_in_range(K)
    else
        l = something(load_form(lf, V), _no_load)
        K, b = allocate_matrix_and_vector(assem, collect_cell_matrix_and_vector(U, V, bf(u, v), l(v), zero(U)))
    end
    fill!(b, zero(eltype(b)))
    K, b, nothing
end
allocate_linear_system(b::AbstractBackend, args...) = Backends.not_available(b, "the linear drivers")

"""
    linear_system!(backend, K, b, bf, lf, U, V, assem, op) -> op

Re-assembles in place the system of `linear_system`: `K` and `b` with the current Dirichlet
values of `U`, or only `K` when `lf === nothing`. Returns the operator to hand back in the next call.
"""
function linear_system!(::LazyBackend, K, b, bf, lf, U, V, assem, op)
    if lf === nothing
        assemble_matrix!(bf, K, assem, U, V)
    else
        u = get_trial_fe_basis(U)
        v = get_fe_basis(V)
        l = something(load_form(lf, V), _no_load)
        data = collect_cell_matrix_and_vector(U, V, bf(u, v), l(v), zero(U))
        assemble_matrix_and_vector!(K, b, assem, data)
    end
    nothing
end
linear_system!(b::AbstractBackend, args...) = Backends.not_available(b, "the linear drivers")

"""
    load_vector!(backend, b, lf, U, V, assem, op) -> op

Vector of the linear form `lf` alone (no Dirichlet lift), as Gridap's `assemble_vector!`; used for
the right-hand sides of a [`StaticLinearModel`](@ref) with several linear forms. Returns the operator
to hand back in the next call.
"""
function load_vector!(::LazyBackend, b, lf, U, V, assem, op)
    l = load_form(lf, V)
    l === nothing ? fill!(b, zero(eltype(b))) : assemble_vector!(l, b, assem, V)
    nothing
end
load_vector!(b::AbstractBackend, args...) = Backends.not_available(b, "the linear drivers")

"""
    StaticLinearModel(lf, bf, U, V, dirichlet; assem_U, ls, xh, backend=:lazy, constraints=nothing)
    StaticLinearModel(bf, U, V, dirichlet; assem_U, ls, xh, backend=:lazy, constraints=nothing)
    StaticLinearModel(lfs::Vector, bf, U0, V0, dirichlet; assem_U, ls, backend=:lazy, constraints=nothing)

Linear problem `bf(u, v) = lf(v)`. With a linear form `lf` the system is the matrix and the vector;
without one (`lf = nothing`) only the matrix (the right-hand side is given to `solve!` or built by
the model's functors); with a vector of linear forms `lfs` one matrix is solved for several
right-hand sides on the repeated spaces of `U0`, `V0`. The constructor only allocates: the first solve
(`solve!` or a functor, whatever `Assembly`) assembles the system with the Dirichlet values and
parameters of that moment and factorises the matrix (numerical setup of `ls`); later solves do it
again only when re-assembled (`Assembly = true`). `HyperFEM.ComputationalModels.ensure_assembled!(m)`
assembles a model that has not been solved yet (to read `m.caches.K`).
`backend` selects who assembles (see `linear_system`): `:lazy` (default), `:compiled`
(HyperFEMKernels extension, `using HyperFEMKernels`) or an [`AbstractBackend`](@ref); `assem_U`
is a custom Gridap assembler for the lazy backend only (see `assembler`). `constraints` are the constraints between
the dofs of `U` on a mesh with hanging nodes (`hanging_constraints(forest, V)`; see [Meshes with hanging nodes](@ref)):
the solution is conforming. With constraints, the solve with a given right-hand side and the two functors (solve with
the matrix, L2 projection) are not available yet.
"""
struct StaticLinearModel{A,B,C,D,E} <: ComputationalModel
    lf::A
    bf::B
    spaces::C
    dirichlet::D
    caches::E

    function StaticLinearModel(
        lf::Union{Nothing,Function,AbstractVector{<:Function}}, bf::Function, U0, V0, dirbc;
        assem_U=nothing,
        ls::LinearSolver=LUSolver(),
        xh::Union{Nothing,FEFunction}=nothing,
        backend=:lazy,
        constraints=nothing)

        multi = lf isa AbstractVector
        spaces = multi ? repeat_spaces(length(lf), U0, V0) : (U0, V0)
        bk = constrained(as_backend(backend), constraints, U0, V0)
        if bk isa ConstrainedBackend
            v = get_fe_basis(V0)
            check_skeleton(bk, V0, bf(get_trial_fe_basis(U0), v), (l(v) for l in (multi ? lf : (lf,)) if l isa Function)...)
        end
        assem = assembler(bk, assem_U, U0, V0)
        K, b, op = allocate_linear_system(bk, bf, multi ? nothing : lf, U0, V0, assem)
        x = multi ? repeated_allocate_in_domain(length(lf), K) :
            get_free_dof_values(xh === nothing ? FEFunction(U0, zero_free_values(U0)) : xh)
        fill!(x, zero(eltype(x)))
        caches = _unassembled_cache(symbolic_setup(ls, K), K, b, x, assem, bk, op, !(lf isa Function))

        A, B, C = typeof(lf), typeof(bf), typeof(spaces)
        D, E = typeof(dirbc), typeof(caches)
        return new{A,B,C,D,E}(lf, bf, spaces, dirbc, caches)
    end

    function (m::StaticLinearModel)(x::AbstractVector; Assembly=false)
        U, V = m.spaces
        c = m.caches
        no_constraints(c.backend, "the solve of a StaticLinearModel with the matrix alone")
        Assembly ? assemble_stiffness!(m, m.bf, U, V, c.assem) : ensure_assembled!(m)
        c.b .= x
        Algebra.solve!(x, numerical_setup!(c), c.b)
        return x
    end

    # L2 projection of `xh`: the load vector ∫(xh v) dMeasure assembled by the backend of the model (no Dirichlet lift)
    function (m::StaticLinearModel)(xh::SingleFieldFEFunction; Measure=nothing, Assembly=false, kwargs...)
        x_ = get_free_dof_values(xh)
        U, V = m.spaces
        c = m.caches
        no_constraints(c.backend, "the L2 projection of a StaticLinearModel")
        Assembly ? assemble_stiffness!(m, m.bf, U, V, c.assem) : ensure_assembled!(m)
        c.op = load_vector!(c.backend, c.b, (v) -> ∫(xh * v)Measure, U, V, c.assem, c.op)
        Algebra.solve!(x_, numerical_setup!(c), c.b)
        return x_
    end
end

StaticLinearModel(bf::Function, U, V, dirbc; kwargs...) = StaticLinearModel(nothing, bf, U, V, dirbc; kwargs...)

# Backend of the model
get_backend(m::StaticLinearModel) = m.caches.backend

# Matrix only, with the backend of the model
function assemble_stiffness!(m::StaticLinearModel, bf, U, V, assem)
    c = m.caches
    c.op = linear_system!(c.backend, c.K, c.b, bf, nothing, U, V, assem, c.op)
    c.stale = true
    c.assembled = true
    nothing
end

"""
    ensure_assembled!(m::StaticLinearModel) -> m

Assembles the model if no solve has assembled it yet (the system with the linear form of the model, or the
matrix alone), with the current Dirichlet values; otherwise does nothing.
"""
function ensure_assembled!(m::StaticLinearModel)
    c = m.caches
    c.assembled && return m
    U, V = m.spaces
    m.lf isa Function ? _assemble_system!(m) :
        m.lf === nothing ? assemble_stiffness!(m, m.bf, U, V, c.assem) : assemble_stiffness!(m, m.bf, U[1], V[1], c.assem)
    m
end

# the matrix and the vector of the model's own linear form, with the current Dirichlet values
function _assemble_system!(m::StaticLinearModel)
    c = m.caches
    U, V = m.spaces
    c.op = linear_system!(c.backend, c.K, c.b, m.bf, m.lf, U, V, c.assem, c.op)
    c.stale = true
    c.assembled = true
    c.loaded = true
    nothing
end


"""
    solve!(m::StaticLinearModel; Assembly=true, post) -> x
    solve!(m::StaticLinearModel, b; Assembly=true, post) -> x

Solve of the linear problem with the right-hand side of the model (or the vector `b`). With
`Assembly = true` the system is re-assembled with the current Dirichlet values (the matrix alone
when the model has no linear form or `b` is given) and the numerical setup updated; with
`Assembly = false` the matrix and its setup of the last assembly are reused (a model never assembled
is assembled first).
"""
function solve!(m::StaticLinearModel; Assembly=true, post=_NO_POST)

    reset!(post)
    U, V = m.spaces
    c = m.caches
    (Assembly || !c.assembled || !c.loaded) && _assemble_system!(m)
    Algebra.solve!(c.x, numerical_setup!(c), c.b)
    fill_slaves!(c.x, c.backend, U)
    post(1.0)
    vtk_save(post)

    return c.x
end



function solve!(m::StaticLinearModel, b::AbstractVector; Assembly=true, post=_NO_POST)

    reset!(post)
    U, V = m.spaces
    c = m.caches
    no_constraints(c.backend, "solve!(m::StaticLinearModel, b)")
    Assembly ? assemble_stiffness!(m, m.bf, U, V, c.assem) : ensure_assembled!(m)
    Algebra.solve!(c.x, numerical_setup!(c), b)
    post(1.0)
    vtk_save(post)
    return c.x
end



function solve!(m::StaticLinearModel{<:AbstractVector}; Assembly=true, post=_NO_POST)
    reset!(post)
    U, V = m.spaces
    U0 = U[1]
    V0 = V[1]
    c = m.caches
    Assembly ? assemble_stiffness!(m, m.bf, U0, V0, c.assem) : ensure_assembled!(m)
    ns = numerical_setup!(c)
    map(blocks(c.x), m.lf) do xi, li
        c.op = load_vector!(c.backend, c.b, li, U0, V0, c.assem, c.op)
        Algebra.solve!(xi, ns, c.b)
        fill_slaves!(xi, c.backend, U0; homogeneous=true)   # the right-hand sides have no Dirichlet lift
    end
    post(1.0)
    vtk_save(post)
    return c.x
end

# Getters
get_state(m::StaticLinearModel) = FEFunction(get_trial_space(m), m.caches.x)
get_spaces(m::StaticLinearModel) = m.spaces
get_assemblers(m::StaticLinearModel) = m.caches.assem
