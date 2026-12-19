#*******************************************************************************
#    					 Models on a mesh that changes during the run
#*******************************************************************************

using HyperFEM.MeshAdaptation: MeshForest, adapt_mesh!
using HyperFEM.Solvers: InjectivityLS

"""
    AdaptiveModel(amr_setup, mesh)
    AdaptiveModel(mesh) do mesh … end

A computational model on a mesh that changes during the run (adaptive mesh refinement, AMR). `amr_setup(mesh)` is the
problem written as a function of the mesh: it builds the spaces, measures, states, forms and the model (a
[`StaticNonlinearModel`](@ref)) on the current mesh and returns the model. `mesh` is a `MeshForest`.

The adaptive model holds the mesh, the function and the model of the current mesh. `solve!(am; adaptivity, …)` runs
the load loop of the model; at a mesh change it calls `amr_setup` again on the new mesh and carries over the state of
the run (the last accepted state, the stage, the [`get_cell_states`](@ref) of the model). Without `adaptivity`,
`solve!(am; …)` is `solve!` of the current model. `get_state`, `get_spaces`, `get_applicators` and `get_cell_states`
give those of the current model; ask them again after a run (the objects of an older mesh are not updated).

The adaptive model owns the mesh: change it only through `solve!`. Build the [`PostProcessor`](@ref) on the adaptive
model and read the current mesh from `get_state(post)` in its callback. See [Adaptive runs](@ref).
"""
mutable struct AdaptiveModel{S,M} <: ComputationalModel
    setup::S
    mesh::M
    model::ComputationalModel
end

AdaptiveModel(setup, mesh) = AdaptiveModel(setup, mesh, _recipe_model(setup(mesh)))

_recipe_model(m::AdaptiveModel) = throw(ArgumentError(
    "HyperFEM: the function of an AdaptiveModel must return the model on the mesh, not another AdaptiveModel"))
_recipe_model(m::ComputationalModel) = m
_recipe_model(x) = throw(ArgumentError("HyperFEM: the function of an AdaptiveModel must return a model; got $(typeof(x))"))

get_state(a::AdaptiveModel) = get_state(a.model)
get_spaces(a::AdaptiveModel) = get_spaces(a.model)
get_applicators(a::AdaptiveModel) = get_applicators(a.model)
get_measure(a::AdaptiveModel) = get_measure(a.model)
get_cell_states(a::AdaptiveModel) = get_cell_states(a.model)

"""
    MeshAdaptivity(mark_cells; stabilize=:step, maxchanges=10)

Options of an adaptive run, given to `solve!(am::AdaptiveModel; adaptivity = …)` (a function alone means the
defaults). `mark_cells(mesh, m, Λ)` is called with the mesh, the model of the current mesh holding a converged
solution at the stage `Λ`, and returns `nothing` or the keyword arguments of `adapt_mesh!` (`(; refine, coarsen)`, cell
lists of the current mesh); no marked cell keeps the mesh.

`stabilize` says what follows a mesh change:
- `:step` (default): the converged step is not accepted; it is solved again on the new mesh (predictor–corrector),
  starting from the converged solution carried to the new mesh when it keeps the injectivity bound of the line
  search (otherwise from the last accepted state), and `mark_cells` is asked again. Every accepted step is a
  solution on the mesh it is written on.
- `:none`: the step is accepted on the old mesh, its state is carried to the new mesh and `mark_cells` is asked
  again before the next step. No step is solved twice; the carried state is not in equilibrium on the new mesh.

`maxchanges` is a safety limit: the largest number of mesh changes between two accepted steps (a warning is given
and the run goes on without asking when it is reached). The level limit of the refinement belongs in `mark_cells`.
"""
struct MeshAdaptivity{F}
    mark::F
    stabilize::Symbol
    maxchanges::Int
    function MeshAdaptivity(mark::F; stabilize::Symbol=:step, maxchanges::Int=10) where {F}
        stabilize in (:step, :none) ||
            throw(ArgumentError("HyperFEM: MeshAdaptivity: `stabilize` is :step or :none (got :$stabilize)"))
        maxchanges >= 1 || throw(ArgumentError("HyperFEM: MeshAdaptivity needs maxchanges ≥ 1 (got $maxchanges)"))
        new{F}(mark, stabilize, maxchanges)
    end
end

as_adaptivity(a::MeshAdaptivity) = a
as_adaptivity(f) = MeshAdaptivity(f)

# How the marks of `mark_cells` change a mesh (a remesher of another mesh type adds its method)
apply_marks!(forest::MeshForest, marks::NamedTuple) = adapt_mesh!(forest; marks...)
apply_marks!(mesh, marks) = throw(ArgumentError(
    "HyperFEM: `mark_cells` must return `nothing` or a NamedTuple `(; refine, coarsen)`; got $(typeof(marks))"))

# Mesh and model in step: the model was built on the current mesh
_in_step(mesh::MeshForest, m::StaticNonlinearModel) = num_cells(mesh) == num_cells(get_triangulation(field_spaces(m.spaces[2])[1]))
_in_step(mesh, m) = true

"""
    solve!(am::AdaptiveModel; adaptivity=nothing, kwargs...) -> (x, flagconv)

Without `adaptivity`: `solve!` of the current model with the same keywords. With `adaptivity` (a function
`mark_cells(mesh, m, Λ)` or a [`MeshAdaptivity`](@ref)): the load loop of the model with mesh changes; the keywords
are those of `solve!` of the model (`stepping`, `post`, `ProjectDirichlet`, `load`, …). `x` is the state on the final
mesh. See [Adaptive runs](@ref).
"""
function solve!(a::AdaptiveModel; adaptivity=nothing, kwargs...)
    _in_step(a.mesh, a.model) || throw(ArgumentError("HyperFEM: the mesh of the AdaptiveModel was changed outside " *
        "`solve!`: it has $(num_cells(a.mesh)) cells and the model was built on another mesh"))
    adaptivity === nothing && return solve!(a.model; kwargs...)
    _adaptive_solve!(a, a.model, as_adaptivity(adaptivity); kwargs...)
end

_adaptive_solve!(a::AdaptiveModel, m::ComputationalModel, ad; kwargs...) = throw(ArgumentError(
    "HyperFEM: adaptive runs are available for StaticNonlinearModel; the function of the AdaptiveModel returned a $(nameof(typeof(m)))"))

mutable struct _AdaptiveRun
    in_step::Int       # mesh changes since the last accepted step
    total::Int         # mesh changes of the run
    recheck::Bool      # stabilize = :none: ask again on the carried state before the next step
    warm::Bool         # stabilize = :step: the next attempt starts from the carried converged solution
    warned::Bool
end

function _check_adaptive_post(a::AdaptiveModel, post)
    post isa PostProcessor || return
    post.model === nothing && return
    post.model === a || throw(ArgumentError("HyperFEM: in an adaptive run the PostProcessor must be built on the " *
        "AdaptiveModel (`PostProcessor(am; …) do p … end`), so that `get_state(p)` is the state on the current mesh"))
    get(post.output.options, :format, :vtu) === :vtkhdf && throw(ArgumentError("HyperFEM: a VTKHDF file holds one " *
        "mesh: use the VTU format (the default) in an adaptive run"))
    nothing
end

function _check_cell_states(m::StaticNonlinearModel)
    m.hooks.state_updater === nothing || m.hooks.cell_states !== nothing || @warn "HyperFEM: the model has a " *
        "`state_updater` but no `cell_states`: its states at quadrature points start again from their initial value " *
        "at every mesh change. Declare them with `cell_states = …` in the model."
    nothing
end

function _adaptive_solve!(a::AdaptiveModel, m::StaticNonlinearModel, ad::MeshAdaptivity;
    stepping=LoadStepping(), RestartState::Bool=false, ProjectDirichlet::Bool=false,
    post=_NO_POST, load=identity, presolver=nothing, on_bisection=nothing, on_converged=nothing)

    stepping = as_stepping(stepping)
    _check_adaptive_post(a, post)
    _check_cell_states(m)
    reset!(post)
    try
        flagconv = 1
        t_run = time()
        st = _start_run!(m, stepping, RestartState, load)
        run = _AdaptiveRun(0, 0, false, false, false)
        while !finished(st)
            status = _advance!(a, a.model, st, stepping, ad, run;
                               ProjectDirichlet, post, load, presolver, on_bisection, on_converged)
            if status === :maxbisec
                @warn "Maximum number of bisections reached"
                flagconv = 0
                break
            end
        end
        c = a.model.caches
        verbose = nls_verbosity(c.nls)
        run_summary(verbose, c.nls, st.Λ, st.nsteps, st.nbisect_total, time() - t_run)
        verbose >= 1 && @printf("mesh changes: %d\n", run.total)
        vtk_save(post)
        return c.x, flagconv
    finally
        _close_writers(post; quiet=true)
    end
end

# The steps on one mesh, behind a function barrier (the model has a concrete type here). Returns at the end of the
# run, after too many bisections, or after a mesh change (`a.model` is then the model of the new mesh).
function _advance!(a::AdaptiveModel, m::StaticNonlinearModel, st::LoadStep, stepping, ad::MeshAdaptivity, run::_AdaptiveRun;
    ProjectDirichlet, kwargs...)

    change = Ref{Any}(nothing)
    guess = Ref{Any}(nothing)     # the converged attempt that was discarded: free values, Dirichlet values, stage
    accept = ad.stabilize === :step ? function (Λ)
        change[] = _ask(a, m, Λ, ad, run)
        change[] === nothing && return true
        guess[] = (copy(m.caches.x), _dirichlet_copies(m.spaces[1]), Λ)
        return false
    end : nothing
    while !finished(st)
        if run.recheck
            run.recheck = false
            change[] = _ask(a, m, st.Λ, ad, run)
        else
            warm = run.warm
            run.warm = false
            ΔΛ, nbisect, nbisect_total = st.ΔΛ, st.nbisect, st.nbisect_total
            ok = step!(m, st, stepping; ProjectDirichlet=ProjectDirichlet && !warm, _accept=accept, kwargs...)
            if warm && !ok && change[] === nothing
                # the warm start failed: the same increment again from the last accepted state, not a bisection
                st.ΔΛ, st.nbisect, st.nbisect_total = ΔΛ, nbisect, nbisect_total
                continue
            end
            if ok
                run.in_step = 0
                ad.stabilize === :none && !finished(st) && (change[] = _ask(a, m, st.Λ, ad, run))
            elseif change[] === nothing && st.nbisect > stepping.maxbisec
                return :maxbisec
            end
        end
        if change[] !== nothing
            _change_mesh!(a, m, change[], guess[], st, ad, run;
                          load=get(kwargs, :load, identity), post=get(kwargs, :post, _NO_POST))
            return :changed
        end
    end
    return :finished
end

# Marks of the user on the current mesh, applied: the MeshChange, or `nothing` to keep the mesh
function _ask(a::AdaptiveModel, m, Λ, ad::MeshAdaptivity, run::_AdaptiveRun)
    if run.in_step >= ad.maxchanges
        run.warned || @warn "HyperFEM: $(ad.maxchanges) mesh changes since the last accepted step (`maxchanges`): " *
            "the run goes on without asking `mark_cells` until the next accepted step"
        run.warned = true
        return nothing
    end
    marks = ad.mark(a.mesh, m, Λ)
    marks === nothing && return nothing
    change = apply_marks!(a.mesh, marks)
    isempty(change) ? nothing : change
end

_dirichlet_copies(U::MultiFieldFESpace) = map(Ui -> copy(get_dirichlet_dof_values(Ui)), U.spaces)
_dirichlet_copies(U) = copy(get_dirichlet_dof_values(U))

# The only place where the model of the adaptive model is replaced
function _change_mesh!(a::AdaptiveModel, old::StaticNonlinearModel, change, guess, st::LoadStep, ad, run; load, post)
    new = try
        _recipe_model(a.setup(a.mesh))
    catch
        @error "HyperFEM: the function of the AdaptiveModel failed after the mesh was changed at Λ = $(st.Λ): the " *
               "mesh is the new one and the model the old one"
        rethrow()
    end
    new isa StaticNonlinearModel || throw(ArgumentError("HyperFEM: the function of the AdaptiveModel returned a " *
        "$(nameof(typeof(new))) on the new mesh and a StaticNonlinearModel on the first one"))
    T = _transfer_state!(new, old, change, st, load)
    _transfer_cell_states!(get_cell_states(new), get_cell_states(old), change)
    run.warm = guess !== nothing && _warm_start!(new, T, guess, st, load)
    _close_writers(post; quiet=false)          # writers are bound to a triangulation: reopened on the new mesh
    a.model = new
    run.in_step += 1
    run.total += 1
    run.recheck = ad.stabilize === :none
    if nls_verbosity(new.caches.nls) >= 1
        @printf("  mesh changed at Λ = %.4f (%s): %d -> %d cells\n", guess === nothing ? st.Λ : guess[3],
                ad.stabilize === :step ? "the step is solved again" : "the step is kept", num_old_cells(change), num_cells(a.mesh))
    end
    nothing
end

# What the static driver keeps between steps: the state at the last accepted stage st.Λ. The trial space of the old
# model holds the Dirichlet values of st.Λ in both strategies (put back by the discard, or set by the accepted step).
function _transfer_state!(new::StaticNonlinearModel, old::StaticNonlinearModel, change, st::LoadStep, load)
    Uo = old.spaces[1]
    U, Un = new.spaces[1], new.spaces[4]
    T = Transfer(Uo, U, change)
    Λ = st.Λ
    TrialFESpace!(U, new.applicators[1], load(Λ); stage=Λ)
    Un === U || TrialFESpace!(Un, new.applicators[3], load(Λ); stage=Λ)
    c = new.caches
    transfer!(c.x⁻, T, old.caches.x⁻, Uo)
    fill_slaves!(c.x⁻, c.backend, U)
    c.x .= c.x⁻
    return T
end

# States at quadrature points, from the points they carry; tuples of equal length by dispatch
_transfer_cell_states!(::Nothing, ::Nothing, change) = nothing
_transfer_cell_states!(new::NTuple{N,Any}, old::NTuple{N,Any}, change) where {N} =
    (foreach((n, o) -> _transfer_cell_states!(n, o, change), new, old); nothing)
_transfer_cell_states!(new, old, change) =
    (transfer!(new, _quadrature_transfer(old.points, new.points, change), old); nothing)

# stabilize = :step: the discarded converged solution, carried to the new mesh, is the start of the repeated attempt
# if the path from the last accepted state to it keeps the injectivity bound of the line search (the Dirichlet
# projection that the warm start skips gives that guarantee otherwise). The slaves are filled by `step!`.
function _warm_start!(m::StaticNonlinearModel, T, guess, st::LoadStep, load)
    xg, dg, Λt = guess
    c = m.caches
    xw = similar(c.x)
    transfer!(xw, T, xg, dg)
    _admissible_start(c.nls, m, xw, st.Λ, Λt, load) || return false
    c.x .= xw
    return true
end

_admissible_start(nls::NewtonRaphson, m, xw, Λ, Λt, load) = _admissible_start(nls.linesearch, m, xw, Λ, Λt, load)
_admissible_start(::Any, m, xw, Λ, Λt, load) = true
function _admissible_start(ls::InjectivityLS, m::StaticNonlinearModel, xw, Λ, Λt, load)
    inj = m.hooks.injectivity
    inj === nothing && return true
    U, app = m.spaces[1], m.applicators[1]
    uh = _frozen_field(U, m.caches.x⁻, inj[2])                 # the last accepted state, Dirichlet values of Λ
    TrialFESpace!(U, app, load(Λt); stage=Λt)
    uw = _frozen_field(U, xw, inj[2])                          # the start, Dirichlet values of Λt
    TrialFESpace!(U, app, load(Λ); stage=Λ)
    injectivity_step(inj[1], uh, uw - uh, ls.β, ls.jmin) >= 1
end

# An FE function (of one field) that does not follow later changes of the Dirichlet values of its space
_frozen_field(U::MultiFieldFESpace, x, i::Int) = _frozen_field(U.spaces[i], restrict_to_field(U, x, i), nothing)
_frozen_field(U, x, ::Nothing) = FEFunction(U, copy(x), copy(get_dirichlet_dof_values(U)))
