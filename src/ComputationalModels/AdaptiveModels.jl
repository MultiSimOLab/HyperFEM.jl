#*******************************************************************************
#    					 Models on a mesh that changes during the run
#*******************************************************************************

using HyperFEM.MeshAdaptation: MeshForest, adapt_mesh!, is_active_model, covers_model, hanging_constraints,
    has_hanging_faces
using HyperFEM.Solvers: InjectivityLS

"""
    AdaptiveModel(amr_setup, mesh)
    AdaptiveModel(mesh) do mesh … end

A model on a mesh that changes during the run (adaptive mesh refinement). `amr_setup(mesh)` builds the problem on
the current mesh (a `MeshForest`) and returns its [`StaticNonlinearModel`](@ref), [`StaggeredModel`](@ref) or
[`TransientModel`](@ref). [`solve!`](@ref)`(am; adaptivity)` runs the loop of the model with mesh changes: at each one
it calls `amr_setup` again and carries over the last accepted state (the whole history of a transient model), the
stage and the [`get_cell_states`](@ref); without `adaptivity` it is `solve!` of the current model. `get_state`,
`get_spaces`, `get_cell_states` (and `get_log` of a staggered model; `get_velocity`, `get_acceleration`,
`get_previous_state`, `get_energies` of a transient one) give those of the current model. The adaptive model owns
the mesh: change it only through `solve!`. Build the post-processor on it. See [Adaptive runs](@ref).
"""
mutable struct AdaptiveModel{S,M} <: ComputationalModel
    setup::S
    mesh::M
    model::ComputationalModel
    warned::Bool                    # fields without constraints: warned already
end

function AdaptiveModel(setup, mesh)
    a = AdaptiveModel(setup, mesh, _recipe_model(setup(mesh)), false)
    _check_constraints!(a)
    a
end

_recipe_model(m::AdaptiveModel) = throw(ArgumentError(
    "HyperFEM: the function of an AdaptiveModel must return the model on the mesh, not another AdaptiveModel"))
_recipe_model(m::ComputationalModel) = m
_recipe_model(x) = throw(ArgumentError(
    "HyperFEM: the function of an AdaptiveModel must return a model; got $(typeof(x))"))

get_state(a::AdaptiveModel) = get_state(a.model)
get_spaces(a::AdaptiveModel) = get_spaces(a.model)
get_applicators(a::AdaptiveModel) = get_applicators(a.model)
get_measure(a::AdaptiveModel) = get_measure(a.model)
get_cell_states(a::AdaptiveModel) = get_cell_states(a.model)
get_log(a::AdaptiveModel) = get_log(a.model)
get_velocity(a::AdaptiveModel) = get_velocity(a.model)
get_acceleration(a::AdaptiveModel) = get_acceleration(a.model)
get_previous_state(a::AdaptiveModel) = get_previous_state(a.model)
get_energies(a::AdaptiveModel) = get_energies(a.model)

"""
    MeshAdaptivity(mark_cells; stabilize=:step, maxchanges=10)

Options of `solve!(am::AdaptiveModel; adaptivity)` (a function alone: the defaults). `mark_cells(mesh, m, Λ)` gets
the model of the current mesh with a converged solution at Λ and returns `nothing` or `(; refine, coarsen)`, cells of
the current mesh (for a [`StaggeredModel`](@ref), Λ is the stage τ of its loop; for a [`TransientModel`](@ref), the
time). After a mesh change, `stabilize = :step` solves the step again on the new mesh (from the converged solution
carried over, if it keeps the injectivity bound of the line search; a staggered model with a coupling tolerance and
`norm = :increment` does the same; otherwise, and always in time, from the last accepted step) and asks again;
`stabilize = :none` accepts the step on the old mesh and asks again before the next step. `maxchanges` limits the
mesh changes between two accepted steps (with a warning). See [Adaptive runs](@ref).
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

# Mesh and model in step: the model was built on the current mesh (its first field may live on part of it)
_in_step(mesh::MeshForest, m::Union{StaticNonlinearModel,TransientModel}) =
    is_active_model(mesh, get_background_model(get_triangulation(field_spaces(m.spaces[2])[1])))
_in_step(mesh::MeshForest, m::StaggeredModel) = all(mi -> _in_step(mesh, mi), m.compmodels)
_in_step(mesh, m) = true

"""
    solve!(am::AdaptiveModel; adaptivity=nothing, kwargs...) -> (x, flagconv)

Without `adaptivity`: `solve!` of the current model with the same keywords. With `adaptivity` (a function
`mark_cells(mesh, m, Λ)` or a [`MeshAdaptivity`](@ref)): the load loop of the model with mesh changes; the keywords
are those of `solve!` of the model (`stepping`, `post`, `ProjectDirichlet`, `load`, …; `kargsolve`, `evolτ`, … for a
`StaggeredModel`). `x` is the state on the final
mesh. See [Adaptive runs](@ref).
"""
function solve!(a::AdaptiveModel; adaptivity=nothing, kwargs...)
    _in_step(a.mesh, a.model) || throw(ArgumentError("HyperFEM: the mesh of the AdaptiveModel was changed " *
        "outside `solve!` (or its function failed after a change): the model was built on another mesh"))
    adaptivity === nothing && return solve!(a.model; kwargs...)
    _adaptive_solve!(a, a.model, as_adaptivity(adaptivity); kwargs...)
end

_adaptive_solve!(a::AdaptiveModel, m::ComputationalModel, ad; kwargs...) = throw(ArgumentError("HyperFEM: " *
    "adaptive runs are available for StaticNonlinearModel, StaggeredModel and TransientModel; the function returned a " *
    "$(nameof(typeof(m)))"))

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
    post.model === a || throw(ArgumentError("HyperFEM: in an adaptive run the PostProcessor must be built on " *
        "the AdaptiveModel (`PostProcessor(am; …) do p … end`), so that `get_state(p)` is on the current mesh"))
    get(post.output.options, :format, :vtu) === :vtkhdf && throw(ArgumentError("HyperFEM: a VTKHDF file holds one " *
        "mesh: use the VTU format (the default) in an adaptive run"))
    nothing
end

# Without its constraints a continuous field is not conforming on hanging faces, and nothing else notices: a warning,
# once per adaptive model.
function _check_constraints!(a::AdaptiveModel)
    (!a.warned && a.mesh isa MeshForest && has_hanging_faces(a.mesh)) || return
    fields = _unconstrained_fields(a.mesh, a.model)
    isempty(fields) && return
    a.warned = true
    @warn "HyperFEM: the mesh has hanging nodes and these fields have no constraints: $(join(fields, "; ")). They are " *
          "not conforming and the result is wrong there. Give the model `constraints = hanging_constraints(mesh, V)`."
    nothing
end

function _unconstrained_fields(mesh, m::Union{StaticNonlinearModel,StaticLinearModel,TransientModel})
    backend = m.caches.backend
    given = backend isa ConstrainedBackend ? _constraint_list(backend.constraints) : ()
    ["field $f" for (f, V) in enumerate(field_spaces(m.spaces[2]))
     if (f > length(given) || _is_empty_constraint(given[f])) && _needs_constraints(mesh, V)]
end
_unconstrained_fields(mesh, m::StaggeredModel) =
    ["model $i, $f" for (i, mi) in enumerate(m.compmodels) for f in _unconstrained_fields(mesh, mi)]
_unconstrained_fields(mesh, m) = String[]

# Only plain spaces on all the cells of the mesh: the others have their own constraints or cannot be checked
function _needs_constraints(mesh, V)
    V isa UnconstrainedFESpace || return false
    triangulation = get_triangulation(V)
    model = get_background_model(triangulation)
    covers_model(triangulation, model) && is_active_model(mesh, model) || return false
    try
        !isempty(hanging_constraints(mesh, V))
    catch e                       # constraints that are needed and cannot be built: the call of the user says why
        e isa ArgumentError || rethrow()
        true
    end
end

function _check_cell_states(m::Union{StaticNonlinearModel,StaggeredModel})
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
function _advance!(a::AdaptiveModel, m::StaticNonlinearModel, st::LoadStep, stepping, ad::MeshAdaptivity,
    run::_AdaptiveRun;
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
            ok = step!(m, st, stepping; ProjectDirichlet=ProjectDirichlet && !warm, _accept=accept, _bisect=!warm,
                       kwargs...)
            warm && !ok && change[] === nothing && continue    # failed warm start: the same increment, cold
            if ok
                run.in_step = 0
                ad.stabilize === :none && !finished(st) && (change[] = _ask(a, m, st.Λ, ad, run))
            elseif change[] === nothing && st.nbisect > stepping.maxbisec
                return :maxbisec
            end
        end
        if change[] !== nothing
            _change_mesh!(a, m, change[], guess[], st, ad, run;
                          load=get(kwargs, :load, identity), post=get(kwargs, :post, _NO_POST),
                          verbose=nls_verbosity(m.caches.nls))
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

# Called at every mesh change, before the model of the new mesh is built (HyperFEMKernels empties its caches of tables
# by triangulation, so that the old meshes can be freed)
const MESH_CHANGE_HOOKS = Function[]

# The only place where the model of the adaptive model is replaced
function _change_mesh!(a::AdaptiveModel, old::ComputationalModel, change, guess, st, ad, run; load, post, verbose)
    foreach(f -> f(), MESH_CHANGE_HOOKS)
    new = try
        _recipe_model(a.setup(a.mesh))
    catch
        @error "HyperFEM: the function of the AdaptiveModel failed after the mesh was changed at " *
               "$(_stage_name(st)) = $(_change_stage(st, guess)): the mesh is the new one and the model the old one"
        rethrow()
    end
    _same_kind(new, old) || throw(ArgumentError("HyperFEM: the function of the AdaptiveModel returned a " *
        "$(_kind(new)) on the new mesh and a $(_kind(old)) on the first one"))
    T = _transfer_state!(new, old, change, st, load)
    _transfer_all_cell_states!(new, old, change)
    _continue_log!(new, old)
    run.warm = guess !== nothing && _warm_start!(new, T, guess, st, load)
    _close_writers(post; quiet=false)          # writers are bound to a triangulation: reopened on the new mesh
    a.model = new
    _check_constraints!(a)
    run.in_step += 1
    run.total += 1
    run.recheck = ad.stabilize === :none
    if verbose >= 1
        @printf("  mesh changed at %s = %.4f (%s): %d -> %d cells\n", _stage_name(st), _change_stage(st, guess),
                ad.stabilize === :step ? "the step is solved again" : "the step is kept", num_old_cells(change),
                num_cells(a.mesh))
    end
    nothing
end

_kind(m::StaggeredModel) = "StaggeredModel of $(length(m.compmodels)) models"
_kind(m::TransientModel) = "TransientModel with the scheme $(m.scheme)"
_kind(m) = string(nameof(typeof(m)))
_same_kind(new::StaticNonlinearModel, old::StaticNonlinearModel) = true
_same_kind(new::StaggeredModel, old::StaggeredModel) = length(new.compmodels) == length(old.compmodels)
_same_kind(new::TransientModel, old::TransientModel) = _same_scheme(new.scheme, old.scheme)
_same_scheme(a, b) = typeof(a) == typeof(b) && all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))
_same_kind(new, old) = false
_stage_name(::LoadStep) = "Λ"
_stage_name(::StaggeredStep) = "τ"
_stage_name(::TimeStep) = "t"
_change_stage(st::LoadStep, guess) = guess === nothing ? st.Λ : guess[3]
_change_stage(st::StaggeredStep, guess) = guess === nothing ? st.τ : guess[3]
_change_stage(st::TimeStep, guess) = guess === nothing ? st.t : guess[3]

_transfer_all_cell_states!(new, old, change) =
    _transfer_cell_states!(get_cell_states(new), get_cell_states(old), change)
function _transfer_all_cell_states!(new::StaggeredModel, old::StaggeredModel, change)
    _transfer_cell_states!(get_cell_states(new), get_cell_states(old), change)
    foreach((n, o) -> _transfer_cell_states!(get_cell_states(n), get_cell_states(o), change), new.compmodels,
            old.compmodels)
end

# The record of the run goes on in the model of the new mesh
_continue_log!(new, old) = nothing
function _continue_log!(new::StaggeredModel, old::StaggeredModel)
    n, o = new.log, old.log
    for f in (:τ, :Δτ, :nsub, :nbisect, :errors, :ω, :times)
        append!(getfield(n, f), getfield(o, f))
    end
    n.nattempts, n.nbisect_total = o.nattempts, o.nbisect_total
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
function _transfer_cell_states!(new, old, change)
    hasproperty(new, :points) && hasproperty(old, :points) || throw(ArgumentError("HyperFEM: `cell_states` must be " *
        "the same states (or tuple of states) on every mesh; got $(typeof(old)) and $(typeof(new))"))
    transfer!(new, _quadrature_transfer(old.points, new.points, change), old)
    nothing
end

# stabilize = :step: the discarded converged solution, carried to the new mesh, is the start of the repeated attempt
# if the path from the last accepted state to it keeps the injectivity bound of the line search (the Dirichlet
# projection that the warm start skips gives that guarantee otherwise). The slaves are filled by `step!`.
function _warm_start!(m::StaticNonlinearModel, T, guess, st::LoadStep, load)
    xg, dg, Λt = guess
    c = m.caches
    xw = similar(c.x)
    transfer!(xw, T, xg, dg)
    U, app = m.spaces[1], m.applicators[1]
    TrialFESpace!(U, app, load(Λt); stage=Λt)
    fill_slaves!(xw, c.backend, U)                        # the start is checked as Newton will see it
    TrialFESpace!(U, app, load(st.Λ); stage=st.Λ)
    _admissible_start(c.nls, m, c.x⁻, xw, Λ -> TrialFESpace!(U, app, load(Λ); stage=Λ), st.Λ, Λt) || return false
    c.x .= xw
    return true
end

# `xa` is the last accepted state, `set!(Λ)` puts the Dirichlet values of Λ in the trial space of the model
_admissible_start(nls::NewtonRaphson, m, xa, xw, set!, Λ, Λt) =
    _admissible_start(nls.linesearch, m, xa, xw, set!, Λ, Λt)
_admissible_start(::Any, m, xa, xw, set!, Λ, Λt) = true
function _admissible_start(ls::InjectivityLS, m::StaticNonlinearModel, xa, xw, set!, Λ, Λt)
    inj = m.hooks.injectivity
    inj === nothing && return true
    U = m.spaces[1]
    uh = _frozen_field(U, xa, inj[2])                          # the last accepted state, Dirichlet values of Λ
    set!(Λt)
    uw = _frozen_field(U, xw, inj[2])                          # the start, Dirichlet values of Λt
    set!(Λ)
    injectivity_step(inj[1], uh, uw - uh, ls.β, ls.jmin) >= 1
end

# An FE function (of one field) that does not follow later changes of the Dirichlet values of its space
_frozen_field(U::MultiFieldFESpace, x, i::Int) = _frozen_field(U.spaces[i], restrict_to_field(U, x, i), nothing)
_frozen_field(U, x, ::Nothing) = FEFunction(U, copy(x), copy(get_dirichlet_dof_values(U)))

#------------------------------- Staggered models -------------------------------

function _adaptive_solve!(a::AdaptiveModel, m::StaggeredModel, ad::MeshAdaptivity;
    stepping=(nsteps=20, nsubsteps=1, maxbisec=15), presolver=nothing, evolτ=t -> max(min(t, 1.0), 0.0),
    verbose=true, kargsolve=ntuple(_ -> (;), length(m.compmodels)), on_substep=nothing, on_step=nothing,
    post=_NO_POST)

    N = length(m.compmodels)
    length(kargsolve) == N || error("HyperFEM: `kargsolve` has $(length(kargsolve)) entries for $N models")
    s = staggered_stepping(stepping)
    relax = _relaxations(s.relaxation, N)
    v = Int(verbose)
    _check_adaptive_post(a, post)
    _check_cell_states(m)
    reset!(m.log)
    reset!(post)
    try
        _start_run!(m)
        flagconv = 1
        st = StaggeredStep(s)
        run = _AdaptiveRun(0, 0, false, false, false)
        t_run = time()
        staggered_header(v, s)
        while !finished(st, s)
            status = _advance!(a, a.model, st, s, relax, ad, run;
                               presolver, evolτ, kargsolve, on_substep, on_step, post, verbose=v)
            if status === :maxbisec
                @warn "Maximum number of bisections reached"
                flagconv = 0
                break
            end
            status === :failed && (flagconv = 0)
        end
        log = a.model.log
        log.t_solve = time() - t_run
        staggered_summary(v, st, log)
        v >= 1 && @printf("mesh changes: %d\n", run.total)
        vtk_save(post)
        return a.model.caches.x⁺, flagconv
    finally
        _close_writers(post; quiet=true)
    end
end

# The steps of a staggered model on one mesh (see the static method). A step counts as accepted when the step counter
# advanced (the fixed loop accepts a step whose inner solve failed: status :failed). The repeated step of
# `stabilize = :step` starts from the discarded converged state with a coupling tolerance and `norm = :increment`
# (the passes then measure the change from it); otherwise from the last accepted step.
function _advance!(a::AdaptiveModel, m::StaggeredModel, st::StaggeredStep, s::StaggeredStepping, relax,
    ad::MeshAdaptivity, run::_AdaptiveRun; evolτ, post, verbose, kwargs...)

    states = map(relaxation_state, relax, m.caches.x⁺)       # the relaxation history starts again on every mesh
    warmable = !fixed_loop(s) && s.norm === :increment
    change = Ref{Any}(nothing)
    guess = Ref{Any}(nothing)     # free values and Dirichlet values of every field, load and stage of the attempt
    accept = ad.stabilize === :step ? function (τ)
        change[] = _ask(a, m, τ, ad, run)
        change[] === nothing && return true
        guess[] = warmable ? (map(copy, m.caches.x⁺), map(mi -> _dirichlet_copies(get_trial_space(mi)), m.compmodels),
                              τ, evolτ(τ)) : (nothing, nothing, τ, evolτ(τ))
        return false
    end : nothing
    status = :finished
    while !finished(st, s)
        if run.recheck
            run.recheck = false
            change[] = _ask(a, m, st.τ, ad, run)
        else
            warm = run.warm
            run.warm = false
            before = st.nsteps
            ok = step!(m, st, s, relax, states; evolτ, post, verbose, _accept=accept, _bisect=!warm, kwargs...)
            if st.nsteps > before
                ok || (status = :failed)
                run.in_step = 0
                ad.stabilize === :none && ok && !finished(st, s) && (change[] = _ask(a, m, st.τ, ad, run))
            elseif change[] === nothing
                warm && continue                                 # failed warm start: the same increment, cold
                st.nbisect > s.maxbisec && return :maxbisec
            end
        end
        if change[] !== nothing
            _change_mesh!(a, m, change[], guess[], st, ad, run; load=evolτ, post, verbose)
            return status === :failed ? :failed : :changed
        end
    end
    return status
end

# The last accepted step of every field (`xₙ`; the old trial spaces hold the Dirichlet values of its load): the free
# values of every field first, then the Dirichlet values (a `Coupling` reads the other fields), then the slaves
function _transfer_state!(new::StaggeredModel, old::StaggeredModel, change, st::StaggeredStep, evolτ)
    cn, co = new.caches, old.caches
    Ts = map(new.compmodels, old.compmodels, cn.xₙ, co.xₙ) do mn, mo, xn, xo
        Un, Uo = get_trial_space(mn), get_trial_space(mo)
        T = Transfer(Uo, Un, change)
        transfer!(xn, T, xo, Uo)
        T
    end
    for _ in 1:2                 # twice: a `Coupling` reads the slaves of the other fields, filled in the first round
        foreach(copyto!, cn.x⁺, cn.xₙ)
        foreach(copyto!, cn.x⁻, cn.xₙ)
        set_dirichlet!(new, evolτ(st.τ))
        foreach((mn, xn) -> fill_slaves!(xn, mn.caches.backend, get_trial_space(mn)), new.compmodels, cn.xₙ)
    end
    foreach(copyto!, cn.x⁺, cn.xₙ)
    foreach(copyto!, cn.x⁻, cn.xₙ)
    _keep_lagged_dirichlet!(cn.dₙ, new)
    return Ts
end

# The discarded converged state of every field, carried over, is the state and the lagged state of the repeated
# attempt (which then runs as a later pass of the step), if no model with an injectivity bound loses it on the path
# from the last accepted state. Otherwise the model stays at the last accepted step.
function _warm_start!(m::StaggeredModel, Ts, guess, st::StaggeredStep, evolτ)
    xg, dg, _, τt = guess
    xg === nothing && return false                          # cold: from the last accepted step
    c = m.caches
    xw = map((T, x, d, xn) -> (y = similar(xn); transfer!(y, T, x, d); y), Ts, xg, dg, c.xₙ)
    for _ in 1:2                 # a `Coupling` reads the other fields (and their slaves, filled in the first round)
        foreach(copyto!, c.x⁺, xw)
        foreach(copyto!, c.x⁻, xw)
        set_dirichlet!(m, τt)
        foreach((mi, x) -> fill_slaves!(x, mi.caches.backend, get_trial_space(mi)), m.compmodels, xw)
    end
    τa = evolτ(st.τ)
    ok = all(map(m.compmodels, c.xₙ, xw) do mi, xa, x
        set!(τ) = TrialFESpace!(get_trial_space(mi), _applicator(mi), τ; stage=1.0)
        set!(τa)
        r = _admissible_start(_nls(mi), mi, xa, x, set!, τa, τt)
        set!(τt)
        r
    end)
    if !ok
        foreach(copyto!, c.x⁺, c.xₙ)
        foreach(copyto!, c.x⁻, c.xₙ)
        set_dirichlet!(m, τa)
        return false
    end
    foreach(copyto!, c.x⁺, xw)
    foreach(copyto!, c.x⁻, xw)
    return true
end

_nls(m::StaticNonlinearModel) = m.caches.nls
_nls(m) = nothing

#------------------------------- Transient models -------------------------------

function _check_cell_states(m::TransientModel)
    m.state_updater === nothing || m.hooks.cell_states !== nothing || @warn "HyperFEM: the model has a " *
        "`state_updater` but no `cell_states`: its states at quadrature points start again from their initial value " *
        "at every mesh change. Declare them with `cell_states = …` in the model."
    m.history === nothing || @warn "HyperFEM: the `history` object of the model starts again at every mesh change"
    nothing
end

function _adaptive_solve!(a::AdaptiveModel, m::TransientModel, ad::MeshAdaptivity; stepping,
    ProjectDirichlet::Bool=false, load=identity, post=_NO_POST, presolver=nothing, on_bisection=nothing,
    on_reject=nothing, on_converged=nothing)

    stepping = as_time_stepping(stepping)
    _check_adaptive_post(a, post)
    _check_cell_states(m)
    reset!(post)
    try
        flagconv = 1
        t_run = time()
        st = _start_run!(m, stepping, load)
        run = _AdaptiveRun(0, 0, false, false, false)
        Δtrange = Ref((Inf, 0.0))
        while !finished(st, stepping)
            status = _advance!(a, a.model, st, stepping, ad, run, Δtrange;
                               ProjectDirichlet, load, post, presolver, on_bisection, on_reject, on_converged)
            if status === :exhausted
                @warn "Time loop exhausted (bisections, rejections or Δt below Δtmin)"
                flagconv = 0
                break
            end
        end
        verbose = nls_verbosity(a.model.caches.nls)
        run_summary_t(verbose, a.model, st, Δtrange[], time() - t_run)
        verbose >= 1 && @printf("mesh changes: %d\n", run.total)
        vtk_save(post)
        return a.model.caches.x, flagconv
    finally
        _close_writers(post; quiet=true)
    end
end

# The steps of a transient model on one mesh (see the static method). The repeated step of `stabilize = :step` starts
# from the last accepted step (the predictor of the scheme on the carried history), as the time control proposes it.
function _advance!(a::AdaptiveModel, m::TransientModel, st::TimeStep, stepping, ad::MeshAdaptivity,
    run::_AdaptiveRun, Δtrange; load, post, kwargs...)

    change = Ref{Any}(nothing)
    guess = Ref{Any}(nothing)     # (nothing, nothing, t) of the discarded attempt: only its time, for the message
    accept = ad.stabilize === :step ? function (t)
        change[] = _ask(a, m, t, ad, run)
        change[] === nothing && return true
        guess[] = (nothing, nothing, t)
        return false
    end : nothing
    while !finished(st, stepping)
        if run.recheck
            run.recheck = false
            change[] = _ask(a, m, st.t, ad, run)
        else
            if step!(m, st, stepping; load, post, _accept=accept, kwargs...)
                run.in_step = 0
                Δtrange[] = (min(Δtrange[][1], st.Δt_prev), max(Δtrange[][2], st.Δt_prev))
                ad.stabilize === :none && !finished(st, stepping) && (change[] = _ask(a, m, st.t, ad, run))
            end
            change[] === nothing && exhausted(st, stepping) && return :exhausted
        end
        if change[] !== nothing
            _change_mesh!(a, m, change[], guess[], st, ad, run; load, post, verbose=nls_verbosity(m.caches.nls))
            return :changed
        end
    end
    return :finished
end

# The history of the last accepted step tₙ (`st.t`) on the new mesh: every vector with its own Dirichlet values (the
# prescribed ones evaluated again at their times, those of the velocities and accelerations transferred), the steps
# and the energies of the run; `initialize!` is not called again. The prescribed values are functions of (x, t).
function _transfer_state!(new::TransientModel, old::TransientModel, change, st::TimeStep, load)
    Uo, U = old.spaces[1], new.spaces[1]
    ho, h, c = old.hist, new.hist, new.caches
    T, D, ranges = _free_and_dirichlet_transfers(Uo, U, change)
    for (x, xo, g) in ((h.xn, ho.xn, ho.gdn), (h.xnm1, ho.xnm1, ho.gdnm1), (h.vn, ho.vn, ho.vdn), (h.an, ho.an, ho.adn),
                       (h.ẋn, ho.ẋn, ho.ẋdn), (h.ẋnm1, ho.ẋnm1, ho.ẋdnm1))
        _transfer_history!(x, T, xo, g)
    end
    for (d, xo, g) in ((h.vdn, ho.vn, ho.vdn), (h.adn, ho.an, ho.adn), (h.ẋdn, ho.ẋn, ho.ẋdn), (h.ẋdnm1, ho.ẋnm1, ho.ẋdnm1))
        foreach(i -> _checked_transfer!(d[i], D[i], view(xo, ranges[i]), g[i]), eachindex(D))
    end
    t, t1 = st.t, st.t - st.Δt_prev                      # tₙ, tₙ₋₁ (h.Δt⁻ is set at the start of a step)
    h.nstored, h.Δt⁻, h.Δt⁻⁻, h.c0 = ho.nstored, ho.Δt⁻, ho.Δt⁻⁻, ho.c0
    if ho.nstored >= 2                                   # uₙ₋₂ (quadratic predictor): the Dirichlet values of its time
        t2 = t1 - ho.Δt⁻⁻
        TrialFESpace!(Uo, old.applicators[1], load(t2); stage=t2)
        _transfer_history!(h.xnm2, T, ho.xnm2, _dirichlet_values(Uo))
        TrialFESpace!(U, new.applicators[1], load(t2); stage=t2)
        fill_slaves!(h.xnm2, c.backend, _dirichlet_values(U))
    end
    if ho.nstored >= 1
        # On a new Dirichlet dof g is exact and its transfer is not: vₙ (transferred) gets the time derivative of that
        # interpolation defect, so that it is consistent with gₙ and gₙ₋₁ (Newmark without dissipation would keep the
        # mismatch, an acceleration that grows step after step)
        ε, ε1 = _dirichlet_defect(new, old, D, ranges, load, t), _dirichlet_defect(new, old, D, ranges, load, t1)
        foreach(i -> h.vdn[i] .+= (ε[i] .- ε1[i]) ./ st.Δt_prev, eachindex(D))
        TrialFESpace!(U, new.applicators[1], load(t1); stage=t1)
        _dcopy!(h.gdnm1, _dirichlet_values(U))
    end
    TrialFESpace!(U, new.applicators[1], load(t); stage=t)
    _dcopy!(h.gdn, _dirichlet_values(U))
    _fill_history!(new)
    c.x .= h.xn
    e, eo = c.energies, old.caches.energies
    e.K, e.Π, e.W, e.K0, e.Π0, e.tracked = eo.K, eo.Π, eo.W, eo.K0, eo.Π0, eo.tracked
    return T
end

# the repeated step starts from tₙ (the predictor of the scheme), never from the discarded attempt
_warm_start!(m::TransientModel, T, guess, st::TimeStep, load) = false

# g − (transfer of g) on the Dirichlet dofs of the new space, field by field, with the values of g at τ
function _dirichlet_defect(new::TransientModel, old::TransientModel, D, ranges, load, τ)
    U, Uo = new.spaces[1], old.spaces[1]
    TrialFESpace!(Uo, old.applicators[1], load(τ); stage=τ)
    TrialFESpace!(U, new.applicators[1], load(τ); stage=τ)
    go, g, xf = _dirichlet_values(Uo), _dirichlet_values(U), old.hist.xn
    map(eachindex(D)) do i
        y = zero(g[i])
        _checked_transfer!(y, D[i], view(xf, ranges[i]), go[i])
        g[i] .- y
    end
end

_transfer_history!(x, T::Transfer, xo, g) = _checked_transfer!(x, T, xo, g[1])
_transfer_history!(x, T::MultiFieldTransfer, xo, g) = transfer!(x, T, xo, g)
