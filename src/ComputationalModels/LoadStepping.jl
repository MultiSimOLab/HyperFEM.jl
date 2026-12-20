#*******************************************************************************
#    					 Incremental loop of the static nonlinear driver
#*******************************************************************************

"""
    LoadStepping(; nsteps=20, maxbisec=15, grow=1.0, easy=10, ΔΛmax=1/nsteps, neasy=1)

Control of the incremental loop of [`solve!`](@ref) for a [`StaticNonlinearModel`](@ref): the stage
parameter Λ runs from 0 to 1 in increments ΔΛ, starting at `ΔΛ0 = 1/nsteps` (an increment may be cut by
the safe load factor of the Dirichlet projection). A failed increment is bisected (ΔΛ/2 from the last
converged state); `maxbisec` is the maximum number of **consecutive** bisections, the count restarts at
every converged increment. After `neasy` consecutive increments converged in at most `easy` Newton iterations
each (one, by default; Abaqus waits for two) the next one grows, `ΔΛ ← min(grow ΔΛ, ΔΛmax)`, and the count
restarts; with `grow = 1` (the default) the increment is never grown again after a
bisection or a cut. `ΔΛmax` is the largest increment the growth may reach, an absolute value of ΔΛ (as `Δtmax`
of [`TimeStepping`](@ref)): by default the initial one, so that the growth only recovers from bisections and
cuts; a larger value lets a run that starts with a small increment (to get through a hard start) speed up where
the problem allows it; `neasy = 2` makes a large `ΔΛmax` safer (fewer rejected attempts, and in problems with
snaps a path that does not jump to another state). A `NamedTuple` `(nsteps = …, maxbisec = …)` is accepted wherever a `LoadStepping` is.
"""
struct LoadStepping
    nsteps::Int
    maxbisec::Int
    grow::Float64
    easy::Int
    ΔΛmax::Float64
    neasy::Int
    function LoadStepping(; nsteps::Int=20, maxbisec::Int=15, grow::Real=1.0, easy::Int=10, ΔΛmax::Union{Nothing,Real}=nothing,
                          neasy::Int=1)
        nsteps >= 1 || error("HyperFEM: LoadStepping needs nsteps ≥ 1 (got $nsteps)")
        maxbisec >= 0 || error("HyperFEM: LoadStepping needs maxbisec ≥ 0 (got $maxbisec)")
        grow >= 1 || error("HyperFEM: LoadStepping needs grow ≥ 1 (got $grow)")
        ΔΛ0 = 1.0 / nsteps
        ΔΛmax === nothing || ΔΛmax >= ΔΛ0 || error("HyperFEM: LoadStepping needs ΔΛmax ≥ 1/nsteps (got ΔΛmax = $ΔΛmax, 1/nsteps = $ΔΛ0)")
        neasy >= 1 || error("HyperFEM: LoadStepping needs neasy ≥ 1 (got $neasy)")
        new(nsteps, maxbisec, Float64(grow), easy, ΔΛmax === nothing ? ΔΛ0 : Float64(ΔΛmax), neasy)
    end
end

as_stepping(s::LoadStepping) = s
as_stepping(s::NamedTuple) = LoadStepping(; s...)
as_stepping(s) = error("HyperFEM: `stepping` must be a LoadStepping or a NamedTuple (nsteps = …, maxbisec = …); got $(typeof(s))")

"""
    LoadStep

State of the incremental loop: the stage `Λ` of the last converged increment (the target of the attempt
while one is running), the current increment `ΔΛ` and the initial one `ΔΛ0`, the converged increments
`nsteps`, the consecutive bisections `nbisect` and the total ones `nbisect_total`, and the consecutive easy
increments `neasy` since the last growth (see `LoadStepping`).
"""
mutable struct LoadStep
    Λ::Float64
    ΔΛ::Float64
    ΔΛ0::Float64
    nsteps::Int
    nbisect::Int
    nbisect_total::Int
    neasy::Int
end
LoadStep(stepping::LoadStepping) = LoadStep(0.0, 1.0 / stepping.nsteps, 1.0 / stepping.nsteps, 0, 0, 0, 0)

finished(st::LoadStep) = isapprox(st.Λ, 1.0; atol=1e-12)

"""
    step!(m::StaticNonlinearModel, st::LoadStep, stepping::LoadStepping;
          ProjectDirichlet, load, post, presolver, on_bisection, on_converged) -> Bool

One attempt of the incremental loop: the next increment of `st` from the last converged state of `m`
(`presolver(Λ, ΔΛ)` is called first with the stage of the last converged increment and the increment to
try; then the Dirichlet projection when `ProjectDirichlet`, which may cut the increment by its safe load
factor), the Newton solve at the target stage and, on convergence, the update of `st` and of the model
(`post` is called at the new stage, then the `state_updater` of the model and `on_converged(xh, xh⁻)`; the
increment grows according to `stepping`); on failure the state, the stage and the Dirichlet values of the trial
space return to the last converged increment, the increment is bisected and `on_bisection(Λ, ΔΛ)` is called with
that stage and the halved increment. A projection that cuts the increment below `√eps ΔΛ0` (the injectivity bound
of the line search stops the load) ends the run: no solve, and `nbisect` set past `maxbisec`. Returns whether the
attempt converged. `presolver` and `on_bisection` are
`nothing` (no call) or functions of `(Λ, ΔΛ)`.
"""
function step!(m::StaticNonlinearModel, st::LoadStep, stepping::LoadStepping;
    ProjectDirichlet::Bool=false, load=identity, post=_NO_POST, presolver=nothing, on_bisection=nothing,
    on_converged=nothing, _accept=nothing, _bisect::Bool=true)

    U, V, ∆U, Un = m.spaces
    app_U, _, app_Un = m.applicators
    c = m.caches
    nls, nls_cache, x, x⁻, assem_U = c.nls, c.nls_cache, c.x, c.x⁻, c.assem
    verbose = nls_verbosity(nls)

    # target stage, cut at Λ = 1
    Λ, ∆Λ = st.Λ, st.ΔΛ
    Λ += ∆Λ
    if Λ > 1.0
        ∆Λ = 1.0 - (Λ - ∆Λ)
        Λ = min(1.0, Λ)
    end
    _hook(presolver, st.Λ, ∆Λ)
    _time_step!(m.hooks.physics, m.hooks.t_end, ∆Λ)       # the time step of the attempt (bisections included)
    α = ProjectDirichlet ? dirichlet_preconditioning!(x, m, Λ, ∆Λ, nls, load) : 1.0
    # a zero safe load factor would leave the stage where it is forever
    α > 0 || error("HyperFEM: the Dirichlet projection at Λ = $(st.Λ) gives a zero safe load factor (α = $α): the " *
                   "state already violates the injectivity bound of the line search along the Dirichlet increment")
    Λ -= ∆Λ
    ∆Λ = α * ∆Λ
    α < 1 && _time_step!(m.hooks.physics, m.hooks.t_end, ∆Λ)  # the projection cut the increment
    Un === U || TrialFESpace!(Un, app_Un, load(Λ); stage=Λ)      # the same space is set at the target stage below
    if α < 1 && ∆Λ < sqrt(eps()) * st.ΔΛ0
        # the injectivity bound stops the load: the projection cuts the increment to nothing. The run ends here
        # (flag 0 of `solve!`): a smaller increment would bring the state no closer to the next stage
        @warn "HyperFEM: the injectivity bound of the line search stops the load at Λ = $(st.Λ) (the Dirichlet " *
              "projection cuts the increment to ΔΛ = $(∆Λ))"
        x .= x⁻
        st.nbisect = stepping.maxbisec + 1
        return false
    end
    Λ += ∆Λ
    TrialFESpace!(U, app_U, load(Λ); stage=Λ)
    fill_slaves!(x, c.backend, U)       # constrained dofs (hanging nodes) at the conditions of the target stage

    res = with_neumann(m.res(Λ), m.neumann, load(Λ))
    jac = m.jac(Λ)
    op = build_operator(c.backend, res, jac, U, V, assem_U, c.op)
    c.op = op
    step_header(verbose, st.nsteps + 1, Λ, ∆Λ)
    t_step = time()
    Algebra.solve!(x, nls, model_operator(m, op, Λ, load(Λ)), nls_cache)
    ok = nls_converged(nls)
    # growth of the increment after an easy step (grow = 1: never; shared with the time stepping)
    neasy⁻ = st.neasy
    # (a step started from the solution of another mesh, `_bisect = false`, is not counted for the growth)
    ∆Λnext, neasy = _bisect ? counted_growth(stepping.grow, stepping.easy, stepping.neasy, st.neasy, ∆Λ,
                                             stepping.ΔΛmax, ok, nls_iterations(nls)) : (∆Λ, st.neasy)
    st.neasy = neasy
    step_line(verbose, nls, st.nsteps + 1, Λ, ∆Λ, ok, time() - t_step, ∆Λnext > ∆Λ,
              _bisect ? "→ bisect" : "→ again from the last step")
    if ok && _accept !== nothing && !_accept(Λ)
        # internal (adaptive runs): the converged attempt is discarded, without a bisection. The state and the
        # Dirichlet values of U go back to the last converged step; the next attempt aims at the same stage
        st.neasy = neasy⁻
        x .= x⁻
        TrialFESpace!(U, app_U, load(st.Λ); stage=st.Λ)
        st.ΔΛ = ∆Λ
        return false
    end
    if !ok && !_bisect
        # internal (adaptive runs): a failed start from the solution of another mesh; back to the last converged
        # step, without a bisection: the same increment is tried again from there
        st.neasy = neasy⁻
        x .= x⁻
        TrialFESpace!(U, app_U, load(st.Λ); stage=st.Λ)
        return false
    end
    if ok
        st.nsteps += 1
        st.nbisect = 0
        post(Λ)
        _converged_hook(m.hooks.state_updater, m.hooks.states)
        _converged_hook(on_converged, m.hooks.states)
        x⁻ .= x
        ∆Λ = ∆Λnext
    else
        @warn "Bisection performed!"
        # back to the last converged step: state, stage (∆Λ already includes α) and the Dirichlet values of
        # U, so that the next attempt (and its Dirichlet projection) starts from a consistent state
        x .= x⁻
        Λ -= ∆Λ
        ∆Λ = ∆Λ / 2
        TrialFESpace!(U, app_U, load(Λ); stage=Λ)
        st.nbisect += 1
        st.nbisect_total += 1
        _hook(on_bisection, Λ, ∆Λ)
    end
    st.Λ, st.ΔΛ = Λ, ∆Λ
    return ok
end

_hook(::Nothing, Λ, ΔΛ) = nothing
_hook(f, Λ, ΔΛ) = (f(Λ, ΔΛ); nothing)

"""
    solve!(m::StaticNonlinearModel; stepping, RestartState, ProjectDirichlet, post, load=identity,
           presolver=nothing, on_bisection=nothing, on_converged=nothing) -> (x, flagconv)

Incremental solve with the stage parameter Λ from 0 to 1 by [`step!`](@ref), controlled by `stepping`
(a [`LoadStepping`](@ref) or a `NamedTuple` `(nsteps = …, maxbisec = …)`). The conditions and the
Neumann term are applied at the load `load(Λ)` (`identity` by default; `StaggeredModel` passes the ramp of
its step). `presolver(Λ, ΔΛ)` runs before every attempt, `on_bisection(Λ, ΔΛ)` after every bisection and
`on_converged(xh, xh⁻)` after every converged step, after the `state_updater` of the model (see `step!`; `xh⁻`
holds the Dirichlet values of the previous step only on a trial space of its own).
`flagconv` is 1 when Λ = 1 was reached and 0 when the consecutive bisections exceeded `maxbisec` or the injectivity
bound of the line search stopped the load.
"""
function solve!(m::StaticNonlinearModel;
    stepping=LoadStepping(), RestartState::Bool=false, ProjectDirichlet::Bool=false,
    post=_NO_POST, load=identity, presolver=nothing, on_bisection=nothing, on_converged=nothing)

    stepping = as_stepping(stepping)
    reset!(post)
    try
        flagconv = 1 # convergence flag 0 (max bisections) 1 (max steps)
        c = m.caches
        nls, x = c.nls, c.x
        verbose = nls_verbosity(nls)
        t_run = time()
        st = _start_run!(m, stepping, RestartState, load)

        while !finished(st)
            step!(m, st, stepping; ProjectDirichlet, load, post, presolver, on_bisection, on_converged)
            if st.nbisect > stepping.maxbisec
                @warn "Maximum number of bisections reached"
                flagconv = 0
                break
            end
        end

        run_summary(verbose, nls, st.Λ, st.nsteps, st.nbisect_total, time() - t_run)
        vtk_save(post)

        return x, flagconv
    finally
        _close_writers(post; quiet=true)     # on failure or interruption (no-op after vtk_save)
    end
end

# Start of a run of the static driver at Λ = 0 (shared by `solve!` and the adaptive loop)
function _start_run!(m::StaticNonlinearModel, stepping::LoadStepping, RestartState::Bool, load)
    U = m.spaces[1]
    TrialFESpace!(U, m.applicators[1], load(0.0); stage=0.0)
    c = m.caches
    nls_reset!(c.nls)
    RestartState && fill!(c.x, zero(eltype(c.x)))  # not `x .*= 0`: a NaN of a diverged run would survive it
    fill_slaves!(c.x, c.backend, U)                # constrained dofs (hanging nodes) at the conditions of Λ = 0
    c.x⁻ .= c.x
    return LoadStep(stepping)
end
