# TransientModel inside an AdaptiveModel: the mesh changes in the middle of a time run and the whole history of the
# scheme is carried to the new mesh. Exact solutions in space and time (round-off through every change), a solution
# that is the same on every mesh (the adaptive run against the fixed one, every scheme), the history vectors of the
# multistep schemes with a moving boundary, and the semantics of the hooks.
using Gridap, Gridap.FESpaces
using HyperFEM
const TAS = HyperFEM.ComputationalModels
using LinearAlgebra
using Logging
using Test

const TA_BACKENDS = Tuple(Symbol.(strip.(split(get(ENV, "HYPERFEM_TEST_BACKENDS", "lazy,compiled"), ","))))
:compiled in TA_BACKENDS && @eval using HyperFEMKernels

ta_centres(model) = map(x -> sum(x) / length(x), get_cell_coordinates(model))
ta_centres(f::MeshForest) = ta_centres(discrete_model(f))
function ta_forest()
  f = MeshForest(CartesianDiscreteModel((0, 1, 0, 1), (4, 4)))
  adapt_mesh!(f; refine=findall(x -> 0.3 < x[1] < 0.6, ta_centres(f)))      # hanging nodes from the start
  f
end
ta_nls() = NewtonRaphson(LUSolver(); maxiter=10, atol=1e-13, rtol=1e-12, verbose=0)
ta_L(x) = 1 + 2x[1] - 3x[2]

# Four changes at the accepted steps 2, 4, 6, 7: refine, refine and coarsen, coarsen all, refine (the hanging edges
# reach the boundary). `log` keeps the times `mark_cells` is asked at; `again(f, m, t)` is called when it is asked
# again at the same time (on the new mesh).
function ta_marks(; at=(2, 4, 6, 7), Δt, log=nothing, again=nothing)
  done = Set{Int}()
  function mark(f, m, t)
    again === nothing || log === nothing || isempty(log) || log[end][1] != t || again(f, m, t)
    log === nothing || push!(log, (t, m))
    k = round(Int, t / Δt)
    (k in at && !(k in done) && abs(t - k * Δt) < 1e-9) || return nothing
    push!(done, k)
    cs = ta_centres(f)
    k == at[1] ? (; refine=findall(x -> x[1] < 0.5, cs)) :
    k == at[2] ? (; coarsen=findall(x -> x[1] < 0.25, cs), refine=findall(x -> x[1] > 0.75 && x[2] > 0.5, cs)) :
    k == at[3] ? (; coarsen=collect(eachindex(cs))) : (; refine=findall(x -> x[2] > 0.5, cs))
  end
end

# max |x[s] − Σ w x[m] − Σ w g| over the slaves of the mesh `f` of the model `m`
function ta_violation(f, m, x, g)
  c = hanging_constraints(f, m.spaces[2])
  maximum(enumerate(c.slaves); init=0.0) do (k, s)
    abs(x[s] - sum(w * (j > 0 ? x[j] : g[-j]) for (j, w) in zip(c.masters[k], c.weights[k])))
  end
end
_ta_g(m, t) = get_dirichlet_dof_values(interpolate_dirichlet(x -> t * ta_L(x), m.spaces[1]))
ta_err(m, x, q) = norm(x - get_free_dof_values(interpolate(x -> q * ta_L(x), m.spaces[1])), Inf)

# u = q(t) L(x) with the whole boundary prescribed: exact in space (P1) and, for a polynomial q of the order of the
# scheme, in time
function ta_patch(forest; scheme, q, f, backend=:lazy, states=nothing, kw...)
  model = discrete_model(forest)
  dΩ = Measure(Triangulation(model), 2)
  bc = BoundaryConditions(BoundaryCondition("boundary", ta_L, q))
  V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), bc, conformity=:H1)
  U = TrialFESpace(V, bc, 0.0)
  res(t) = (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ - ∫((x -> f(t) * ta_L(x)) * v)dΩ
  jac(t) = (u, du, v) -> ∫(∇(du) ⋅ ∇(v))dΩ
  mass(a, v) = ∫(a * v)dΩ
  hooks = states === nothing ? (;) : states(dΩ)       # (; state_updater, cell_states) on the measure of the model
  TransientModel(res, jac, U, V, bc; scheme, mass, nls=ta_nls(), backend,
                 constraints=hanging_constraints(forest, V), hooks..., kw...)
end

# u = q(t) Lb(x) on every mesh (a reaction, no Dirichlet dofs): the adaptive run is the run of a fixed mesh
ta_Lb(x) = 2 + x[1] - 0.5x[2]
function ta_reaction(forest; scheme, lumping=false, Lx=ta_Lb, tangent_update=:iteration)
  model = discrete_model(forest)
  dΩ = Measure(Triangulation(model), 2)
  bc = NothingBC()
  V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), bc, conformity=:H1)
  U = TrialFESpace(V, bc, 0.0)
  res(t) = (u, v) -> ∫(4.0 * (u * v))dΩ - ∫((x -> sin(3t) * Lx(x)) * v)dΩ
  jac(t) = (u, du, v) -> ∫(4.0 * (du * v))dΩ
  mass(a, v) = ∫(a * v)dΩ
  TransientModel(res, jac, U, V, bc; scheme, mass, nls=ta_nls(), xh=interpolate(Lx, U),
                 vh=interpolate(x -> 0.5Lx(x), U), mass_lumping=lumping, tangent_update, initial_acceleration=:solve,
                 constraints=hanging_constraints(forest, V))
end
# the scalar q of a run on a fixed mesh, and the distance of an adaptive run to q·Lx
function ta_qdist(m, m0, Lx)
  q = m0.caches.x ./ get_free_dof_values(interpolate(Lx, m0.spaces[1]))
  maximum(q) - minimum(q), norm(m.caches.x .- q[1] .* get_free_dof_values(interpolate(Lx, m.spaces[1])), Inf)
end

@testset "TransientModel with mesh changes" begin

  @testset "no mesh change: the TransientModel itself" begin
    for (scheme, stepping, kw) in ((TAS.Newmark(), TimeStepping(; Δt=0.05, t_end=0.4), (;)),
                                   (TAS.BDF(2), AdaptiveStepping(; Δt=0.01, t_end=0.5, rtol=1e-4, atol=0.0), (;)),
                                   (TAS.CentralDifference(), TimeStepping(; Δt=0.01, t_end=0.2), (; lumping=true)))
      build(f) = ta_reaction(f; scheme, Lx=(kw == (;) ? ta_Lb : (x -> 1.0)), kw...)
      m = build(ta_forest())
      solve!(m; stepping)
      for adaptivity in (nothing, MeshAdaptivity((f, m, t) -> nothing; stabilize=:step),
                         MeshAdaptivity((f, m, t) -> nothing; stabilize=:none))
        am = AdaptiveModel(build, ta_forest())
        solve!(am; stepping, adaptivity)
        @test get_free_dof_values(get_state(am)) == get_free_dof_values(get_state(m))
        @test get_free_dof_values(get_velocity(am)) == get_free_dof_values(get_velocity(m))
        @test get_free_dof_values(get_acceleration(am)) == get_free_dof_values(get_acceleration(m))
      end
    end
  end

  @testset "u = t² L(x), moving boundary, four changes: $scheme, $stabilize, $backend" for
      scheme in (TAS.Newmark(), TAS.GeneralizedAlpha(0.5)), stabilize in (:step, :none), backend in TA_BACKENDS
    Δt = 0.1
    am = AdaptiveModel(f -> ta_patch(f; scheme, q=t -> t^2, f=t -> 2.0, backend, initial_acceleration=:solve),
                       ta_forest())
    log = Any[]
    x, flag = solve!(am; stepping=TimeStepping(; Δt, t_end=0.8), adaptivity=MeshAdaptivity(ta_marks(; Δt, log); stabilize))
    @test flag == 1
    m = am.model
    @test ta_err(m, x, 0.64) < 1e-10
    @test ta_err(m, get_free_dof_values(get_acceleration(am)), 2.0) < 1e-9
    for (v, h) in ((x, m.hist.gdn[1]), (m.hist.vn, m.hist.vdn[1]), (m.hist.an, m.hist.adn[1]))
      @test ta_violation(am.mesh, m, v, h) < 1e-12
    end
    # the times asked: increasing, repeated only right after a change (:none) or after a discarded step (:step)
    ts = first.(log)
    @test issorted(ts) && count(i -> ts[i] == ts[i-1], 2:length(ts)) == 4
  end

  # The vectors of the multistep schemes before tₙ with their own Dirichlet values: xₙ₋₁ with g(tₙ₋₁), xₙ₋₂ with
  # g(tₙ₋₂) (the final error does not see them, so they are checked when `mark_cells` is asked again on the new mesh)
  @testset "history before tₙ, moving boundary: $scheme" for scheme in (TAS.BDF(2), TAS.Theta(0.5), TAS.SDIRK(2))
    Δt = 0.1
    am = AdaptiveModel(f -> ta_patch(f; scheme, q=t -> t, f=t -> 1.0), ta_forest())
    errs = Float64[]
    function again(f, m, t)
      h = m.hist
      push!(errs, ta_err(m, h.xn, t), ta_err(m, h.xnm1, t - Δt), ta_violation(f, m, h.xnm1, h.gdnm1[1]))
      h.nstored >= 2 && push!(errs, ta_err(m, h.xnm2, t - 2Δt), ta_violation(f, m, h.xnm2, _ta_g(m, t - 2Δt)))
    end
    solve!(am; stepping=TimeStepping(; Δt, t_end=0.8),
           adaptivity=MeshAdaptivity(ta_marks(; Δt, log=Any[], again); stabilize=:none))
    @test length(errs) == 20
    @test maximum(errs) < 1e-12
  end

  @testset "u = q(t) L(x) on every mesh: $name" for (name, scheme, kw) in (
      ("Newmark", TAS.Newmark(), (;)), ("GeneralizedAlpha", TAS.GeneralizedAlpha(0.5), (;)),
      ("HHT", TAS.HHT(0.1), (; tangent_update=:Δt)), ("BDF(1)", TAS.BDF(1), (;)), ("BDF(2)", TAS.BDF(2), (;)),
      ("Theta", TAS.Theta(0.5), (;)), ("SDIRK(2)", TAS.SDIRK(2), (;)), ("CentralDifference", TAS.CentralDifference(), (;)),
      ("CentralDifference lumped", TAS.CentralDifference(), (; lumping=true, Lx=x -> 1.0)))
    Δt = 0.05
    build(f) = ta_reaction(f; scheme, kw...)
    m0 = build(ta_forest())
    stepping = TimeStepping(; Δt, t_end=0.4)
    solve!(m0; stepping)
    am = AdaptiveModel(build, ta_forest())
    solve!(am; stepping, adaptivity=MeshAdaptivity(ta_marks(; Δt); stabilize=:none))
    spread, d = ta_qdist(am.model, m0, get(kw, :Lx, ta_Lb))
    @test spread < 1e-11 && d < 1e-11
  end

  @testset "AdaptiveStepping goes on through the changes: $scheme" for scheme in (TAS.BDF(2), TAS.Theta(0.5))
    stepping = AdaptiveStepping(; Δt=0.01, t_end=1.0, rtol=1e-4, atol=0.0)
    times(log) = unique(first.(log))
    log0, log1 = Any[], Any[]
    am0 = AdaptiveModel(f -> ta_reaction(f; scheme), ta_forest())
    solve!(am0; stepping, adaptivity=MeshAdaptivity((f, m, t) -> (push!(log0, (t, m)); nothing); stabilize=:none))
    k = 0
    function mark(f, m, t)
      push!(log1, (t, m))
      k += 1
      k in (5, 15, 30) ? (; refine=findall(x -> x[1] < 0.5, ta_centres(f))) :
      k in (10, 40) ? (; coarsen=collect(eachindex(ta_centres(f)))) : nothing
    end
    am1 = AdaptiveModel(f -> ta_reaction(f; scheme), ta_forest())
    solve!(am1; stepping, adaptivity=MeshAdaptivity(mark; stabilize=:none))
    t0, t1 = times(log0), times(log1)
    @test length(t0) == length(t1) && maximum(abs.(t0 .- t1)) < 1e-6
    @test ta_qdist(am1.model, am0.model, ta_Lb)[2] < 1e-9
  end

  @testset "hooks, states and :step" begin
    Δt = 0.1
    nupdates, nposts = Ref(0), Ref(0)
    function states(dΩ)
      ψ = CellState(0.0, dΩ)                                           # a counter at every point
      updater(uh, unh) = (nupdates[] += 1; update_state!((h, g) -> (true, h + 1), ψ, uh))
      (; state_updater=updater, cell_states=ψ)
    end
    build(f) = ta_patch(f; scheme=TAS.Newmark(), q=t -> t^2, f=t -> 2.0, states)
    am = AdaptiveModel(build, ta_forest())
    log = Any[]
    solve!(am; stepping=TimeStepping(; Δt, t_end=0.8), adaptivity=MeshAdaptivity(ta_marks(; Δt, log); stabilize=:step),
           on_converged=(xh, xh⁻) -> (nposts[] += 1))
    @test nupdates[] == 8 && nposts[] == 8                             # once per accepted step, none per discarded one
    @test all(==(8.0), Iterators.flatten(get_cell_states(am).values))  # carried through refinement and coarsening
    @test get_energies(am).K isa Float64 && get_previous_state(am) isa FEFunction
  end

  @testset "errors and warnings" begin
    calls = Ref(0)
    am = AdaptiveModel(f -> ta_reaction(f; scheme=(calls[] += 1) == 1 ? TAS.BDF(2) : TAS.Theta(0.5)), ta_forest())
    mark(f, m, t) = (; refine=[1])
    @test_throws ArgumentError with_logger(NullLogger()) do
      solve!(am; stepping=TimeStepping(; Δt=0.1, t_end=0.3), adaptivity=MeshAdaptivity(mark))
    end
    bm = AdaptiveModel(f -> ta_patch(f; scheme=TAS.Newmark(), q=t -> t^2, f=t -> 2.0, state_updater=(u, un) -> nothing),
                       ta_forest())
    @test_logs (:warn, r"no `cell_states`") match_mode=:any solve!(bm; stepping=TimeStepping(; Δt=0.1, t_end=0.1),
                                                                   adaptivity=MeshAdaptivity((f, m, t) -> nothing))
  end
end
