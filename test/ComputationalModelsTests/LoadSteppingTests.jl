# LoadStepping and the incremental loop step! of StaticNonlinearModel.
using Gridap, Gridap.FESpaces
using HyperFEM
using HyperFEM.ComputationalModels: as_stepping, LoadStep, finished
using LinearAlgebra
using Logging
using Test

@testset "LoadStepping" begin
  s = LoadStepping()
  @test (s.nsteps, s.maxbisec, s.grow, s.easy) == (20, 15, 1.0, 10)
  @test as_stepping((nsteps=4, maxbisec=2)) === LoadStepping(nsteps=4, maxbisec=2)
  @test as_stepping(s) === s
  @test_throws MethodError as_stepping((nsteps=4, maxbisect=2))
  @test_throws ErrorException as_stepping(4)
  @test_throws ErrorException LoadStepping(nsteps=0)
  @test_throws ErrorException LoadStepping(grow=0.5)
  # the largest increment: the initial one by default, an absolute value otherwise, never below the initial one
  @test s.ΔΛmax == 1 / 20 && LoadStepping(nsteps=8).ΔΛmax == 0.125
  @test LoadStepping(nsteps=10, ΔΛmax=0.3).ΔΛmax == 0.3 && LoadStepping(nsteps=10, ΔΛmax=1).ΔΛmax == 1.0
  @test as_stepping((nsteps=10, grow=2.0, ΔΛmax=0.3)) === LoadStepping(nsteps=10, grow=2.0, ΔΛmax=0.3)
  @test_throws ErrorException LoadStepping(nsteps=10, ΔΛmax=0.05)
  # consecutive easy increments before a growth: one by default
  @test s.neasy == 1 && LoadStepping(neasy=2).neasy == 2
  @test_throws ErrorException LoadStepping(neasy=0)

  # the NamedTuple and the LoadStepping give the same run; step! driven by hand gives the same run
  nls() = NewtonRaphson(LUSolver(); maxiter=20, atol=1e-12, rtol=1e-12, verbose=0)
  p = drivers_test_problem()
  m = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=nls())
  xref, flag = solve!(m; stepping=(nsteps=4, maxbisec=0), ProjectDirichlet=true)
  xref = copy(xref)
  @test flag == 1
  p = drivers_test_problem()
  m = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=nls())
  x, flag = solve!(m; stepping=LoadStepping(nsteps=4, maxbisec=0), ProjectDirichlet=true)
  @test flag == 1 && x == xref
  p = drivers_test_problem()
  m = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=nls())
  stepping = LoadStepping(nsteps=4, maxbisec=0)
  st = LoadStep(stepping)
  @test (st.Λ, st.ΔΛ, st.ΔΛ0, st.nsteps, st.nbisect, st.nbisect_total, st.neasy) == (0.0, 0.25, 0.25, 0, 0, 0, 0)
  Λs = Float64[]
  while !finished(st)
    @test step!(m, st, stepping; ProjectDirichlet=true)
    push!(Λs, st.Λ)
  end
  @test Λs == [0.25, 0.5, 0.75, 1.0] && st.nsteps == 4 && st.nbisect_total == 0
  @test m.caches.x == xref
end

# A solver whose attempts listed in `fails` (1-based count of calls) fail without touching the state
mutable struct FailAt{N<:NewtonRaphson,L} <: Gridap.Algebra.NonlinearSolver
  nls::N
  fails::Vector{Int}
  calls::Int
  ls::L
end
FailAt(nls, fails) = FailAt(nls, fails, 0, nls.ls)
HyperFEM.ComputationalModels.instantiate_caches(x, s::FailAt, op) = HyperFEM.ComputationalModels.instantiate_caches(x, s.nls, op)
function Gridap.Algebra.solve!(x::AbstractVector, s::FailAt, op::Gridap.Algebra.NonlinearOperator, cache)
  s.calls += 1
  s.calls in s.fails && return cache
  solve!(x, s.nls, op, cache)
end
HyperFEM.ComputationalModels.nls_converged(s::FailAt) = !(s.calls in s.fails) && converged(s.nls)
HyperFEM.ComputationalModels.nls_message(s::FailAt, msg) = nothing
HyperFEM.ComputationalModels.nls_iterations(s::FailAt) = HyperFEM.ComputationalModels.nls_iterations(s.nls)

@testset "Growth of the increment and consecutive bisections" begin
  nls() = NewtonRaphson(LUSolver(); maxiter=20, atol=1e-12, rtol=1e-12, verbose=0)
  function runcase(stepping, fails)
    p = drivers_test_problem()
    m = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=FailAt(nls(), fails))
    Λs = Float64[]
    post = PostProcessor(post -> push!(Λs, get_time(post)), m)
    x, flag = @test_logs min_level = Logging.Error solve!(m; stepping, post)
    Λs, flag
  end
  # no failure: the increment never exceeds ΔΛ0, so growth does not act
  Λs, flag = runcase(LoadStepping(nsteps=4, grow=2.0, easy=50), Int[])
  @test flag == 1 && Λs == [0.25, 0.5, 0.75, 1.0]
  # a first failed attempt: the increment is halved, then grows back to ΔΛ0 after the easy step
  Λs, flag = runcase(LoadStepping(nsteps=10, maxbisec=1, grow=2.0, easy=50), [1])
  @test flag == 1 && Λs ≈ [0.05; 0.15:0.1:0.95; 1.0]
  # the same without growth (grow = 1, as before): the halved increment stays
  Λs, flag = runcase(LoadStepping(nsteps=10, maxbisec=1), [1])
  @test flag == 1 && Λs ≈ 0.05:0.05:1.0
  # the same with growth but a step that is not easy (easy = 0): no growth either
  Λs, flag = runcase(LoadStepping(nsteps=10, maxbisec=1, grow=2.0, easy=0), [1])
  @test flag == 1 && Λs ≈ 0.05:0.05:1.0
  # growth by 1.5 is capped at ΔΛ0: 0.05 → 0.075 → 0.1
  Λs, flag = runcase(LoadStepping(nsteps=10, maxbisec=1, grow=1.5, easy=50), [1])
  @test flag == 1 && Λs[1:3] ≈ [0.05, 0.125, 0.225] && all(diff(Λs[3:end-1]) .≈ 0.1)
  # ΔΛmax above the initial increment: the growth goes on up to it, 0.1 → 0.2 → 0.4 → 0.4 → cut at Λ = 1
  Λs, flag = runcase(LoadStepping(nsteps=10, grow=2.0, easy=50, ΔΛmax=0.4), Int[])
  @test flag == 1 && Λs ≈ [0.1, 0.3, 0.7, 1.0]
  # … by 1.5 up to an absolute value that is not a multiple: 0.1, 0.15, 0.225, 0.25, 0.25, cut
  Λs, flag = runcase(LoadStepping(nsteps=10, grow=1.5, easy=50, ΔΛmax=0.25), Int[])
  @test flag == 1 && Λs ≈ [0.1, 0.25, 0.475, 0.725, 0.975, 1.0]
  # without growth, or with steps that are not easy, ΔΛmax changes nothing
  Λs, flag = runcase(LoadStepping(nsteps=4, ΔΛmax=1.0), Int[])
  @test flag == 1 && Λs == [0.25, 0.5, 0.75, 1.0]
  Λs, flag = runcase(LoadStepping(nsteps=4, grow=2.0, easy=0, ΔΛmax=1.0), Int[])
  @test flag == 1 && Λs == [0.25, 0.5, 0.75, 1.0]
  # a failed attempt with a grown increment is bisected from that increment: 0.1, 0.2 (fails: 0.1), then growth again
  Λs, flag = runcase(LoadStepping(nsteps=10, maxbisec=1, grow=2.0, easy=50, ΔΛmax=0.4), [2])
  @test flag == 1 && Λs ≈ [0.1, 0.2, 0.4, 0.8, 1.0]
  # two consecutive easy increments before every growth (Abaqus): 0.1, 0.1 → 0.2, 0.2 → 0.4, cut at Λ = 1
  Λs, flag = runcase(LoadStepping(nsteps=10, grow=2.0, easy=50, ΔΛmax=0.4, neasy=2), Int[])
  @test flag == 1 && Λs ≈ [0.1, 0.2, 0.4, 0.6, 1.0]
  # a failed attempt restarts the count: 0.1 (1), fails (0, ΔΛ = 0.05), 0.05 (1), 0.05 (2 → 0.1), …
  Λs, flag = runcase(LoadStepping(nsteps=10, maxbisec=1, grow=2.0, easy=50, ΔΛmax=0.4, neasy=2), [2])
  @test flag == 1 && Λs ≈ [0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]
  # neasy = 1 is the rule of every easy increment (the same run as without the keyword)
  Λs1, _ = runcase(LoadStepping(nsteps=10, maxbisec=1, grow=2.0, easy=50, ΔΛmax=0.4, neasy=1), [2])
  Λs0, _ = runcase(LoadStepping(nsteps=10, maxbisec=1, grow=2.0, easy=50, ΔΛmax=0.4), [2])
  @test Λs1 == Λs0
  # bisections are counted consecutively: failures at attempts 1 and 3 (one bisection each, a converged
  # step in between) pass with maxbisec = 1; two failures in a row do not
  Λs, flag = runcase(LoadStepping(nsteps=4, maxbisec=1), [1, 3])
  @test flag == 1 && Λs ≈ [0.125, 0.1875, 0.25, 0.3125, 0.375, 0.4375, 0.5, 0.5625, 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375, 1.0]
  Λs, flag = runcase(LoadStepping(nsteps=4, maxbisec=1), [1, 2])
  @test flag == 0 && isempty(Λs)
end

@testset "Hooks of the incremental loop" begin
  nls = NewtonRaphson(LUSolver(); maxiter=20, atol=1e-12, rtol=1e-12, verbose=0)
  p = drivers_test_problem()
  m = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=FailAt(nls, [2]))
  pre, bis = Tuple{Float64,Float64}[], Tuple{Float64,Float64}[]
  x, flag = @test_logs min_level = Logging.Error begin
    solve!(m; stepping=LoadStepping(nsteps=2, maxbisec=1), presolver=(Λ, ΔΛ) -> push!(pre, (Λ, ΔΛ)),
           on_bisection=(Λ, ΔΛ) -> push!(bis, (Λ, ΔΛ)))
  end
  @test flag == 1
  # attempts: 0 → 0.5 ✓, 0.5 → 1 ✗ (bisected to 0.25), 0.5 → 0.75 ✓, 0.75 → 1 ✓
  @test pre == [(0.0, 0.5), (0.5, 0.5), (0.5, 0.25), (0.75, 0.25)]
  @test bis == [(0.5, 0.25)]
  # the model-level hooks accept nothing (default) and the loop is the same without them
  p = drivers_test_problem()
  m2 = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=FailAt(nls, [2]))
  x2, _ = @test_logs min_level = Logging.Error solve!(m2; stepping=LoadStepping(nsteps=2, maxbisec=1))
  @test x2 == x
end

# A line search whose safe load factor of the Dirichlet projection is zero
struct ZeroStepLS <: HyperFEM.Solvers.AbstractLineSearch end
HyperFEM.Solvers.update_cellstate!(::ZeroStepLS, xh, dxh) = 0.0
(::ZeroStepLS)(x, dx, b, op) = 1.0

@testset "Restart and a zero safe load factor" begin
  nls = NewtonRaphson(LUSolver(); maxiter=20, atol=1e-12, rtol=1e-12, verbose=0)
  p = drivers_test_problem()
  m = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=nls)
  x, _ = solve!(m; stepping=(nsteps=2, maxbisec=0))
  xref = copy(x)
  # RestartState clears the state, NaNs included
  m.caches.x .= NaN
  x, flag = solve!(m; stepping=(nsteps=2, maxbisec=0), RestartState=true)
  @test flag == 1 && x == xref
  # a zero safe load factor cannot advance the stage: an error instead of an endless loop
  p = drivers_test_problem()
  nls0 = NewtonRaphson(LUSolver(); maxiter=20, atol=1e-12, rtol=1e-12, verbose=0, linesearch=ZeroStepLS())
  m0 = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=nls0)
  @test_throws ErrorException solve!(m0; stepping=(nsteps=2, maxbisec=0), ProjectDirichlet=true)
  # a safe load factor that tends to zero (compression against jmin = 0.9): the run ends with flag 0, not endlessly
  model = CartesianDiscreteModel((0, 1, 0, 1), (6, 6))
  labels = get_face_labeling(model)
  add_tag_from_tags!(labels, "bottom", [1, 2, 5]); add_tag_from_tags!(labels, "top", [3, 4, 6])
  dΩ = Measure(Triangulation(model), 4)
  bc = BoundaryConditions(BoundaryCondition("bottom", [0.0, 0.0]),
                          BoundaryCondition("top", [0.0, -0.2], HyperFEM.DiscreteModeling.EvolutionFunctions.ramp()))
  V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), bc, conformity=:H1)
  phys, kin = NonlinearMooneyRivlin2D(λ=2.0, μ1=1.0, μ2=1.0, α1=1.0, α2=1.0), Kinematics(Mechano, Solid)
  res(Λ) = (u, v) -> residual(phys, kin, u, v, dΩ)
  jac(Λ) = (u, du, v) -> jacobian(phys, kin, u, du, v, dΩ)
  nlsj = NewtonRaphson(LUSolver(); maxiter=20, rtol=1e-10, verbose=0, linesearch=InjectivityLS(jmin=0.9, β=0.8))
  mj = StaticNonlinearModel(res, jac, TrialFESpace(V, bc, 0.0), V, bc; nls=nlsj, injectivity=dΩ)
  Λs = Float64[]
  x, flag = @test_logs (:warn, r"injectivity bound") match_mode=:any solve!(mj; stepping=(nsteps=4, maxbisec=6),
    ProjectDirichlet=true, presolver=(Λ, ΔΛ) -> push!(Λs, Λ))
  @test flag == 0
  @test length(Λs) < 30 && 0 < maximum(Λs) < 1
end

@testset "write_step: accepted steps, named by step, with the schedule; output finished on failure" begin
  nls() = NewtonRaphson(LUSolver(); maxiter=20, atol=1e-12, rtol=1e-12, verbose=0)
  pvd_times(file) = [parse(Float64, m[1]) for m in eachmatch(r"timestep=\"([^\"]+)\"", read(file, String))]
  # the first attempt fails: 8 steps of 0.125; Every(3) writes steps 3 and 6, At(1.0) the last one
  p = drivers_test_problem()
  m = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=FailAt(nls(), [1]))
  Ω, dir = get_triangulation(p.U), mktempdir()
  post = PostProcessor(post -> write_step(post, Ω, "u" => get_state(post)), m; filepath=dir, name="r",
                       when=(Every(3), At(1.0)))
  @test_logs min_level = Logging.Error solve!(m; stepping=LoadStepping(nsteps=4, maxbisec=1), post)
  @test sort(readdir(dir)) == ["r.pvd", "r_0003.vtu", "r_0006.vtu", "r_0008.vtu"]
  @test pvd_times(joinpath(dir, "r.pvd")) == post.Λ[[3, 6, 8]] == [0.375, 0.75, 1.0]
  # a failure in the callback: the error goes out and the files written before it are complete (asynchronous writes)
  p = drivers_test_problem()
  m = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls=nls())
  Ω, dir = get_triangulation(p.U), mktempdir()
  post = PostProcessor(m; filepath=dir, name="f", writer=(; async=true)) do post
    write_step(post, Ω, "u" => get_state(post))
    get_step(post) == 3 && error("stop")
  end
  @test_throws ErrorException solve!(m; stepping=(nsteps=4, maxbisec=0), post)
  @test length(pvd_times(joinpath(dir, "f.pvd"))) == 3 &&
        all(k -> endswith(rstrip(read(joinpath(dir, "f_000$k.vtu"), String)), "</VTKFile>"), 1:3)
end

@testset "write_step: a triangulation built again at every step, the same cells" begin
  nls = NewtonRaphson(LUSolver(); maxiter=20, atol=1e-12, rtol=1e-12, verbose=0)
  p = drivers_test_problem()
  m = StaticNonlinearModel(p.res, p.jac, p.U, p.V, p.bc; nls)
  model = get_background_model(get_triangulation(p.U))
  half(k) = Triangulation(model, collect(k:2:num_cells(model)))      # a new cell list at every call
  dir = mktempdir()
  post = PostProcessor(post -> write_step(post, half(1), "u" => get_state(post)), m; filepath=dir, name="r")
  @test last(solve!(m; stepping=(nsteps=2, maxbisec=0), post)) == 1
  @test count(endswith(".vtu"), readdir(dir)) == 2
  # other cells under the same name: an error
  post = PostProcessor(m; filepath=mktempdir(), name="r") do post
    write_step(post, half(get_step(post)), "u" => get_state(post))
  end
  @test_throws ArgumentError solve!(m; stepping=(nsteps=2, maxbisec=0), post)
end
