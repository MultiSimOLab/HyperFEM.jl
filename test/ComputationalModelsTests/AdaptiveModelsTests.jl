using Gridap, Gridap.FESpaces, Gridap.CellData
using HyperFEM
using HyperFEM.DiscreteModeling.EvolutionFunctions
using LinearAlgebra
using Test

# both backends, as the simulation tests (HYPERFEM_TEST_BACKENDS, default "lazy,compiled")
const ADAPTIVE_TEST_BACKENDS =
  Tuple(Symbol.(strip.(split(get(ENV, "HYPERFEM_TEST_BACKENDS", "lazy,compiled"), ","))))
:compiled in ADAPTIVE_TEST_BACKENDS && @eval using HyperFEMKernels

adaptive_centres(model) = map(x -> sum(x) / length(x), get_cell_coordinates(model))
adaptive_centres(m::HyperFEM.ComputationalModels.ComputationalModel) =
  adaptive_centres(get_background_model(get_triangulation(get_state(m))))
function adaptive_forest(n=4)
  base = CartesianDiscreteModel((0, 1, 0, 1), (n, n))
  labels = get_face_labeling(base)
  add_tag_from_tags!(labels, "bottom", [1, 2, 5])
  add_tag_from_tags!(labels, "top", [3, 4, 6])
  MeshForest(base)
end

# Hyperelastic square; `patch`: the affine field Λ uex on the whole boundary, a solution at every stage. The history
# ψ = max over the steps of |∇u| is uniform in the patch test: Λ |G| after the step Λ.
const ADAPTIVE_G = TensorValue(0.10, -0.04, 0.05, 0.08)
adaptive_uex(x) = ADAPTIVE_G ⋅ x
function adaptive_model(forest; backend, patch, order=2,
                        nls=NewtonRaphson(LUSolver(); maxiter=20, rtol=1e-11, atol=1e-11, verbose=0))
  phys = NonlinearMooneyRivlin2D(λ=2.0, μ1=1.0, μ2=1.0, α1=1.0, α2=1.0)
  kin = Kinematics(Mechano, Solid)
  model = discrete_model(forest)
  dΩ = Measure(Triangulation(model), 4)
  bc = patch ? BoundaryConditions(BoundaryCondition("boundary", adaptive_uex, ramp())) :
               BoundaryConditions(BoundaryCondition("bottom", [0.0, 0.0]), BoundaryCondition("top", [0.3, 0.2], ramp()))
  V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, order), bc, conformity=:H1)
  U, Un = TrialFESpace(V, bc, 0.0), TrialFESpace(V, bc, 0.0)
  uh, unh = FEFunction(U, zero_free_values(U)), FEFunction(Un, zero_free_values(Un))
  ψ = CellState(0.0, dΩ)
  state_updater(uh, unh) = update_state!((h, g) -> (true, max(h, norm(g))), ψ, ∇(uh))
  res(Λ) = (u, v) -> residual(phys, kin, u, v, dΩ)
  jac(Λ) = (u, du, v) -> jacobian(phys, kin, u, du, v, dΩ)
  StaticNonlinearModel(res, jac, U, V, bc; nls, xh=uh, xh⁻=unh, backend, state_updater, cell_states=ψ,
                       constraints=hanging_constraints(forest, V))
end

struct AdaptiveStop <: Exception end

@testset "Adaptive runs (AdaptiveModel)" begin

  @testset "without mesh changes: the solve of the model" begin
    for backend in ADAPTIVE_TEST_BACKENDS, ProjectDirichlet in (false, true)
      forests = [adaptive_forest(6) for _ in 1:2]
      foreach(f -> adapt_mesh!(f; refine=findall(x -> 0.3 < x[1] < 0.6, adaptive_centres(discrete_model(f)))), forests)
      kw = (; stepping=(nsteps=4, maxbisec=4), ProjectDirichlet)
      x, _ = solve!(adaptive_model(forests[1]; backend, patch=false); kw...)
      am = AdaptiveModel(f -> adaptive_model(f; backend, patch=false), forests[2])
      xk, _ = solve!(am; adaptivity=(f, m, Λ) -> nothing, kw...)
      @test xk == x
    end
  end

  # refinement of the left half at Λ = 0.3; coarsening of a quarter and refinement of a corner at Λ = 0.6
  function patch_marks()
    done = Set{Float64}()
    function (forest, m, Λ)
      cs, r = adaptive_centres(m), round(Λ; digits=6)
      (r in done || r ∉ (0.3, 0.6)) && return nothing
      push!(done, r)
      r == 0.3 ? (; refine=findall(x -> x[1] < 0.5, cs)) :
                 (; coarsen=findall(x -> x[1] < 0.25, cs), refine=findall(x -> x[1] > 0.75 && x[2] > 0.5, cs))
    end
  end

  @testset "patch test across mesh changes: state, history, output" begin
    for backend in ADAPTIVE_TEST_BACKENDS, stabilize in (:step, :none), with_post in (true, false)
      with_post || stabilize === :none || continue
      dir = mktempdir()
      am = AdaptiveModel(f -> adaptive_model(f; backend, patch=true), adaptive_forest())
      post = !with_post ? PostProcessor() : PostProcessor(am; filepath=dir, name="run") do p
        uh = get_state(p); Ω = get_triangulation(uh); Λ = get_time(p)
        write_step(p, Ω, "u" => uh)
        e = uh - CellField(x -> Λ * adaptive_uex(x), Ω)
        ψ = get_cell_states(p.model)
        (; err=sqrt(sum(∫(e ⋅ e)Measure(Ω, 4))), cells=num_cells(Ω), ψ=extrema(Iterators.flatten(ψ.values)))
      end
      x, flag = solve!(am; post, adaptivity=MeshAdaptivity(patch_marks(); stabilize), stepping=(nsteps=10, maxbisec=2),
                       ProjectDirichlet=true)
      @test flag == 1
      @test num_cells(get_triangulation(get_state(am))) == 34
      uh = get_state(am); Ω = get_triangulation(uh)
      e = uh - CellField(adaptive_uex, Ω)
      @test sqrt(sum(∫(e ⋅ e)Measure(Ω, 4))) < 1e-10
      ψ = get_cell_states(am)
      @test all(v -> isapprox(v, norm(ADAPTIVE_G); atol=1e-10), Iterators.flatten(ψ.values))
      with_post || continue
      h = get_history(post)
      @test h.step == 1:10 && h.time ≈ 0.1:0.1:1.0              # no bisection, no step lost or repeated
      @test maximum(h.err) < 1e-10
      # the post runs before the state update: ψ of the previous step, carried over every mesh change
      @test all((((lo, hi), t),) -> isapprox(lo, (t - 0.1) * norm(ADAPTIVE_G); atol=1e-10) &&
                                 isapprox(hi, (t - 0.1) * norm(ADAPTIVE_G); atol=1e-10), zip(h.ψ, h.time))
      # :step writes every step on the mesh it was solved on; :none writes the step that asked on the old mesh
      @test h.cells == (stabilize === :step ? [16, 16, 40, 40, 40, 34, 34, 34, 34, 34] :
                                              [16, 16, 16, 40, 40, 40, 34, 34, 34, 34])
      @test count(endswith(".vtu"), readdir(dir)) == 10
      @test count("<DataSet", read(joinpath(dir, "run.pvd"), String)) == 10
    end
  end

  # Newton iterations of every attempt, from the solver's counter before each attempt
  attempt_iterations(nls) = (its = Int[]; ((Λ, ΔΛ) -> push!(its, nls.log.niters), its))

  @testset "repeated step from the converged solution, and its injectivity check" begin
    for backend in ADAPTIVE_TEST_BACKENDS
      forest = adaptive_forest()
      nls = NewtonRaphson(LUSolver(); maxiter=20, rtol=1e-11, atol=1e-11, verbose=0)
      am = AdaptiveModel(f -> adaptive_model(f; backend, patch=false, nls), forest)
      once = Ref(false)
      mark(f, m, Λ) = once[] ? nothing : (once[] = true; (; refine=findall(x -> x[2] > 0.5, adaptive_centres(m))))
      presolver, its = attempt_iterations(nls)
      x, flag = solve!(am; adaptivity=mark, stepping=(nsteps=4, maxbisec=2), presolver)
      warm = its[3] - its[2]                    # the repeated first step, on the new mesh
      presolver, its = attempt_iterations(nls)
      xf, _ = solve!(adaptive_model(forest; backend, patch=false, nls); stepping=(nsteps=4, maxbisec=2), presolver)
      @test flag == 1
      @test norm(x - xf, Inf) < 1e-10           # every step solved on the final mesh
      @test warm < its[2] - its[1]              # the first step from the last accepted state takes more iterations
    end
    # compression with jmin = 0.9: the converged solution of the discarded attempt, carried to the finer mesh, leaves
    # the bound; the repeated attempt starts from the last accepted state and the accepted states keep it
    forest = adaptive_forest(6)
    nls = NewtonRaphson(LUSolver(); maxiter=20, rtol=1e-10, verbose=0, linesearch=InjectivityLS(jmin=0.9, β=0.8))
    function compressed(forest)
      model = discrete_model(forest); dΩ = Measure(Triangulation(model), 4)
      bc = BoundaryConditions(BoundaryCondition("bottom", [0.0, 0.0]), BoundaryCondition("top", [0.0, -0.2], ramp()))
      V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), bc, conformity=:H1)
      U = TrialFESpace(V, bc, 0.0)
      phys, kin = NonlinearMooneyRivlin2D(λ=2.0, μ1=1.0, μ2=1.0, α1=1.0, α2=1.0), Kinematics(Mechano, Solid)
      res(Λ) = (u, v) -> residual(phys, kin, u, v, dΩ)
      jac(Λ) = (u, du, v) -> jacobian(phys, kin, u, du, v, dΩ)
      StaticNonlinearModel(res, jac,
                           U, V, bc; nls, injectivity=dΩ, constraints=hanging_constraints(forest, V))
    end
    am = AdaptiveModel(compressed, forest)
    once = Ref(false)
    mark_top(f, m, Λ) = once[] ? nothing : (once[] = true; (; refine=findall(x -> x[2] > 0.6, adaptive_centres(m))))
    Jmin = Ref(Inf)
    post = PostProcessor(am) do p
      uh = get_state(p)
      J = (det ∘ (one(TensorValue{2,2,Float64}) + ∇(uh)'))(get_cell_points(Measure(get_triangulation(uh), 4)))
      Jmin[] = minimum(minimum, get_array(J))
      throw(AdaptiveStop())                  # the first accepted step (the bound stops the load later)
    end
    @test_throws AdaptiveStop solve!(am; post, adaptivity=mark_top, stepping=(nsteps=1, maxbisec=3),
                                     ProjectDirichlet=true)
    @test num_cells(forest) == 72
    @test Jmin[] >= 0.9
  end

  @testset "failed warm start, two fields: the same increment again, not a bisection" begin
    forest = adaptive_forest(6)
    nls = NewtonRaphson(LUSolver(); maxiter=20, rtol=1e-10, verbose=0, linesearch=InjectivityLS(jmin=0.95, β=0.8))
    function two_fields(forest)
      model = discrete_model(forest); dΩ = Measure(Triangulation(model), 4)
      bcu = BoundaryConditions(BoundaryCondition("bottom", [0.0, 0.0]), BoundaryCondition("top", [0.0, -0.2], ramp()))
      bcp = BoundaryConditions(BoundaryCondition("bottom", 0.0), BoundaryCondition("top", 1.0, ramp()))
      Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), bcu, conformity=:H1)
      Vp = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), bcp, conformity=:H1)
      V = MultiFieldFESpace([Vu, Vp]); bc = MultiFieldBC(bcu, bcp)
      phys, kin = NonlinearMooneyRivlin2D(λ=2.0, μ1=1.0, μ2=1.0, α1=1.0, α2=1.0), Kinematics(Mechano, Solid)
      res(Λ) = ((u, p), (v, q)) -> residual(phys, kin, u, v, dΩ) + ∫(∇(p) ⋅ ∇(q))dΩ
      jac(Λ) = ((u, p), (du, dp), (v, q)) -> jacobian(phys, kin, u, du, v, dΩ) + ∫(∇(dp) ⋅ ∇(q))dΩ
      StaticNonlinearModel(res, jac, TrialFESpace(V, bc, 0.0), V, bc; nls, injectivity=(dΩ, 1),
                           constraints=hanging_constraints(forest, V))
    end
    am = AdaptiveModel(two_fields, forest)
    once = Ref(false)
    mark_two(f, m, Λ) = once[] ? nothing : (once[] = true; (; refine=findall(x -> x[2] > 0.6, adaptive_centres(m))))
    attempts, bisections = Tuple{Float64,Float64}[], Tuple{Float64,Float64}[]
    post = PostProcessor(p -> throw(AdaptiveStop()), am)     # the first accepted step (the bound stops the load later)
    @test_throws AdaptiveStop solve!(am; post, adaptivity=mark_two, stepping=(nsteps=4, maxbisec=3),
        ProjectDirichlet=true, presolver=(Λ, ΔΛ) -> push!(attempts, (Λ, ΔΛ)),
        on_bisection=(Λ, ΔΛ) -> push!(bisections, (Λ, ΔΛ)))
    @test any(k -> attempts[k] == attempts[k+1], 2:length(attempts)-1)   # the failed warm attempt, tried again cold
    @test allunique(bisections)                                           # and not counted as a bisection
  end

  @testset "maxchanges stops marks that never settle" begin
    am = AdaptiveModel(f -> adaptive_model(f; backend=first(ADAPTIVE_TEST_BACKENDS), patch=true), adaptive_forest())
    asked = Ref(0)
    flip(f, m, Λ) = (asked[] += 1; isodd(asked[]) ? (; refine=findall(x -> x[1] < 0.5, adaptive_centres(m))) :
                                                    (; coarsen=findall(x -> x[1] < 0.5, adaptive_centres(m))))
    x, flag = solve!(am; adaptivity=MeshAdaptivity(flip; maxchanges=3), stepping=(nsteps=2, maxbisec=2))
    uh = get_state(am); Ω = get_triangulation(uh); e = uh - CellField(adaptive_uex, Ω)
    @test flag == 1
    @test asked[] == 2 * 3                     # three changes per step, then the step is accepted
    @test sqrt(sum(∫(e ⋅ e)Measure(Ω, 4))) < 1e-10
  end

end
