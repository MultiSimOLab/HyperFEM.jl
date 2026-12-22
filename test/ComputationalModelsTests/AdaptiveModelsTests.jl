using Gridap, Gridap.FESpaces, Gridap.CellData
using HyperFEM
using HyperFEM.DiscreteModeling.EvolutionFunctions
using LinearAlgebra
using Logging
using Test

# both backends, as the simulation tests (HYPERFEM_TEST_BACKENDS, default "lazy,compiled")
const ADAPTIVE_TEST_BACKENDS =
  Tuple(Symbol.(strip.(split(get(ENV, "HYPERFEM_TEST_BACKENDS", "lazy,compiled"), ","))))
:compiled in ADAPTIVE_TEST_BACKENDS && @eval using HyperFEMKernels

adaptive_centres(model) = map(x -> sum(x) / length(x), get_cell_coordinates(model))
adaptive_centres(m::HyperFEM.ComputationalModels.ComputationalModel) =
  adaptive_centres(get_background_model(get_triangulation((s = get_state(m); s isa Tuple ? s[1] : s))))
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
                        nls=NewtonRaphson(LUSolver(); maxiter=20, rtol=1e-11, atol=1e-11, verbose=0),
                        constrained=true)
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
                       constraints=constrained ? hanging_constraints(forest, V) : nothing)
end


# Staggered displacement u / damage d on one forest (a phase-field-like coupling): the stiffness of u is degraded by
# d, d is driven by the history H = max ψ(ε(u)) of the accepted steps. `patch`: u = τ uex on the whole boundary, a
# solution at every stage with a uniform d. A counts the calls of the state updater; `du⁻` records ‖xh − xh⁻‖ of u.
const STAG_λ, STAG_μ, STAG_Gc, STAG_ℓ = 1.0, 1.0, 1.0, 0.25
stag_σ(e) = STAG_λ * tr(e) * one(e) + 2STAG_μ * e
stag_ψ(e) = 0.5 * (e ⊙ stag_σ(e))
stag_g(d) = (1 - d)^2 + 1e-3
stag_drive(H, e) = max(H, stag_ψ(e))
stag_dexact(τ) = (D = τ^2 * stag_ψ(0.5 * (ADAPTIVE_G + ADAPTIVE_G')); 2D / (STAG_Gc / STAG_ℓ + 2D))
function staggered_model(forest; backend=:lazy, patch, du⁻=Float64[], fail=false)
  model = discrete_model(forest)
  Ω = Triangulation(model); dΩ = Measure(Ω, 4)
  bc_u = patch ? BoundaryConditions(BoundaryCondition("boundary", adaptive_uex, ramp())) :
                 BoundaryConditions(BoundaryCondition("bottom", [0.0, 0.0]),
                                    BoundaryCondition("top", [0.05, 0.4], ramp()))
  bc_d = NothingBC()
  Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bc_u, conformity=:H1)
  Vd = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), bc_d, conformity=:H1)
  Uu, Uu⁻ = TrialFESpace(Vu, bc_u, 0.0), TrialFESpace(Vu, bc_u, 0.0)
  Ud, Ud⁻ = TrialFESpace(Vd, bc_d, 0.0), TrialFESpace(Vd, bc_d, 0.0)
  uh⁺, uh⁻ = FEFunction(Uu, zero_free_values(Uu)), FEFunction(Uu⁻, zero_free_values(Uu⁻))
  dh⁺, dh⁻ = FEFunction(Ud, zero_free_values(Ud)), FEFunction(Ud⁻, zero_free_values(Ud⁻))
  H, A = CellState(0.0, dΩ), CellState(0.0, dΩ)
  res_u(Λ) = (u, v) -> ∫((stag_g ∘ dh⁺) * (ε(v) ⊙ (stag_σ ∘ ε(u))))dΩ
  jac_u(Λ) = (u, du, v) -> ∫((stag_g ∘ dh⁺) * (ε(v) ⊙ (stag_σ ∘ ε(du))))dΩ
  res_d(Λ) = (d, w) -> ∫(STAG_Gc * STAG_ℓ * (∇(d) ⋅ ∇(w)) + (STAG_Gc / STAG_ℓ) * d * w -
                         2 * (stag_drive ∘ (H, ε(uh⁺))) * (1 - d) * w)dΩ
  jac_d(Λ) = (d, dd, w) -> ∫(STAG_Gc * STAG_ℓ * (∇(dd) ⋅ ∇(w)) +
                             (STAG_Gc / STAG_ℓ + 2 * (stag_drive ∘ (H, ε(uh⁺)))) * dd * w)dΩ
  newton() = fail ? NewtonRaphson(LUSolver(); maxiter=1, rtol=1e-30, atol=0.0, verbose=0) :
                    NewtonRaphson(LUSolver(); maxiter=10, rtol=1e-11, atol=1e-12, verbose=0)
  m_u = StaticNonlinearModel(res_u, jac_u, Uu, Vu, bc_u; nls=newton(), xh=uh⁺, backend,
                             constraints=hanging_constraints(forest, Vu))
  m_d = StaticNonlinearModel(res_d, jac_d, Ud, Vd, bc_d; nls=newton(), xh=dh⁺, backend,
                             constraints=hanging_constraints(forest, Vd))
  function state_updater(xh, xh⁻)
    update_state!((h, e) -> (true, stag_drive(h, e)), H, ε(xh[1]))
    update_state!((a, e) -> (true, a + 1.0), A, ε(xh[1]))
    e = xh[1] - xh⁻[1]
    push!(du⁻, sqrt(sum(∫(e ⋅ e)dΩ)))
  end
  StaggeredModel((m_u, m_d), (uh⁺, dh⁺), (uh⁻, dh⁻); state_updater, cell_states=(H, A))
end
const STAG_INNER = (stepping=(nsteps=1, maxbisec=0),)
const STAG_LOOPS = (fixed=StaggeredStepping(nsteps=10, max_substeps=2),
                    tol=StaggeredStepping(nsteps=10, max_substeps=40, coupling_tol=1e-10))
adaptive_hanging(f) = (adapt_mesh!(f; refine=findall(x -> 0.3 < x[1] < 0.6, adaptive_centres(discrete_model(f)))); f)


# Two scalar fields on one forest: a = Λ y (ramp at the top), b = a on the whole boundary through a `Coupling`
function coupled_model(forest; Δb)
  model = discrete_model(forest)
  dΩ = Measure(Triangulation(model), 2)
  bc_a = BoundaryConditions(BoundaryCondition("bottom", 0.0), BoundaryCondition("top", 1.0, ramp()))
  Va = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), bc_a, conformity=:H1)
  Ua, Ua⁻ = TrialFESpace(Va, bc_a, 0.0), TrialFESpace(Va, bc_a, 0.0)
  ah⁺, ah⁻ = FEFunction(Ua, zero_free_values(Ua)), FEFunction(Ua⁻, zero_free_values(Ua⁻))
  bc_b = BoundaryConditions(BoundaryCondition("boundary", Coupling(τ -> ah⁻ + (ah⁺ - ah⁻) * τ)))
  Vb = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), bc_b, conformity=:H1)
  Ub, Ub⁻ = TrialFESpace(Vb, bc_b, 0.0), TrialFESpace(Vb, bc_b, 0.0)
  bh⁺, bh⁻ = FEFunction(Ub, zero_free_values(Ub)), FEFunction(Ub⁻, zero_free_values(Ub⁻))
  res(Λ) = (a, v) -> ∫(∇(a) ⋅ ∇(v))dΩ
  jac(Λ) = (a, da, v) -> ∫(∇(da) ⋅ ∇(v))dΩ
  nls() = NewtonRaphson(LUSolver(); maxiter=10, rtol=1e-11, atol=1e-12, verbose=0)
  m_a = StaticNonlinearModel(res, jac, Ua, Va, bc_a; nls=nls(), xh=ah⁺, constraints=hanging_constraints(forest, Va))
  m_b = StaticNonlinearModel(res, jac, Ub, Vb, bc_b; nls=nls(), xh=bh⁺, constraints=hanging_constraints(forest, Vb))
  state_updater(xh, xh⁻) = push!(Δb, maximum(abs, get_dirichlet_dof_values(get_fe_space(xh[2])) -
                                                  get_dirichlet_dof_values(get_fe_space(xh⁻[2]))))
  StaggeredModel((m_a, m_b), (ah⁺, bh⁺), (ah⁻, bh⁻); state_updater)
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

  @testset "patch test across mesh changes, hexahedra" begin
    G = TensorValue(0.10, -0.04, 0.02, 0.05, 0.08, -0.03, 0.01, 0.02, -0.06)
    function hexahedral_model(forest)
      model = discrete_model(forest)
      dΩ = Measure(Triangulation(model), 3)
      phys, kin = NeoHookean3D(λ=3.0, μ=1.0), Kinematics(Mechano, Solid)
      bc = BoundaryConditions(BoundaryCondition("boundary", x -> G ⋅ x, ramp()))
      V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1), bc, conformity=:H1)
      U, Un = TrialFESpace(V, bc, 0.0), TrialFESpace(V, bc, 0.0)
      uh, unh = FEFunction(U, zero_free_values(U)), FEFunction(Un, zero_free_values(Un))
      ψ = CellState(0.0, dΩ)
      state_updater(uh, unh) = update_state!((h, g) -> (true, max(h, norm(g))), ψ, ∇(uh))
      res(Λ) = (u, v) -> residual(phys, kin, u, v, dΩ)
      jac(Λ) = (u, du, v) -> jacobian(phys, kin, u, du, v, dΩ)
      nls = NewtonRaphson(LUSolver(); maxiter=20, rtol=1e-11, atol=1e-11, verbose=0)
      StaticNonlinearModel(res, jac, U, V, bc; nls, xh=uh, xh⁻=unh, backend=last(ADAPTIVE_TEST_BACKENDS),
                           state_updater, cell_states=ψ, constraints=hanging_constraints(forest, V))
    end
    asked = Float64[]                                 # once at 0.25 (refine) and once at 0.75 (refine and coarsen)
    function marks(forest, m, Λ)
      (Λ in asked || Λ ∉ (0.25, 0.75)) && return nothing
      push!(asked, Λ)
      cs = adaptive_centres(m)
      Λ == 0.25 ? (; refine=findall(x -> x[1] < 0.5 && x[2] < 0.5, cs)) :
                  (; refine=findall(x -> x[1] > 0.5 && x[3] > 0.5, cs), coarsen=findall(x -> x[3] < 0.5, cs))
    end
    forest = MeshForest(CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (2, 2, 2)))
    am = AdaptiveModel(hexahedral_model, forest)
    _, flag = solve!(am; adaptivity=MeshAdaptivity(marks; stabilize=:none), stepping=(nsteps=4, maxbisec=2),
                     ProjectDirichlet=true)
    uh = get_state(am); Ω = get_triangulation(uh)
    e = uh - CellField(x -> G ⋅ x, Ω)
    @test flag == 1 && asked == [0.25, 0.75] && any(>(0), cell_level(forest))
    @test sqrt(sum(∫(e ⋅ e)Measure(Ω, 4))) < 1e-10
    @test all(v -> isapprox(v, norm(G); atol=1e-10), Iterators.flatten(get_cell_states(am).values))
  end

  @testset "a field without constraints on hanging nodes: a warning" begin
    model(constrained) = f -> adaptive_model(f; backend=:lazy, patch=true, constrained)
    hanging = adaptive_hanging(adaptive_forest())
    @test_logs AdaptiveModel(model(false), adaptive_forest())                          # no hanging nodes
    @test_logs AdaptiveModel(model(true), hanging)
    for _ in 1:2                                                                       # once per adaptive model
      @test_logs (:warn, r"no constraints: field 1\.") AdaptiveModel(model(false), hanging)
    end
    # Spaces that need no warning, or that cannot be checked, never stop the model
    Ω = Triangulation(discrete_model(hanging))
    faces = Triangulation(ReferenceFE{1}, discrete_model(hanging))
    P1 = ReferenceFE(lagrangian, Float64, 1)
    V = TestFESpace(Ω, P1)
    c = hanging_constraints(hanging, V)
    needs(W) = HyperFEM.ComputationalModels._needs_constraints(hanging, W)
    @test needs(V)
    @test !needs(TestFESpace(Ω, P1; conformity=:L2)) && !needs(TestFESpace(faces, P1)) &&
          !needs(FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V))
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


  @testset "staggered model: without mesh changes, the staggered solve" begin
    for backend in ADAPTIVE_TEST_BACKENDS, (name, s) in pairs(STAG_LOOPS)
      backend === :compiled && name === :fixed && continue
      kw = (; stepping=s, kargsolve=(STAG_INNER, STAG_INNER), verbose=false)
      m = staggered_model(adaptive_hanging(adaptive_forest(6)); backend, patch=false)
      x, _ = solve!(m; kw...)
      am = AdaptiveModel(f -> staggered_model(f; backend, patch=false), adaptive_hanging(adaptive_forest(6)))
      xa, _ = solve!(am; adaptivity=(f, m, τ) -> nothing, kw...)
      @test all(map(==, xa, x))
      @test get_cell_states(am)[1].values == get_cell_states(m)[1].values
    end
  end

  @testset "staggered model: patch test across mesh changes" begin
    for backend in ADAPTIVE_TEST_BACKENDS, (name, s) in pairs(STAG_LOOPS), stabilize in (:step, :none)
      backend === :compiled && (name, stabilize) != (:tol, :step) && continue
      dir, du⁻ = mktempdir(), Float64[]
      am = AdaptiveModel(f -> staggered_model(f; backend, patch=true, du⁻), adaptive_forest())
      post = PostProcessor(am; filepath=dir, name="run") do p
        uh, dh = get_state(p); Ω = get_triangulation(uh); τ = get_time(p); dΩ = Measure(Ω, 4)
        write_step(p, Ω, "u" => uh, "d" => dh)
        eu, ed = uh - CellField(x -> τ * adaptive_uex(x), Ω), dh - stag_dexact(τ)
        (; err=max(sqrt(sum(∫(eu ⋅ eu)dΩ)), sqrt(sum(∫(ed * ed)dΩ))), cells=num_cells(Ω))
      end
      x, flag = solve!(am; post, adaptivity=MeshAdaptivity(patch_marks(); stabilize), stepping=s,
                       kargsolve=(STAG_INNER, STAG_INNER), verbose=false)
      @test flag == 1
      h = get_history(post)
      @test h.time ≈ 0.1:0.1:1.0 && maximum(h.err) < 1e-12
      @test h.cells == (stabilize === :step ? [16, 16, 40, 40, 40, 34, 34, 34, 34, 34] :
                                              [16, 16, 16, 40, 40, 40, 34, 34, 34, 34])
      @test count(endswith(".vtu"), readdir(dir)) == 10
      @test length(get_log(am).τ) == 10 && get_log(am).nattempts == (stabilize === :step ? 12 : 10)
      H, A = get_cell_states(am)
      ψG = stag_ψ(0.5 * (ADAPTIVE_G + ADAPTIVE_G'))
      @test all(v -> isapprox(v, ψG; atol=1e-12), Iterators.flatten(H.values))
      @test all(==(10.0), Iterators.flatten(A.values))         # one update per accepted step, carried over
      # xh⁻ of the state updater is the previous accepted step: ‖xh − xh⁻‖ = Δτ ‖uex‖
      ref = 0.1 * sqrt(sum(∫(x -> adaptive_uex(x) ⋅ adaptive_uex(x))Measure(Triangulation(discrete_model(am.mesh)), 4)))
      @test length(du⁻) == 10 && all(v -> isapprox(v, ref; atol=1e-12), du⁻)
    end
  end

  @testset "staggered model: the repeated step gives the solution on the new mesh" begin
    # tolerance loop: the repeated step starts from the discarded converged state; fixed loop: from the last step
    for (name, s) in pairs(STAG_LOOPS)
      forest = adaptive_forest(6)
      am = AdaptiveModel(f -> staggered_model(f; patch=false), forest)
      once = Ref(false)
      mark(f, m, τ) = once[] ? nothing : (once[] = true; (; refine=findall(x -> x[2] > 0.5, adaptive_centres(m))))
      kw = (; stepping=s, kargsolve=(STAG_INNER, STAG_INNER), verbose=false)
      first_pass = Vector{Float64}[]                           # coupling errors of the first pass of every attempt
      x, flag = solve!(am; adaptivity=mark, on_substep=(k, e) -> k == 1 && push!(first_pass, collect(e)), kw...)
      xr, _ = solve!(staggered_model(forest; patch=false); kw...)
      @test flag == 1 && get_log(am).nattempts == 11
      @test all(map((a, b) -> isapprox(a, b; rtol=1e-12), x, xr))
      # the repeated attempt (the second) starts from the converged state (warm) or from the last step, zero (cold)
      @test name === :tol ? maximum(first_pass[2]) < 0.1 : all(e -> e ≈ 1, first_pass[2])
    end
  end

  @testset "staggered model: no update of the history in rejected or discarded attempts" begin
    s = StaggeredStepping(nsteps=2, max_substeps=6, coupling_tol=1e-10, maxbisec=6, grow=2.0, easy=6)
    am = AdaptiveModel(f -> staggered_model(f; patch=false), adaptive_forest(6))
    changed = Ref(false)
    top_half(m) = (; refine=findall(x -> x[2] > 0.5, adaptive_centres(m)))
    mark(f, m, τ) = (τ > 0.4 && !changed[]) ? (changed[] = true; top_half(m)) : nothing
    with_logger(NullLogger()) do
      solve!(am; adaptivity=mark, stepping=s, kargsolve=(STAG_INNER, STAG_INNER), verbose=false)
    end
    log = get_log(am)
    @test changed[] && log.nbisect_total > 0
    @test all(==(length(log.τ)), Iterators.flatten(get_cell_states(am)[2].values))
  end

  @testset "staggered model: no marks after a failed step of the fixed loop" begin
    for stabilize in (:step, :none)
      asked = Ref(0)
      am = AdaptiveModel(f -> staggered_model(f; patch=false, fail=true), adaptive_forest())
      _, flag = solve!(am; adaptivity=MeshAdaptivity((f, m, τ) -> (asked[] += 1; nothing); stabilize),
                       stepping=StaggeredStepping(nsteps=3, max_substeps=1), kargsolve=(STAG_INNER, STAG_INNER),
                       verbose=false)
      @test flag == 0 && asked[] == 0
      @test all(iszero, Iterators.flatten(get_cell_states(am)[2].values))    # no update of the history either
    end
  end


  @testset "staggered model: a Coupling between the fields, in the state updater and the warm start" begin
    Δb, first_pass, at = Float64[], Vector{Float64}[], Ref(0)
    am = AdaptiveModel(f -> coupled_model(f; Δb), adaptive_forest())
    mark(f, m, τ) = (at[] == 0 && τ > 0.39) ? (at[] = length(first_pass); (; refine=findall(x -> x[2] > 0.5,
                                                                         adaptive_centres(m)))) : nothing
    x, flag = solve!(am; adaptivity=mark, stepping=StaggeredStepping(nsteps=5, max_substeps=40, coupling_tol=1e-10),
                     kargsolve=(STAG_INNER, STAG_INNER), on_substep=(k, e) -> k == 1 && push!(first_pass, collect(e)),
                     verbose=false)
    @test flag == 1 && at[] > 0
    @test length(Δb) == 5 && all(v -> isapprox(v, 0.2; atol=1e-12), Δb)   # xh⁻: the previous step, also on Γ of b
    @test maximum(first_pass[at[]+1]) < 1e-10      # the repeated attempt starts from the converged state, b included
  end


  @testset "staggered model: relaxed states keep the hanging-node constraints" begin
    # a first pass with a factor below 1 mixes the Dirichlet values of the two stages next to a hanging node
    for relaxation in (0.5, Aitken(ω0=0.5, ωmin=0.5), IQNILS(ω0=0.5, reuse=0))
      m = staggered_model(adaptive_hanging(adaptive_forest(6)); patch=false)
      solve!(m; stepping=StaggeredStepping(; nsteps=4, max_substeps=1, relaxation), kargsolve=(STAG_INNER, STAG_INNER),
             verbose=false)
      violation(mi, x) =
        first(HyperFEM.ComputationalModels.constraint_violation(x, mi.caches.backend.condensation, get_trial_space(mi)))
      @test all(map((mi, x) -> violation(mi, x) <= 1e-14, m.compmodels, m.caches.x⁺))
    end
  end

end
