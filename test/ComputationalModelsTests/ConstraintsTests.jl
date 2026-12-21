using Gridap, Gridap.FESpaces, Gridap.MultiField
using HyperFEM
using HyperFEM.Solvers: InjectivityLS
using LinearAlgebra
using Test
using SparseArrays

const CMc = HyperFEM.ComputationalModels

# the enlarged pattern of the lazy backend is that of Cᵀ S C + S (S: the pattern of A with the slave diagonals)
function same_pattern(A, cnd)
  n, s = size(A, 1), Int.(cnd.slaves)
  S = SparseMatrixCSC(n, n, copy(A.colptr), copy(A.rowval), ones(nnz(A))) + sparse(s, s, ones(length(s)), n, n)
  C = CMc.constraint_matrix(cnd, n)
  R = C' * S * C + S
  P = CMc.constrained_pattern(A, cnd)
  P.colptr == R.colptr && P.rowval == R.rowval && iszero(nonzeros(P))
end

# both backends, as the simulation tests (HYPERFEM_TEST_BACKENDS, default "lazy,compiled"); :compiled is compared
# with :lazy where it runs
const CONSTRAINT_TEST_BACKENDS =
  Tuple(Symbol.(strip.(split(get(ENV, "HYPERFEM_TEST_BACKENDS", "lazy,compiled"), ","))))
:compiled in CONSTRAINT_TEST_BACKENDS && @eval using HyperFEMKernels
same(x, y; rtol) = norm(x - y, Inf) <= rtol * max(1.0, norm(y, Inf))

# A mesh with a band of two refinement levels (0.3 < x < 0.6): its hanging edges reach the bottom and the top sides
function band_forest(; levels=2, n=8)
  base = CartesianDiscreteModel((0, 1, 0, 1), (n, n))
  labels = get_face_labeling(base)
  add_tag_from_tags!(labels, "bottom", [1, 2, 5])
  add_tag_from_tags!(labels, "top", [3, 4, 6])
  forest = MeshForest(base)
  for _ in 1:levels
    centres = map(x -> sum(x) / length(x), get_cell_coordinates(discrete_model(forest)))
    adapt_mesh!(forest; refine=findall(x -> 0.3 < x[1] < 0.6, centres))
  end
  forest
end

# max |x[s] − Σ w x[m] − Σ w g| over the slaves
function violation(x, c, U)
  g = get_dirichlet_dof_values(U)
  maximum(enumerate(c.slaves); init=0.0) do (k, s)
    abs(x[s] - sum(w * (m > 0 ? x[m] : g[-m]) for (m, w) in zip(c.masters[k], c.weights[k])))
  end
end

l2(e, dΩ) = sqrt(sum(∫(e ⋅ e)dΩ))

@testset "Constraints between dofs (hanging nodes)" begin

  @testset "patch test, StaticLinearModel" begin
    forest = band_forest()
    model = discrete_model(forest)
    dΩ = Measure(Triangulation(model), 8)
    exact = ((x -> 1 + x[1] + 2x[2], x -> 0.0),
             (x -> 1 + x[1]^2 + x[1] * x[2] + 2x[2]^2, x -> -6.0),
             (x -> x[1]^3 + x[2]^3 + x[1]^2 * x[2], x -> -(6x[1] + 8x[2])))
    for p in 1:3
      uex, f = exact[p]
      bc = BoundaryConditions(BoundaryCondition("boundary", uex))
      V = TestFESpace(model, ReferenceFE(lagrangian, Float64, p), bc, conformity=:H1)
      U = TrialFESpace(V, bc, 1.0)
      c = hanging_constraints(forest, V)
      a(u, v) = ∫(∇(u) ⋅ ∇(v))dΩ
      x = solve!(StaticLinearModel(v -> ∫(f * v)dΩ, a, U, V, bc; constraints=c))
      @test norm(x - get_free_dof_values(interpolate(uex, U)), Inf) <= 1e-12
      @test same_pattern(assemble_matrix(a, U, V), CMc.Condensation(c, U, V))
      if p == 2   # several loads (no Dirichlet lift) against Gridap's reduced space, with both backends
        loads = [v -> ∫(f * v)dΩ, v -> ∫(v)dΩ]
        Vc = FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V)
        ucs = [solve(AffineFEOperator(a, li, TrialFESpace(Vc, 0.0), Vc)) for li in loads]
        xs = map(CONSTRAINT_TEST_BACKENDS) do backend
          x = copy(solve!(StaticLinearModel(loads, a, U, V, bc; backend, constraints=c)))
          for (xi, uc) in zip(CMc.blocks(x), ucs)
            @test l2(FEFunction(TrialFESpace(V, 0.0), xi) - uc, dΩ) <= 1e-12
          end
          x
        end
        length(xs) == 2 && @test same(xs[2], xs[1]; rtol=1e-10)
      end
    end
    uex(x) = VectorValue(1 + x[1] + 2x[2], 3x[1] - x[2])
    σ(ε) = 2.0 * ε + 1.0 * tr(ε) * one(ε)
    for p in 1:2
      bc = BoundaryConditions(BoundaryCondition("boundary", uex))
      V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, p), bc, conformity=:H1)
      U = TrialFESpace(V, bc, 1.0)
      c = hanging_constraints(forest, V)
      m = StaticLinearModel(v -> 0.0, (u, v) -> ∫(ε(v) ⊙ (σ ∘ ε(u)))dΩ, U, V, bc; constraints=c)
      x = solve!(m)
      @test norm(x - get_free_dof_values(interpolate(uex, U)), Inf) <= 1e-12
    end
  end

  @testset "load steps, StaticNonlinearModel" begin
    forest = band_forest()
    model = discrete_model(forest)
    physmodel = NonlinearMooneyRivlin2D(λ=2.0, μ1=1.0, μ2=1.0, α1=1.0, α2=1.0)
    k = Kinematics(Mechano, Solid)
    dΩ = Measure(Triangulation(model), 4)
    top = VectorValue(0.3, 0.2)
    bc = BoundaryConditions(BoundaryCondition("bottom", [0.0, 0.0]),
                            BoundaryCondition("top", [top[1], top[2]], EvolutionFunctions.ramp()))
    V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), bc, conformity=:H1)
    c = hanging_constraints(forest, V)
    res(Λ) = (u, v) -> residual(physmodel, k, u, v, dΩ)
    jac(Λ) = (u, du, v) -> jacobian(physmodel, k, u, du, v, dΩ)
    en(Λ) = u -> energy(physmodel, k, u, dΩ)

    # Gridap's Newton on the reduced space, same load path
    Vc = FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V)
    Uc = TrialFESpace(Vc, [x -> VectorValue(0.0, 0.0), x -> top])
    uc = FEFunction(Uc, zeros(num_free_dofs(Uc)))
    gridap = FESolver(Gridap.Algebra.NewtonRaphsonSolver(LUSolver(), 1e-11, 40))
    for Λ in 0.1:0.1:1.0
      TrialFESpace!(Uc, [x -> VectorValue(0.0, 0.0), x -> Λ * top])
      uc = FEFunction(Uc, get_free_dof_values(uc))
      uc, _ = solve!(uc, gridap, FEOperator(res(Λ), jac(Λ), Uc, Vc))
    end

    # projection; Armijo search on the energy; bisections (few Newton iterations, large steps)
    cases = (((; maxiter=20), (;), (; ProjectDirichlet=true, stepping=(nsteps=10, maxbisec=5))),
             ((; maxiter=20, linesearch=InjectivityLS(armijo=true)),
              (; energy=en, injectivity=dΩ), (; stepping=(nsteps=10, maxbisec=5))),
             ((; maxiter=4), (;), (; stepping=(nsteps=2, maxbisec=8))))
    xs = Dict{Tuple{Symbol,Int},Vector{Float64}}()
    withenv("HYPERFEM_CHECK_CONSTRAINTS" => "1") do
      for backend in CONSTRAINT_TEST_BACKENDS, (case, (nls_kw, extra, skw)) in enumerate(cases)
        U = TrialFESpace(V, bc, 0.0)
        nls = NewtonRaphson(LUSolver(); rtol=1e-11, atol=1e-11, nls_kw...)
        m = StaticNonlinearModel(res, jac, U, V, bc; nls, backend, constraints=c, extra...)
        worst = Ref(0.0)
        on_converged(xh, xh⁻) = (worst[] = max(worst[], violation(get_free_dof_values(xh), c, U)))
        _, flag = solve!(m; on_converged, skw...)
        @test flag == 1
        @test worst[] <= 1e-12
        @test l2(get_state(m) - uc, dΩ) <= 1e-10
        xs[(backend, case)] = copy(get_free_dof_values(get_state(m)))
      end
    end
    for case in 1:3
      length(CONSTRAINT_TEST_BACKENDS) == 2 && @test same(xs[(:compiled, case)], xs[(:lazy, case)]; rtol=1e-10)
    end
    # the matrix-free tangent, condensed on the fly (GMRES with the lagged condensed matrix), with the projection of the
    # moving top boundary: the solution of the reduced space
    if :compiled in CONSTRAINT_TEST_BACKENDS
      U = TrialFESpace(V, bc, 0.0)
      ls = MatrixFreeSolver(; krylov=:gmres, rtol=1e-10, maxiter=500,
                            preconditioner=LaggedAssembled(LUSolver(); every=2))
      m = StaticNonlinearModel(res, jac, U, V, bc; nls=NewtonRaphson(ls; rtol=1e-11, atol=1e-11, maxiter=20),
                               backend=CompiledBackend(jacobian=:matrixfree), constraints=c)
      _, flag = solve!(m; ProjectDirichlet=true, stepping=(nsteps=10, maxbisec=5))
      @test flag == 1 && violation(get_free_dof_values(get_state(m)), c, U) <= 1e-12
      @test l2(get_state(m) - uc, dΩ) <= 1e-10
    end
  end

  # The near null space of the conforming space is zero on the slaves (and the plain one without constraints)
  @testset "near_nullspace" begin
    forest = band_forest()
    model = discrete_model(forest)
    V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), dirichlet_tags=["bottom"])
    Q = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1))
    c, cq = hanging_constraints(forest, V), hanging_constraints(forest, Q)
    for (U, cs, slaves) in ((V, c, Int.(c.slaves)),
                            (MultiFieldFESpace([V, Q]), (c, cq), [Int.(c.slaves); num_free_dofs(V) .+ Int.(cq.slaves)]))
      N0, N = near_nullspace(U), near_nullspace(U; constraints=cs)
      @test near_nullspace(U; constraints=nothing) == N0
      B = copy(N0); B[slaves, :] .= 0.0
      @test iszero(N[slaves, :]) && N' * N ≈ I && norm(N * (N' * B) - B) <= 1e-10 * norm(B)
    end
  end

  @testset "u–p, constraints on both fields" begin
    forest = band_forest()
    model = discrete_model(forest)
    tags = ["tag_1", "tag_2", "tag_3", "tag_4", "tag_5", "tag_6", "tag_7"]   # the right side is free
    Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2); conformity=:H1, dirichlet_tags=tags)
    Vp = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
    gu(x) = VectorValue(x[2] * (1 - x[2]), 0.0)
    U = MultiFieldFESpace([TrialFESpace(Vu, gu), TrialFESpace(Vp)])
    V = MultiFieldFESpace([Vu, Vp])
    dΩ = Measure(Triangulation(model), 4)
    a((u, p), (v, q)) = ∫(∇(u) ⊙ ∇(v) - (∇ ⋅ v) * p - q * (∇ ⋅ u))dΩ
    l((v, q)) = ∫(VectorValue(0.0, -1.0) ⋅ v)dΩ
    cu, cp = hanging_constraints(forest, V)
    Vuc = FESpaceWithLinearConstraints(cu.slaves, cu.masters, cu.weights, Vu)
    Vpc = FESpaceWithLinearConstraints(cp.slaves, cp.masters, cp.weights, Vp)
    Uc = MultiFieldFESpace([TrialFESpace(Vuc, gu), TrialFESpace(Vpc)])
    uc, pc = solve(AffineFEOperator(a, l, Uc, MultiFieldFESpace([Vuc, Vpc])))
    @test same_pattern(assemble_matrix(a, U, V), CMc.Condensation((cu, cp), U, V))   # no p–p block in A
    xs = map(CONSTRAINT_TEST_BACKENDS) do backend
      x = copy(solve!(StaticLinearModel(l, a, U, V, nothing; backend, constraints=(cu, cp))))
      uh, ph = FEFunction(U, x)
      @test l2(uh - uc, dΩ) <= 1e-9
      @test l2(ph - pc, dΩ) <= 1e-9
      x
    end
    length(xs) == 2 && @test same(xs[2], xs[1]; rtol=1e-9)
  end

  @testset "no constraints: the plain model" begin
    forest = band_forest(levels=0)
    model = discrete_model(forest)
    dΩ = Measure(Triangulation(model), 4)
    bc = BoundaryConditions(BoundaryCondition("bottom", [0.0, 0.0]), BoundaryCondition("top", [0.1, 0.1]))
    V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2), bc, conformity=:H1)
    c = hanging_constraints(forest, V)
    @test isempty(c)
    a(u, v) = ∫(∇(u) ⊙ ∇(v))dΩ
    l(v) = ∫(VectorValue(0.0, -1.0) ⋅ v)dΩ
    U = TrialFESpace(V, bc, 1.0)
    @test solve!(StaticLinearModel(l, a, U, V, bc; constraints=c)) == solve!(StaticLinearModel(l, a, U, V, bc))
    physmodel = NonlinearMooneyRivlin2D(λ=2.0, μ1=1.0, μ2=1.0, α1=1.0, α2=1.0)
    k = Kinematics(Mechano, Solid)
    res(Λ) = (u, v) -> residual(physmodel, k, u, v, dΩ)
    jac(Λ) = (u, du, v) -> jacobian(physmodel, k, u, du, v, dΩ)
    x = map((nothing, c)) do constraints
      U = TrialFESpace(V, bc, 0.0)
      m = StaticNonlinearModel(res, jac, U, V, bc; nls=NewtonRaphson(LUSolver(); maxiter=20, rtol=1e-10), constraints)
      copy(first(solve!(m; stepping=(nsteps=2, maxbisec=2))))
    end
    @test x[1] == x[2]
  end

  @testset "skeleton terms across hanging faces" begin
    forest = band_forest(levels=1)
    model = discrete_model(forest)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); conformity=:H1, dirichlet_tags="boundary")
    U = TrialFESpace(V, 0.0)
    c = hanging_constraints(forest, V)
    dΩ = Measure(Triangulation(model), 4)
    centres = map(x -> sum(x) / length(x), get_cell_coordinates(model))
    coarse = SkeletonTriangulation(Triangulation(model, findall(x -> x[1] > 0.7, centres)))
    jumps(Λ) = (u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ + ∫(jump(∇(u)) ⋅ jump(∇(v)))Measure(Λ, 4)
    whole = jumps(SkeletonTriangulation(model))
    @test_throws ArgumentError StaticLinearModel(v -> ∫(v)dΩ, whole, U, V, nothing; constraints=c)
    x = solve!(StaticLinearModel(v -> ∫(v)dΩ, jumps(coarse), U, V, nothing; constraints=c))
    Vc = FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V)
    uc = solve(AffineFEOperator(jumps(coarse), v -> ∫(v)dΩ, TrialFESpace(Vc, 0.0), Vc))
    @test l2(FEFunction(U, x) - uc, dΩ) <= 1e-12

    # exact in the region: a coarse cell whose only neighbours inside are across the hanging face is rejected; cells
    # that touch the refined ones only by an edge (3D) are accepted
    function accepts(base, inside)
      forest = MeshForest(base)
      adapt_mesh!(forest; refine=1)
      model = discrete_model(forest)
      cells = findall(x -> inside(x[1] < 1, x[2] < 1), map(x -> sum(x) / length(x), get_cell_coordinates(model)))
      V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
      dΩ, dΛ = Measure(Triangulation(model), 2), Measure(SkeletonTriangulation(Triangulation(model, cells)), 2)
      a(u, v) = ∫(u * v)dΩ + ∫(jump(∇(u)) ⋅ jump(∇(v)))dΛ
      try
        StaticLinearModel(v -> ∫(v)dΩ, a, TrialFESpace(V), V, nothing; constraints=hanging_constraints(forest, V))
        true
      catch e
        e isa ArgumentError ? false : rethrow()
      end
    end
    G = Gridap.Geometry
    flat = G.UnstructuredDiscreteModel(CartesianDiscreteModel((0, 2, 0, 2), (2, 2)))
    slab = CartesianDiscreteModel((0, 2, 0, 2, 0, 1), (2, 2, 1))
    @test !accepts(flat, (left, bottom) -> bottom)
    @test !accepts(slab, (left, bottom) -> bottom)
    @test accepts(slab, (left, bottom) -> left == bottom)
    X = map(x -> Point(x[1], x[2], x[1] * x[2]), G.get_node_coordinates(flat))
    surface = G.UnstructuredGrid(X, G.get_cell_node_ids(flat), G.get_reffes(flat), G.get_cell_type(flat))
    @test !accepts(G.UnstructuredDiscreteModel(surface), (left, bottom) -> true)
  end
end
