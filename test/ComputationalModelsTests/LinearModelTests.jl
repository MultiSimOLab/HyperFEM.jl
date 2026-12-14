# StaticLinearModel: one constructor for the three forms of the problem, nothing assembled at construction,
# and a numerical setup of the linear solver only when the matrix was (re-)assembled.
using Gridap, Gridap.FESpaces, Gridap.Algebra
using HyperFEM
using LinearAlgebra
using Test

mutable struct CountingLinearSolver <: Gridap.Algebra.LinearSolver
  setups::Int
  updates::Int
end
struct CountingLinearSS <: Gridap.Algebra.SymbolicSetup
  ls::CountingLinearSolver
end
mutable struct CountingLinearNS <: Gridap.Algebra.NumericalSetup
  ls::CountingLinearSolver
  ns::Gridap.Algebra.LUNumericalSetup
end
Gridap.Algebra.symbolic_setup(ls::CountingLinearSolver, A::AbstractMatrix) = CountingLinearSS(ls)
Gridap.Algebra.numerical_setup(ss::CountingLinearSS, A::AbstractMatrix) =
  (ss.ls.setups += 1; CountingLinearNS(ss.ls, numerical_setup(symbolic_setup(LUSolver(), A), A)))
Gridap.Algebra.numerical_setup!(ns::CountingLinearNS, A::AbstractMatrix) = (ns.ls.updates += 1; numerical_setup!(ns.ns, A); ns)
Gridap.Algebra.solve!(x::AbstractVector, ns::CountingLinearNS, b::AbstractVector) = solve!(x, ns.ns, b)

function linear_test_problem()
  geometry = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
  labels = get_face_labeling(geometry)
  add_tag_from_tags!(labels, "left", [1, 3, 7])
  Ω = Triangulation(geometry)
  dΩ = Measure(Ω, 2)
  bc = BoundaryConditions(BoundaryCondition("left", 1.0))
  reffe = ReferenceFE(lagrangian, Float64, 1)
  V = TestFESpace(Ω, reffe, bc, conformity=:H1)
  U = TrialFESpace(V, bc, 1.0)
  a(u, v) = ∫(∇(u) ⋅ ∇(v))dΩ
  l(v) = ∫(1.0 * v)dΩ
  l2(v) = ∫(2.0 * v)dΩ
  (; a, l, l2, U, V, bc, dΩ)
end

@testset "StaticLinearModel: setup only when K changed" begin
  p = linear_test_problem()
  # reference: Gridap's affine problem
  xref = get_free_dof_values(solve(LUSolver(), AffineFEOperator(p.a, p.l, p.U, p.V)))
  ls = CountingLinearSolver(0, 0)
  m = StaticLinearModel(p.l, p.a, p.U, p.V, p.bc; ls)
  @test (ls.setups, ls.updates) == (0, 0) && m.caches.ns === nothing    # the constructor only allocates
  x = solve!(m; Assembly=false)                      # never assembled: assembled and set up once
  @test x == xref && (ls.setups, ls.updates) == (1, 0)
  x = solve!(m; Assembly=true)                       # re-assembled: one update
  @test x == xref && (ls.setups, ls.updates) == (1, 1) && !m.caches.stale
  x = solve!(m; Assembly=false)
  @test x == xref && (ls.setups, ls.updates) == (1, 1)
  # a right-hand side given to solve!, matrix untouched
  b = copy(m.caches.b)
  x = solve!(m, b; Assembly=false)
  @test x == xref && (ls.setups, ls.updates) == (1, 1)
  x = solve!(m, b; Assembly=true)
  @test x == xref && (ls.setups, ls.updates) == (1, 2)
  # the functor over free values: the matrix of the last assembly
  y = copy(b)
  @test m(y; Assembly=false) == xref && (ls.setups, ls.updates) == (1, 2)
  # a matrix changed by other means: the caller marks the cache
  m.caches.stale = true
  x = solve!(m; Assembly=false)
  @test x == xref && (ls.setups, ls.updates) == (1, 3)

  # matrix-only model and the model with several linear forms: the same constructor
  ls = CountingLinearSolver(0, 0)
  m0 = StaticLinearModel(p.a, p.U, p.V, p.bc; ls)
  @test m0.lf === nothing && (ls.setups, ls.updates) == (0, 0)
  @test solve!(m0, b; Assembly=false) == xref && (ls.setups, ls.updates) == (1, 0)
  ls = CountingLinearSolver(0, 0)
  mv = StaticLinearModel([p.l, p.l2], p.a, p.U, p.V, p.bc; ls)
  @test mv isa StaticLinearModel{<:AbstractVector} && (ls.setups, ls.updates) == (0, 0)
  xv = solve!(mv; Assembly=false)
  @test (ls.setups, ls.updates) == (1, 0)
  @test length(HyperFEM.ComputationalModels.blocks(xv)) == 2
  x1, x2 = HyperFEM.ComputationalModels.blocks(xv)
  # without the Dirichlet lift (load vectors alone); the second load is twice the first
  @test norm(x1) > 0 && x2 ≈ 2 .* x1
  xv = solve!(mv; Assembly=true)
  @test (ls.setups, ls.updates) == (1, 1)
  @test_throws MethodError StaticLinearModel(1.0, p.a, p.U, p.V, p.bc)

  # the functor over an FE function (L2 projection through the model's backend, no Dirichlet lift)
  ls = CountingLinearSolver(0, 0)
  m0 = StaticLinearModel(p.a, p.U, p.V, p.bc; ls)
  fh() = interpolate_everywhere(x -> x[1], p.U)       # the functor solves into the free values of its argument
  bref = assemble_vector(v -> ∫(fh() * v)p.dΩ, p.V)
  xf = copy(m0(fh(); Measure=p.dΩ))                  # a functor before any solve assembles the matrix
  @test xf ≈ m0.caches.K \ bref && (ls.setups, ls.updates) == (1, 0)
  @test copy(m0(fh(); Measure=p.dΩ, Assembly=true)) == xf && (ls.setups, ls.updates) == (1, 1)
  ls = CountingLinearSolver(0, 0)
  m0 = StaticLinearModel(p.a, p.U, p.V, p.bc; ls)
  @test m0(copy(b)) == xref && (ls.setups, ls.updates) == (1, 0)
end

const LINEAR_TEST_BACKENDS = Tuple(Symbol.(strip.(split(get(ENV, "HYPERFEM_TEST_BACKENDS", "lazy,compiled"), ","))))
:compiled in LINEAR_TEST_BACKENDS && @eval using HyperFEMKernels

@testset "StaticLinearModel: one assembly and one setup for construction + solve! ($backend)" for backend in LINEAR_TEST_BACKENDS
  p = linear_test_problem()
  xref = get_free_dof_values(solve(LUSolver(), AffineFEOperator(p.a, p.l, p.U, p.V)))
  ls = CountingLinearSolver(0, 0)
  m = StaticLinearModel(p.l, p.a, p.U, p.V, p.bc; ls, backend)
  @test solve!(m) ≈ xref && (ls.setups, ls.updates) == (1, 0)
  # Dirichlet values changed after construction: the first solve assembles with them
  ls = CountingLinearSolver(0, 0)
  m = StaticLinearModel(p.l, p.a, p.U, p.V, p.bc; ls, backend)
  TrialFESpace!(p.U, p.bc, 2.0)
  x2 = get_free_dof_values(solve(LUSolver(), AffineFEOperator(p.a, p.l, p.U, p.V)))
  @test solve!(m; Assembly=false) ≈ x2 && (ls.setups, ls.updates) == (1, 0)
  TrialFESpace!(p.U, p.bc, 1.0)
  # first call with the matrix alone on a model with its own linear form: its vector is assembled later
  ls = CountingLinearSolver(0, 0)
  m = StaticLinearModel(p.l, p.a, p.U, p.V, p.bc; ls, backend)
  solve!(m, ones(num_free_dofs(p.U)); Assembly=true)
  @test solve!(m; Assembly=false) ≈ xref
  # the functor and the model with several linear forms as first calls
  ls = CountingLinearSolver(0, 0)
  m0 = StaticLinearModel(p.a, p.U, p.V, p.bc; ls, backend)
  bref = assemble_matrix(p.a, p.U, p.V) * xref
  @test m0(copy(bref)) ≈ xref && (ls.setups, ls.updates) == (1, 0)
  mv = StaticLinearModel([p.l, p.l2], p.a, p.U, p.V, p.bc; ls=CountingLinearSolver(0, 0), backend)
  x1, x2 = HyperFEM.ComputationalModels.blocks(solve!(mv; Assembly=false))
  @test norm(x1) > 0 && x2 ≈ 2 .* x1
  # ensure_assembled! gives the matrix of the constructor of before, without a setup; a setup before it is an error
  m = StaticLinearModel(p.a, p.U, p.V, p.bc; ls=CountingLinearSolver(0, 0), backend)
  @test_throws ErrorException numerical_setup!(m.caches)
  HyperFEM.ComputationalModels.ensure_assembled!(m)
  @test m.caches.K ≈ assemble_matrix(p.a, p.U, p.V) && m.caches.ns === nothing
end

@testset "LinearSystemCache with a numerical setup given (assembled)" begin
  p = linear_test_problem()
  K = assemble_matrix(p.a, p.U, p.V)
  ns = numerical_setup(symbolic_setup(LUSolver(), K), K)
  b = zeros(size(K, 1))
  c = LinearSystemCache(ns, K, b, copy(b), nothing, HyperFEM.Backends.LazyBackend(), nothing)
  @test c.assembled && !c.stale && numerical_setup!(c) === ns
end

@testset "StaticLinearModel on complex-valued spaces: complex Dirichlet data, both backends" begin
  # damped plane wave: -Δu - k²u = 0 with u = exp(i k x₁); complex data on one side, a real piecewise one on another
  geometry = CartesianDiscreteModel((0, 1, 0, 1), (8, 8))
  labels = get_face_labeling(geometry)
  add_tag_from_tags!(labels, "left", [1, 3, 7]); add_tag_from_tags!(labels, "right", [2, 4, 8])
  Ω = Triangulation(geometry); dΩ = Measure(Ω, 4)
  k = 6.0 - 0.3im
  g(x) = exp(im * k * x[1])
  h(x) = x[2] < 0.5 ? 1.0 : 0.0
  bc = BoundaryConditions(BoundaryCondition("left", g), BoundaryCondition("right", h))
  V = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 2), bc; conformity=:H1, vector_type=Vector{ComplexF64})
  U = TrialFESpace(V, bc, 1.0)
  a(u, v) = ∫(∇(u) ⋅ ∇(v) - k^2 * (u * v))dΩ
  l(v) = ∫(0.0 * v)dΩ
  Vg = TestFESpace(geometry, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=["left", "right"], vector_type=Vector{ComplexF64})
  uref = solve(LUSolver(), AffineFEOperator(a, l, TrialFESpace(Vg, [g, h]), Vg))   # Gridap alone
  for backend in LINEAR_TEST_BACKENDS
    m = StaticLinearModel(l, a, U, V, bc; backend)
    uh = FEFunction(U, solve!(m))
    @test sqrt(sum(∫(abs2 ∘ (uh - uref))dΩ)) < 1e-10
  end
end

@testset "HarmonicModel: frequency sweep of a damped wave, both backends" begin
  # -Δu - k(ω)²u = s(ω): a complex separable load on one side, the travelling wave exp(-i k(ω) x₁) on another
  geometry = CartesianDiscreteModel((0, 1, 0, 1), (8, 8))
  labels = get_face_labeling(geometry)
  add_tag_from_tags!(labels, "left", [1, 3, 7]); add_tag_from_tags!(labels, "right", [2, 4, 8])
  Ω = Triangulation(geometry); dΩ = Measure(Ω, 4)
  k(ω) = ω * (1.0 - 0.05im)
  s(ω) = 0.1im * ω
  load(ω) = exp(-0.1im * ω)
  g(x, ω) = exp(-im * k(ω) * x[1])
  bc = BoundaryConditions(BoundaryCondition("left", 1.0, load), BoundaryCondition("right", NonSeparable(g)))
  V = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 2), bc; conformity=:H1, vector_type=Vector{ComplexF64})
  U = TrialFESpace(V, bc, 1.0)
  a(ω) = (u, v) -> ∫(∇(u) ⋅ ∇(v) - k(ω)^2 * (u * v))dΩ
  l(ω) = v -> ∫(s(ω) * v)dΩ
  Vg = TestFESpace(geometry, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=["left", "right"],
                   vector_type=Vector{ComplexF64})
  for backend in LINEAR_TEST_BACKENDS
    backend === :compiled && HyperFEMKernels.reset_counters!()
    m = HarmonicModel(l, a, U, V, bc; backend)
    for ω in (4.0, 9, 6.5)   # back to a lower frequency, and an integer one
      solve!(m, ω)
      Ug = TrialFESpace(Vg, [x -> load(ω), x -> g(x, ω)])
      uref = solve(LUSolver(), AffineFEOperator(a(ω), l(ω), Ug, Vg))   # Gridap alone
      @test sqrt(sum(∫(abs2 ∘ (get_state(m) - uref))dΩ)) < 1e-10
    end
    if backend === :compiled   # one operator and one pattern for the whole sweep
      c = HyperFEMKernels.counters()
      @test c.update_full == 0 && c.patterns_built == 1
    end
  end
end

@testset "sweep! of a HarmonicModel: one record per frequency, NaN where there is no solution" begin
  geometry = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
  Ω = Triangulation(geometry); dΩ = Measure(Ω, 4)
  c(ω) = ω^2 * (1.0 - 0.05im) - 0.1im / ω                     # matrix not finite at ω = 0
  s(ω) = 1 / (ω - 3) + 0im                                     # load not finite at ω = 3
  bc = BoundaryConditions(BoundaryCondition("boundary", 1.0, ω -> exp(-0.1im * ω)))
  V = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 2), bc; conformity=:H1, vector_type=Vector{ComplexF64})
  U = TrialFESpace(V, bc, 1.0)
  a(ω) = (u, v) -> ∫(∇(u) ⋅ ∇(v) - c(ω) * (u * v))dΩ
  l(ω) = v -> ∫(s(ω) * v)dΩ
  energy(m) = sum(∫(abs2 ∘ get_state(m))dΩ)
  for backend in LINEAR_TEST_BACKENDS
    m = HarmonicModel(l, a, U, V, bc; backend)
    post = PostProcessor(p -> (; e=energy(m)), m)
    @test_logs (:warn,) (:warn,) sweep!(m, (0.0, 2.0, 3.0, 4.0); post)    # fails at the first frequency too
    h = get_history(post)
    ref = HarmonicModel(l, a, U, V, bc; backend)                   # the same frequencies one by one
    e = [(solve!(ref, ω); energy(ref)) for ω in (2.0, 4.0)]
    @test h.time == [0.0, 2.0, 3.0, 4.0] && all(isnan, h.e[[1, 3]]) && h.e[[2, 4]] ≈ e
  end
end

@testset "Complex Dirichlet values with a form that takes the adjoint of the trial gradient, both backends" begin
  # `∇(u)'` conjugates a complex field: the Dirichlet lift must still be linear in the values (as Gridap's)
  geometry = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
  labels = get_face_labeling(geometry); add_tag_from_tags!(labels, "left", [1, 3, 7])
  Ω = Triangulation(geometry); dΩ = Measure(Ω, 2)
  load(ω) = exp(-0.1im * ω)
  bc = BoundaryConditions(BoundaryCondition("left", VectorValue(1.0e-3, 2.0e-3), load))
  reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
  V = TestFESpace(Ω, reffe, bc; conformity=:H1, vector_type=Vector{ComplexF64})
  U = TrialFESpace(V, bc, 1.0)
  a(ω) = (u, v) -> ∫(∇(v)' ⊙ ∇(u)' + (1.0 + 0.1im) * (tr(∇(u)) * tr(∇(v))) - ω^2 * (u ⋅ v))dΩ
  l(ω) = v -> ∫(VectorValue(0.0, 1.0) ⋅ v)dΩ
  Vg = TestFESpace(geometry, reffe; dirichlet_tags="left", vector_type=Vector{ComplexF64})
  ω = 2.0
  Ug = TrialFESpace(Vg, x -> VectorValue(1.0e-3, 2.0e-3) * load(ω))
  uref = solve(LUSolver(), AffineFEOperator(a(ω), l(ω), Ug, Vg))   # Gridap alone
  for backend in LINEAR_TEST_BACKENDS
    m = HarmonicModel(l, a, U, V, bc; backend)
    solve!(m, ω)
    @test sqrt(abs(sum(∫((e -> e ⋅ conj(e)) ∘ (get_state(m) - uref))dΩ))) < 1e-12 * norm(get_free_dof_values(uref))
    @test all(d -> d ≈ 1.0e-3 * load(ω) || d ≈ 2.0e-3 * load(ω), get_dirichlet_dof_values(U))
  end
end

@testset "A linear form returning zero is no load (Dirichlet lift only), a nonzero number an error, both backends" begin
  p = linear_test_problem()
  l0(v) = 0.0
  xref = get_free_dof_values(solve(LUSolver(), AffineFEOperator(p.a, v -> ∫(0.0 * v)p.dΩ, p.U, p.V)))
  x1 = assemble_matrix(p.a, p.U, p.V) \ assemble_vector(p.l, p.V)   # several linear forms: no Dirichlet lift
  for backend in LINEAR_TEST_BACKENDS
    @test solve!(StaticLinearModel(l0, p.a, p.U, p.V, p.bc; backend)) ≈ xref
    y1, y0 = HyperFEM.ComputationalModels.blocks(solve!(StaticLinearModel([p.l, l0], p.a, p.U, p.V, p.bc; backend)))
    @test y1 ≈ x1 && iszero(y0)
    @test_throws ArgumentError solve!(StaticLinearModel(v -> 1.0, p.a, p.U, p.V, p.bc; backend))
  end
end

@testset "HarmonicModel: another load with the factorisation of the last frequency" begin
  geometry = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
  Ω = Triangulation(geometry); dΩ = Measure(Ω, 4)
  bc = BoundaryConditions(BoundaryCondition("boundary", 1.0, ω -> exp(-0.1im * ω)))
  V = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 2), bc; conformity=:H1, vector_type=Vector{ComplexF64})
  U = TrialFESpace(V, bc, 1.0)
  a(ω) = (u, v) -> ∫(∇(u) ⋅ ∇(v) - ω^2 * (1.0 - 0.05im) * (u * v))dΩ
  l1(ω) = v -> ∫(1.0 * v)dΩ
  l2(ω) = v -> ∫((x -> x[1] * ω) * v)dΩ
  for backend in LINEAR_TEST_BACKENDS
    ls = CountingLinearSolver(0, 0)
    m = HarmonicModel(l1, a, U, V, bc; backend, ls)
    solve!(m, 3.0)
    lift = get_vector(m) - assemble_vector(l1(3.0), V)
    x2 = solve!(similar(m.x), m, assemble_vector(l2(3.0), V) + lift)
    @test (ls.setups, ls.updates) == (1, 0)                         # one factorisation for both loads
    @test x2 ≈ solve!(HarmonicModel(l2, a, U, V, bc; backend), 3.0)
  end
end
