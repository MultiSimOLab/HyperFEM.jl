using Gridap
using HyperFEM
using Test


model = CartesianDiscreteModel((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), (2, 2, 2))
Ω = Triangulation(model)
dΩ = Measure(Ω, 2)
u(x) = VectorValue(2x[1], -3x[2], x[1] + x[3])
uh = interpolate(u, FESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1)))


# the default post-processor runs in every inner solve of a StaggeredModel: it must not allocate
_default_post_allocations(post) = (@allocated post(0.5)) + (@allocated reset!(post)) + (@allocated vtk_save(post))

@testset "PostProcessor() allocates nothing" begin
  post = PostProcessor()
  _default_post_allocations(post)
  @test _default_post_allocations(post) == 0
end


@testset "L2_projection" begin
  f(x) = x[1] + 2x[2] - x[3]
  V0 = FESpace(Ω, ReferenceFE(lagrangian, Float64, 0), conformity=:L2)
  V1 = FESpace(Ω, ReferenceFE(lagrangian, Float64, 1), conformity=:L2)
  fh0 = L2_projection(f, V0, dΩ)
  fh1 = L2_projection(f, V1, dΩ)
  @test sum(∫(fh0)dΩ) ≈ sum(∫(f)dΩ)    # The mean value is preserved
  @test sum(∫((fh1 - f) * (fh1 - f))dΩ) < 1e-20    # A linear field is exactly represented
end


@testset "interpolate_L2_field" begin
  # Constant fields must be recovered exactly
  ∇u = ∇(uh)
  A = ∇(u)(Point(0.5, 0.5, 0.5))
  Ah = interpolate_L2_field(∇u, dΩ)
  @test Ah isa FEFunction
  @test sum(∫((Ah - A) ⊙ (Ah - A))dΩ) < 1e-20
  Jh = interpolate_L2_field(det ∘ ∇u, dΩ)
  @test sum(∫((Jh - det(A)) * (Jh - det(A)))dΩ) < 1e-20
  bh = interpolate_L2_field(∇u ⋅ VectorValue(1.0, 1.0, 1.0), dΩ)
  b = A ⋅ VectorValue(1.0, 1.0, 1.0)
  @test sum(∫((bh - b) ⋅ (bh - b))dΩ) < 1e-20
  # The destination triangulation can be given explicitly
  Ah2 = interpolate_L2_field(∇u, dΩ, Ω)
  @test get_free_dof_values(Ah2) ≈ get_free_dof_values(Ah)
end


@testset "interpolate_L2_field order" begin
  V2 = FESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 2))
  u2(x) = VectorValue(x[1]^2, x[2] * x[3], x[3])
  u2h = interpolate(u2, V2)
  dΩ4 = Measure(Ω, 4)
  Ah = interpolate_L2_field(∇(u2h), dΩ4; order=2)
  # A linear gradient is exactly represented with order 2
  @test sum(∫((Ah - ∇(u2)) ⊙ (Ah - ∇(u2)))dΩ4) < 1e-20
  # The default order is 1
  Ah1 = interpolate_L2_field(∇(u2h), dΩ4)
  @test length(get_free_dof_values(Ah1)) < length(get_free_dof_values(Ah))
  @test_throws ArgumentError interpolate_L2_field(∇(u2h), dΩ4; order=0)
end

const L2_TEST_BACKENDS = Tuple(Symbol.(strip.(split(get(ENV, "HYPERFEM_TEST_BACKENDS", "lazy,compiled"), ","))))
:compiled in L2_TEST_BACKENDS && @eval using HyperFEMKernels

@testset "L2Projector" begin
  # values [1, 2, 4] by cell in 1D: the lumped mass averages the cells around each node (within [1, 4]); the
  # consistent mass is the L2 projection, which overshoots at the jumps
  m1 = CartesianDiscreteModel((0, 3), (3,))
  dΩ1 = Measure(Triangulation(m1), 1)
  x1 = FEFunction(FESpace(m1, ReferenceFE(lagrangian, Float64, 0), conformity=:L2), [1.0, 2.0, 4.0])
  @test get_free_dof_values(L2_projection(x1, L2Projector(dΩ1))) ≈ [1.0, 1.5, 3.0, 4.0]
  @test get_free_dof_values(interpolate_L2_field(x1, dΩ1)) ≈ [1.0, 1.5, 3.0, 4.0]
  xc = get_free_dof_values(L2_projection(x1, L2Projector(dΩ1; mass=:consistent)))
  @test xc ≈ get_free_dof_values(L2_projection(x1, FESpace(m1, ReferenceFE(lagrangian, Float64, 1)), Measure(Triangulation(m1), 2)))
  @test minimum(xc) < 1.0 && maximum(xc) > 4.0
  @test get_free_dof_values(interpolate_L2_field(x1, dΩ1; mass=:consistent)) ≈ xc

  # a tensor field in 3D: the consistent mass is L2_projection; a constant is exact with both masses
  m3 = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (4, 3, 2))
  Ω3 = Triangulation(m3)
  dΩ3 = Measure(Ω3, 2)
  vh = interpolate(x -> VectorValue(x[1] * x[2], x[3]^2, -x[1] * x[3]), FESpace(m3, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1)))
  A = ∇(vh)' ⋅ ∇(vh)
  VT = FESpace(Ω3, ReferenceFE(lagrangian, TensorValue{3,3,Float64,9}, 1), conformity=:H1)
  @test get_free_dof_values(L2_projection(A, L2Projector(dΩ3; mass=:consistent))) ≈ get_free_dof_values(L2_projection(A, VT, dΩ3))
  C = TensorValue(1.0:9.0...)
  for mass in (:lumped, :consistent)
    Ch = L2_projection(CellField(C, Ω3), L2Projector(dΩ3; mass))
    @test maximum(abs, get_free_dof_values(Ch) - repeat(collect(1.0:9.0), num_free_dofs(VT) ÷ 9)) < 1e-12
  end

  # the projector is reused: a new state gives the new projection, the same with both backends
  for mass in (:lumped, :consistent)
    ref = L2_projection(A, L2Projector(dΩ3; mass))
    for backend in L2_TEST_BACKENDS
      @testset "$mass, $backend" begin
        proj = L2Projector(dΩ3; mass, backend)
        Ah = L2_projection(A, proj)
        @test get_free_dof_values(Ah) ≈ get_free_dof_values(ref) rtol = 1e-10
        get_free_dof_values(vh) .*= 2.0
        L2_projection!(Ah, A, proj)
        get_free_dof_values(vh) ./= 2.0
        @test get_free_dof_values(Ah) ≈ 4 * get_free_dof_values(ref) rtol = 1e-10
      end
    end
  end

  # internal variables at the integration points; types with dependent components; a type given as a UnionAll;
  # a destination triangulation that is another object
  cs = CellState(2.0, dΩ3)
  @test all(≈(2.0), get_free_dof_values(L2_projection(3.0 * cs, L2Projector(dΩ3))) ./ 3.0)
  Q = Gridap.TensorValues.SymTracelessTensorValue(1.0, 2.0, 3.0, 4.0, 5.0)
  @test all(get_free_dof_values(interpolate_L2_field(CellField(Q, Ω3), dΩ3)) .≈ repeat([1.0, 2.0, 3.0, 4.0, 5.0], num_free_dofs(VT) ÷ 9))
  @test get_free_dof_values(interpolate_L2_field(A, dΩ3, Ω3, TensorValue{3,3,Float64})) == get_free_dof_values(interpolate_L2_field(A, dΩ3))
  Ah2 = interpolate_L2_field(A, dΩ3, Triangulation(m3))
  @test get_free_dof_values(Ah2) ≈ get_free_dof_values(interpolate_L2_field(A, dΩ3))

  @test_throws ArgumentError L2_projection!(interpolate_L2_field(A, dΩ3), A, L2Projector(dΩ3))
  @test_throws ArgumentError L2Projector(dΩ3; order=2)        # lumped: order 1 only
  @test_throws ArgumentError L2Projector(dΩ3; order=0)
  @test_throws ArgumentError L2Projector(dΩ3; mass=:diagonal)
end

@testset "L2Projector on a mesh with hanging nodes" begin
  base = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
  forest = MeshForest(base)
  for _ in 1:2
    cs = map(x -> sum(x) / length(x), get_cell_coordinates(discrete_model(forest)))
    adapt_mesh!(forest; refine=findall(x -> 0.3 < x[1] < 0.6, cs))
  end
  model = discrete_model(forest)
  dΩ = Measure(Triangulation(model), 4)
  lin(x) = 2.0 + 3.0 * x[1] - 1.5 * x[2]
  wave(x) = VectorValue(sin(5x[1]) * x[2], cos(3x[2]))
  # the projected field satisfies the constraints of its space (continuous): both masses, scalar and vector fields
  violation(xh, c) = maximum(k -> abs(get_free_dof_values(xh)[c.slaves[k]] -
    sum(w * get_free_dof_values(xh)[m] for (m, w) in zip(c.masters[k], c.weights[k]))), eachindex(c.slaves))
  for mass in (:lumped, :consistent)
    P = L2Projector(dΩ; mass, constraints=hanging_constraints(forest))
    for f in (x -> sin(5x[1]) * x[2], wave)
      ph = L2_projection(f, P)
      @test violation(ph, hanging_constraints(forest, Gridap.FESpaces.get_fe_space(ph))) < 1e-13
    end
    # the consistent projection is exact for a field of the conforming space
    mass === :consistent && @test maximum(abs, get_free_dof_values(L2_projection(lin, P)) -
                                               get_free_dof_values(interpolate(lin, P.space))) < 1e-12
  end
  # without the constraints the lumped value at a hanging node is its own local average
  @test violation(L2_projection(x -> sin(5x[1]) * x[2], L2Projector(dΩ)),
                  hanging_constraints(forest, L2Projector(dΩ).space)) > 1e-3
end
