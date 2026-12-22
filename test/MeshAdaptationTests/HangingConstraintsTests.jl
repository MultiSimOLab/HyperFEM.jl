# Uses labelled_base, adapted_forest from DiscreteModelTests.jl.
using HyperFEM.MeshAdaptation: DofConstraints
using SparseArrays
using Gridap.TensorValues: SymTensorValue

# x = C x̄ + x⁰, with the Dirichlet part of the masters in x⁰.
function constraint_operator(c::DofConstraints, n, dirichlet_values)
  I, J, W, x0 = Int[], Int[], Float64[], zeros(n)
  is_slave = falses(n)
  is_slave[c.slaves] .= true
  for i in 1:n
    is_slave[i] || (push!(I, i); push!(J, i); push!(W, 1.0))
  end
  for (k, s) in enumerate(c.slaves), (g, w) in zip(c.masters[k], c.weights[k])
    g > 0 ? (push!(I, s); push!(J, g); push!(W, w)) : (x0[s] += w * dirichlet_values[-g])
  end
  sparse(I, J, W, n, n), x0
end

function condensed_solution(a, l, U, V, c)
  op = AffineFEOperator(a, l, U, V)
  A, b = get_matrix(op), get_vector(op)
  C, x0 = constraint_operator(c, num_free_dofs(V), get_dirichlet_dof_values(U))
  Ac, bc = C' * A * C, C' * (b - A * x0)
  for s in c.slaves
    Ac[s, s] = 1.0
  end
  FEFunction(U, C * (Ac \ bc) + x0)
end

# Hanging edges by geometry: an edge of a cell whose midpoint is a vertex of the mesh.
function count_hanging_edges(model)
  X = Gridap.Geometry.get_node_coordinates(model)
  vertices = Set(x.data for x in X)
  polytope = only(get_polytopes(model))
  sum(get_cell_node_ids(model)) do cell
    count(e -> ((X[cell[e[1]]] + X[cell[e[2]]]) / 2).data in vertices, get_faces(polytope, 1, 0))
  end
end

@testset "hanging_constraints $name" for (name, simplex) in (("QUAD", false), ("TRI", true))
  f = adapted_forest(labelled_base(simplex))
  model = discrete_model(f)
  Ω = Triangulation(model)

  @testset "patch test, order $order, $(T == Float64 ? "scalar" : "vector")" for order in 1:3,
                                                                                 T in (Float64, VectorValue{2,Float64})
    polynomial(x) = (1 + x[1] + 2x[2])^order
    laplacian(x) = order >= 2 ? 5order * (order - 1) * (1 + x[1] + 2x[2])^(order - 2) : 0.0
    u = T == Float64 ? polynomial : (x -> VectorValue(polynomial(x), -2polynomial(x)))
    source = T == Float64 ? (x -> -laplacian(x)) : (x -> VectorValue(-laplacian(x), 2laplacian(x)))
    V = TestFESpace(model, ReferenceFE(lagrangian, T, order); conformity=:H1,
                    dirichlet_tags=["boundary", "interface"])  # hanging nodes on the interface: Dirichlet wins
    U = TrialFESpace(V, u)
    c = hanging_constraints(f, V)
    dΩ = Measure(Ω, 2order)
    a(u, v) = ∫(∇(u) ⊙ ∇(v))dΩ
    l(v) = ∫(source ⋅ v)dΩ
    uh = condensed_solution(a, l, U, V, c)
    Vc = FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V)     # the route the docstring gives
    uc = solve(AffineFEOperator(a, l, TrialFESpace(Vc, u), Vc))
    @test all(e -> sqrt(sum(∫(e ⋅ e)dΩ)) < 1e-11, (uh - u, uc - u))
  end

  # Tensor fields: every slave has its masters (a symmetric tensor has 3 independent components in 2D), and a
  # polynomial of the order of the space satisfies the constraints at its nodes
  @testset "tensor fields, order $order, $T" for order in 1:2,
      T in (SymTensorValue{2,Float64,3}, SymTensorValue{3,Float64,6}, TensorValue{2,2,Float64,4})
    p(x) = (1 + x[1] + 2x[2])^order
    u = T == SymTensorValue{2,Float64,3} ? (x -> SymTensorValue(p(x), -p(x), 2p(x))) :
        T == SymTensorValue{3,Float64,6} ? (x -> SymTensorValue(p(x), -p(x), 2p(x), 1 - p(x), 3p(x), 0.5p(x))) :
                                           (x -> TensorValue(p(x), -p(x), 2p(x), 3 - p(x)))
    V = TestFESpace(model, ReferenceFE(lagrangian, T, order); conformity=:H1)
    c = hanging_constraints(f, V)
    x = get_free_dof_values(interpolate(u, V))
    @test !isempty(c.slaves) && all(!isempty, c.masters)
    @test maximum(k -> abs(x[c.slaves[k]] - sum(c.weights[k] .* x[c.masters[k]])), eachindex(c.slaves)) < 1e-12
  end

  @testset "structure of the constraints" begin
    ncomponents = 2
    V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2); conformity=:H1,
                    dirichlet_tags="boundary")
    c = hanging_constraints(f, V)
    @test issorted(c.slaves) && allunique(c.slaves) && all(>(0), c.slaves)
    @test length(c.slaves) == ncomponents * 3 * count_hanging_edges(model)   # (2p - 1) dofs per hanging edge
    # A complex-valued space has the same constraints as the real one (P1 used to be rejected).
    V1 = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
    V1c = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1, vector_type=Vector{ComplexF64})
    c1, c1c = hanging_constraints(f, V1), hanging_constraints(f, V1c)
    rows(c) = (c.slaves, c.masters.data, c.masters.ptrs, c.weights.data)
    @test rows(c1) == rows(c1c) && !isempty(c1)
  end

  @testset "empty on a conforming mesh or a discontinuous space" begin
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); conformity=:H1)
    c = hanging_constraints(f, V)
    conforming = MeshForest(labelled_base(simplex))
    V0 = TestFESpace(discrete_model(conforming), ReferenceFE(lagrangian, Float64, 2); conformity=:H1)
    VL2 = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:L2)
    @test isempty(hanging_constraints(conforming, V0)) && isempty(hanging_constraints(f, VL2))
    @test typeof(hanging_constraints(conforming, V0)) == typeof(c) && !isempty(c)
  end
end

# Hanging faces and edges, inside and on the boundary, between cells with different local numberings. Order 3 has
# several dofs per edge and face, so it needs their relative orientation.
@testset "hanging_constraints 3D" begin
  function adapted_cube(base)
    f = MeshForest(base)
    for step in 1:2
      adapt_mesh!(f; refine=cells_close(discrete_model(f), Point(0.0, 0.3, 0.3), 0.5^step))
    end
    f
  end
  function patch_error(f, T, order, u, source)
    model = discrete_model(f)
    dΩ = Measure(Triangulation(model), 2order)
    V = TestFESpace(model, ReferenceFE(lagrangian, T, order); conformity=:H1, dirichlet_tags="boundary")
    c = hanging_constraints(f, V)
    uh = condensed_solution((u, v) -> ∫(∇(u) ⊙ ∇(v))dΩ, v -> ∫(source ⋅ v)dΩ, TrialFESpace(V, u), V, c)
    @test !isempty(c)
    e = uh - u
    sqrt(sum(∫(e ⋅ e)dΩ))
  end
  s(x) = 1 + x[1] + 2x[2] - x[3]                       # |∇s|² = 6
  for base in (rotated_cube(3), shuffled_tetrahedra(2))
    f = adapted_cube(base)
    @test patch_error(f, VectorValue{3,Float64}, 2, x -> VectorValue(s(x)^2, -s(x)^2, x[1] * x[3]),
                      x -> VectorValue(-12.0, 12.0, 0.0)) < 1e-11
    @test patch_error(f, Float64, 3, x -> s(x)^3, x -> -36s(x)) < 1e-10
  end
  @test patch_error(adapted_cube(rotated_cube(3; warp=2.0)), Float64, 2, s, x -> 0.0) < 1e-11

  # A Dirichlet tag without the border of its face (tag_25: the inside of x = 0): the hanging nodes on it would depend
  # on the free dofs of the border
  f = MeshForest(CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (2, 2, 2)))
  adapt_mesh!(f; refine=1)
  space(tag) = TestFESpace(discrete_model(f), ReferenceFE(lagrangian, Float64, 1); conformity=:H1, dirichlet_tags=tag)
  @test !isempty(hanging_constraints(f, space("boundary")))
  @test_throws ArgumentError hanging_constraints(f, space("tag_25"))
end

# Refined simplices are not numbered in increasing order: Gridap ≥ 0.20.11 has elements for them. Without hanging faces
# the normal (or tangential) component is continuous and there is nothing to constrain; with them, an error.
if pkgversion(Gridap) >= v"0.20.11"
  @testset "Raviart-Thomas and Nédélec spaces $name" for (name, base) in (
      ("TRI", simplexify(CartesianDiscreteModel((0, 1, 0, 1), (2, 2)))), ("TET", shuffled_tetrahedra(1)))
    space(model, family, order, conformity) =
      TestFESpace(model, ReferenceFE(family, Float64, order; change_dof=false); conformity)
    f = MeshForest(base)
    adapt_mesh!(f; refine=:)
    model = discrete_model(f)
    Vdiv, Vcurl = space(model, raviart_thomas, 1, :HDiv), space(model, nedelec, 0, :HCurl)
    Λ = SkeletonTriangulation(model)
    dΛ, n = Measure(Λ, 4), get_normal_vector(Λ).⁺
    function jumps(V)                                                 # normal and tangential, of a function of V
      vh = FEFunction(V, sin.(1:num_free_dofs(V)))
      normal, tangential = (d = vh.⁺ - vh.⁻; (d ⋅ n, d - (d ⋅ n) * n))
      sum(∫(normal * normal)dΛ), sum(∫(tangential ⋅ tangential)dΛ)
    end
    @test jumps(Vdiv)[1] < 1e-20 && jumps(Vcurl)[2] < 1e-20
    @test all(isempty, hanging_constraints(f, MultiFieldFESpace([Vdiv, Vcurl])))
    adapt_mesh!(f; refine=1)
    @test_throws ArgumentError hanging_constraints(f, space(discrete_model(f), raviart_thomas, 0, :HDiv))
  end
end
