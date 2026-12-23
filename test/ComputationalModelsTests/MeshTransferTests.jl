using Gridap, Gridap.FESpaces, Gridap.MultiField
using HyperFEM
using LinearAlgebra
using Test

const CMt = HyperFEM.ComputationalModels

transfer_centres(forest) = map(x -> sum(x) / length(x), get_cell_coordinates(discrete_model(forest)))

# A 4x4 forest of quadrilaterals (affine or with a bilinear map) or triangles, with the left half refined once:
# hanging edges at x = 0.5
function transfer_forest(shape; left=true)
  bend(x) = VectorValue(x[1] + 0.2x[1] * x[2], x[2] + 0.1x[1]^2)
  base = shape === :bent ? CartesianDiscreteModel((0, 1, 0, 1), (4, 4); map=bend) :
         CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
  forest = MeshForest(shape === :tri ? simplexify(base) : base)
  left && adapt_mesh!(forest; refine=findall(x -> x[1] < 0.5, transfer_centres(forest)))
  forest
end

# Vector field of order p (linear on bent quadrilaterals, whose spaces hold the linear fields only), fixed on the
# left side and, for its second component only, on the bottom side
transfer_u(p) = x -> VectorValue((1 + x[1] + 2x[2])^p, (2 - x[1] + x[2])^p)
transfer_u(p, shape) = shape === :bent ? transfer_u(1) : transfer_u(p)
function transfer_spaces(forest, p, u=transfer_u(p))
  V = TestFESpace(discrete_model(forest), ReferenceFE(lagrangian, VectorValue{2,Float64}, p); conformity=:H1,
                  dirichlet_tags=["tag_7", "tag_5"], dirichlet_masks=[(true, true), (false, true)])
  V, TrialFESpace(V, u)
end

function transfer_violation(x, c, U)
  g = get_dirichlet_dof_values(U)
  maximum(enumerate(c.slaves); init=0.0) do (k, s)
    abs(x[s] - sum(w * (m > 0 ? x[m] : g[-m]) for (m, w) in zip(c.masters[k], c.weights[k])))
  end
end

filled(x, c, U, V) = CMt.fill_slaves!(x, CMt.Condensation(c, U, V), U)

@testset "Transfer from a MeshChange" begin

  @testset "refinement is exact ($shape, order $p)" for shape in (:quad, :tri, :bent), p in 1:2
    forest = transfer_forest(shape)
    u = transfer_u(p, shape)
    Vo, Uo = transfer_spaces(forest, p, u)
    co = hanging_constraints(forest, Vo)
    xo = copy(get_free_dof_values(interpolate(u, Uo)))
    xr = filled(sin.(1:num_free_dofs(Uo)), co, Uo, Vo)            # any field of the old conforming space
    # the strip x > 0.75 and a cell at level 1 next to a cell at level 0: the balance refines that one too
    c = transfer_centres(forest)
    marked = findall(x -> x[1] > 0.75, c)
    push!(marked, argmin(i -> abs(c[i][1] - 0.45) + abs(c[i][2] - 0.45), eachindex(c)))
    change = adapt_mesh!(forest; refine=marked)
    Vn, Un = transfer_spaces(forest, p, u)
    T = Transfer(Uo, Un, change)
    y = transfer!(zero_free_values(Un), T, xo, Uo)
    @test norm(y - get_free_dof_values(interpolate(u, Un)), Inf) <= 1e-12
    # the old conforming function is in the new conforming space: the new constraints hold before any fill
    yr = transfer!(zero_free_values(Un), T, xr, Uo)
    @test transfer_violation(yr, hanging_constraints(forest, Vn), Un) <= 1e-14
  end

  @testset "refine and coarsen back: the same vector ($shape, order $p)" for shape in (:quad, :tri), p in 1:2
    forest = transfer_forest(shape)
    V0, U0 = transfer_spaces(forest, p)
    x0 = filled(sin.(1:num_free_dofs(U0)), hanging_constraints(forest, V0), U0, V0)
    change = adapt_mesh!(forest; refine=findall(x -> x[1] > 0.75, transfer_centres(forest)))
    V1, U1 = transfer_spaces(forest, p)
    x1 = transfer!(zero_free_values(U1), Transfer(U0, U1, change), x0, U0)
    filled(x1, hanging_constraints(forest, V1), U1, V1)
    change = adapt_mesh!(forest; coarsen=findall(x -> x[1] > 0.75, transfer_centres(forest)))
    V2, U2 = transfer_spaces(forest, p)
    T = Transfer(U1, U2, change)
    @test is_gather(T)
    @test transfer!(zero_free_values(U2), T, x1, U1) == x0
  end

  @testset "refinement and coarsening in one change, u–p ($shape)" for shape in (:quad, :tri)
    forest = transfer_forest(shape; left=false)
    adapt_mesh!(forest; refine=:)
    pfun(x) = 1 + x[1] - 2x[2]
    function up_spaces(forest)
      Vu, Uu = transfer_spaces(forest, 2)
      Vp = TestFESpace(discrete_model(forest), ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
      MultiFieldFESpace([Vu, Vp]), MultiFieldFESpace([Uu, TrialFESpace(Vp)])
    end
    V1, U1 = up_spaces(forest)
    x1 = copy(get_free_dof_values(interpolate([transfer_u(2), pfun], U1)))
    c = transfer_centres(forest)
    change = adapt_mesh!(forest; coarsen=findall(x -> x[1] < 0.5, c),
                         refine=findall(x -> x[1] > 0.75 && x[2] > 0.5, c))
    V2, U2 = up_spaces(forest)
    y = transfer!(zero_free_values(U2), Transfer(U1, U2, change), x1, U1)
    filled(y, hanging_constraints(forest, V2), U2, V2)
    @test norm(y - get_free_dof_values(interpolate([transfer_u(2), pfun], U2)), Inf) <= 1e-12
  end

  # The rows of the Dirichlet dofs of the new space (the history of the transient driver): exact after refining, the
  # nodal values after coarsening; the rows of the free dofs are those of `Transfer`
  @testset "Dirichlet rows ($shape, order $p)" for shape in (:quad, :tri), p in 1:2
    forest = transfer_forest(shape)
    w = transfer_u(p)
    Uo = transfer_spaces(forest, p)[2]
    wo = interpolate_everywhere(w, Uo)
    for marks in ((; refine=findall(x -> x[1] > 0.75, transfer_centres(forest))),
                  (; coarsen=findall(x -> x[1] < 0.5 || x[1] > 0.75, transfer_centres(forest))))
      change = adapt_mesh!(forest; marks...)
      Un = transfer_spaces(forest, p)[2]
      T, D, ranges = CMt._free_and_dirichlet_transfers(Uo, Un, change)
      L = Transfer(Uo, Un, change).location
      @test all(f -> getfield(T.location, f) == getfield(L, f), fieldnames(typeof(L)))
      d = zero(get_dirichlet_dof_values(Un))
      CMt.transfer!(d, D[1], get_free_dof_values(wo), get_dirichlet_dof_values(wo))
      @test norm(d - get_dirichlet_dof_values(interpolate_everywhere(w, Un)), Inf) <= 1e-12
      Uo, wo = Un, interpolate_everywhere(w, Un)
    end
  end
end

const QUADRATURE_TEST_BACKENDS =
  Tuple(Symbol.(strip.(split(get(ENV, "HYPERFEM_TEST_BACKENDS", "lazy,compiled"), ","))))
:compiled in QUADRATURE_TEST_BACKENDS && @eval using HyperFEMKernels

# States at quadrature points: the old state holds the old cell number and the physical position of its point
function numbered_states(dΩ)
  x = get_cell_points(dΩ).cell_phys_point
  num, pos = CellState(0.0, dΩ), CellState(VectorValue(0.0, 0.0), dΩ)
  for c in eachindex(num.values)
    num.values[c] .= c
    pos.values[c] .= x[c]
  end
  num, pos
end

@testset "QuadratureTransfer ($shape)" for shape in (:quad, :tri)
  forest = transfer_forest(shape)
  dΩo = Measure(Triangulation(discrete_model(forest)), 2)      # degrees 2 and 6: different points old and new
  old = numbered_states(dΩo)
  # coarsen the left half and refine a patch on the right in one call
  c = transfer_centres(forest)
  change = adapt_mesh!(forest; coarsen=findall(x -> x[1] < 0.5, c), refine=findall(x -> x[1] > 0.75 && x[2] > 0.5, c))
  dΩn = Measure(Triangulation(discrete_model(forest)), 6)
  new = (CellState(-1.0, dΩn), CellState(VectorValue(-1.0, -1.0), dΩn))
  Q = QuadratureTransfer(dΩo, dΩn, change)
  @test transfer!(new, Q, old) === new
  num, pos = new
  ptrs, data, lcs = change.old_cells.ptrs, change.old_cells.data, change.level_change
  xn = get_cell_points(dΩn).cell_phys_point
  olds(cell) = data[ptrs[cell]:ptrs[cell+1]-1]
  # every new value comes from an old cell of the relation, at one of its points
  @test all(cell -> all(in(olds(cell)), num.values[cell]), eachindex(lcs))
  @test all(cell -> all(v -> any(o -> v in old[2].values[o], olds(cell)), pos.values[cell]), eachindex(lcs))
  # quadrilaterals: the nearest old point of the relation (reference and physical distances agree here), also in
  # coarsened cells
  function nearest_taken(cell)
    o = reduce(vcat, old[2].values[olds(cell)])
    all(q -> norm(pos.values[cell][q] - xn[cell][q]) ≈ minimum(p -> norm(p - xn[cell][q]), o), eachindex(xn[cell]))
  end
  shape === :quad && @test all(nearest_taken, eachindex(lcs))
  if :compiled in QUADRATURE_TEST_BACKENDS
    knew = KernelState(new[2])
    transfer!(knew, Q, KernelState(old[2]))
    @test knew.values == reduce(hcat, pos.values)
  end
end

@testset "QuadratureTransfer: refine and coarsen back, tagged subdomain ($shape)" for shape in (:quad, :tri)
  base = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
  shape === :tri && (base = simplexify(base))
  add_tag_from_vertex_filter!(get_face_labeling(base), "left", base, x -> x[1] <= 0.5)
  forest = MeshForest(base)
  model = discrete_model(forest)
  dΩ0, dΩ0l = Measure(Triangulation(model), 4), Measure(Triangulation(model; tags="left"), 4)
  num0, pos0 = numbered_states(dΩ0)
  numl, _ = numbered_states(dΩ0l)
  change = adapt_mesh!(forest; refine=findall(x -> 0.25 < x[1] < 0.75, transfer_centres(forest)))
  model1 = discrete_model(forest)
  dΩ1, dΩ1l = Measure(Triangulation(model1), 4), Measure(Triangulation(model1; tags="left"), 4)
  num1, num1l, pos1 = CellState(0.0, dΩ1), CellState(0.0, dΩ1l), CellState(VectorValue(0.0, 0.0), dΩ1)
  transfer!((num1, pos1), QuadratureTransfer(dΩ0, dΩ1, change), (num0, pos0))
  transfer!(num1l, QuadratureTransfer(dΩ0l, dΩ1l, change), numl)
  # on the subdomain: the transfer of the restriction is the restriction of the transfer (old numbers translated)
  cells0 = Gridap.Geometry.get_glue(Triangulation(model; tags="left"), Val(2)).tface_to_mface
  cells1 = Gridap.Geometry.get_glue(Triangulation(model1; tags="left"), Val(2)).tface_to_mface
  @test [cells0[Int.(v)] for v in num1l.values] == [num1.values[c] for c in cells1]
  change = adapt_mesh!(forest; coarsen=findall(x -> 0.25 < x[1] < 0.75, transfer_centres(forest)))
  model2 = discrete_model(forest)
  dΩ2, dΩ2l = Measure(Triangulation(model2), 4), Measure(Triangulation(model2; tags="left"), 4)
  num2, pos2, num2l = CellState(0.0, dΩ2), CellState(VectorValue(0.0, 0.0), dΩ2), CellState(0.0, dΩ2l)
  transfer!((num2, pos2), QuadratureTransfer(dΩ1, dΩ2, change), (num1, pos1))
  transfer!(num2l, QuadratureTransfer(dΩ1l, dΩ2l, change), num1l)
  # back on the same mesh: the same states, also the position of every point and on the subdomain
  @test num2.values == num0.values && pos2.values == pos0.values && num2l.values == numl.values
end

# Refining and coarsening base tetrahedra (their three diagonals): every old cell holds its number, and the points of
# the new cells are placed in the old ones by their coordinates.
@testset "QuadratureTransfer: refined and coarsened tetrahedra" begin
  function contains(x, p)
    t = inv(TensorValue((x[2] - x[1])..., (x[3] - x[1])..., (x[4] - x[1])...)) ⋅ (p - x[1])
    all(>=(-1e-12), Tuple(t)) && sum(Tuple(t)) <= 1 + 1e-12
  end
  forest = MeshForest(simplexify(CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (1, 1, 1))))
  for marks in ((; refine=:), (; coarsen=:))
    old_model = discrete_model(forest)
    old_dΩ = Measure(Triangulation(old_model), 2)
    old = CellState(0.0, old_dΩ)
    foreach(c -> old.values[c] .= c, eachindex(old.values))
    change = adapt_mesh!(forest; marks...)
    dΩ = Measure(Triangulation(discrete_model(forest)), 4)
    new = transfer!(CellState(0.0, dΩ), QuadratureTransfer(old_dΩ, dΩ, change), old)
    X, points = get_cell_coordinates(old_model), get_cell_points(dΩ).cell_phys_point
    wrong = sum(count(((v, p),) -> !contains(X[Int(v)], p), zip(new.values[c], points[c])) for c in eachindex(points))
    @test wrong == 0
  end
end
