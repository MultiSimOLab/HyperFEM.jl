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
end
