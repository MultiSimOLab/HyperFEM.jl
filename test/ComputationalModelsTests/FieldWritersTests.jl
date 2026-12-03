using Gridap
using HyperFEM
using HyperFEM.ComputationalModels: plan_field, node_values!, _lazy_plan, _LazyNode, ncells, npoints
using Test

# values from the dofs against Gridap's evaluation at the vertices (averaged at the points: exact for continuous fields)
function fast_vs_gridap(w, f)
  node = plan_field(w, f)
  node isa _LazyNode && return false
  v = collect(node_values!(node))
  if node.loc === :cell
    pts = Gridap.CellData.CellPoint(Gridap.Arrays.Fill(w.mesh.verts, ncells(w.mesh)), w.Ω, ReferenceDomain())
    return v == [first(c) for c in f(pts)]
  end
  isapprox(v, collect(node_values!(_lazy_plan(w, f))); rtol=1e-12, atol=1e-12)
end

@testset "FieldWriters" begin

  @testset "Values from the dofs ($(name))" for (name, model) in (
      ("QUAD", CartesianDiscreteModel((0, 2, 0, 1), (6, 3))),
      ("HEX", CartesianDiscreteModel((0, 2, 0, 1, 0, 1), (3, 2, 2))),
      ("TRI", simplexify(CartesianDiscreteModel((0, 2, 0, 1), (4, 3)))),
      ("TET", simplexify(CartesianDiscreteModel((0, 2, 0, 1, 0, 1), (2, 2, 2)))))
    D = num_cell_dims(model)
    Ω = Triangulation(model)
    g(x) = 0.3 + x[1]^2 - 0.5 * x[2]
    gv(x) = D == 2 ? VectorValue(x[1], -x[2]) : VectorValue(x[1], -x[2], x[3])
    V0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity=:L2)
    V1 = FESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1, dirichlet_tags="boundary")
    U1 = TrialFESpace(V1, x -> 2.0)                       # Dirichlet values differ from the free ones
    Vv = FESpace(model, ReferenceFE(lagrangian, VectorValue{D,Float64}, 1); conformity=:H1)
    V2 = FESpace(model, ReferenceFE(lagrangian, VectorValue{D,Float64}, 2); conformity=:H1)
    Vt = FESpace(model, ReferenceFE(lagrangian, TensorValue{D,D,Float64}, 1); conformity=:H1)
    f0, f1 = interpolate_everywhere(g, V0), interpolate(g, U1)
    fv, f2 = interpolate_everywhere(gv, Vv), interpolate_everywhere(gv, V2)
    ft = interpolate_everywhere(x -> gv(x) ⊗ gv(x), Vt)
    fm = interpolate_everywhere([g, gv], MultiFieldFESpace([FESpace(model, ReferenceFE(lagrangian, Float64, 1)), Vv]))
    dir = mktempdir()
    w = FieldWriter(Ω, joinpath(dir, "f"))
    @test npoints(w.mesh) == num_vertices(model) && ncells(w.mesh) == num_cells(model)
    for f in (f0, f1, fv, f2, ft, fm[2], (r -> tanh(4 * (r - 0.5))) ∘ f1, 1.0 - f1)
      @test fast_vs_gridap(w, f)
    end
    write_fields(w, 0, "p0" => f0, "p1" => f1, "v" => fv, "q2" => f2)
    close(w)
    @test isfile(joinpath(dir, "f_0000.vtu"))
    # VTK vertex order of n-cubes: points 0 and 2 (quad) or 0 and 6 (hexahedron) are opposite corners
    if name in ("QUAD", "HEX")
      X, h = w.mesh.points, D == 2 ? hypot(2 / 6, 1 / 3) : sqrt((2 / 3)^2 + (1 / 2)^2 + (1 / 2)^2)
      @test all(c -> isapprox(hypot((X[:, c.connectivity[1]] - X[:, c.connectivity[D == 2 ? 3 : 7]])...), h),
                w.mesh.cells)
    end
  end

  @testset "Partial triangulation; a new field under the same name" begin
    model = CartesianDiscreteModel((0, 3, 0, 1), (12, 4))
    xc = [sum(c)[1] / length(c) for c in get_cell_coordinates(Triangulation(model))]
    Ωs = Triangulation(model, xc .> 0.5)
    Ωd = Triangulation(model, 1.0 .< xc .< 2.0)
    V1 = FESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
    f, f2 = interpolate_everywhere(x -> x[1] + x[2], V1), interpolate_everywhere(x -> 2x[1], V1)
    fd = interpolate_everywhere(x -> x[1], FESpace(Ωd, ReferenceFE(lagrangian, Float64, 1); conformity=:H1))
    w = FieldWriter(Ωs, joinpath(mktempdir(), "s"))
    @test ncells(w.mesh) == num_cells(Ωs) && fast_vs_gridap(w, f)        # a field of the whole model, on a part
    @test_throws ArgumentError write_fields(w, 0, "fd" => fd)            # a field of a smaller part
    write_fields(w, 0, "a" => f)
    write_fields(w, 1, "a" => f2)                                        # the plan of f is not reused
    @test collect(w.buffers[1]) ≈ collect(node_values!(plan_field(w, f2)))'
    @test_logs (:warn, r"evaluated by Gridap") write_fields(w, 2, "grad" => ∇(f))   # no fast path
    close(w)
  end

end
