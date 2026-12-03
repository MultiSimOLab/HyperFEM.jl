using Gridap
using HyperFEM
using HDF5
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

# the VTK cells are not tangled: consecutive vertices of every face (and the vertical sides of a hexahedron) are
# joined by an edge of the cell, of length one of the cell sizes h
function untangled(w, h)
  X = w.mesh.points
  len(i, j) = sqrt(sum(abs2, X[:, i] - X[:, j]))
  edges = length(h) == 2 ? [(1, 2), (2, 3), (3, 4), (4, 1)] :
          [(1, 2), (2, 3), (3, 4), (4, 1), (5, 6), (6, 7), (7, 8), (8, 5), (1, 5), (2, 6), (3, 7), (4, 8)]
  all(c -> all(((a, b),) -> any(x -> isapprox(len(c.connectivity[a], c.connectivity[b]), x), h), edges), w.mesh.cells)
end

@testset "FieldWriters" begin

  @testset "Values from the dofs ($(name))" for (name, model, h) in (
      ("QUAD", CartesianDiscreteModel((0, 2, 0, 1), (6, 3)), (1 / 3, 1 / 3)),
      ("HEX", CartesianDiscreteModel((0, 2, 0, 1, 0, 1), (3, 2, 2)), (2 / 3, 1 / 2, 1 / 2)),
      ("TRI", simplexify(CartesianDiscreteModel((0, 2, 0, 1), (4, 3))), ()),
      ("TET", simplexify(CartesianDiscreteModel((0, 2, 0, 1, 0, 1), (2, 2, 2))), ()))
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
    w = FieldWriter(Ω, joinpath(mktempdir(), "f"))
    for f in (f0, f1, fv, f2, ft, fm[2], (r -> tanh(4 * (r - 0.5))) ∘ f1, 1.0 - f1)
      @test fast_vs_gridap(w, f)
    end
    # each value is at its point: the coordinates interpolated in P1 are the points of the mesh
    x = collect(node_values!(plan_field(w, interpolate_everywhere(identity, Vv))))
    @test all(i -> all(d -> x[i][d] ≈ w.mesh.points[d, i], 1:D), eachindex(x))
    isempty(h) || @test untangled(w, h)
    write_fields(w, 0, "p0" => f0, "p1" => f1, "v" => fv, "q2" => f2)
    close(w)
  end

  @testset "Partial triangulation, a new field under the same name, slow path" begin
    model = CartesianDiscreteModel((0, 3, 0, 1), (12, 4))
    Ω = Triangulation(model)
    xc = [sum(c)[1] / length(c) for c in get_cell_coordinates(Ω)]
    Ωs = Triangulation(model, xc .> 0.5)
    Ωd = Triangulation(model, 1.0 .< xc .< 2.0)
    V1 = FESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
    f, f2 = interpolate_everywhere(x -> x[1] + x[2], V1), interpolate_everywhere(x -> 2x[1], V1)
    fd = interpolate_everywhere(x -> x[1], FESpace(Ωd, ReferenceFE(lagrangian, Float64, 1); conformity=:H1))
    w = FieldWriter(Ωs, joinpath(mktempdir(), "s"))
    @test fast_vs_gridap(w, f)                                           # a field of the whole model, on a part
    @test_throws ArgumentError write_fields(w, 0, "fd" => fd)            # a field of a smaller part
    write_fields(w, 0, "a" => f)
    write_fields(w, 1, "a" => f2)                                        # the plan of f is not reused
    @test collect(w.buffers[1]) ≈ collect(node_values!(plan_field(w, f2)))'
    # fields without fast path (the only run of the slow path through write_fields): a gradient, integer cell data
    # (averaged as floats) and an operation that cannot be evaluated at zero
    ids = CellField(collect(1:num_cells(Ωs)), Ωs)
    @test_logs (:warn, r"evaluated by Gridap") (:warn,) (:warn,) match_mode=:any write_fields(w, 2, "grad" => ∇(f),
      "id" => ids, "s" => (r -> sqrt(r - 1)) ∘ (f + 1.0))
    @test eltype(w.buffers[2]) == Float64 && all(isfinite, w.buffers[3])
    # a new space at every step (Gridap's U(t)) does not make the cache grow
    for t in 1:20
      write_fields(w, 3 + t, "u" => interpolate(x -> t * x[1], TrialFESpace(V1, x -> 0.0)))
    end
    @test length(w.plans.dof_ids) <= HyperFEM.ComputationalModels._MAX_SPACES
    close(w)
  end

  @testset "Asynchronous writes" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (8, 8))
    Ω = Triangulation(model)
    V = FESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1); conformity=:H1)
    newu() = interpolate_everywhere(x -> VectorValue(x[1], x[2]^2), V)
    dir = mktempdir()
    # steps queued back to back: each job keeps its own copy of the values while the next ones are prepared
    u = newu()
    a = FieldWriter(Ω, joinpath(dir, "a"); async=true, maxpending=2)
    for k in 1:4
      write_fields(a, k, "u" => u; index=k)
      get_free_dof_values(u) .*= 2
    end
    close(a)
    u, s = newu(), FieldWriter(Ω, joinpath(dir, "s"))
    for k in 1:4
      write_fields(s, k, "u" => u; index=k)
      get_free_dof_values(u) .*= 2
    end
    @test all(k -> read(joinpath(dir, "s_000$k.vtu")) == read(joinpath(dir, "a_000$k.vtu")), 1:4)
    # the error of a write in the task is thrown by the next call (here, a collection that rejects the time)
    for next in (b -> write_fields(b, 2, "u" => u), close)
      b = FieldWriter(Ω, joinpath(dir, "b"); async=true, collection=Dict{Int,String}())
      write_fields(b, 0.5, "u" => u)
      while b.queue.pending[] > 0                   # the write has failed in the task
        sleep(0.001)
      end
      @test_throws InexactError next(b)
      close(b)
    end
  end


  @testset "VTKHDF" begin
    model = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (4, 3, 2))
    Ω = Triangulation(model)
    V0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity=:L2)
    Vv = FESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1); conformity=:H1)
    f0 = interpolate_everywhere(x -> x[1], V0)
    fv = interpolate_everywhere(x -> VectorValue(x[1], x[2], x[3]), Vv)
    dir = mktempdir()
    keys_ = ("Points", "Connectivity", "Offsets", "Types", "CellData/rho", "PointData/u", "Steps/Values",
             "Steps/CellDataOffsets/rho", "Steps/PointDataOffsets/u")
    data(file) = h5open(h -> Dict(k => read(h["VTKHDF/" * k]) for k in keys_), file)
    for async in (false, true)
      w = FieldWriter(Ω, joinpath(dir, "h$async"); format=:vtkhdf, precision=Float32, async)
      for t in 0:3
        write_fields(w, t, "rho" => f0, "u" => (2.0 + t) * fv)
      end
      close(w)
    end
    d = data(joinpath(dir, "hfalse.vtkhdf"))
    @test d == data(joinpath(dir, "htrue.vtkhdf"))                       # async writes the same data
    @test d["Steps/Values"] == [0.0, 1.0, 2.0, 3.0] && eltype(d["CellData/rho"]) == Float32
    # the last step holds the values of the dofs at the points of the mesh (and the mesh holds the cells)
    w = FieldWriter(Ω, joinpath(dir, "ref"))
    np, nc = npoints(w.mesh), ncells(w.mesh)
    u3 = reinterpret(reshape, Float64, collect(node_values!(plan_field(w, 5.0 * fv))))
    @test d["PointData/u"][:, 3np+1:4np] ≈ u3 && d["CellData/rho"][3nc+1:4nc] ≈ node_values!(plan_field(w, f0))
    # cells: hexahedra (VTK type 12) of 8 points, each with the centroid of its cell; one offset per step and field
    X, conn = d["Points"], reshape(d["Connectivity"] .+ 1, 8, nc)
    xc = [sum(c) / 8 for c in get_cell_coordinates(Ω)]
    @test all(c -> vec(sum(X[:, conn[:, c]]; dims=2)) / 8 ≈ [Tuple(xc[c])...], 1:nc)
    @test d["Offsets"] == 0:8:8nc && all(==(12), d["Types"])
    @test d["Steps/CellDataOffsets/rho"] == [0, nc, 2nc, 3nc] && d["Steps/PointDataOffsets/u"] == [0, np, 2np, 3np]
    # the same fields at every step and increasing times
    h = FieldWriter(Ω, joinpath(dir, "e"); format=:vtkhdf)
    write_fields(h, 0, "rho" => f0, "u" => fv)
    @test_throws ArgumentError write_fields(h, 1, "rho" => f0)          # a field missing
    @test_throws ArgumentError write_fields(h, 0, "rho" => f0, "u" => fv)   # repeated time
    close(h)
    # resume: the steps up to t = 1 kept, the next ones appended; a file of another mesh is refused
    r = FieldWriter(Ω, joinpath(dir, "hfalse"); format=:vtkhdf, precision=Float32, resume_upto=1)
    @test_throws ArgumentError write_fields(r, 1, "rho" => f0, "u" => fv)   # not after the last time kept
    write_fields(r, 2, "rho" => f0, "u" => fv)
    close(r)
    d = data(joinpath(dir, "hfalse.vtkhdf"))
    @test d["Steps/Values"] == [0.0, 1.0, 2.0] && length(d["CellData/rho"]) == 3nc
    @test d["Steps/PointDataOffsets/u"] == [0, np, 2np]
    # resumed before the first step: the fields of the file are still required
    r = FieldWriter(Ω, joinpath(dir, "hfalse"); format=:vtkhdf, precision=Float32, resume_upto=-1)
    @test_throws ArgumentError write_fields(r, 0, "rho" => f0)
    close(r)
    other = Triangulation(CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (2, 2, 2)))
    @test_throws ArgumentError FieldWriter(other, joinpath(dir, "hfalse"); format=:vtkhdf, resume_upto=0)
    @test_throws ArgumentError FieldWriter(Ω, joinpath(dir, "x"); format=:xdmf)
  end

end
