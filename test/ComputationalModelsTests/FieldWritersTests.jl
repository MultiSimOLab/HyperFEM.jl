using Gridap
using HyperFEM
using HDF5
using HyperFEM.ComputationalModels: plan_field, node_values!, _lazy_plan, _LazyNode, ncells, npoints
using Gridap.TensorValues: SymTensorValue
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
    V0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity=:L2)
    V1 = FESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1, dirichlet_tags="boundary")
    Vv = FESpace(model, ReferenceFE(lagrangian, VectorValue{D,Float64}, 2); conformity=:H1)
    f0, f1 = interpolate_everywhere(g, V0), interpolate(g, TrialFESpace(V1, x -> 2.0))   # Dirichlet values differ
    fm = interpolate_everywhere([g, identity], MultiFieldFESpace([V0, Vv]))
    w = FieldWriter(Ω, joinpath(mktempdir(), "f"))
    # cell data, point data with Dirichlet values, a vector component of a multi-field function, an operation
    @test all(f -> fast_vs_gridap(w, f), (f0, f1, fm[2], 1.0 - f1))
    # each value is at its point (the coordinates are the points of the mesh); n-cubes in VTK order
    x = collect(node_values!(plan_field(w, fm[2])))
    @test all(i -> all(d -> x[i][d] ≈ w.mesh.points[d, i], 1:D), eachindex(x))
    isempty(h) || @test untangled(w, h)
    # P0 tensors declared without their number of components (an incomplete type in Gridap's dof basis)
    Vt = FESpace(model, ReferenceFE(lagrangian, TensorValue{D,D,Float64}, 0); conformity=:L2)
    Vs = FESpace(model, ReferenceFE(lagrangian, SymTensorValue{D,Float64}, 0); conformity=:L2)
    ft = interpolate_everywhere(x -> TensorValue{D,D}(ntuple(i -> i * x[1], D * D)), Vt)
    fs = interpolate_everywhere(x -> SymTensorValue{D}(ntuple(i -> i * x[2], D * (D + 1) ÷ 2)), Vs)
    @test fast_vs_gridap(w, ft) && fast_vs_gridap(w, fs)
  end

  @testset "Partial triangulation, a new field under the same name, slow path" begin
    model = CartesianDiscreteModel((0, 3, 0, 1), (12, 4))
    xc = [sum(c)[1] / length(c) for c in get_cell_coordinates(Triangulation(model))]
    Ωs = Triangulation(model, xc .> 0.5)
    V1 = FESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
    f, f2 = interpolate_everywhere(x -> x[1] + x[2], V1), interpolate_everywhere(x -> 2x[1], V1)
    w = FieldWriter(Ωs, joinpath(mktempdir(), "s"))
    @test fast_vs_gridap(w, f)                                           # a field of the whole model, on a part
    write_fields(w, 0, "a" => f)
    write_fields(w, 1, "a" => f2)                                        # the plan of f is not reused
    @test collect(w.buffers[1]) ≈ collect(node_values!(plan_field(w, f2)))'
    # no fast path: a gradient, and integer cell data (averaged as floats)
    @test_logs (:warn, r"evaluated by Gridap") (:warn,) write_fields(w, 2, "grad" => ∇(f),
      "id" => CellField(collect(1:num_cells(Ωs)), Ωs))
    close(w)
  end

  @testset "Asynchronous writes" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (8, 8))
    Ω = Triangulation(model)
    V = FESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1); conformity=:H1)
    newu() = interpolate_everywhere(x -> VectorValue(x[1], x[2]^2), V)
    dir = mktempdir()
    # steps queued back to back: each job keeps its own copy of the values while the next ones are prepared
    for (name, async) in (("a", true), ("s", false))
      u, w = newu(), FieldWriter(Ω, joinpath(dir, name); async, maxpending=2)
      for k in 1:4
        write_fields(w, k, "u" => u; index=k)
        get_free_dof_values(u) .*= 2
      end
      close(w)
    end
    @test all(k -> read(joinpath(dir, "s_000$k.vtu")) == read(joinpath(dir, "a_000$k.vtu")), 1:4)
    # the error of a write in the task is thrown by the next call (here, a collection that rejects the time)
    b = FieldWriter(Ω, joinpath(dir, "b"); async=true, collection=Dict{Int,String}())
    write_fields(b, 0.5, "u" => newu())
    while b.queue.pending[] > 0
      sleep(0.001)
    end
    @test_throws InexactError write_fields(b, 2, "u" => newu())
    close(b)
  end

  @testset "VTKHDF" begin
    model = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (4, 3, 2))
    Ω = Triangulation(model)
    f0 = interpolate_everywhere(x -> x[1], FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity=:L2))
    fv = interpolate_everywhere(identity, FESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1)))
    file = joinpath(mktempdir(), "h")
    data() = h5open(h -> Dict(k => read(h["VTKHDF/"*k]) for k in ("Points", "Connectivity", "Offsets", "Types",
      "CellData/rho", "PointData/u", "Steps/Values", "Steps/PointDataOffsets/u")), file * ".vtkhdf")
    w = FieldWriter(Ω, file; format=:vtkhdf)
    for t in 0:3
      write_fields(w, t, "rho" => f0, "u" => (2.0 + t) * fv)
    end
    @test_throws ArgumentError write_fields(w, 4, "rho" => f0)          # the same fields at every step
    close(w)
    # mesh (hexahedra, each with the centroid of its cell), offsets per step, values of the last step at the points
    d, np, nc = data(), num_vertices(model), num_cells(model)
    X, conn = d["Points"], reshape(d["Connectivity"] .+ 1, 8, nc)
    xc = [sum(c) / 8 for c in get_cell_coordinates(Ω)]
    @test all(c -> vec(sum(X[:, conn[:, c]]; dims=2)) / 8 ≈ [Tuple(xc[c])...], 1:nc)
    @test d["Offsets"] == 0:8:8nc && all(==(12), d["Types"]) && d["Steps/PointDataOffsets/u"] == [0, np, 2np, 3np]
    @test d["PointData/u"][:, 3np+1:4np] ≈ 5X && d["CellData/rho"][3nc+1:4nc] ≈ [c[1] for c in vec(xc)]
    # resume: the steps up to t = 1 kept, the next ones appended; before the first step the fields are still required
    r = FieldWriter(Ω, file; format=:vtkhdf, resume_upto=1)
    write_fields(r, 2, "rho" => f0, "u" => fv)
    close(r)
    d = data()
    @test d["Steps/Values"] == [0.0, 1.0, 2.0] && length(d["CellData/rho"]) == 3nc
    @test d["Steps/PointDataOffsets/u"] == [0, np, 2np]
    r = FieldWriter(Ω, file; format=:vtkhdf, resume_upto=-1)
    @test_throws ArgumentError write_fields(r, 0, "rho" => f0)
    close(r)
  end

  @testset "Complex-valued fields: parts and level" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (3, 2))
    Ω = Triangulation(model)
    Vp = FESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary", vector_type=Vector{ComplexF64})
    ph = FEFunction(TrialFESpace(Vp, x -> 2im), rand(ComplexF64, num_free_dofs(Vp)) .+ 1)
    Vu = FESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1); vector_type=Vector{ComplexF64})
    uh = FEFunction(Vu, rand(ComplexF64, num_free_dofs(Vu)))
    Vs = FESpace(model, ReferenceFE(lagrangian, SymTensorValue{2,Float64}, 0); conformity=:L2,
                 vector_type=Vector{ComplexF64})
    sh = FEFunction(Vs, rand(ComplexF64, num_free_dofs(Vs)))       # P0: cell data
    parts = (complex_fields("p", ph)..., complex_fields("u", uh)..., complex_fields("s", sh)...,
             "L" => level_db(ph, 1e-6))
    file = joinpath(mktempdir(), "c")
    w = FieldWriter(Ω, file; format=:vtkhdf)
    @test all(q -> fast_vs_gridap(w, q.second), parts)                 # fast path, complex dofs and Dirichlet values
    p, u, s = (collect(node_values!(plan_field(w, f))) for f in (ph, uh, sh))
    for t in (1.0, 2.0)                                                 # the plans of the second step are reused
      write_fields(w, t, parts...)
    end
    close(w)
    d = h5open(file * ".vtkhdf") do h
      Dict(n => read(h["VTKHDF/" * (startswith(n, "s") ? "CellData/" : "PointData/") * n]) for n in first.(parts))
    end
    np, nc = length(p), length(s)
    @test d["p_re"][np+1:end] ≈ real(p) && d["p_im"][np+1:end] ≈ imag(p) && d["p_phase"][np+1:end] ≈ angle.(p)
    @test d["p_abs"][np+1:end] ≈ abs.(p) && d["L"][np+1:end] ≈ 20 * log10.(abs.(p) / (sqrt(2) * 1e-6))
    @test d["u_abs"][np+1:end] ≈ [sqrt(sum(abs2, v.data)) for v in u]
    @test d["s_abs"][nc+1:end] ≈ [sqrt(abs2(t[1, 1]) + 2abs2(t[1, 2]) + abs2(t[2, 2])) for t in s]
  end

end
