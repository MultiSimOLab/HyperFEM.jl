# Writers of fields (FieldWriter): one write of a P1 vector and a P0 scalar on the meshes of issue #257, VTU and
# VTKHDF, and one field that takes the slow path (evaluated by Gridap at the vertices).
using HDF5

function writer_case(partition, format; slow=false)
  model = CartesianDiscreteModel(ntuple(i -> isodd(i) ? 0.0 : 1.0, 2length(partition)), partition)
  D = length(partition)
  Ω = Triangulation(model)
  uh = interpolate_everywhere(x -> x, FESpace(model, ReferenceFE(lagrangian, VectorValue{D,Float64}, 1)))
  ρh = interpolate_everywhere(x -> x[1], FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity=:L2))
  w = FieldWriter(Ω, joinpath(mktempdir(), "w"); format)
  fields = slow ? ("u" => uh, "g" => ∇(uh)) : ("u" => uh, "rho" => ρh)
  t = Ref(0.0)
  write_fields(w, (t[] += 1), fields...; index=1)        # first write: plans and file
  () -> write_fields(w, (t[] += 1), fields...; index=1)   # VTU: the same file every time
end

SUITE["Writers"] = BenchmarkGroup(["2D", "3D"])
SUITE["Writers"]["2D"] = BenchmarkGroup()
SUITE["Writers"]["3D"] = BenchmarkGroup()
for (dim, partition) in (("2D", (150, 50)), ("3D", (40, 40, 40))), format in (:vtu, :vtkhdf)
  f = writer_case(partition, format)
  SUITE["Writers"][dim][string(format)] = @benchmarkable $f() evals = 1 samples = 100   # VTKHDF grows
end
let f = writer_case((40, 40, 40), :vtu; slow=true)
  SUITE["Writers"]["3D"]["slow path"] = @benchmarkable $f() evals = 1 samples = 100
end
