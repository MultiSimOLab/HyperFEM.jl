using HyperFEM
using HyperFEM.MeshAdaptation
using Gridap
using Test

@testset "MeshAdaptation" begin

  include("Bases3D.jl")

  @time begin
    include("MeshForestTests.jl")
  end

  @time begin
    include("DiscreteModelTests.jl")
    include("HangingConstraintsTests.jl")
  end

end
