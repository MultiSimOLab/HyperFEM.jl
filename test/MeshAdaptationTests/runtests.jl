using HyperFEM
using HyperFEM.MeshAdaptation
using Gridap
using Test

@testset "MeshAdaptation" begin

  @time begin
    include("MeshForestTests.jl")
  end

  @time begin
    include("DiscreteModelTests.jl")
    include("HangingConstraintsTests.jl")
  end

end
