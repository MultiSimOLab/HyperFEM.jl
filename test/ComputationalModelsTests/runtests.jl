using HyperFEM
using Gridap
using Test

@testset "ComputationalModels" begin

  @time begin
    include("PostProcessorsTests.jl")
  end

  @time begin
    include("FieldWritersTests.jl")
  end

  @time begin
    include("BoundaryConditionsTests.jl")
  end

  @time begin
    include("CartesianTagsTests.jl")
  end

  @time begin
    include("TransferTests.jl")
  end

  @time begin
    include("MeshTransferTests.jl")
  end

  @time begin
    include("CouplingTransferTests.jl")
  end

  @time begin
    include("DriversTests.jl")
  end

  @time begin
    include("ConstraintsTests.jl")
  end

  @time begin
    include("AdaptiveModelsTests.jl")
  end

  @time begin
    include("StaggeredModelTests.jl")
  end

  @time begin
    include("BackendsTests.jl")
  end

  @time begin
    include("LoadSteppingTests.jl")
  end

  @time begin
    include("TimeSteppingTests.jl")
  end

  @time begin
    include("TimeSchemesTests.jl")
  end

  @time begin
    include("TransientModelTests.jl")
  end

  @time begin
    include("TransientModelTests2.jl")
  end

  @time begin
    include("TransientEnergyTests.jl")
  end

  @time begin
    include("TransientGridapTests.jl")
  end

  @time begin
    include("TransientConstraintsTests.jl")
  end

  @time begin
    include("TransientAdaptiveTests.jl")
  end

  @time begin
    include("LinearModelTests.jl")
  end

end
