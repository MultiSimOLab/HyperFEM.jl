using HyperFEM
using Test
using LinearAlgebra
using Gridap.TensorValues: HighOrderTensorValue

# Temporary: these tests compare norms of high-order tensors with hardcoded values. To be removed with those tests.
LinearAlgebra.norm(A::HighOrderTensorValue) = sqrt(A ⊙ A)

@testset "ConstitutiveModels" begin

  @time begin
    include("KinematicsTests.jl")
  end

  @time begin
    include("PhysicalModelTests.jl")
  end

  @time begin
    include("ViscousModelsTests.jl")
  end

  @time begin
    include("ElectroMechanicalTests.jl")
  end

  @time begin
    include("ThermalLawsTests.jl")
  end

  @time begin
    include("DerivativeConsistencyTests.jl")
  end

end
