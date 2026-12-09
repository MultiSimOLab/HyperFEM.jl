# Code quality checks with Aqua.jl, run by .github/workflows/aqua.yml.
# Locally: julia --project=test/aqua test/aqua/runtests.jl
using Aqua
using Gridap
using HyperFEM
using Test

"""
    submodules(m::Module)

`m` and all the modules nested in it.
"""
function submodules(m::Module)
  nested = (getfield(m, n) for n in names(m; all=true) if isdefined(m, n))
  children = (x for x in nested if x isa Module && x !== m && parentmodule(x) === m)
  return [m; reduce(vcat, submodules.(children); init=Module[])]
end

const known_piracies = Dict(
  HyperFEM.GridapPerformancePatches => [
    Gridap.Arrays._common_size,
    Gridap.Arrays.return_cache,
    Gridap.Arrays.evaluate!,
  ],
  HyperFEM.ComputationalModels => [
    Gridap.FESpaces.TrialFESpace!,       # FESpaces.jl:    Gridap.FESpaces.TrialFESpace!(space::SingleFieldFESpace, ::Nothing, ...)
  ],
  HyperFEM.WeakForms => [
    Gridap.CellData.DomainContribution,  # WeakForms.jl:   Base.(+)
    Base.:+,                             # WeakForms.jl:   Base.(+)(::Nothing, ::Nothing)   FIXME
  ],
  HyperFEM.TensorAlgebra => [
    Gridap.TensorValues.HighOrderTensorValue,
    Gridap.TensorValues.TensorValue,
  ]
)

@testset "Aqua" begin
  # Aqua's piracy check only inspects methods defined in the top module, not in its submodules.
  Aqua.test_all(
    HyperFEM;
    ambiguities=(exclude=[
      HyperFEM.ComputationalModels.PointLocation,
      HyperFEM.ComputationalModels.PostProcessor,
      HyperFEM.ComputationalModels.∂t],),
    piracies=false,
  )
  @testset "Piracy: $m" for m in submodules(HyperFEM)
    Aqua.test_piracies(m; treat_as_own=get(known_piracies, m, []))
  end
end
