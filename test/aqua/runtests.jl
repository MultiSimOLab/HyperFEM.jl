# Code quality checks with Aqua.jl, run by .github/workflows/aqua.yml.
# Locally: julia --project=test/aqua test/aqua/runtests.jl
using Aqua
using HyperFEM
using Test

@testset "Aqua" begin
  Aqua.test_all(HyperFEM)
end
