# Hooks of the linear solvers used by the Newton.
using Gridap, Gridap.Algebra
using HyperFEM
using LinearAlgebra, SparseArrays
using Test

@testset "set_tolerance! is a no-op for direct solvers" begin
  A = [4.0 1.0; 1.0 3.0]; b = [1.0, 2.0]
  ns = numerical_setup(symbolic_setup(LUSolver(), A), A)
  @test set_tolerance!(ns, 1e-2) === ns
  x = zeros(2); solve!(x, ns, b)
  @test x ≈ A \ b
end

# A setup must free the factors that it replaces, without waiting for the garbage collector
@testset "LUSolver: the old factors are freed at every setup" begin
  A = sparse([4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]); b = [1.0, 2.0, 3.0]; x = zeros(3)
  ns = numerical_setup(symbolic_setup(LUSolver(), A), A)
  old = ns.factors.numeric
  HyperFEM.Solvers.update_setup!(ns, 2A)
  @test old.p == C_NULL
  @test solve!(x, ns, b) ≈ (2A) \ b
  S = copy(A); nonzeros(S) .= 0.0                                                # singular, same pattern
  @test_throws SingularException HyperFEM.Solvers.update_setup!(ns, S)
  HyperFEM.Solvers.update_setup!(ns, A)                                          # usable after a failed setup
  @test solve!(x, ns, b) ≈ A \ b
end
