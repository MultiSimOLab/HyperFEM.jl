using Gridap.TensorValues
using Gridap.Arrays
using HyperFEM.TensorAlgebra
using Test
using ForwardDiff
using LinearAlgebra
using Random
using StaticArrays
using Gridap.TensorValues: contracted_product  # Gridap's ⋅², which HyperFEM redefines between fourth-order tensors


digits1(D) = [Float64(i) for i in 1:D]
digits2(D) = [Float64(10i + j) for i in 1:D, j in 1:D]
digits3(D) = [Float64(100i + 10j + k) for i in 1:D, j in 1:D, k in 1:D]
digits4(D) = [Float64(1000i + 100j + 10k + l) for i in 1:D, j in 1:D, k in 1:D, l in 1:D]

third(a::Array{Float64,3}) = ThirdOrderTensorValue{size(a)...}(a...)
fourth(a::Array{Float64,4}) = FourthOrderTensorValue(Tuple(a))


@testset "transpose" begin
  for D in (2, 3)
    # third-order tensors: cyclic index shift Wᵀ[i,j,k] = W[k,i,j]
    w = digits3(D)
    W = third(w)
    @test W'ᵏⁱʲ == third([w[k, i, j] for i in 1:D, j in 1:D, k in 1:D])
    @test W'ʲᵏⁱ == third([w[j, k, i] for i in 1:D, j in 1:D, k in 1:D])
    @test (W'ᵏⁱʲ)'ʲᵏⁱ == (W'ʲᵏⁱ)'ᵏⁱʲ == W
    @test ((W'ᵏⁱʲ)'ᵏⁱʲ)'ᵏⁱʲ == W
    x, y, z = VectorValue(digits1(D)...), VectorValue(2 .* digits1(D)...), VectorValue(digits1(D) .^ 2...)
    @test W⋅x⋅y⋅z ≈ W'ᵏⁱʲ⋅z⋅x⋅y ≈ W'ʲᵏⁱ⋅y⋅z⋅x
    # fourth-order tensors: major transpose Hᵀ[i,j,k,l] = H[k,l,i,j]
    h = digits4(D)
    H = fourth(h)
    @test H'ᵏˡⁱʲ == fourth([h[k, l, i, j] for i in 1:D, j in 1:D, k in 1:D, l in 1:D])
    @test (H'ᵏˡⁱʲ)'ᵏˡⁱʲ == H
    @test Tuple(H'ᵏˡⁱʲ) == Tuple(flat_tensor(H)')  # the transpose of the D²×D² matrix
    A, B = TensorValue(digits2(D)...), TensorValue(digits2(D) .^ 2...)
    @test A ⊙ (H'ᵏˡⁱʲ ⋅² B) ≈ B ⊙ (H ⋅² A)
  end
end


@testset "outer" begin
  A = TensorValue(1.0, 2.0, 3.0, 4.0)
  B = TensorValue(5.0, 6.0, 7.0, 8.0)
  u = VectorValue(1.0, 2.0)
  v = VectorValue(3.0, 4.0)
  @test u ⊗ v == TensorValue(3.0, 6.0, 4.0, 8.0)
  @test Tuple(A ⊗ B)     == (5.0, 10.0, 15.0, 20.0, 6.0, 12.0, 18.0, 24.0, 7.0, 14.0, 21.0, 28.0, 8.0, 16.0, 24.0, 32.0)
  @test Tuple(A ⊗ᵢₖʲˡ B) == (5.0, 10.0, 6.0, 12.0, 15.0, 20.0, 18.0, 24.0, 7.0, 14.0, 8.0, 16.0, 21.0, 28.0, 24.0, 32.0)
  @test Tuple(A ⊗ᵢₗʲᵏ B) == (5.0, 10.0, 6.0, 12.0, 7.0, 14.0, 8.0, 16.0, 15.0, 20.0, 18.0, 24.0, 21.0, 28.0, 24.0, 32.0)
  @test Tuple(u ⊗ A)     == (1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0)
  @test Tuple(A ⊗ u)     == (1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0)
  @test Tuple(A ⊗ᵢₖʲ u)  == (1.0, 2.0, 2.0, 4.0, 3.0, 4.0, 6.0, 8.0)
end


@testset "cross" begin
  A = TensorValue(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0) * 1e-3
  B = TensorValue(4.6, 2.1, 1.7, 3.2, 6.5, 1.4, 9.2, 8.0, 9.0) * 1e-3
  C = A ⊗ B
  D = ThirdOrderTensorValue(Tuple([4.6 2.1 1.7 3.2 6.5 1.4 9.2 8.0 9.0;
                          1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0;
                          5.3 2.0 3.1 1.9 5.4 9.8 0.4 8.8 3.1] * 1e-3))
  @test sqrt(×ᵢ⁴(A) ⊙ ×ᵢ⁴(A)) == 0.033763886032268264
  @test norm(A × B) == 6.246230863488798e-5
  @test sqrt((C × B) ⊙ (C × B)) == 2.4491455542698976e-6
  @test sqrt((B × C) ⊙ (B × C)) == 1.104276381618298e-6
  @test sqrt((D × A) ⊙ (D × A)) == 0.00012378691368638284

  Random.seed!(1)
  ε(i, j, k) = (i - j) * (j - k) * (k - i) ÷ 2
  R = 1:3
  rT() = TensorValue{3,3}(Tuple(randn(9)))
  rv() = VectorValue{3}(Tuple(randn(3)))
  A, B, C, A1, A2, B1, B2, Σ = (rT() for _ in 1:8)
  F = one(A) + 0.3 * rT()
  H = FourthOrderTensorValue{3}(Tuple(randn(81)))
  W = ThirdOrderTensorValue{3,3,3}(Tuple(randn(27)))
  v, w, v1, v2, w1, w2 = (rv() for _ in 1:6)
  α = randn()
  I3 = one(A)

  # definitions in index notation (Bonet et al. 2015, Eq. A.3)
  X = FourthOrderTensorValue{3}(Tuple(sum(ε(i, k, m) * ε(j, l, n) * A[m, n] for m in R, n in R) for i in R, j in R, k in R, l in R))
  @test ×ᵢ⁴(A) == X
  @test A × B ≈ TensorValue{3,3}(Tuple(sum(ε(i, k, l) * ε(j, m, n) * A[k, m] * B[l, n] for k in R, l in R, m in R, n in R) for i in R, j in R))
  @test H × A ≈ FourthOrderTensorValue{3}(Tuple(sum(H[i, j, m, n] * X[m, n, k, l] for m in R, n in R) for i in R, j in R, k in R, l in R))
  @test A × H ≈ FourthOrderTensorValue{3}(Tuple(sum(X[i, j, m, n] * H[m, n, k, l] for m in R, n in R) for i in R, j in R, k in R, l in R))
  @test W × A ≈ ThirdOrderTensorValue{3,3,3}(Tuple(sum(W[e, m, n] * X[m, n, i, j] for m in R, n in R) for e in R, i in R, j in R))

  # bitwise identical to the contraction with ×ᵢ⁴ in Gridap
  @test Tuple(A × B) === Tuple(contracted_product(Val(2), ×ᵢ⁴(A), B))
  @test Tuple(H × A) === Tuple(contracted_product(Val(2), H, ×ᵢ⁴(A)))
  @test Tuple(A × H) === Tuple(contracted_product(Val(2), ×ᵢ⁴(A), H))
  @test Tuple(W × A) === Tuple(contracted_product(Val(2), W, ×ᵢ⁴(A)))

  # properties (Bonet et al. 2015, Eqs. A.5-A.19)
  lcross(v, A) = TensorValue{3,3}(Tuple(sum(ε(i, k, l) * v[k] * A[l, j] for k in R, l in R) for i in R, j in R))  # (A.1)
  rcross(A, v) = TensorValue{3,3}(Tuple(sum(ε(j, k, l) * A[i, k] * v[l] for k in R, l in R) for i in R, j in R))  # (A.2)
  @test A × B ≈ B × A                                                           # (A.5)
  @test (A × B)' ≈ A' × B'                                                      # (A.6)
  @test A × (B1 + B2) ≈ A × B1 + A × B2                                         # (A.7)
  @test α * (A × B) ≈ (α * A) × B                                               # (A.8)
  @test (A × B) ⊙ C ≈ (B × C) ⊙ A ≈ (A × C) ⊙ B                                # (A.9)
  @test A × I3 ≈ tr(A) * I3 - A'                                                # (A.10)
  @test I3 × I3 == 2 * I3                                                       # (A.11)
  @test (A × A) ⊙ A ≈ 6 * det(A)                                                # (A.12)
  @test 0.5 * (A × A) ≈ det(A) * inv(A)'                                        # (A.13)
  @test (v1 ⊗ v2) × (w1 ⊗ w2) ≈ (v1 × w1) ⊗ (v2 × w2)                           # (A.14)
  @test v × (A ⋅ w) ≈ lcross(v, A) ⋅ w                                          # (A.15)
  @test A × (v ⊗ w) ≈ -rcross(lcross(v, A), w)                                  # (A.16)
  @test (A × B) ⋅ (v × w) ≈ (A ⋅ v) × (B ⋅ w) + (B ⋅ v) × (A ⋅ w)               # (A.17)
  @test (A1 × A2) ⋅ (B1 × B2) ≈ (A1 ⋅ B1) × (A2 ⋅ B2) + (A1 ⋅ B2) × (A2 ⋅ B1)   # (A.18)
  @test (A1 ⋅ B) × (A2 ⋅ B) ≈ (A1 × A2) ⋅ (det(B) * inv(B)')                    # (A.19)
  @test (A × H)'ᵏˡⁱʲ ≈ H'ᵏˡⁱʲ × A

  # derivatives: ∂f[i,j]/∂F[k,l], and the bilinear forms of Bonet et al. 2015, Eq. (24)
  jac(f, F) = FourthOrderTensorValue{3}(Tuple(ForwardDiff.jacobian(x -> collect(Tuple(f(TensorValue{3,3}(Tuple(x))))), collect(Tuple(F)))))
  cof(F) = 0.5 * (F × F)
  @test jac(cof, F) ≈ ×ᵢ⁴(F)
  @test jac(G -> Σ × G, F) ≈ ×ᵢ⁴(Σ)
  @test jac(G -> (H ⋅² cof(G)) × G, F) ≈ F × (H × F) + ×ᵢ⁴(H ⋅² cof(F))   # Ψ_H = H : cof(F)
  du, dv = rT(), rT()
  @test dv ⊙ ((F × (H × F)) ⋅² du) ≈ (dv × F) ⊙ (H ⋅² (du × F))
  @test dv ⊙ (×ᵢ⁴(Σ) ⋅² du) ≈ Σ ⊙ (dv × du)

  # element types
  A32 = TensorValue{3,3,Float32}(Tuple(randn(Float32, 9)))
  H32 = FourthOrderTensorValue{3}(Tuple(randn(Float32, 81)))
  W32 = ThirdOrderTensorValue{3,3,3}(Tuple(randn(Float32, 27)))
  @test eltype(×ᵢ⁴(A32)) == Float32
  @test eltype(A32 × A32) == Float32
  @test eltype(H32 × A32) == Float32
  @test eltype(A32 × H32) == Float32
  @test eltype(W32 × A32) == Float32
  @test eltype(A32 × A) == Float64

  # type inference and no allocations (the function barrier avoids counting the globals)
  allocations(f, args...) = (f(args...); @allocated f(args...))
  for (f, args) in ((×ᵢ⁴, (A,)), (×, (A, B)), (×, (H, A)), (×, (A, H)), (×, (W, A)))
    @inferred f(args...)
    @test allocations(f, args...) == 0
  end

  # only the tensors with all their components stored
  S = SymTensorValue{3}(Tuple(randn(6)))
  @test_throws ArgumentError TensorAlgebra.cross_contraction(A, S)
  @test_throws ArgumentError TensorAlgebra.contraction_cross(S, A)
  @test_throws DimensionMismatch TensorAlgebra.cross_contraction(A, VectorValue(1.0, 2.0, 3.0))
end


@testset "inner" begin
  H = fourth(reshape(collect(1.0:16.0), 2, 2, 2, 2))
  G = third(reshape(collect(1.0:8.0), 2, 2, 2))
  A = TensorValue(1.0, 2.0, 3.0, 4.0)
  V = VectorValue(5.0, 6.0)
  @test inner(H,H) == 1496.0
  @test inner(G,G) == 204.0
  @test inner(A,A) == 30.0
  @test inner(V,V) == 61.0
end


@testset "sum" begin
  A = TensorValue(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
  B = TensorValue(4.1, 5.2, 6.3, 7.4, 8.5, 9.6, 1.7, 2.8, 3.9)
  @test A + B == TensorValue(5.1, 7.2, 9.3, 11.4, 13.5, 15.6, 8.7, 10.8, 12.9)
  @test norm(A + B) ≈ 32.842807431765024
  @test B - A ≈ TensorValue(3.1, 3.2, 3.3, 3.4, 3.5, 3.6, -5.3, -5.2, -5.1)
  @test -A == TensorValue(-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0, -9.0)
  C = TensorValue{2,3}(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
  @test C + C == TensorValue{2,3}(2.0, 4.0, 6.0, 8.0, 10.0, 12.0)
  @test TensorValue{2,2}(1, 2, 3, 4) + TensorValue{2,2}(0.5, 0.5, 0.5, 0.5) isa TensorValue{2,2,Float64}
  E = TensorValue{0,3,Float64}(())  # empty tensor, built by Gridap for vertex grids
  @test E + E == E
  @test E - E == E
  @test -E == E
  # high-order tensors
  for D in (2, 3)
    h, g = digits4(D), reverse(digits4(D))
    H, G = fourth(h), fourth(g)
    @test H + G == fourth(h + g)
    @test H - G == fourth(h - g)
    @test -H == fourth(-h)
    W = third(digits3(D))
    @test W + W == third(2 * digits3(D))
  end
end


@testset "identity" begin
  @test I2D == TensorValue(1.0, 0.0, 0.0, 1.0)
  @test I3D == TensorValue(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
  for (D, 𝕀) in ((2, 𝕀2D), (3, 𝕀3D))
    @test 𝕀 isa FourthOrderTensorValue{D,Float64}
    @test 𝕀 == fourth([Float64(i == k && j == l) for i in 1:D, j in 1:D, k in 1:D, l in 1:D])
    @test Tuple(flat_tensor(𝕀)) == Tuple(one(TensorValue{D^2,D^2,Float64}))  # the identity matrix
    A = TensorValue{D,D}(digits2(D)...)
    @test 𝕀 ⋅² A == A
  end
  @test Id(TensorValue(1, 2, 3, 4)) === TensorValue(1, 0, 0, 1)
  @test 𝕀d(TensorValue(1, 2, 3, 4)) === FourthOrderTensorValue{2,Int}(Tuple(Int(i == k && j == l) for i in 1:2, j in 1:2, k in 1:2, l in 1:2))
end


@testset "matrix representation and constructors" begin
  for D in (2, 3)
    H = fourth(digits4(D))
    M = TensorValue(Tuple(H))
    @test M isa TensorValue{D^2,D^2,Float64}
    @test M[1 + (2 - 1) * D, D] == H[1, 2, D, 1]  # rows (i,j), columns (k,l)
    @test FourthOrderTensorValue(Tuple(M)) == H
    @test FourthOrderTensorValue(Tuple(get_array(M))) == H
    w = digits3(D)
    @test ThirdOrderTensorValue(Tuple(reshape(w, D, D^2))) == third(w)
    @test FourthOrderTensorValue(Tuple(digits4(D))...) == H  # varargs
  end
end


@testset "tensor conversions" begin
  for D in (2, 3)
    # third-order tensor -> D×D² matrix, rows i, columns (j,k)
    w = digits3(D)
    W = third(w)
    @test (@inferred flat_tensor(W)) isa TensorValue{D,D^2,Float64}
    @test get_array(flat_tensor(W)) == reshape(w, D, D^2)
    @test ThirdOrderTensorValue(Tuple(flat_tensor(W))) == W
    # fourth-order tensor -> D²×D² matrix, rows (i,j), columns (k,l)
    h = digits4(D)
    H = fourth(h)
    @test (@inferred flat_tensor(H)) isa TensorValue{D^2,D^2,Float64}
    @test get_array(flat_tensor(H)) == reshape(h, D^2, D^2)
    @test FourthOrderTensorValue(Tuple(flat_tensor(H))) == H
    for X in (W, H)
      M = flat_tensor(X)
      @test (@inferred flat_smatrix(X)) isa SMatrix{size(M)...,Float64}
      @test flat_smatrix(X) == get_array(M)
      @test (@inferred flat_matrix(X)) isa Matrix{Float64}
      @test flat_matrix(X) == Matrix(get_array(M))
    end
  end
end


@testset "products in index notation" begin
  # each product against its Einstein summation on plain arrays
  for D in (2, 3)
    a, b, h, v = randn(D, D), randn(D, D), randn(D, D, D, D), randn(D)
    A, B, H, V = TensorValue{D,D}(a...), TensorValue{D,D}(b...), fourth(h), VectorValue{D}(v...)
    r = 1:D
    @test A ⊗ᵢₖʲ V == third([a[i, k] * v[j] for i in r, j in r, k in r])
    @test A ⊗ᵢₖʲˡ B == fourth([a[i, k] * b[j, l] for i in r, j in r, k in r, l in r])
    @test A ⊗ᵢₗʲᵏ B == fourth([a[i, l] * b[j, k] for i in r, j in r, k in r, l in r])
    @test A ⊗ᵢₘʲᵐᵏˡ H ≈ fourth([sum(a[i, m] * h[j, m, k, l] for m in r) for i in r, j in r, k in r, l in r])
  end
  # the operands must have all their dimensions equal
  @test_throws DimensionMismatch I2D ⊗ᵢₖʲˡ I3D
end


@testset "contraction" begin
  for D in (2, 3)
    a, w, h = digits2(D), digits3(D), digits4(D)
    A, W, H, V = TensorValue{D,D}(a...), third(w), fourth(h), VectorValue{D}(digits1(D)...)
    r = 1:D
    @test A ⋅ H == fourth([sum(a[i, m] * h[m, j, k, l] for m in r) for i in r, j in r, k in r, l in r])
    @test W ⋅ W == fourth([sum(w[i, j, m] * w[m, k, l] for m in r) for i in r, j in r, k in r, l in r])
    @test W ⋅ A == third([sum(w[i, j, m] * a[m, k] for m in r) for i in r, j in r, k in r])
    @test W ⋅ V == TensorValue{D,D}([sum(w[i, j, m] * V[m] for m in r) for i in r, j in r]...)
    @test V ⋅ W == TensorValue{D,D}([sum(V[m] * w[m, i, j] for m in r) for i in r, j in r]...)
    # double contraction
    g = reverse(h)
    G = fourth(g)
    @test H ⋅² G == fourth([sum(h[i, j, m, n] * g[m, n, k, l] for m in r, n in r) for i in r, j in r, k in r, l in r])
    @test H ⋅² G == FourthOrderTensorValue(Tuple(flat_tensor(H) ⋅ flat_tensor(G)))  # the product of the D²×D² matrices
    @test H ⋅² A == TensorValue{D,D}([sum(h[i, j, m, n] * a[m, n] for m in r, n in r) for i in r, j in r]...)
    @test A ⋅² H == TensorValue{D,D}([sum(a[m, n] * h[m, n, i, j] for m in r, n in r) for i in r, j in r]...)
    @test W ⋅² A == VectorValue([sum(w[i, m, n] * a[m, n] for m in r, n in r) for i in r]...)
  end
  @test 𝕀2D ⋅² 𝕀2D == 𝕀2D
end


@testset "IIsym" begin
  A  = TensorValue(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
  B  = TensorValue(1.0, 4.0, 2.0, 5.0, 3.0, 6.0, 8.0, 7.0, 9.0)
  # 1. IIsym(I3D) ⋅² B yields the symmetric part 0.5 * (B + Bᵀ)
  @test IIsym(I3D) ⋅² B == 0.5 * (B + B')
  # 2. IIsym(A) ⋅² B yields 0.5 * (A ⋅ B ⋅ Aᵀ + A ⋅ Bᵀ ⋅ Aᵀ)
  @test IIsym(A) ⋅² B ≈ 0.5 * (A ⋅ B ⋅ A' + A ⋅ B' ⋅ A')
  # 3. IIsym(I3D) == ½ (δᵢₖδⱼₗ + δᵢₗδⱼₖ)
  @test IIsym(I3D) == 0.5 * (I3D ⊗ᵢₖʲˡ I3D + I3D ⊗ᵢₗʲᵏ I3D)
  @test I3D ⊗ᵢₖʲˡ I3D == 𝕀3D
end


@testset "push_forward_C_to_F" begin
  H = fourth(rand(3, 3, 3, 3))
  H = H'ᵏˡⁱʲ ⋅² H
  F = TensorValue(rand(9)...) * 1e-2 + I3D
  DCDF = F' ⊗ᵢₖʲˡ I3D + I3D ⊗ᵢₗʲᵏ F'
  S_ref = 0.5 * DCDF'ᵏˡⁱʲ ⋅² H ⋅² DCDF
  @test push_forward_C_to_F(F, H) ≈ S_ref
end


@testset "sqrt" begin
  A = TensorValue(1.:9...)
  A = A'*A + I3D
  sqrtA = TensorValue(sqrt(get_array(A)))
  @test isapprox(sqrt(A), sqrtA, rtol=1e-14)
end


@testset "sqrt_sym" begin
  A = TensorValue(1.:9...)
  A = A'*A + I3D                                   # symmetric positive definite
  @test (@inferred sqrt_sym(A)) isa TensorValue{3,3,Float64}
  @test isapprox(sqrt_sym(A), sqrt(A), rtol=1e-12)
  @test isapprox(sqrt_sym(A) * sqrt_sym(A), A, rtol=1e-12)
  @test sqrt_sym(I3D) ≈ I3D
  B = TensorValue(4.0, 1.0, 1.0, 3.0)
  @test isapprox(sqrt_sym(B), TensorValue(sqrt(get_array(B))), rtol=1e-12)
  # No allocations. Skipped when bounds checking is forced (Pkg.test runs with --check-bounds=yes), as for
  # regularize_hessian: @inbounds is then ignored and the MMatrix scratch arrays of _sym_eigen can escape to
  # the heap through the BoundsError path (80-160 bytes, depending on the Julia version).
  forced_boundscheck = Base.JLOptions().check_bounds == 1
  allocs(A) = @allocated sqrt_sym(A)
  for X in (A, B)
    allocs(X)
    @test allocs(X) == 0 skip = forced_boundscheck
  end
end


@testset "regularize_hessian" begin
  # TensorValue from a Matrix by splatting (TensorValue(::Matrix) fails for 9x9 on Julia 1.14.0-alpha1)
  tensor(M::AbstractMatrix) = TensorValue{size(M, 1),size(M, 2)}(M...)
  # Reference: the former implementation of HessianRegularization (LAPACK eigen on the upper triangle)
  function reference_regularization(C::TensorValue, δ)
    vecval = LinearAlgebra.eigen(LinearAlgebra.Symmetric(get_array(C)))
    vec, val = vecval.vectors, vecval.values
    tensor(vec * LinearAlgebra.diagm(max.(δ, val)) * vec')
  end
  function random_symmetric(N, λ)
    Q = Matrix(LinearAlgebra.qr(randn(N, N)).Q)
    A = Q * LinearAlgebra.Diagonal(λ) * Q'
    tensor((A + A') / 2)
  end
  allocs(C, δ) = @allocated regularize_hessian(C, δ)
  # Both computations are backward stable: the eigenvectors carry an absolute error ~ ε‖C‖, which is the
  # error to expect in the result, whatever its own size (an indefinite C with large negative eigenvalues
  # clamped to a small δ gives ‖R‖ ≪ ‖C‖, and a tolerance relative to ‖R‖ alone fails on those draws)
  close(X, Y, C) = isapprox(X, Y; rtol=1e-12, atol=1e3 * eps() * LinearAlgebra.norm(get_array(C)))

  Random.seed!(20261030)
  for N in (4, 9), _ in 1:200
    scale = 10.0^rand(-2:5)
    δ = 1e-6 * scale
    spectra = (scale .* (0.1 .+ rand(N)),                          # positive definite
               scale .* randn(N),                                   # indefinite
               scale .* [rand((-1.0, 0.5, 2.0)) for _ in 1:N],      # repeated eigenvalues
               δ .* (1 .+ 1e-3 .* randn(N)),                        # eigenvalues around δ
               scale .* [i <= N ÷ 2 ? 0.0 : rand() for i in 1:N])  # singular
    for λ in spectra
      C = random_symmetric(N, λ)
      R = reference_regularization(C, δ)
      @test close(regularize_hessian(C, δ), R, C)
    end
    # only the upper triangle counts, as with Symmetric
    C = random_symmetric(N, scale .* randn(N))
    A = get_array(C) + 1e-3 * scale * LinearAlgebra.triu(randn(N, N), 1)'
    @test close(regularize_hessian(tensor(A), δ), reference_regularization(tensor(A), δ), tensor(A))
  end

  # positive definite above δ: returned unchanged
  C = random_symmetric(9, 1.0 .+ rand(9))
  @test regularize_hessian(C, 1e-6) == C

  # No allocations, on the fast path (positive definite) and on the eigen-decomposition path. Skipped when
  # bounds checking is forced (Pkg.test runs with --check-bounds=yes): @inbounds is then ignored and the
  # MMatrix scratch arrays can escape to the heap through the BoundsError path (depending on the Julia
  # version). The allocation-free behaviour is also tracked by the "regularize_hessian" benchmarks.
  forced_boundscheck = Base.JLOptions().check_bounds == 1
  for N in (4, 9)
    Cpd = random_symmetric(N, 1.0 .+ rand(N))
    Cind = random_symmetric(N, randn(N))
    regularize_hessian(Cpd, 1e-6); regularize_hessian(Cind, 1e-6)
    @test allocs(Cpd, 1e-6) == 0 skip = forced_boundscheck
    @test allocs(Cind, 1e-6) == 0 skip = forced_boundscheck
  end
end


@testset "regularize_hessian of fourth-order tensors" begin
  # same as the regularization of the D²×D² matrix
  for D in (2, 3)
    Q = Matrix(LinearAlgebra.qr(randn(D^2, D^2)).Q)
    M = Q * LinearAlgebra.Diagonal(randn(D^2)) * Q'
    H = FourthOrderTensorValue(Tuple((M + M') / 2))
    @test regularize_hessian(H, 1e-6) == FourthOrderTensorValue(Tuple(regularize_hessian(flat_tensor(H), 1e-6)))
  end
end
