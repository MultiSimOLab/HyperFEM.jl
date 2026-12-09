# Tensor operations.
#
# The tensors are stored with full indices (Gridap ≥ 0.20). Gridap provides the arithmetic, the products
# (`⊗`, `⋅`, `⋅²`, `⊙`), the cross product `×` of 3D tensors and `inv` of fourth-order tensors. HyperFEM adds:
#   - the products in index notation that the operators above cannot write;
#   - the transpose of third- and fourth-order tensors, and the fourth-order tensor of the cross product.
#
# Public operators:
#   a ⊗ b    outer product
#   a ⋅ b    single contraction: last index of `a` with the first index of `b`
#   a ⋅² b   double contraction: last two indices of `a` with the first two indices of `b`
#   a ⊙ b    full contraction: tensors of the same order
#   a × b    cross product (3D)
#   a * b    same as `a ⋅ b` for second-order tensors (to be removed)


# =====================
# Arithmetic
# =====================

function (*)(Ten1::TensorValue, Ten2::VectorValue)
  return (⋅)(Ten1, Ten2)
end

function (*)(Ten1::TensorValue, Ten2::TensorValue)
  return (⋅)(Ten1, Ten2)
end


# =====================
# Products in index notation
# =====================
# Subscripts: indices of the first operand. Superscripts: indices of the second operand.
# The free indices i, j, k, l are the indices of the result, the indices m, n are summed.

"""
    A ⊗ᵢₖʲ v

Outer product with the indices of the result reordered: `R[i,j,k] = A[i,k] v[j]`.
"""
@inline (⊗ᵢₖʲ)(A::TensorValue, v::VectorValue) = einstein_sum(Val((:i, :k)), Val((:j,)), A, v)

"""
    A ⊗ᵢₖʲˡ B

Outer product with the indices of the result reordered: `R[i,j,k,l] = A[i,k] B[j,l]`.
"""
@inline (⊗ᵢₖʲˡ)(A::TensorValue, B::TensorValue) = einstein_sum(Val((:i, :k)), Val((:j, :l)), A, B)

"""
    A ⊗ᵢₗʲᵏ B

Outer product with the indices of the result reordered: `R[i,j,k,l] = A[i,l] B[j,k]`.
"""
@inline (⊗ᵢₗʲᵏ)(A::TensorValue, B::TensorValue) = einstein_sum(Val((:i, :l)), Val((:j, :k)), A, B)

"""
    A ⊗ᵢₘʲᵐᵏˡ H

Contraction of the second index of `A` with the second index of `H`: `R[i,j,k,l] = Σm A[i,m] H[j,m,k,l]`.
"""
@inline (⊗ᵢₘʲᵐᵏˡ)(A::TensorValue, H::FourthOrderTensorValue) = einstein_sum(Val((:i, :m)), Val((:j, :m, :k, :l)), A, H)


# =====================
# Transpose
# =====================
# Gridap returns the tensor unchanged.

"""
    W'ᵏⁱʲ

Transpose of a third-order tensor by cyclic index shift, `W'ᵏⁱʲ[i,j,k] = W[k,i,j]`,
such that `W⋅x⋅y⋅z = W'ᵏⁱʲ⋅z⋅x⋅y` for all `x,y,z`. It is the inverse of [`W'ʲᵏⁱ`](@ref),
applying it three times gives the identity.
`Gridap.permutedims(W, (2,3,1))` uses the inverse permutation, `invperm((3,1,2))`.
"""
var"'ᵏⁱʲ"(W::ThirdOrderTensorValue{D,D,D}) where {D} = permutedims(W, Val((2, 3, 1)))

"""
    W'ʲᵏⁱ

Transpose of a third-order tensor by cyclic index shift, `W'ʲᵏⁱ[i,j,k] = W[j,k,i]`,
such that `W⋅x⋅y⋅z = W'ʲᵏⁱ⋅y⋅z⋅x` for all `x,y,z`. It is the inverse of [`W'ᵏⁱʲ`](@ref),
applying it three times gives the identity.
`Gridap.permutedims(W, (3,1,2))` uses the inverse permutation, `invperm((2,3,1))`.
"""
var"'ʲᵏⁱ"(W::ThirdOrderTensorValue{D,D,D}) where {D} = permutedims(W, Val((3, 1, 2)))

# Deprecated: type piracy of Base on a Gridap type, kept to warn about `W'`, which Gridap does not reject.
function Base.transpose(W::ThirdOrderTensorValue{D,D,D}) where {D}
  Base.depwarn("`transpose(W::ThirdOrderTensorValue)` is deprecated, use `W'ᵏⁱʲ` instead.", :transpose)
  W'ᵏⁱʲ
end
function Base.adjoint(W::ThirdOrderTensorValue{D,D,D,<:Real}) where {D}
  Base.depwarn("`W'` for a `ThirdOrderTensorValue` is deprecated, use `W'ᵏⁱʲ` instead.", :adjoint)
  W'ᵏⁱʲ
end

"""
    H'ᵏˡⁱʲ

Major transpose of a fourth-order tensor, `H'ᵏˡⁱʲ[i,j,k,l] = H[k,l,i,j]`,
such that `A ⊙ (H'ᵏˡⁱʲ ⋅² B) = B ⊙ (H ⋅² A)` for all `A,B`. It is its own inverse, and
the transpose of the corresponding D²×D² matrix.
"""
var"'ᵏˡⁱʲ"(H::FourthOrderTensorValue{D}) where {D} = permutedims(H, Val((3, 4, 1, 2)))

# Deprecated: type piracy of Base on a Gridap type, kept to warn about `H'`, which Gridap does not reject.
function Base.transpose(H::FourthOrderTensorValue{D}) where {D}
  Base.depwarn("`transpose(H::FourthOrderTensorValue)` is deprecated, use `H'ᵏˡⁱʲ` instead.", :transpose)
  H'ᵏˡⁱʲ
end
function Base.adjoint(H::FourthOrderTensorValue{D,<:Real}) where {D}
  Base.depwarn("`H'` for a `FourthOrderTensorValue` is deprecated, use `H'ᵏˡⁱʲ` instead.", :adjoint)
  H'ᵏˡⁱʲ
end


# =====================
# Norm
# =====================
# Gridap defines the (Frobenius) norm for the tensors of order 1 and 2 only. It is also used by `isapprox`.

LinearAlgebra.norm(A::HighOrderTensorValue{S,<:Real}) where {S} = sqrt(sum(abs2, Tuple(A)))


# =====================
# Other products
# =====================

"""
    IIsym(A::TensorValue{D,D})::FourthOrderTensorValue{D}

Symmetrised outer product `IIsym(A)[i,j,k,l] = ½ (A[i,k] A[j,l] + A[i,l] A[j,k])`.
"""
@inline @generated function IIsym(A::TensorValue{D,D}) where {D}
  a(I...) = component(:tA, I, D)
  components = [:(0.5 * ($(a(i, k)) * $(a(j, l)) + $(a(i, l)) * $(a(j, k)))) for l in 1:D for k in 1:D for j in 1:D for i in 1:D]
  quote
    tA = Tuple(A)
    $(tensor_type(4, D, eltype(A)))(($(components...),))
  end
end

"""
    push_forward_C_to_F(F::TensorValue{D,D}, H::FourthOrderTensorValue{D})::FourthOrderTensorValue{D}

Assumming `C` is symmetric, compute directly `0.5 * DCDF'ᵏˡⁱʲ ⋅² H ⋅² DCDF` without
computing the 4th order tensor `DCDF`:

    R[i,j,k,l] = Σmn ½ F[i,m] F[k,n] (H[m,j,n,l] + H[m,j,l,n] + H[j,m,n,l] + H[j,m,l,n])
"""
@inline @generated function push_forward_C_to_F(F::TensorValue{D,D}, H::FourthOrderTensorValue{D}) where {D}
  f(I...) = component(:tF, I, D)
  h(I...) = component(:tH, I, D)
  components = map(Iterators.product(1:D, 1:D, 1:D, 1:D)) do (i, j, k, l)
    terms = [:(0.5 * $(f(i, m)) * $(f(k, n)) * ($(h(m, j, n, l)) + $(h(m, j, l, n)) + $(h(j, m, n, l)) + $(h(j, m, l, n))))
             for n in 1:D for m in 1:D]
    Expr(:call, :+, terms...)
  end
  quote
    tF, tH = Tuple(F), Tuple(H)
    $(tensor_type(4, D, promote_type(eltype(F), eltype(H))))(($(components...),))
  end
end



# =====================
# Cross products (3D)
# =====================
# Tensor cross product of de Boer (1982), as in Bonet, Gil and Ortigosa (2015), Appendix:
#
#   (A × B)[i,j] = ε[i,k,l] ε[j,m,n] A[k,m] B[l,n]                                    (A.3)
#
# Its derivative with respect to `B` is the fourth-order tensor
#
#   ×ᵢ⁴(A)[i,j,k,l] = ε[i,k,m] ε[j,l,n] A[m,n],    A × B = ×ᵢ⁴(A) ⋅² B,
#
# and the products with tensors of other orders cross the two indices next to `A`:
#
#   H × A = H ⋅² ×ᵢ⁴(A),    A × H = ×ᵢ⁴(A) ⋅² H,    W × A = W ⋅² ×ᵢ⁴(A).
#
# E.g. the Hessian of Ψ(H(F)), with H = ½ F × F, is F × (Ψ_HH × F) + ×ᵢ⁴(Ψ_H), the bilinear forms of
# Bonet et al. (2015), Eq. (24): δv : (F × (M × F)) : δu = (δv × F) : M : (δu × F) and δv : ×ᵢ⁴(Σ) : δu = Σ : (δv × δu).
# Between second-order tensors the product commutes, A × B = B × A; with H it does not, (A × H)ᵀ = Hᵀ × A.
#
# Gridap defines the cross products (`×`). HyperFEM adds ×ᵢ⁴(A), which keeps the nonzero terms only.

"Levi-Civita symbol in 3D."
levi_civita(i::Int, j::Int, k::Int) = (i - j) * (j - k) * (k - i) ÷ 2

"""
Component `[i,j,k,l]` of `×ᵢ⁴(A)`: `nothing` if it is zero, or `(s, p, q)` such that `×ᵢ⁴(A)[i,j,k,l] = s A[p,q]`.
"""
function cross_term(i::Int, j::Int, k::Int, l::Int)
  (i == k || j == l) && return nothing
  p, q = 6 - i - k, 6 - j - l
  return levi_civita(i, k, p) * levi_civita(j, l, q), p, q
end

"""
    ×ᵢ⁴(A::TensorValue{3,3})::FourthOrderTensorValue{3}

Fourth-order tensor of the cross product with `A`, `×ᵢ⁴(A)[i,j,k,l] = ε[i,k,m] ε[j,l,n] A[m,n]`, such that
`×ᵢ⁴(A) ⋅² B = A × B`. It is the derivative of `A × F` with respect to `F`, e.g. `∂cof(F)/∂F = ×ᵢ⁴(F)`.
"""
@inline @generated function (×ᵢ⁴)(A::TensorValue{3,3,T}) where {T}
  components = map(Iterators.product(1:3, 1:3, 1:3, 1:3)) do (i, j, k, l)
    t = cross_term(i, j, k, l)
    t === nothing && return :(zero($T))
    s, p, q = t
    a = component(:tA, (p, q), 3)
    s > 0 ? a : :(-$a)
  end
  quote
    tA = Tuple(A)
    FourthOrderTensorValue{3,$T}(($(components...),))
  end
end
