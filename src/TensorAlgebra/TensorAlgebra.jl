module TensorAlgebra

using Gridap
using Gridap.TensorValues
using Gridap.TensorValues: MultiValue, ThirdOrderTensorValue, HighOrderTensorValue
using StaticArrays
using LinearAlgebra
import Base: *
import Base: +
import Base: -

"""
    FourthOrderTensorValue{D,T,L}
    FourthOrderTensorValue(data::Tuple)
    FourthOrderTensorValue(data::Number...)
    FourthOrderTensorValue{D}(data::Tuple)
    FourthOrderTensorValue{D}(data::Number...)

Fourth-order tensor in dimension `D`, with full indices `H[i,j,k,l]` (Gridap's `HighOrderTensorValue`).

The components are stored in column-major order, as in its D²×D² matrix (rows `(i,j)`, columns `(k,l)`):

    M = flat_tensor(H)                     # D²×D² matrix, e.g. for `inv` or a linear system
    H = FourthOrderTensorValue(Tuple(M))   # from a D²×D² TensorValue, SMatrix or Matrix

Pass the components as a tuple: splatting 81 components is not type-stable.
"""
const FourthOrderTensorValue{D,T,L} = HighOrderTensorValue{Tuple{D,D,D,D},T,4,L}

FourthOrderTensorValue(data::Tuple) = HighOrderTensorValue(Val(4), data)
FourthOrderTensorValue(data::Number...) = HighOrderTensorValue(Val(4), data)
FourthOrderTensorValue{D}(data::Tuple) where {D} = HighOrderTensorValue{Tuple{D,D,D,D}}(data)
FourthOrderTensorValue{D}(data::Number...) where {D} = FourthOrderTensorValue{D}(data)

export (*)
export (+)
export (-)
export (⋅²)  # Gridap's double contraction
export ThirdOrderTensorValue
export FourthOrderTensorValue

# Products in index notation (see Operations.jl)
export (⊗ᵢₖʲ), (⊗ᵢₖʲˡ), (⊗ᵢₗʲᵏ), (⊗ᵢₘʲᵐᵏˡ)
export var"'ᵏⁱʲ", var"'ʲᵏⁱ"  # transposes of third-order tensors
export var"'ᵏˡⁱʲ"  # major transpose of fourth-order tensors

export ×ᵢ⁴
export IIsym
export I2D
export I3D
export 𝕀2D
export 𝕀3D
export Id
export 𝕀d

export push_forward_C_to_F
export regularize_hessian
export sqrt_sym
export hessian_nonaffine

export Box
export Ellipsoid

export flat_tensor
export flat_smatrix
export flat_matrix

# outer               ⊗   \otimes
# single contraction  ⋅   \cdot
# double contraction  ⋅²  \cdot\^2
# full contraction    ⊙   \odot
# cross               ×   \times
# index notation      ⊗ᵢₖʲˡ  \otimes\_i\_k\^j\^l

include("Kernel.jl")

include("FunctionalAlgebra.jl")

include("Definitions.jl")

include("Operations.jl")

include("SymmetricEigen.jl")

include("Hessian.jl")

end
