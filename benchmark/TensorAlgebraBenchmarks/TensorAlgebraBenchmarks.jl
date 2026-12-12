using HyperFEM.TensorAlgebra
using BenchmarkTools


# Each benchmark maps the operation over arrays of NELEMS different 3D operands (like the integration points of a mesh).
const NELEMS = 1000

operands(x) = [x * (1 + k / NELEMS) for k in 1:NELEMS]

function add_tensor_benchmark!(group, label, f, args...)
  as = map(operands, args)
  out = map(f, as...)
  group[label] = @benchmarkable map!($f, $out, $(as)...)
end

v = VectorValue(1.0, 2.0, 3.0)
u = VectorValue(4.0, 5.0, 6.0)
A = TensorValue(ntuple(i -> 1.0 + i / 10, 9))
B = TensorValue(ntuple(i -> 2.0 - i / 10, 9))
W = ThirdOrderTensorValue(ntuple(i -> 1.0 + i / 100, 27)...)
H = FourthOrderTensorValue(ntuple(i -> 1.0 + i / 1000, 81)...)
group = SUITE["Tensor algebra"]

for (label, a, b) in (("1⊗1", v, u), ("1⊗2", v, A), ("2⊗1", A, v), ("2⊗2", A, B), ("1⊗3", v, W), ("3⊗1", W, v))
  add_tensor_benchmark!(group["outer"], label, ⊗, a, b)
end

for (label, a, b) in (("1⊙1", v, u), ("2⊙2", A, B), ("3⊙3", W, W), ("4⊙4", H, H))
  add_tensor_benchmark!(group["inner"], label, ⊙, a, b)
end

for (label, a, b) in (("1⋅1", v, u), ("1⋅2", v, A), ("2⋅1", A, v), ("2⋅2", A, B), ("1⋅3", v, W), ("3⋅1", W, v),
                      ("2⋅3", A, W), ("3⋅2", W, A), ("3⋅3", W, W), ("2⋅4", A, H), ("4⋅2", H, A))
  add_tensor_benchmark!(group["dot"], label, ⋅, a, b)
end

for (label, a, b) in (("2⋅²2", A, B), ("4⋅²2", H, A), ("2⋅²4", A, H), ("4⋅²4", H, H), ("3⋅²2", W, A), ("3⋅²4", W, H))
  add_tensor_benchmark!(group["double dot"], label, ⋅², a, b)
end

add_tensor_benchmark!(group["cross"], "1×1", ×, v, u)

for (name, X) in (("2", A), ("4", H))
  add_tensor_benchmark!(group["arithmetic"], "$name+$name", +, X, X)
  add_tensor_benchmark!(group["arithmetic"], "α*$name", *, 2.0, X)
  add_tensor_benchmark!(group["arithmetic"], "$name'", transpose, X)
end

for (label, f, args) in (("⊗ᵢₖʲ", ⊗ᵢₖʲ, (A, v)), ("⊗ᵢₖʲˡ", ⊗ᵢₖʲˡ, (A, B)), ("⊗ᵢₗʲᵏ", ⊗ᵢₗʲᵏ, (A, B)),
                         ("⊗ᵢₘʲᵐᵏˡ", ⊗ᵢₘʲᵐᵏˡ, (A, H)), ("IIsym", IIsym, (A,)), ("push_forward_C_to_F", push_forward_C_to_F, (A, H)))
  add_tensor_benchmark!(group["index notation"], label, f, args...)
end

# Projection of tangents onto {eigenvalues >= δ}: fast path (positive definite) and eigen-decomposition path (indefinite)
regularize(C) = regularize_hessian(C, 1e-6)
add_tensor_benchmark!(group["regularize hessian"], "definite", regularize, H ⋅² H'ᵏˡⁱʲ / 10000 + 𝕀3D)
add_tensor_benchmark!(group["regularize hessian"], "indefinite", regularize, H + H'ᵏˡⁱʲ)
