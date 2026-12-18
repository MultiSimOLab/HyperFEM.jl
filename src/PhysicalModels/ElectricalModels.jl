
# ===================
# Electrical models
# ===================

struct IdealDielectric <: Electro
  ε::Float64
  function IdealDielectric(; ε::Float64)
    new(ε)
  end
end

function (obj::IdealDielectric)()
  J, H = det, cof

  # Energy #
  HE(F, E) = H(F) * E
  HEHE(F, E) = HE(F, E) ⋅ HE(F, E)
  Ψem(F, E) = (-obj.ε / (2.0 * J(F))) * HEHE(F, E)

  # First Derivatives #
  ∂Ψem_∂H(F, E) = (-obj.ε / (J(F))) * (HE(F, E) ⊗ E)
  ∂Ψem_∂J(F, E) = (+obj.ε / (2.0 * J(F)^2.0)) * HEHE(F, E)
  ∂Ψem_∂E(F, E) = (-obj.ε / (J(F))) * (H(F)' * HE(F, E))
  ∂Ψem∂F(F, E) = ∂Ψem_∂H(F, E) × F + ∂Ψem_∂J(F, E) * H(F)
  ∂Ψem∂E(F, E) = ∂Ψem_∂E(F, E)

  # Second Derivatives #
  ∂Ψem_HH(F, E) = (-obj.ε / (J(F))) * (I3D ⊗ᵢₖʲˡ (E ⊗ E))
  ∂Ψem_HJ(F, E) = (+obj.ε / (J(F))^2.0) * (HE(F, E) ⊗ E)
  ∂Ψem_JJ(F, E) = (-obj.ε / (J(F))^3.0) * HEHE(F, E)
  ∂Ψem∂FF(F, E) = (F × (∂Ψem_HH(F, E) × F)) +
                  H(F) ⊗ (∂Ψem_HJ(F, E) × F) +
                  (∂Ψem_HJ(F, E) × F) ⊗ H(F) +
                  ∂Ψem_JJ(F, E) * (H(F) ⊗ H(F)) +
                  ×ᵢ⁴(∂Ψem_∂H(F, E) + ∂Ψem_∂J(F, E) * F)

  ∂Ψem_EH(F, E) = (-obj.ε / (J(F))) * ((I3D ⊗ᵢₖʲ HE(F, E)) + (H(F)' ⊗ E))
  ∂Ψem_EJ(F, E) = (+obj.ε / (J(F))^2.0) * (H(F)' * HE(F, E))
  ∂Ψem∂EF(F, E) = (∂Ψem_EH(F, E) × F) + (∂Ψem_EJ(F, E) ⊗ H(F))

  ∂Ψem∂EE(F, E) = (-obj.ε / (J(F))) * (H(F)' * H(F))

  return (Ψem, ∂Ψem∂F, ∂Ψem∂E, ∂Ψem∂FF, ∂Ψem∂EF, ∂Ψem∂EE)
end

"""
    IdealDielectric2D(; ε)

Ideal dielectric in plane strain, `Ψ(F, E) = -ε/(2J) |H E|²` with `H` the cofactor of `F` (2D version of
`IdealDielectric`).
"""
struct IdealDielectric2D <: Electro
  ε::Float64
  IdealDielectric2D(; ε::Float64) = new(ε)
end

function (obj::IdealDielectric2D)()
  ε = obj.ε
  J, H = det, cof

  # Energy #
  HE(F, E) = H(F) * E
  HEHE(F, E) = HE(F, E) ⋅ HE(F, E)
  Ψem(F, E) = (-ε / (2.0 * J(F))) * HEHE(F, E)

  # First Derivatives #
  ∂Ψem_∂H(F, E) = (-ε / J(F)) * (HE(F, E) ⊗ E)
  ∂Ψem_∂J(F, E) = (+ε / (2.0 * J(F)^2.0)) * HEHE(F, E)
  ∂Ψem∂F(F, E) = (tr(∂Ψem_∂H(F, E)) * I2D) - ∂Ψem_∂H(F, E)' + ∂Ψem_∂J(F, E) * H(F)
  ∂Ψem∂E(F, E) = (-ε / J(F)) * (H(F)' * HE(F, E))

  # Second Derivatives #
  ∂Ψem_HH(F, E) = (-ε / J(F)) * (I2D ⊗ᵢₖʲˡ (E ⊗ E))
  ∂Ψem_HJ(F, E) = (+ε / J(F)^2.0) * (HE(F, E) ⊗ E)
  ∂Ψem_JJ(F, E) = (-ε / J(F)^3.0) * HEHE(F, E)
  ∂Ψem∂FF(F, E) = ∂H∂F(F)'ᵏˡⁱʲ ⋅² ∂Ψem_HH(F, E) ⋅² ∂H∂F(F) + ∂H∂F(F)'ᵏˡⁱʲ ⋅² (∂Ψem_HJ(F, E) ⊗ H(F)) +
                  (H(F) ⊗ ∂Ψem_HJ(F, E)) ⋅² ∂H∂F(F) + ∂Ψem_JJ(F, E) * (H(F) ⊗ H(F)) + ∂Ψem_∂J(F, E) * ∂H∂F(F)

  ∂Ψem_EH(F, E) = (-ε / J(F)) * ((I2D ⊗ᵢₖʲ HE(F, E)) + (H(F)' ⊗ E))
  ∂Ψem_EJ(F, E) = (+ε / J(F)^2.0) * (H(F)' * HE(F, E))
  ∂Ψem∂EF(F, E) = ∂Ψem_EH(F, E) ⋅² ∂H∂F(F) + (∂Ψem_EJ(F, E) ⊗ H(F))
  ∂Ψem∂EE(F, E) = (-ε / J(F)) * (H(F)' * H(F))

  return (Ψem, ∂Ψem∂F, ∂Ψem∂E, ∂Ψem∂FF, ∂Ψem∂EF, ∂Ψem∂EE)
end
