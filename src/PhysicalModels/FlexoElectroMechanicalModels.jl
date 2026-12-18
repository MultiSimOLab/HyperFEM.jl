
# ======================================================
# Flexoelectricity: micromorphic electro-mechanical model
# ======================================================

"""
    FlexoElectroModel(electro, mechano; κ, μ, ℓ, ν)

Flexoelectric model at finite strains with a micro-deformation `Fbar` and its gradient `𝔾 = ∇₀Fbar`:
`Ψ(F, E, Fbar, 𝔾) = Ψem(F, E) + κ/2 |F - Fbar|² + μℓ²/2 𝔾⋮𝔾 + ν (Fbar⁻ᵀE)⋅g`, with `g = 𝔾:I` (`gᵢ = 𝔾ᵢⱼⱼ`).
`model()` returns a NamedTuple of functions of `(F, E, Fbar, 𝔾, vars...)` (`vars`: those of the electro-mechanical
model, e.g. the state of a viscous one): the six of `ElectroMechModel` for the complete energy, the derivatives in
`Fbar` and `𝔾`, and the second derivatives with `𝔾` reduced (`∂Ψ∂Eg ⊗ I`, `∂Ψ∂Fbarg ⊗ I`, `∂Ψ∂𝔾𝔾 𝕀`).
`update_state!` and `Dissipation` take the arguments of the electro-mechanical model, without `Fbar` and `𝔾`.
Ortigosa, Martínez-Frutos and Gil, CMAME 401 (2022) 115604.
"""
struct FlexoElectroModel{EM<:ElectroMechano} <: FlexoElectro{EM}
  electromechano::EM
  κ::Float64
  μ::Float64
  ℓ::Float64
  ν::Float64
end

FlexoElectroModel(electromechano::ElectroMechano; κ, μ, ℓ, ν) = FlexoElectroModel(electromechano, κ, μ, ℓ, ν)
FlexoElectroModel(electro::Electro, mechano::Mechano; κ, μ, ℓ, ν) =
  FlexoElectroModel(ElectroMechModel(electro, mechano); κ, μ, ℓ, ν)
FlexoElectroModel(; electro::Electro, mechano::Mechano, κ, μ, ℓ, ν) = FlexoElectroModel(electro, mechano; κ, μ, ℓ, ν)

"`𝔾 : I`, the contraction of the last two indices of a third-order tensor, `gᵢ = 𝔾ᵢⱼⱼ`."
micro_divergence(𝔾::ThirdOrderTensorValue{D,D,D,T}) where {D,T} = 𝔾 ⋅² one(TensorValue{D,D,T})

function (obj::FlexoElectroModel)()
  Ψem, ∂Ψem∂F, ∂Ψem∂E, ∂Ψem∂FF, ∂Ψem∂EF, ∂Ψem∂EE = obj.electromechano()
  κ, ν = obj.κ, obj.ν
  gradient_modulus = obj.μ * obj.ℓ^2
  e(E, Fbar) = inv(Fbar)' ⋅ E
  w(Fbar, 𝔾) = inv(Fbar) ⋅ micro_divergence(𝔾)

  Ψ(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = Ψem(F, E, vars...) + κ / 2 * ((F - Fbar) ⊙ (F - Fbar)) +
    gradient_modulus / 2 * (𝔾 ⊙ 𝔾) + ν * (e(E, Fbar) ⋅ micro_divergence(𝔾))

  ∂Ψ∂F(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = ∂Ψem∂F(F, E, vars...) + κ * (F - Fbar)
  ∂Ψ∂E(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = ∂Ψem∂E(F, E, vars...) + ν * w(Fbar, 𝔾)
  ∂Ψ∂Fbar(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = κ * (Fbar - F) - ν * (e(E, Fbar) ⊗ w(Fbar, 𝔾))
  ∂Ψ∂𝔾(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = gradient_modulus * 𝔾 + ν * (e(E, Fbar) ⊗ one(Fbar))

  ∂Ψ∂FF(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = ∂Ψem∂FF(F, E, vars...) + κ * 𝕀d(F)
  ∂Ψ∂EF(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = ∂Ψem∂EF(F, E, vars...)
  ∂Ψ∂EE(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = ∂Ψem∂EE(F, E, vars...)
  ∂Ψ∂FbarF(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = -κ * 𝕀d(F)
  ∂Ψ∂FbarFbar(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = κ * 𝕀d(F) +
    ν * (inv(Fbar)' ⊗ᵢₗʲᵏ (w(Fbar, 𝔾) ⊗ e(E, Fbar)) + (e(E, Fbar) ⊗ w(Fbar, 𝔾)) ⊗ᵢₗʲᵏ inv(Fbar))
  ∂Ψ∂EFbar(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = -ν * (inv(Fbar) ⊗ w(Fbar, 𝔾))

  # second derivatives with 𝔾, reduced: Ψ depends on 𝔾 through 𝔾⋮𝔾 and, linearly, through g = 𝔾:I
  ∂Ψ∂Eg(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = ν * inv(Fbar)
  ∂Ψ∂Fbarg(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = -ν * (e(E, Fbar) ⊗ inv(Fbar))
  ∂Ψ∂𝔾𝔾(F, E, Fbar, 𝔾, vars::Vararg{Any,K}) where {K} = gradient_modulus

  return (; Ψ, ∂Ψ∂F, ∂Ψ∂E, ∂Ψ∂FF, ∂Ψ∂EF, ∂Ψ∂EE,
    ∂Ψ∂Fbar, ∂Ψ∂𝔾, ∂Ψ∂FbarF, ∂Ψ∂FbarFbar, ∂Ψ∂EFbar, ∂Ψ∂Eg, ∂Ψ∂Fbarg, ∂Ψ∂𝔾𝔾)
end

# the state, the time step and the dissipation are those of the electro-mechanical model
update_time_step!(obj::FlexoElectroModel, Δt::Float64) = update_time_step!(obj.electromechano, Δt)
initial_state(obj::FlexoElectroModel) = initial_state(obj.electromechano)
Gridap.CellData.update_state!(obj::FlexoElectroModel, state, args...) =
  update_state!(obj.electromechano, state, args...)
Dissipation(obj::FlexoElectroModel) = Dissipation(obj.electromechano)
