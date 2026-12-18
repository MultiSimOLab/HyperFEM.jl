
# ===================================================
# Flexo-electro-mechanics (micromorphic), monolithic
# ===================================================
# Fields (u, φ, χ), with the micro-deformation Fbar = I + χ; kine = (mechanical, electrical, micromorphic).

function flexo_state(kine::NTuple{3,KinematicModel}, (u, φ, χ), Λ, vars...)
  F, _, _ = get_Kinematics(kine[1]; Λ=Λ)
  E = get_Kinematics(kine[2]; Λ=Λ)
  Fbar, 𝔾 = get_Kinematics(kine[3]; Λ=Λ)
  (F ∘ ∇(u)', E ∘ ∇(φ), Fbar ∘ χ, 𝔾 ∘ ∇(χ), vars...)
end

micro_gradient(kine::NTuple{3,KinematicModel}, χ, Λ) = get_Kinematics(kine[3]; Λ=Λ)[2] ∘ ∇(χ)

function residual(physicalmodel::FlexoElectro, kine::NTuple{3,KinematicModel}, (u, φ, χ), (v, vφ, vχ), dΩ, Λ=1.0,
                  vars...)
  D = physicalmodel()
  s = flexo_state(kine, (u, φ, χ), Λ, vars...)
  v𝔾 = micro_gradient(kine, vχ, Λ)
  ∫(∇(v)' ⊙ (D.∂Ψ∂F ∘ s) - ∇(vφ) ⋅ (D.∂Ψ∂E ∘ s) + vχ ⊙ (D.∂Ψ∂Fbar ∘ s) + v𝔾 ⊙ (D.∂Ψ∂𝔾 ∘ s))dΩ
end

function jacobian(physicalmodel::FlexoElectro, kine::NTuple{3,KinematicModel}, (u, φ, χ), (du, dφ, dχ), (v, vφ, vχ),
                  dΩ, Λ=1.0, vars...)
  D = physicalmodel()
  s = flexo_state(kine, (u, φ, χ), Λ, vars...)
  v𝔾, d𝔾 = micro_gradient(kine, vχ, Λ), micro_gradient(kine, dχ, Λ)
  vg, dg = micro_divergence ∘ v𝔾, micro_divergence ∘ d𝔾
  # (u, φ) block, as the electro-mechanical model
  ∫(∇(v)' ⊙ ((D.∂Ψ∂FF ∘ s) ⋅² ∇(du)') + ∇(vφ) ⋅ ((D.∂Ψ∂EE ∘ s) ⋅ ∇(dφ)) -
    ∇(dφ) ⋅ ((D.∂Ψ∂EF ∘ s) ⋅² ∇(v)') - ∇(vφ) ⋅ ((D.∂Ψ∂EF ∘ s) ⋅² ∇(du)'))dΩ +
  # χ rows and columns: penalty coupling with F, micro-deformation and gradient terms
  ∫(vχ ⊙ ((D.∂Ψ∂FbarF ∘ s) ⋅² ∇(du)') + dχ ⊙ ((D.∂Ψ∂FbarF ∘ s) ⋅² ∇(v)') + vχ ⊙ ((D.∂Ψ∂FbarFbar ∘ s) ⋅² dχ) +
    vχ ⊙ ((D.∂Ψ∂Fbarg ∘ s) ⋅ dg) + dχ ⊙ ((D.∂Ψ∂Fbarg ∘ s) ⋅ vg) + (D.∂Ψ∂𝔾𝔾 ∘ s) * (v𝔾 ⊙ d𝔾))dΩ -
  # (φ, χ) coupling: flexoelectric polarisation
  ∫(∇(vφ) ⋅ ((D.∂Ψ∂EFbar ∘ s) ⋅² dχ) + ∇(dφ) ⋅ ((D.∂Ψ∂EFbar ∘ s) ⋅² vχ) +
    ∇(vφ) ⋅ ((D.∂Ψ∂Eg ∘ s) ⋅ dg) + ∇(dφ) ⋅ ((D.∂Ψ∂Eg ∘ s) ⋅ vg))dΩ
end
