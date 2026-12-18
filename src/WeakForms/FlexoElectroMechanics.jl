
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
  DΨ = physicalmodel()
  s = flexo_state(kine, (u, φ, χ), Λ, vars...)
  v𝔾 = micro_gradient(kine, vχ, Λ)
  ∫(∇(v)' ⊙ (DΨ.∂Ψ∂F ∘ s) - ∇(vφ) ⋅ (DΨ.∂Ψ∂E ∘ s) + vχ ⊙ (DΨ.∂Ψ∂Fbar ∘ s) + v𝔾 ⊙ (DΨ.∂Ψ∂𝔾 ∘ s))dΩ
end

function jacobian(physicalmodel::FlexoElectro, kine::NTuple{3,KinematicModel}, (u, φ, χ), (du, dφ, dχ), (v, vφ, vχ),
                  dΩ, Λ=1.0, vars...)
  DΨ = physicalmodel()
  s = flexo_state(kine, (u, φ, χ), Λ, vars...)
  v𝔾, d𝔾 = micro_gradient(kine, vχ, Λ), micro_gradient(kine, dχ, Λ)
  vg, dg = micro_divergence ∘ v𝔾, micro_divergence ∘ d𝔾
  # (u, φ) block, as the electro-mechanical model
  ∫(∇(v)' ⊙ ((DΨ.∂Ψ∂FF ∘ s) ⋅² ∇(du)') + ∇(vφ) ⋅ ((DΨ.∂Ψ∂EE ∘ s) ⋅ ∇(dφ)) -
    ∇(dφ) ⋅ ((DΨ.∂Ψ∂EF ∘ s) ⋅² ∇(v)') - ∇(vφ) ⋅ ((DΨ.∂Ψ∂EF ∘ s) ⋅² ∇(du)'))dΩ +
  # χ rows and columns: penalty coupling with F, micro-deformation and gradient terms
  ∫(vχ ⊙ ((DΨ.∂Ψ∂FbarF ∘ s) ⋅² ∇(du)') + dχ ⊙ ((DΨ.∂Ψ∂FbarF ∘ s) ⋅² ∇(v)') + vχ ⊙ ((DΨ.∂Ψ∂FbarFbar ∘ s) ⋅² dχ) +
    vχ ⊙ ((DΨ.∂Ψ∂Fbarg ∘ s) ⋅ dg) + dχ ⊙ ((DΨ.∂Ψ∂Fbarg ∘ s) ⋅ vg) + (DΨ.∂Ψ∂𝔾𝔾 ∘ s) * (v𝔾 ⊙ d𝔾))dΩ -
  # (φ, χ) coupling: flexoelectric polarisation
  ∫(∇(vφ) ⋅ ((DΨ.∂Ψ∂EFbar ∘ s) ⋅² dχ) + ∇(dφ) ⋅ ((DΨ.∂Ψ∂EFbar ∘ s) ⋅² vχ) +
    ∇(vφ) ⋅ ((DΨ.∂Ψ∂Eg ∘ s) ⋅ dg) + ∇(dφ) ⋅ ((DΨ.∂Ψ∂Eg ∘ s) ⋅ vg))dΩ
end
