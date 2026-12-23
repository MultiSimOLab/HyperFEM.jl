module WeakForms

using Gridap
using HyperFEM.TensorAlgebra
using HyperFEM.PhysicalModels
using HyperFEM.PhysicalModels: micro_divergence

export residual
export jacobian
export energy
export mass_term
export (+)

import Gridap.Algebra:residual,jacobian

"""
    energy(op, x)

Incremental energy of an operator at the state `x` (see `HyperFEM.Solvers.ModelOperator`); the
methods for the physical models follow.
"""
function energy end
import Base: +

# ===================
# Coupling management
# ===================

function (+)(::Nothing, b::Gridap.CellData.DomainContribution)
b
end
function (+)(b::Gridap.CellData.DomainContribution, ::Nothing)
b
end
function (+)(a::Nothing, ::Nothing)
    a
end

# ===================
# Mechanics
# ===================

"""
    residual(...)::Gridap.CellData.Integrand

Calculate the residual using the given constitutive model and finite element functions.
"""
function residual(physicalmodel::Mechano, km::KinematicModel, u, v, dΩ, Λ=1.0, vars...)
  _, ∂Ψu, _ = physicalmodel()
  F, _, _   = get_Kinematics(km; Λ=Λ)
  ∫(∇(v)' ⊙ (∂Ψu ∘ (F∘∇(u)', vars...)))dΩ
end

"""
    jacobian(...)::Gridap.CellData.Integrand

Calculate the jacobian using the given constitutive model and finite element functions.
"""
function jacobian(physicalmodel::Mechano, km::KinematicModel, u, du, v, dΩ, Λ=1.0, vars...)
  _, _, ∂Ψuu = physicalmodel()
  F, _, _    = get_Kinematics(km; Λ=Λ)
  ∫(∇(v)' ⊙ ((∂Ψuu ∘ (F∘∇(u)', vars...)) ⋅² ∇(du)'))dΩ
end

"""
    energy(physicalmodel, km, u, dΩ, Λ=1.0, vars...)::Gridap.CellData.DomainContribution

Stored energy of the constitutive model over `dΩ` for the displacement `u`; its first variation is
`residual(physicalmodel, km, u, v, dΩ, Λ, vars...)`. Summed over the subdomains of a model (plus
the regularisation terms and the Neumann work, added by the driver) it is the energy of the
Armijo line search ([`InjectivityLS`](@ref HyperFEM.Solvers.InjectivityLS) with `armijo = true`).
"""
function energy(physicalmodel::Mechano, km::KinematicModel, u, dΩ, Λ=1.0, vars...)
  Ψ, _, _ = physicalmodel()
  F, _, _ = get_Kinematics(km; Λ=Λ)
  ∫(Ψ ∘ (F∘∇(u)', vars...))dΩ
end


# ===================
# Mass term
# ===================

function mass_term(u, v, Coeff, dΩ)
  ∫(Coeff* (u⋅v))dΩ
end


# ===================
# ThermoElectroMech
# ===================

# Stagered strategy
# -----------------
function residual(physicalmodel::ThermoElectroMechano, ::Type{Mechano}, kine::NTuple{3,KinematicModel},(u, φ, θ), v, dΩ, Λ=1.0)
  DΨ = physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  E     = get_Kinematics(kine[2]; Λ=Λ)
  ∂Ψu=DΨ[2]
  return ∫(∇(v)' ⊙ (∂Ψu ∘ (F∘(∇(u)'), E∘(∇(φ)), θ)))dΩ
end

function residual(physicalmodel::ThermoElectroMechano, ::Type{Electro}, kine::NTuple{3,KinematicModel}, (u, φ, θ), vφ, dΩ, Λ=1.0)
  DΨ = physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  E     = get_Kinematics(kine[2]; Λ=Λ)
  ∂Ψφ=DΨ[3]
  return -1.0*∫(∇(vφ)' ⋅ (∂Ψφ ∘ (F∘(∇(u)'), E∘(∇(φ)), θ)))dΩ
end

function residual(physicalmodel::ThermoElectroMechano, ::Type{Thermo}, kine::NTuple{3,KinematicModel}, (u, φ, θ), vθ, dΩ, Λ=1.0, vars...)
  κ = physicalmodel.thermo.κ
  D, ∂D = Dissipation()
  return ∫(κ * ∇(θ) ⋅ ∇(vθ) -D(u, φ, θ, vars...))dΩ
end

function transient_residual(physicalmodel::ThermoElectroMechano, ::Type{Thermo}, kine::NTuple{3,KinematicModel}, (u, φ, θ), (un, φn, θn), vθ, dΩ, Λ, Δt, vars...)
  DΨ = physicalmodel()
  η = -DΨ[4]
  return ∫((1/Δt)*(θ*η(F,E,θ,vars...) - θn*η(Fn,En,θn,vars...) + η(F,E,θ)*(θ - θn)))dΩ
end


function jacobian(physicalmodel::ThermoElectroMechano, ::Type{Mechano}, kine::NTuple{3,KinematicModel}, (u, φ, θ), du, v, dΩ, Λ=1.0)
  DΨ = physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  E     = get_Kinematics(kine[2]; Λ=Λ)
  ∂Ψuu = DΨ[5]
  ∫(∇(v)' ⊙ ((∂Ψuu ∘ (F∘(∇(u)'), E∘(∇(φ)), θ)) ⋅² (∇(du)')))dΩ
end

function jacobian(physicalmodel::ThermoElectroMechano, ::Type{Electro}, kine::NTuple{3,KinematicModel}, (u, φ, θ), dφ, vφ, dΩ, Λ=1.0)
  DΨ = physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  E     = get_Kinematics(kine[2]; Λ=Λ)
  ∂Ψφφ = DΨ[6]
  ∫(∇(vφ) ⋅ ((∂Ψφφ ∘ (F∘(∇(u)'), E∘(∇(φ)), θ)) ⋅ ∇(dφ)))dΩ
end

function jacobian(physicalmodel::ThermoElectroMechano, ::Type{Thermo}, kine::NTuple{3,KinematicModel}, dθ, vθ, dΩ, Λ=1.0)
  κ = physicalmodel.thermo.κ
  ∫(κ * ∇(dθ) ⋅ ∇(vθ))dΩ
end

function jacobian(physicalmodel::ThermoElectroMechano, ::Type{Thermo}, kine::NTuple{3,KinematicModel}, (u, φ, θ)::Tuple, dθ, vθ, dΩ, Λ=1.0)
  κ = physicalmodel.thermo.κ   # constant conductivity: the state does not enter
  ∫(κ * ∇(dθ) ⋅ ∇(vθ))dΩ
end

function jacobian(physicalmodel::ThermoElectroMechano, ::Type{ElectroMechano}, kine::NTuple{3,KinematicModel},(u, φ, θ), (du, dφ), (v,vφ), dΩ, Λ=1.0)
  DΨ = physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  E     = get_Kinematics(kine[2]; Λ=Λ)
  ∂Ψφu = DΨ[8]
  -1.0*∫(∇(dφ) ⋅ ((∂Ψφu ∘ (F∘(∇(u)'), E∘(∇(φ)), θ)) ⋅² (∇(v)')))dΩ -
  ∫(∇(vφ) ⋅ ((∂Ψφu ∘ (F∘(∇(u)'), E∘(∇(φ)), θ)) ⋅² (∇(du)')))dΩ 
end

function jacobian(physicalmodel::ThermoElectroMechano, ::Type{ThermoMechano},kine::NTuple{3,KinematicModel}, (u, φ, θ), dθ, v, dΩ, Λ=1.0)
  DΨ = physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  E     = get_Kinematics(kine[2]; Λ=Λ)
  ∂Ψuθ = DΨ[9]
  ∫(∇(v)' ⊙ (∂Ψuθ ∘ (F∘(∇(u)'), E∘(∇(φ)), θ)) * dθ)dΩ 
end

function jacobian(physicalmodel::ThermoElectroMechano, ::Type{ThermoElectro}, kine::NTuple{3,KinematicModel},(u, φ, θ), dθ, vφ, dΩ, Λ=1.0)
  DΨ= physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  E     = get_Kinematics(kine[2]; Λ=Λ)
  ∂Ψφθ = DΨ[10]
  -1.0*∫(∇(vφ) ⋅ ((∂Ψφθ ∘ (F∘(∇(u)'), E∘(∇(φ)), θ)) * dθ))dΩ
end

# Monolithic strategy
# -------------------
function residual(physicalmodel::ThermoElectroMechano, kine::NTuple{3,KinematicModel}, (u, φ, θ), (v, vφ, vθ), dΩ, Λ=1.0)
  residual(physicalmodel, Mechano, kine, (u, φ, θ), v, dΩ, Λ) +
  residual(physicalmodel, Electro, kine, (u, φ, θ), vφ, dΩ, Λ) +
  residual(physicalmodel, Thermo, kine,(u, φ, θ), vθ, dΩ, Λ)
end

function jacobian(physicalmodel::ThermoElectroMechano, kine::NTuple{3,KinematicModel}, (u, φ, θ), (du, dφ, dθ), (v, vφ, vθ), dΩ, Λ=1.0)
  jacobian(physicalmodel, Mechano, kine, (u, φ, θ), du, v, dΩ, Λ) +
  jacobian(physicalmodel, Electro, kine, (u, φ, θ), dφ, vφ, dΩ, Λ) +
  jacobian(physicalmodel, Thermo, kine, dθ, vθ, dΩ, Λ) +
  jacobian(physicalmodel, ElectroMechano, kine, (u, φ, θ), (du, dφ), (v,vφ), dΩ, Λ) +
  jacobian(physicalmodel, ThermoMechano, kine, (u, φ, θ), dθ, v, dΩ, Λ) +
  jacobian(physicalmodel, ThermoElectro, kine, (u, φ, θ), dθ, vφ, dΩ, Λ)
end


# ===================
# ThermoMech
# ===================

# Stagered strategy
# -----------------
function residual(physicalmodel::ThermoMechano, ::Type{Mechano}, kine::NTuple{2,KinematicModel}, (u, θ), v, dΩ, Λ=1.0)
  DΨ = physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  ∂Ψu = DΨ[2]
  ∫(∇(v)' ⊙ (∂Ψu ∘ (F∘(∇(u)'), θ)))dΩ
end

function residual(physicalmodel::ThermoMechano, ::Type{Thermo}, kine::NTuple{2,KinematicModel}, (u, θ), vθ, dΩ, Λ=1.0)
  κ = physicalmodel.thermo.κ
  ∫(κ * ∇(θ) ⋅ ∇(vθ))dΩ
end

function jacobian(physicalmodel::ThermoMechano, ::Type{Mechano}, kine::NTuple{2,KinematicModel}, (u, θ), du, v, dΩ, Λ=1.0)
  DΨ = physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  ∂Ψuu = DΨ[4]
  ∫(∇(v)' ⊙ ((∂Ψuu ∘ (F∘(∇(u)'), θ)) ⋅² (∇(du)')))dΩ
end

function jacobian(physicalmodel::ThermoMechano, ::Type{Thermo}, kine::NTuple{2,KinematicModel},dθ, vθ, dΩ, Λ=1.0)
  κ = physicalmodel.thermo.κ
  ∫(κ * ∇(dθ) ⋅ ∇(vθ))dΩ
end

function jacobian(physicalmodel::ThermoMechano, ::Type{Thermo}, kine::NTuple{2,KinematicModel}, (u, θ)::Tuple, dθ, vθ, dΩ, Λ=1.0)
  κ = physicalmodel.thermo.κ   # constant conductivity: the state does not enter
  ∫(κ * ∇(dθ) ⋅ ∇(vθ))dΩ
end

function jacobian(physicalmodel::ThermoMechano, ::Type{ThermoMechano}, kine::NTuple{2,KinematicModel}, (u, θ), (du, dθ), v, dΩ, Λ=1.0)
  DΨ = physicalmodel()
  F,_,_ = get_Kinematics(kine[1]; Λ=Λ)
  ∂Ψuθ = DΨ[6]
  ∫(∇(v)' ⊙ (∂Ψuθ ∘ (F∘(∇(u)'), θ)) * dθ)dΩ 
end

# Monolithic strategy
# -------------------
function residual(physicalmodel::ThermoMechano, kine::NTuple{2,KinematicModel},(u, θ), (v, vθ), dΩ, Λ=1.0)
  residual(physicalmodel, Mechano, kine, (u, θ), v, dΩ, Λ) +
  residual(physicalmodel, Thermo, kine, (u, θ), vθ, dΩ, Λ)
end

function jacobian(physicalmodel::ThermoMechano, kine::NTuple{2,KinematicModel}, (u, θ), (du, dθ), (v, vθ), dΩ, Λ=1.0)
  jacobian(physicalmodel, Mechano, kine, (u, θ), du, v, dΩ, Λ) +
  jacobian(physicalmodel, Thermo, kine,dθ, vθ, dΩ, Λ) +
  jacobian(physicalmodel, ThermoMechano, kine,(u, θ), (du, dθ), v, dΩ, Λ)
end

# ===================
# ElectroMechanics
# ===================

include("ElectroMechanics.jl")


include("FlexoElectroMechanics.jl")


function transient_residual(physicalmodel::ThermoElectroMechModel, ::Type{Thermo}, kine::NTuple{3,KinematicModel}, (u, φ, θ), vθ, dΩ, Λ=1.0)
  κ = physicalmodel.thermo.κ
  return ∫(κ * ∇(θ) ⋅ ∇(vθ))dΩ
end


end