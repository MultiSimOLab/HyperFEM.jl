module PhysicalModels

using Gridap
using Gridap.CellData
using Gridap.Helpers
using ForwardDiff
using LinearAlgebra
using StaticArrays

using ..TensorAlgebra

import Base: +
import Gridap.CellData: CellState, update_state!

export Yeoh3D
export Gent2D
export Gent3D
export NeoHookean3D
export IsochoricNeoHookean3D
export IncompressibleNeoHookean3D
export IncompressibleNeoHookean2D
export IncompressibleNeoHookean2D_CV
export ARAP2D
export ARAP2D_regularized
export NonlinearARAP2D
export VolumetricEnergy
export CoerciveVolumetric
export LogBarrier
export TangentSwitch
export is_projected
export set_projected!
export MooneyRivlin3D
export MooneyRivlin2D
export NonlinearMooneyRivlin3D
export NonlinearMooneyRivlin2D
export NonlinearMooneyRivlin2D_CV
export NonlinearNeoHookean_CV
export NonlinearMooneyRivlin_CV
export NonlinearIncompressibleMooneyRivlin2D_CV
export EightChain
export TransverseIsotropy3D
export TransverseIsotropy2D
export LinearElasticity3D
export LinearElasticity2D
export Magnetic
export IdealDielectric
export IdealDielectric2D
export IdealMagnetic
export IdealMagnetic2D
export HardMagnetic
export HardMagnetic2D
export ThermalModel
export ThermalVolumetric
export ThermalDeviatoric
export ElectroMechModel
export ThermoElectroMechModel
export ThermoMechModel
export ThermoElectroModel
export ThermoMech_Bonet
export ThermoMech_EntropicPolyconvex
export FlexoElectroModel
export ThermoElectroMech_Bonet
export ThermoElectroMech_Govindjee
export MagnetoMechModel
export GeneralizedMaxwell
export ViscousIncompressible
export ViscousPolyconvex
export HGO_4Fibers
export HGO_1Fiber

export PhysicalModel
export Mechano
export Elasto
export AnisoElastic
export IsoElastic
export Visco
export ViscoElastic
export Electro
export Magneto
export Thermo
export Micromorphic
export ElectroMechano
export MagnetoMechano
export ThermoElectroMechano
export ThermoMechano
export ThermoElectro
export FlexoElectro
export EnergyInterpolationScheme
export SecondPiola
export Dissipation
export shear_modulus
export storage_modulus
export loss_modulus

export CellState      # reexport from Gridap
export update_state!  # reexport form Gridap
export initial_state
export return_mapping
export update_time_step!

export Kinematics
export KinematicDescription
export Solid
export KinematicModel
export EvolutiveKinematics
export get_Kinematics
export getIsoInvariants

export HessianRegularization
export Hessian∇JRegularization

"""
    PhysicalModel

Supertype of the constitutive models. A model is a functor: `model()` returns the energy density and its
derivatives as functions of the kinematic fields (for a mechanical model, `(Ψ, ∂Ψ/∂F, ∂²Ψ/∂F²)` as functions of
`F`). The magnetic models (`Magnetic`, `IdealMagnetic`, `HardMagnetic`, … and the magneto-mechanical models
built from them) take the load factor, `model(Λ=1.0)`, which scales the remanent field `ℋᵣ = αr Λ N`.
A material parameter that has to be ramped is a mutable field of the model (e.g. `αr` of the magnetic models)
updated between steps.

Many mechanical models store a reference density `ρ` (keyword argument, `0.0` by default). The model does not use
it: it is kept for the user, e.g. as the coefficient of the inertial term, `mass_term(u, v, model.ρ, dΩ)`.
"""
abstract type PhysicalModel end
abstract type Mechano <: PhysicalModel end
abstract type Electro <: PhysicalModel end
abstract type Magneto <: PhysicalModel end
abstract type Thermo <: PhysicalModel end
"""
    Micromorphic

Tag of the micromorphic kinematics, `Kinematics(Micromorphic, Solid)`: micro-deformation `Fbar = I + χ` and its
gradient `𝔾 = ∇₀Fbar`, with `𝔾ᵢⱼₖ = ∂Fbarᵢⱼ/∂Xₖ`.
"""
abstract type Micromorphic <: PhysicalModel end

abstract type Elasto <: Mechano end
abstract type IsoElastic <: Elasto end
abstract type AnisoElastic <: Elasto end
abstract type Volumetric <: IsoElastic end
abstract type Visco <: Mechano end
abstract type ViscoElastic{E<:Elasto} <: Mechano end

abstract type InternalFibers end
abstract type ThermalLaw end

abstract type MultiPhysicalModel <: PhysicalModel end
abstract type ElectroMechano{E,M} <: MultiPhysicalModel end
abstract type ThermoElectroMechano{T,E,M} <: MultiPhysicalModel end
abstract type ThermoMechano{T,M} <: MultiPhysicalModel end
abstract type ThermoElectro{E} <: MultiPhysicalModel end
abstract type FlexoElectro{EM} <: MultiPhysicalModel end
abstract type MagnetoMechano{G,M} <: MultiPhysicalModel end

include("KinematicModels.jl")

include("Kinematics.jl")

include("MechanicalModels.jl")

include("ViscousModels.jl")

include("ViscousPolyconvex.jl")

include("MagneticModels.jl")

include("ElectricalModels.jl")

include("ThermalModels.jl")

include("ThermoMechanicalModels.jl")

include("ThermoElectroModels.jl")

include("ElectroMechanicalModels.jl")

include("FlexoElectroMechanicalModels.jl")

include("MagnetoMechanicalModels.jl")

include("ThermoElectroMechanicalModels.jl")



# ============================================
# Physical models interface
# ============================================

Base.broadcastable(m::PhysicalModel) = Ref(m) # Allows to use the @. syntax for passing a single constitutive model into a vectorized function

"""
    CellState(model, dΩ)
    CellState(model, A0, dΩ)

State variables of `model` at the points of `dΩ`, with the value [`initial_state`](@ref)`(model)` or `A0`,
an initially prestretched, prestressed or relaxed configuration of the same type (for several viscous branches,
a tuple with one value per branch, or one value for all of them).
"""
Gridap.CellData.CellState(model::PhysicalModel, points) = CellState(model, initial_state(model), points)
Gridap.CellData.CellState(model::PhysicalModel, A0, points) = build_state(CellState, model, A0, points)

"""
    build_state(storage, model, A0, points)

State variables of `model` with the initial value `A0`, stored by `storage` (`CellState`, `KernelState`).
"""
function build_state(storage::Type{S}, model::PhysicalModel, A0, points) where {S}
  default = initial_state(model)
  A = _per_branch(default, A0)
  typeof(A) === typeof(default) || throw(ArgumentError("$(nameof(typeof(model))): the initial state must be " *
    "a $(typeof(default)), the type returned by initial_state, but a $(typeof(A0)) was given"))
  _build_state(storage, A, points)
end
_per_branch(default, A0) = A0
_per_branch(default::Tuple, A0::Tuple) = A0
_per_branch(default::Tuple, A0) = map(_ -> A0, default)     # one value for every branch
_build_state(storage::Type{S}, A0, points) where {S} = storage(A0, points)
# one state per branch; a recursion (not a closure over `storage`) keeps the type of the tuple concrete
_build_state(storage::Type{S}, A0::Tuple, points) where {S} =
  (_build_state(storage, first(A0), points), _build_state(storage, Base.tail(A0), points)...)
_build_state(storage::Type{S}, ::Tuple{}, points) where {S} = ()
_build_state(storage::Type{S}, ::Nothing, points) where {S} = nothing


"""
    initial_state(model)

State variables of `model` at a Gauss point in the reference configuration, as a number or a tensor
(a tuple of them for several viscous branches), or `nothing`. It fixes the type of the states built by
[`CellState`](@ref) and of the initial values they accept.
"""
function initial_state(::PhysicalModel)
  return nothing
end

Base.@deprecate initialize_state(model) initial_state(model)


"""
    update_state!(model, A, F, Fn)

Update the state variables, built by [`CellState`](@ref) (Gridap's loop) or `KernelState` (compiled kernels).

The Gridap function expects the following order of arguments: `update_state!(updater, cell_states, cell_fields)`,
hence, the order of the arguments differ from the standard energy function, like `Ψ(F, Fn, A...)`
"""
function Gridap.CellData.update_state!(model::PhysicalModel, vars...)
  state = initial_state(model)
  (isnothing(state) || state === ()) && return nothing
  throw(ArgumentError("update_state!: $(nameof(typeof(model))) has internal variables, but none of its " *
    "methods matches the arguments it received, so the state would not be updated. If it was called " *
    "through a composite model (electro-, thermo-mechanical...), check the arguments of that call."
    ))
end


"""
    return_mapping(model, F, Fn, A...)

Update the state variables at a Gauss point. Unlike the function [`update_state!`](@ref), the state variables are represented by a number or a tensor.
"""
function return_mapping(::PhysicalModel, vars...)
end


"""
    Dissipation(model)

Return the dissipation and its derivatives if any.
"""
function Dissipation(::PhysicalModel, args...)
  D(::Any...) = 0.0
end


"""
    SecondPiola(model)

Return the energy density and its derivatives as functions of C instead of F.
"""
function SecondPiola(::T, args...) where {T<:PhysicalModel}
  throw("The function 'SecondPiola' has not been implemented for $T.")
end


"""
    update_time_step!(model, Δt)

Set the time step to be used internally by the constitutive model.
The time step is a reference, hence, the weak forms derived from the 
constitutive model will be automatically updated with the new time step.
"""
function update_time_step!(::PhysicalModel, Δt::Float64)
  Δt
end

end
