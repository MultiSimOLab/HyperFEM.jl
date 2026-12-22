
using ..TensorAlgebra


# =====================
# Visco elastic models
# =====================

"""
    ViscousIncompressible(elasto; τ)

Viscous branch with an incompressible viscous strain (multiplicative split `C = Uvᵀ Ce Uv`): elastic model
`elasto` (used through `SecondPiola`) and relaxation time `τ`. The state variable at each point is the viscous
stretch `Uv` and the multiplier `λα` of the incompressibility constraint, `VectorValue(Uv..., λα)`. The functor
`model()` returns `(Ψ, ∂Ψ/∂F, ∂²Ψ/∂F²)` as functions of `(F, Fn, A)`, with `Fn` the deformation gradient
of the previous step and `A` the state; the time step is set with `update_time_step!`.

The stress `∂Ψ/∂F` returned by the functor is the algorithmic stress: the first Piola–Kirchhoff stress with
the viscous internal variable fixed at the value given by the return mapping of the step. It is not the total
derivative `dΨ/dF` of the returned energy (which would include `∂Ψ/∂(internal variable)` times its
derivative); the tangent `∂²Ψ/∂F²` is the consistent tangent, the derivative of that stress.
"""
struct ViscousIncompressible{E<:Elasto} <: Visco
  elasto::E
  τ::Float64
  Δt::Base.RefValue{Float64}
  function ViscousIncompressible(elasto::E; τ::Float64) where {E<:Elasto}
    new{E}(elasto, τ, Ref(0.0))
  end
end

function (obj::ViscousIncompressible)()
  Ψe, Se, ∂Se∂Ce   = SecondPiola(obj.elasto)
  Ψ(F, Fn, A)      = Energy(obj, Ψe, Se, ∂Se∂Ce, F, Fn, A)
  ∂Ψ∂F(F, Fn, A)   = Piola(obj, Se, ∂Se∂Ce, F, Fn, A)
  ∂Ψ∂F∂F(F, Fn, A) = Tangent(obj, Se, ∂Se∂Ce, F, Fn, A)
  return Ψ, ∂Ψ∂F, ∂Ψ∂F∂F
end

function update_time_step!(obj::ViscousIncompressible, Δt::Float64)
  obj.Δt[] = Δt
end

function initial_state(::ViscousIncompressible)
  VectorValue(I3D..., 0.0)
end

function Gridap.CellData.update_state!(obj::ViscousIncompressible, A, F, Fn)
  updater(Aᵅ, Fᵅ, Fnᵅ) = (true, return_mapping(obj, Fᵅ, Fnᵅ, Aᵅ))
  update_state!(updater, A, F, Fn)
end

function return_mapping(obj::ViscousIncompressible, F, Fn, A)
  _, Se, ∂Se∂Ce = SecondPiola(obj.elasto)
  ReturnMapping(obj, Se, ∂Se∂Ce, F, Fn, A)
end

function Dissipation(obj::ViscousIncompressible)
  _, Se, ∂Se∂Ce = SecondPiola(obj.elasto)
  D(F, Fn, A) = ViscousDissipation(obj, Se, ∂Se∂Ce, F, Fn, A)
end

shear_modulus(obj::ViscousIncompressible) = shear_modulus(obj.elasto)

struct NVisco{N,B<:NTuple{N,Visco}} <: Visco
  branches::B
end

function NVisco(branches::Vararg{Visco})
  NVisco(branches)
end

function Base.length(::NVisco{N}) where N
  N
end

function Base.getindex(obj::NVisco,i)
  obj.branches[i]
end

function Base.map(f, obj::NVisco, rest...)
  map(f, obj.branches, rest...)
end

function Base.foreach(f, obj::NVisco, rest...)
  foreach(f, obj.branches, rest...)
end

# Sum of f(g, A) over tuples, unrolled by the compiler (allocation-free).
# Like zip, it stops at the shortest tuple.
@inline _sum_branches(f, ::Tuple{}, ::Tuple{}, acc) = acc
@inline _sum_branches(f, ::Tuple{}, ::Tuple, acc) = acc
@inline _sum_branches(f, ::Tuple, ::Tuple{}, acc) = acc
@inline _sum_branches(f, gs::Tuple, As::Tuple, acc) =
  _sum_branches(f, Base.tail(gs), Base.tail(As), acc + f(first(gs), first(As)))

function (obj::NVisco)()
  DΨv   = map(b -> b(), obj)
  Ψα    = map(d -> d[1], DΨv)
  ∂ΨαF  = map(d -> d[2], DΨv)
  ∂ΨαFF = map(d -> d[3], DΨv)
  Ψ(F, Fn, A::Vararg{Any,N})     where N = _sum_branches((Ψi, Ai) -> Ψi(F, Fn, Ai), Ψα, A, 0.0)
  zero2 = zero(TensorValue{3,3,Float64,9})
  zero4 = zero(FourthOrderTensorValue{3,Float64,81})
  ∂Ψ∂F(F, Fn, A::Vararg{Any,N})  where N = _sum_branches((∂ΨiF, Ai) -> ∂ΨiF(F, Fn, Ai), ∂ΨαF, A, zero2)
  ∂Ψ∂FF(F, Fn, A::Vararg{Any,N}) where N = _sum_branches((∂ΨiFF, Ai) -> ∂ΨiFF(F, Fn, Ai), ∂ΨαFF, A, zero4)
  (Ψ, ∂Ψ∂F, ∂Ψ∂FF)
end

function update_time_step!(obj::NVisco, Δt::Float64)
  foreach(b -> update_time_step!(b, Δt), obj)
  Δt
end

function initial_state(obj::NVisco)
  map(initial_state, obj)
end

function Gridap.CellData.update_state!(obj::NVisco, states, F, Fn)
  @assert length(obj) == length(states)
  map((b, s) -> update_state!(b, s, F, Fn), obj, states)
end

function return_mapping(obj::NVisco, F, Fn, A::Vararg{Any,K}) where {K}
  map((b, Ai) -> return_mapping(b, F, Fn, Ai), obj, A)
end

function Dissipation(obj::NVisco)
  Dα = map(Dissipation, obj)
  D(F, Fn, A::Vararg{Any,N}) where N = _sum_branches((Di, Ai) -> Di(F, Fn, Ai), Dα, A, 0.0)
end

"""
    GeneralizedMaxwell(longterm, branches...)

Generalised Maxwell model: an elastic long-term model plus any number of viscous branches
(`ViscousIncompressible`, `ViscousPolyconvex`). The functor `model()` returns `(Ψ, ∂Ψ/∂F, ∂²Ψ/∂F²)` as
functions of `(F, Fn, A...)` (one state per branch; `(F, n, Fn, A...)` with an anisotropic long-term model).

The stress `∂Ψ/∂F` returned by the functor is the algorithmic stress: the first Piola–Kirchhoff stress with
the viscous internal variable fixed at the value given by the return mapping of the step. It is not the total
derivative `dΨ/dF` of the returned energy (which would include `∂Ψ/∂(internal variable)` times its
derivative); the tangent `∂²Ψ/∂F²` is the consistent tangent, the derivative of that stress. Without branches, the stress is the derivative of the energy.
"""
struct GeneralizedMaxwell{E<:Elasto,B<:NVisco} <: ViscoElastic{E}
  longterm::E
  branches::B
  Δt::Base.RefValue{Float64}
  function GeneralizedMaxwell(longTerm::E, branches::Vararg{Visco}) where {E<:Elasto}
    nvisco = NVisco(branches)
    new{E,typeof(nvisco)}(longTerm, nvisco, Ref(0.0))
  end
end

function (obj::GeneralizedMaxwell{<:IsoElastic})()
  Ψe, ∂ΨeF, ∂ΨeFF = obj.longterm()
  Ψv, ∂ΨvF, ∂ΨvFF = obj.branches()
  Ψ(F, Fn, A::Vararg{Any,N})     where N = Ψe(F) + Ψv(F, Fn, A...)
  ∂Ψ∂F(F, Fn, A::Vararg{Any,N})  where N = ∂ΨeF(F) + ∂ΨvF(F, Fn, A...)
  ∂Ψ∂FF(F, Fn, A::Vararg{Any,N}) where N = ∂ΨeFF(F) + ∂ΨvFF(F, Fn, A...)
  (Ψ, ∂Ψ∂F, ∂Ψ∂FF)
end

function (obj::GeneralizedMaxwell{<:AnisoElastic})()
  Ψe, ∂ΨeF, ∂ΨeFF = obj.longterm()
  Ψv, ∂ΨvF, ∂ΨvFF = obj.branches()
  Ψ(F, n, Fn, A::Vararg{Any,N})     where N = Ψe(F, n) + Ψv(F, Fn, A...)
  ∂Ψ∂F(F, n, Fn, A::Vararg{Any,N})  where N = ∂ΨeF(F, n) + ∂ΨvF(F, Fn, A...)
  ∂Ψ∂FF(F, n, Fn, A::Vararg{Any,N}) where N = ∂ΨeFF(F, n) + ∂ΨvFF(F, Fn, A...)
  (Ψ, ∂Ψ∂F, ∂Ψ∂FF)
end

function update_time_step!(obj::GeneralizedMaxwell, Δt::Float64)
  update_time_step!(obj.longterm, Δt)
  update_time_step!(obj.branches, Δt)
end

function initial_state(obj::GeneralizedMaxwell)
  initial_state(obj.branches)
end

function Gridap.CellData.update_state!(obj::GeneralizedMaxwell{<:IsoElastic}, states, F, Fn)
  update_state!(obj.branches, states, F, Fn)
end

function Gridap.CellData.update_state!(obj::GeneralizedMaxwell{<:AnisoElastic}, states, F, n, Fn)
  update_state!(obj.branches, states, F, Fn)
end

function return_mapping(obj::GeneralizedMaxwell{<:IsoElastic}, F, Fn, A::Vararg{Any,K}) where {K}
  return_mapping(obj.branches, F, Fn, A...)
end

function return_mapping(obj::GeneralizedMaxwell{<:AnisoElastic}, F, n, Fn, A::Vararg{Any,K}) where {K}
  return_mapping(obj.branches, F, Fn, A...)
end

function Dissipation(obj::GeneralizedMaxwell{<:IsoElastic})
  Dissipation(obj.branches)
end

function Dissipation(obj::GeneralizedMaxwell{<:AnisoElastic})
  Dvis = Dissipation(obj.branches)
  D(F, n, Fn, A::Vararg{Any,N}) where N = Dvis(F, Fn, A...)
end


# ======================
# Linear viscoelasticity
# ======================

"""
    storage_modulus(model, ω)

Shear storage modulus of small oscillations about the reference configuration, with `ω` the angular frequency
[rad/s] (`ω = 2πf`). With `μₑ`, `μᵢ` the [`shear_modulus`](@ref) of the long-term model and of the branches,

```math
G'(\\omega) = \\mu_e + \\sum_i \\mu_i \\frac{(\\omega\\tau_i)^2}{1 + (\\omega\\tau_i)^2}
```

An elastic model or a single viscous branch returns its term of the sum. See also [`loss_modulus`](@ref).
"""
storage_modulus(obj::IsoElastic, ω) = shear_modulus(obj)

function storage_modulus(obj::Visco, ω)
  ωτ = ω * obj.τ
  shear_modulus(obj) * ωτ^2 / (1 + ωτ^2)
end

storage_modulus(obj::NVisco, ω) = sum(b -> storage_modulus(b, ω), obj.branches; init=0.0)

storage_modulus(obj::GeneralizedMaxwell, ω) = storage_modulus(obj.longterm, ω) + storage_modulus(obj.branches, ω)

"""
    loss_modulus(model, ω)

Shear loss modulus of small oscillations about the reference configuration, with `ω` the angular frequency [rad/s].
The notation is that of [`storage_modulus`](@ref); the elastic models do not contribute.

```math
G''(\\omega) = \\sum_i \\mu_i \\frac{\\omega\\tau_i}{1 + (\\omega\\tau_i)^2}
```
"""
loss_modulus(obj::IsoElastic, ω) = 0.0

function loss_modulus(obj::Visco, ω)
  ωτ = ω * obj.τ
  shear_modulus(obj) * ωτ / (1 + ωτ^2)
end

loss_modulus(obj::NVisco, ω) = sum(b -> loss_modulus(b, ω), obj.branches; init=0.0)

loss_modulus(obj::GeneralizedMaxwell, ω) = loss_modulus(obj.longterm, ω) + loss_modulus(obj.branches, ω)


# =====================
# Internal functions
# =====================


"""Right Cauchy-Green deformation tensor."""
@inline function Cauchy(F)
  F' · F
end


"""Elastic right Cauchy-Green deformation tensor."""
@inline function ElasticCauchy(C::TensorValue, Uv⁻¹::TensorValue)
  Uv⁻¹' · C · Uv⁻¹
end

"""
Multiplicative decomposition of visous strain.

# Return
- `Ue::TensorValue`
- `Uv::TensorValue`
- `Uv⁻¹::TensorValue`
"""
function ViscousStrain(Ce, C)
  Ue = sqrt_sym(Ce)
  Ue_C_Ue = Ue * C * Ue
  invUe = inv(Ue)
  Uv = invUe * sqrt_sym(Ue_C_Ue) * invUe
  invUv = inv(Uv)
  return Ue, Uv, invUv
end


"""
  return_mapping_algorithm!

Compute the elastic Cauchy deformation tensor and the incompressibility condition.

# Arguments
- `obj::ViscousIncompressible`: The viscous model
- `Se_::Function`: Elastic 2nd Piola-Kirchhoff stress (function of C)    
- `∂Se_∂Ce_::Function`: Derivatives of elastic 2nd Piola-Kirchhoff stress (function of C)  
- `F`: Deformation gradient
- `Ce_trial`: Elastic right Green-Cauchy at intermediate statep
- `Ce`: Elastic right Green-Cauchy deformation tensor
- `λα`: incompressibility constraint (Lagrange multiplier)

# Return
- `Ce`
- `λα`
"""
function return_mapping_algorithm!(obj::ViscousIncompressible,
                            Se::Function, ∂Se∂Ce::Function,
                            C, Ce_trial, Ce, λα)
  γα = obj.τ / (obj.τ + obj.Δt[])
  Se_trial = Se(Ce_trial)
  res, ∂res = JacobianReturnMapping(γα, Ce, Se(Ce), Se_trial, ∂Se∂Ce(Ce), C, λα)
  maxiter = 20
  tol = 1e-6
  for i in 1:maxiter
    #---------- Update -----------#
    local Δu
    try
      Δu = -∂res \ res[:]
    catch e
      if e isa LinearAlgebra.SingularException
        error("Singular jacobian in return mapping algorithm (singular value at pos $(e.info), iteration $i)")
      else
        rethrow()
      end
    end
    Ce += TensorValue{3,3}(Tuple(Δu[1:end-1]))  # TODO: Check reconstruction of TensorValue. ERROR: MethodError: no method matching (TensorValue{3, 3})(::Vector{Float64})
    λα += Δu[end]
    #---- Residual and jacobian ---------#
    res, ∂res = JacobianReturnMapping(γα, Ce, Se(Ce), Se_trial, ∂Se∂Ce(Ce), C, λα)
    #---- Monitor convergence ---------#
    if norm(res) < tol
      break
    end
  end
  return Ce, λα
end


"""
Residual of the return mapping algorithm and 
its Jacobian with respect to {Ce,λα} for 
incompressible case

# Arguments

# Return
- `res`
- `∂res`
"""
function JacobianReturnMapping(γα, Ce, Se, Se_trial, ∂Se∂Ce, C, λα)
  Ge = cof(Ce)
  #--------------------------------
  # Residual
  #--------------------------------
  res1 = Se - γα * Se_trial - (1-γα) * λα * Ge
  res2 = det(Ce) - det(C)
  #--------------------------------
  # Derivatives of residual
  #--------------------------------
  ∂res1_∂Ce = ∂Se∂Ce - (1-γα) * λα * ×ᵢ⁴(Ce)
  ∂res1_∂λα = -(1-γα) * Ge
  ∂res2_∂Ce = Ge
  res = [get_array(res1)[:]; res2]
  ∂res = MMatrix{10,10}(zeros(10, 10))  # TODO: It'd be nice to use hvcat: ∂res = [∂res1_Ce ∂res1_∂λα; ∂res2_∂Ce 0.0]
  ∂res[1:9, 1:9] = flat_smatrix(∂res1_∂Ce)
  ∂res[1:9, 10] = get_array(∂res1_∂λα)[:]
  ∂res[10, 1:9] = (get_array(∂res2_∂Ce)[:])'
  return res, ∂res
end


"""
  ViscousPiola(Se::Function, Ce::SMatrix, invUv::SMatrix, F::SMatrix)::SMatrix

Viscous 1st Piola-Kirchhoff stress

# Arguments
- `Se` Elastic Piola (function of C)
- `Ce` Elastic right Green-Cauchy deformation tensor
- `invUv` Inverse of viscous strain
- `F` Deformation gradient

# Return
- `Pα::SMatrix`
"""
function ViscousPiola(Se::Function, Ce::TensorValue, invUv::TensorValue, F::TensorValue)
  Sα = invUv' * Se(Ce) * invUv
  F * Sα
end


"""
  ∂Ce_∂C(::ViscousIncompressible, γα, ∂Se_∂Ce_, invUvn, Ce, Ce_trial, λα, F)

Tangent operator of Ce for the incompressible case

# Arguments
- `::ViscousIncompressible` The viscous model
- `γα`: Characteristic time τα / (τα + Δt)
- `∂Se∂Ce_`: Function of C
- ...

# Return
- `∂Ce∂C`
"""
function ∂Ce_∂C(::ViscousIncompressible, γα, ∂Se∂Ce_, invUvn, Ce, Ce_trial, λα, F)
  C = F' * F
  G = cof(C)
  Ge = cof(Ce)
  ∂Se∂Ce = ∂Se∂Ce_(Ce)
  ∂Se∂Ce_trial = ∂Se∂Ce_(Ce_trial)
  ∂Ce_trial_∂C = invUvn ⊗ᵢₖʲˡ invUvn
  #------------------------------------------
  # Derivative of return mapping with respect to Ce and λα
  #------------------------------------------   
  K11 = ∂Se∂Ce - (1-γα) * λα * ×ᵢ⁴(Ce)
  K12 = -(1-γα) * Ge
  K21 = Ge
  #------------------------------------------
  # Derivative of return mapping with respect to C
  #------------------------------------------   
  F1 = (γα * ∂Se∂Ce_trial) ⋅² ∂Ce_trial_∂C
  F2 = G
  #------------------------------------------
  # Derivative of {Ce,λα} with respect to C
  #------------------------------------------   
  K = MMatrix{10,10}(zeros(10, 10))
  K[1:9, 1:9] = flat_smatrix(K11)
  K[1:9, 10] = get_array(K12)[:]
  K[10, 1:9] = get_array(K21)[:]  # There is no need to transpose the vector
  F = [flat_smatrix(F1); (get_array(F2)[:])']
  ∂u∂C = K \ F
  ∂Ce∂C = ∂u∂C[SOneTo(9), SOneTo(9)]  # Static slice (SMatrix), not a Matrix
  return FourthOrderTensorValue(Tuple(∂Ce∂C))
end


"""
Tangent operator of Ce at fixed Uv
"""
function ∂Ce_∂C_Uvfixed(invUv)
  invUv ⊗ᵢₖʲˡ invUv
end


"""
∂Ce∂(Uv^{-1})
"""
function ∂Ce_∂invUv(C, invU)
  invU_C = invU * C
  invU_C ⊗ᵢₖʲˡ I3D + I3D ⊗ᵢₖʲˡ invU_C
end


"""
  ViscousTangentOperator::TensorValue

Tangent operator for the incompressible case

# Arguments
- `obj::ViscousIncompressible`
- `Se_::Function`: Function of C
- `∂Se∂Ce_::Function`: Function of C
- `F::TensorValue`: Deformation tensor
- `Ce_trial`: Right Green-Cauchy deformation tensor at intermediate step
- `Ce`: Right Green-Cauchy deformation tensor at curent step
- `invUv`
- `invUvn`
- `λα`

# Return
- `Cv::FourthOrderTensorValue{3}`: fourth-order tangent
"""
function ViscousTangentOperator(obj::ViscousIncompressible,
                  Se_::Function, ∂Se∂Ce_::Function,
                  F::TensorValue, Ce_trial, Ce, invUv, invUvn, λα)
  # -----------------------------------------
  # Characteristic time
  #------------------------------------------
  γα = obj.τ / (obj.τ + obj.Δt[])
  #------------------------------------------
  # Elastic tensor and derivatives
  #------------------------------------------
  C = Cauchy(F)
  DCe_DC = ∂Ce_∂C(obj, γα, ∂Se∂Ce_, invUvn, Ce, Ce_trial, λα, F)
  DCe_DC_Uvfixed = ∂Ce_∂C_Uvfixed(invUv)
  DCe_DinvUv = ∂Ce_∂invUv(C, invUv)
  DinvUv_DC = FourthOrderTensorValue(Tuple(inv(flat_smatrix(DCe_DinvUv)))) ⋅² (DCe_DC - DCe_DC_Uvfixed)
  DCDF = F' ⊗ᵢₖʲˡ I3D + I3D ⊗ᵢₗʲᵏ F'
  #------------------------------------------
  # 0.5*δC_{Uvfixed}:DSe[ΔC]
  #------------------------------------------
  C1 = 0.5 * DCe_DC_Uvfixed'ᵏˡⁱʲ ⋅² ∂Se∂Ce_(Ce) ⋅² DCe_DC
  #------------------------------------------
  # Se:0.5*(DUv^{-1}[ΔC]*δC*Uv^{-1} + Uv^{-1}*δC*DUv^{-1}[ΔC])
  #------------------------------------------
  invUv_Se = invUv * Se_(Ce)
  C2 = 0.5 * ((invUv_Se ⊗ᵢₘʲᵐᵏˡ DinvUv_DC) +
              (invUv_Se ⋅ DinvUv_DC))
  #------------------------------------------
  # Sv:(D(δC_{Uvfixed})[ΔC])
  #------------------------------------------
  Sv = invUv_Se * invUv
  C3 = I3D ⊗ᵢₖʲˡ Sv
  #------------------------------------------
  # Total Contribution
  #------------------------------------------
  Cv = DCDF'ᵏˡⁱʲ ⋅² (C1 + C2) ⋅² DCDF + C3
  Cv
end


function Energy(obj::ViscousIncompressible,
                Ψe::Function, Se_::Function, ∂Se∂Ce_::Function,
                F::TensorValue, Fn::TensorValue, A::VectorValue)
  Uvn = TensorValue{3,3}(ntuple(i -> A[i], Val(9)))   # static: A[1:9]... is type unstable
  λαn = A[10]
  #------------------------------------------
  # Get kinematics
  #------------------------------------------
  invUvn = inv(Uvn)
  C = Cauchy(F)
  Cn = Cauchy(Fn)
  Ceᵗʳ = ElasticCauchy(C, invUvn)
  Cen  = ElasticCauchy(Cn, invUvn)
  #------------------------------------------
  # Return mapping algorithm
  #------------------------------------------
  Ce, _ = return_mapping_algorithm!(obj, Se_, ∂Se∂Ce_, C, Ceᵗʳ, Cen, λαn)
  #------------------------------------------
  # Elastic energy
  #------------------------------------------
  Ψe(Ce)
end


"""
  First Piola-Kirchhoff for the incompressible case

# Arguments
- `obj::ViscousIncompressible`: The visous model
- `Se_`: Elastic 2nd Piola (function of C)
- `∂Se∂Ce_`: 2nd Piola Derivatives (function of C)
- `F`: Current deformation gradient
- `Fn`: Previous deformation gradient
- `A`: State variables (Uvα and λα)

# Return
- `Pα::Gridap.TensorValues.TensorValue`
"""
function Piola(obj::ViscousIncompressible,
                Se_::Function, ∂Se∂Ce_::Function,
                F::TensorValue, Fn::TensorValue, A::VectorValue)
  Uvn = TensorValue{3,3}(ntuple(i -> A[i], Val(9)))   # static: A[1:9]... is type unstable
  λαn = A[10]
  #------------------------------------------
  # Get kinematics
  #------------------------------------------
  invUvn  = inv(Uvn)
  C = Cauchy(F)
  Cn = Cauchy(Fn)
  Ceᵗʳ = ElasticCauchy(C, invUvn)
  Cen  = ElasticCauchy(Cn, invUvn)
  #------------------------------------------
  # Return mapping algorithm
  #------------------------------------------
  Ce, _ = return_mapping_algorithm!(obj, Se_, ∂Se∂Ce_, C, Ceᵗʳ, Cen, λαn)
  #------------------------------------------
  # Get invUv and Pα
  #------------------------------------------
  _, _, invUv = ViscousStrain(Ce, C)
  Pα = ViscousPiola(Se_, Ce, invUv, F)
  Pα
end


"""
Visco-Elastic model for incompressible case

# Arguments
- `obj::ViscousIncompressible`: The visous model
- `Se_`: Elastic 2nd Piola (function of C)
- `∂Se∂Ce_`: 2nd Piola Derivatives (function of C)
- `∇u_`: Current deformation gradient
- `∇un_`: Previous deformation gradient
- `A`: State variables (Uvα and λα)

# Return
- `Cα::Gridap.TensorValues.TensorValue`
"""
function Tangent(obj::ViscousIncompressible,
                 Se_::Function, ∂Se∂Ce_::Function,
                 F::TensorValue, Fn::TensorValue, A::VectorValue)
  Uvn = TensorValue{3,3}(ntuple(i -> A[i], Val(9)))   # static: A[1:9]... is type unstable
  λαn = A[10]
  #------------------------------------------
  # Get kinematics
  #------------------------------------------
  invUvn  = inv(Uvn)
  C = Cauchy(F)
  Cn = Cauchy(Fn)
  Ceᵗʳ = ElasticCauchy(C, invUvn)
  Cen  = ElasticCauchy(Cn, invUvn)
  #------------------------------------------
  # Return mapping algorithm
  #------------------------------------------
  Ce, λα = return_mapping_algorithm!(obj, Se_, ∂Se∂Ce_, C, Ceᵗʳ, Cen, λαn)
  #------------------------------------------
  # Get invUv and Sα
  #------------------------------------------
  _, _, invUv = ViscousStrain(Ce, C)
  #------------------------------------------
  # Tangent operator
  #------------------------------------------
  Cα = ViscousTangentOperator(obj, Se_, ∂Se∂Ce_, F, Ceᵗʳ, Ce, invUv, invUvn, λα)
  return Cα
end


"""
    Return mapping for the incompressible case

    # Arguments
    - `::ViscousIncompressible`
    - `Se_::Function`: Elastic Piola (function of C)
    - `∂Se∂Ce_::Function`: Piola Derivatives (function of C)
    - `∇u_::TensorValue`
    - `∇un_::TensorValue`
    - `A::VectorValue`: State variables (10-component vector gathering Uvα and λα)

    # Return
    - `::bool`: indicates whether the state variables should be updated
    - `::VectorValue`: State variables at new time step
"""
function ReturnMapping(obj::ViscousIncompressible,
                       Se_::Function, ∂Se∂Ce_::Function,
                       F::TensorValue, Fn::TensorValue, A::VectorValue)
  Uvn = TensorValue{3,3}(ntuple(i -> A[i], Val(9)))   # static: A[1:9]... is type unstable
  λαn = A[10]
  #------------------------------------------
  # Get kinematics
  #------------------------------------------
  invUvn  = inv(Uvn)
  C = Cauchy(F)
  Cn = Cauchy(Fn)
  Ceᵗʳ = ElasticCauchy(C, invUvn)
  Cen  = ElasticCauchy(Cn, invUvn)
  #------------------------------------------
  # Return mapping algorithm
  #------------------------------------------
  Ce, λα = return_mapping_algorithm!(obj, Se_, ∂Se∂Ce_, C, Ceᵗʳ, Cen, λαn)
  #------------------------------------------
  # Get Uv and λα
  #------------------------------------------
  _, Uv, _ = ViscousStrain(Ce, C)
  VectorValue(Uv..., λα)
end


function ViscousDissipation(obj::ViscousIncompressible,
                       Se_::Function, ∂Se∂Ce_::Function,
                       F::TensorValue, Fn::TensorValue, A::VectorValue)
  Uvn = TensorValue{3,3}(ntuple(i -> A[i], Val(9)))   # static: A[1:9]... is type unstable
  λαn = A[10]
  #------------------------------------------
  # Get kinematics
  #------------------------------------------
  invUvn  = inv(Uvn)
  C = Cauchy(F)
  Cn = Cauchy(Fn)
  Ceᵗʳ = ElasticCauchy(C, invUvn)
  Cen  = ElasticCauchy(Cn, invUvn)
  #------------------------------------------
  # Return mapping algorithm
  #------------------------------------------
  Ce, λα = return_mapping_algorithm!(obj, Se_, ∂Se∂Ce_, C, Ceᵗʳ, Cen, λαn)
  #------------------------------------------
  # Dissipation
  #------------------------------------------
  τ = obj.τ
  Se = Se_(Ce)
  Ge = cof(Ce)
  ∂Se∂Ce = ∂Se∂Ce_(Ce)
  α = 1.e3abs(tr(flat_tensor(∂Se∂Ce)))  # Ensure invertibility of the elasticity tensor.
  invCCe = FourthOrderTensorValue(Tuple(inv(flat_smatrix(2*∂Se∂Ce + α*Ge⊗Ge))))
  ∂Se = -1/τ * (Se - λα*Ge)
  Dvis = -Se ⊙ (invCCe ⋅² ∂Se)
  Dvis
end
