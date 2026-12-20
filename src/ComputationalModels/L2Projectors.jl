# Reusable L2 projection onto a continuous Lagrangian space: the mass (or its lumped weights) is assembled once and
# every projection only assembles the right-hand side b = ∫ Nᵢ x dΩ, with the backend of the projector.

"""
    L2Projector(dΩ; order=1, mass=:lumped, backend=:lazy, constraints=nothing)

Projector of fields given at the integration points of `dΩ` (stresses, internal variables, any `CellField`) onto
the continuous Lagrangian space of order `order` over the triangulation of `dΩ`. It is built once; each projection
([`L2_projection`](@ref), [`L2_projection!`](@ref)) only assembles `bᵢ = ∫ Nᵢ x dΩ`, with `backend` (`:lazy` or
`:compiled`, as in the drivers).

- `mass = :lumped` (default): the value at a node is the average of `x` weighted by its shape function,
  `bᵢ / ∫ Nᵢ dΩ`. It stays within the range of `x` (no overshoot where `x` jumps, e.g. between materials) and
  solves nothing, but it smooths the nodes of the boundary towards the interior. Only for `order = 1`.
- `mass = :consistent`: the L2 projection, `M a = b` with the scalar mass `M` factorised once (and integrated
  exactly). Valid for any order and exact for the fields of the space when `dΩ` integrates `Nᵢ x` exactly (degree
  `2order` on simplices), but it overshoots where `x` jumps.

Scalar, vector and tensor fields share the scalar mass. The space has no Dirichlet conditions. With
`backend = :compiled` the right-hand side is a compiled kernel (`using HyperFEMKernels`). `x` may hold internal
variables (`CellState`, `KernelState`), provided `dΩ` is the measure of the state. On a mesh with hanging nodes,
`constraints = hanging_constraints(forest)` makes the projected field continuous (the projection on the conforming space).

```julia
proj = L2Projector(dΩ)                          # once
σh = L2_projection(σ ∘ (F∘∇(uh)'), proj)       # each step
```
"""
struct L2Projector{B<:AbstractBackend,S,M,C}
  dΩ::Measure
  order::Int
  space::S               # scalar continuous space of the nodes
  mass::Symbol
  M::M                   # lumped weights (Vector) or factorisation of the consistent mass
  backend::B
  caches::Dict{Type,Any}
  condensation::C        # constraints of the hanging nodes on the scalar space, or nothing
end

function L2Projector(dΩ::Measure; order::Int=1, mass::Symbol=:lumped, backend=:lazy, constraints=nothing)
  order ≥ 1 || throw(ArgumentError("HyperFEM: L2Projector: the order must be at least 1 (got $order)"))
  mass in (:lumped, :consistent) ||
    throw(ArgumentError("HyperFEM: L2Projector: mass must be :lumped or :consistent (got :$mass)"))
  mass === :lumped && order > 1 &&
    throw(ArgumentError("HyperFEM: L2Projector: the lumped mass is only valid for order 1 (some of its weights " *
                        "are not positive for order $order); use mass = :consistent"))
  Ω = _get_triangulation(dΩ)
  Vs = FESpace(Ω, ReferenceFE(lagrangian, Float64, order); conformity=:H1)
  c = constraints_on(constraints, Vs)
  cnd = c === nothing || _is_empty_constraint(c) ? nothing : Condensation(c, Vs, Vs)
  if mass === :lumped
    M = assemble_vector(v -> ∫(v)dΩ, Vs)
    # the conforming space: the weights of the slaves moved to their masters (Cᵀ m); 1 at the slaves, filled after
    cnd === nothing || (condense_vector!(M, cnd); M[cnd.slaves] .= 1.0)
  else
    A = assemble_matrix((u, v) -> ∫(u * v)Measure(Ω, 2order), Vs, Vs)   # exact quadrature
    cnd === nothing || (A = condense_matrix!(_with_pattern(A, constrained_pattern(A, cnd)), cnd))
    M = cholesky(Symmetric(A))
  end
  L2Projector(dΩ, order, Vs, mass, M, as_backend(backend), Dict{Type,Any}(), cnd)
end

# the values of A in the (larger) pattern of K
function _with_pattern(A::SparseMatrixCSC, K::SparseMatrixCSC)
  rv, nz = rowvals(A), nonzeros(A)
  for j in 1:size(A, 2), q in nzrange(A, j)
    nonzeros(K)[_position(K, rv[q], j)] += nz[q]
  end
  K
end

"""
    L2_projection(x, P::L2Projector) -> FEFunction

Projection of `x` with the projector `P` (see [`L2Projector`](@ref)), in a new `FEFunction` of the continuous
space of the type of `x` (scalar, vector or tensor).
"""
function L2_projection(x, P::L2Projector)
  x = _as_cellfield(x, P.dΩ)
  _project(P, x, _get_cell_field_type(x, P.dΩ))
end

"""
    L2_projection!(xh, x, P::L2Projector) -> xh

As [`L2_projection`](@ref), writing into the free values of `xh`, a result of `L2_projection(_, P)` for a field of
the same type.
"""
function L2_projection!(xh::FEFunction, x, P::L2Projector)
  x = _as_cellfield(x, P.dΩ)
  c = _l2_cache!(P, _get_cell_field_type(x, P.dΩ))
  get_fe_space(xh) === c.VT ||
    throw(ArgumentError("HyperFEM: L2_projection!: the FE function must be a result of `L2_projection(x, P)` with " *
                        "this projector and a field of the same type"))
  _project!(get_free_dof_values(xh), P, c, x)
  xh
end

function _project(P::L2Projector, x, T::Type)
  c = _l2_cache!(P, T)
  vals = zeros(num_free_dofs(c.VT))
  _project!(vals, P, c, x)
  FEFunction(c.VT, vals)
end

_as_cellfield(x::CellField, dΩ) = x
_as_cellfield(x::Function, dΩ) = CellField(x, _get_triangulation(dΩ))
_as_cellfield(x::Number, dΩ) = CellField(x, _get_triangulation(dΩ))

# the independent components of x as a vector (the test function of the right-hand side)
_flat(a::Real) = a
_flat(a::T) where {T<:MultiValue} =
  VectorValue(ntuple(i -> Gridap.TensorValues.indep_comp_getindex(a, i), Val(_ncomp(T))))
_ncomp(::Type{T}) where {T} = Gridap.TensorValues.num_indep_components(T)

struct _L2Cache{VT,W}
  VT::VT                  # continuous space of the values (type T)
  W::W                    # space of the test function of the right-hand side (Float64 or VectorValue{n})
  b::Vector{Float64}
  X::Matrix{Float64}      # nodes × components
  Y::Matrix{Float64}      # solution of the consistent mass (X itself with the lumped one)
  nodeW::Vector{Int}; compW::Vector{Int}
  nodeT::Vector{Int}; compT::Vector{Int}
  rhs::Base.RefValue{Any} # cache of the backend (assembler or compiled operator)
end

function _l2_cache!(P::L2Projector, T::Type)
  get!(P.caches, T) do
    Ω = _get_triangulation(P.dΩ)
    n = _ncomp(T)
    S = n == 1 ? Float64 : VectorValue{n,Float64}
    if T === Float64                     # the scalar space of the projector itself
      N = num_free_dofs(P.space)
      X = zeros(N, 1)
      return _L2Cache(P.space, P.space, zeros(N), X, P.mass === :lumped ? X : zeros(N, 1), collect(1:N), ones(Int, N),
                      collect(1:N), ones(Int, N), Ref{Any}(nothing))
    end
    VT = FESpace(Ω, ReferenceFE(lagrangian, T, P.order); conformity=:H1)
    W = T === S ? VT : FESpace(Ω, ReferenceFE(lagrangian, S, P.order); conformity=:H1)
    nodeW, compW = _node_and_comp(W, S, P.space, P.order, n)
    nodeT, compT = W === VT || _same_dofs(get_cell_dof_ids(W), get_cell_dof_ids(VT)) ? (nodeW, compW) :
                   _node_and_comp(VT, T, P.space, P.order, n)
    X = zeros(num_free_dofs(P.space), n)
    _L2Cache(VT, W, zeros(num_free_dofs(W)), X, P.mass === :lumped ? X : similar(X), nodeW, compW, nodeT, compT,
             Ref{Any}(nothing))
  end
end

# node (dof of the scalar space) and component of each dof of V
function _node_and_comp(V, ::Type{T}, Vs, order, n) where {T}
  Ω = get_triangulation(V)
  polys = map(Gridap.ReferenceFEs.get_polytope, Gridap.Geometry.get_reffes(Ω))
  n2d = [map(_ints, Gridap.ReferenceFEs.get_node_and_comp_to_dof(Gridap.ReferenceFEs.LagrangianRefFE(T, p, order)))
         for p in polys]
  _fill_node_and_comp(n2d, Gridap.Geometry.get_cell_type(Ω), get_cell_dof_ids(V), get_cell_dof_ids(Vs),
                      num_free_dofs(V), n)
end

function _fill_node_and_comp(n2d, ctype, idsV, idsS, ndofs, n)
  cV, cS = Gridap.Arrays.array_cache(idsV), Gridap.Arrays.array_cache(idsS)
  node = zeros(Int, ndofs); comp = zeros(Int, ndofs)
  for k in eachindex(ctype)
    dV, dS = Gridap.Arrays.getindex!(cV, idsV, k), Gridap.Arrays.getindex!(cS, idsS, k)
    for (j, dofs) in enumerate(n2d[ctype[k]]), c in 1:n
      g = dV[dofs[c]]
      node[g] = dS[j]; comp[g] = c
    end
  end
  node, comp
end

# the dofs of two spaces of n components are numbered alike (same layout of nodes and components)
_same_dofs(a::Gridap.Arrays.Table, b::Gridap.Arrays.Table) = a.ptrs == b.ptrs && a.data == b.data
_same_dofs(a, b) = false

_ints(d::Integer) = (d,)
_ints(d::MultiValue) = d.data

function _project!(vals, P::L2Projector, c::_L2Cache, x)
  lf = v -> ∫(v ⊙ (_flat ∘ x))P.dΩ
  c.rhs[] = projection_rhs!(P.backend, c.b, lf, c.W, c.rhs[])
  X = c.X
  for g in eachindex(c.b)
    X[c.nodeW[g], c.compW[g]] = c.b[g]
  end
  cnd = P.condensation
  cnd === nothing || foreach(j -> condense_vector!(view(X, :, j), cnd), axes(X, 2))
  if P.mass === :lumped
    X ./= P.M
  else
    ldiv!(c.Y, P.M, X)
  end
  Y = c.Y
  cnd === nothing || foreach(j -> _fill_field!(view(Y, :, j), cnd, eachindex(cnd.slaves), nothing), axes(Y, 2))
  for g in eachindex(vals)
    vals[g] = Y[c.nodeT[g], c.compT[g]]
  end
  vals
end

"""
    projection_rhs!(backend, b, lf, W, previous) -> cache

Right-hand side `b = lf(v)` of an [`L2Projector`](@ref) over the test space `W`. `previous` is the cache returned by
the previous call (or `nothing`).
"""
function projection_rhs!(::LazyBackend, b, lf, W, previous)
  assem = previous === nothing ? SparseMatrixAssembler(W, W) : previous
  assemble_vector!(lf, b, assem, W)
  assem
end
projection_rhs!(b::AbstractBackend, args...) = Backends.not_available(b, "the L2 projection")
