#*******************************************************************************
#    					 Constraints between dofs (hanging nodes)
#*******************************************************************************

# The drivers solve on the full space: the dofs on hanging edges (slaves) are ordinary free dofs, tied to their
# masters by x[s] = Σ w x[m] + Σ w g (g: Dirichlet values). With C the matrix of the constraints (identity on the
# other dofs), the system solved is the condensed one, Cᵀ A C and Cᵀ r, assembled into the full-size matrix: the slave
# rows and columns hold only a diagonal, so the solve gives zero at the slaves and the drivers fill them afterwards.
# The state `x` of a model satisfies the constraints whenever it is read (fill_slaves! after every change).

"""
    Condensation

The constraints of a model in the numbering of its free dofs, fields one after the other: slave `k` is the free dof
`slaves[k]` of field `field[k]`, its free masters and weights are `fmasters`, `fweights` in `fptrs[k]:fptrs[k+1]-1`
and its Dirichlet masters (indices into the Dirichlet values of the field) and weights `dmasters`, `dweights` in
`dptrs[k]:dptrs[k+1]-1`. The slaves of field `f` are `franges[f]`. `slave_of[i]` is the index `k` of the free dof
`i` as a slave, 0 when it is not one. `scale` holds the diagonal of the slave rows per field of the last condensed
matrix.
"""
struct Condensation
  slaves::Vector{Int32}
  slave_of::Vector{Int32}
  field::Vector{Int32}
  franges::Vector{UnitRange{Int}}
  fptrs::Vector{Int32}
  fmasters::Vector{Int32}
  fweights::Vector{Float64}
  dptrs::Vector{Int32}
  dmasters::Vector{Int32}
  dweights::Vector{Float64}
  scale::Vector{Float64}
end

field_spaces(U::MultiFieldFESpace) = Tuple(U.spaces)
field_spaces(U) = (U,)

_constraint_entries(c::AbstractVector, n) = _constraint_entries(Tuple(c), n)
_constraint_entries(c::Tuple, n) = length(c) == n ? c : throw(ArgumentError(
  "HyperFEM: `constraints` has $(length(c)) entries for a space of $n fields (one per field, `nothing` for none)"))
_constraint_entries(c, n) = n == 1 ? (c,) : throw(ArgumentError(
  "HyperFEM: a multi-field space of $n fields takes a tuple of constraints, one per field (`nothing` for none); " *
  "`hanging_constraints(forest, V)` with the multi-field `V` gives it"))

_constraint_list(c::Union{Tuple,AbstractVector}) = c
_constraint_list(c) = (c,)

# The constraints of the space V: given (an object with `slaves`), or a function of the space, as
# `hanging_constraints(forest)` (for a space built inside, such as the one of an L2Projector)
constraints_on(::Nothing, V) = nothing
function constraints_on(c, V)
  hasproperty(c, :slaves) && return c
  applicable(c, V) || throw(ArgumentError("HyperFEM: `constraints` takes the constraints of one single-field space " *
    "(`hanging_constraints(forest, V)`) or `hanging_constraints(forest)`; got $(typeof(c))"))
  c(V)
end

_is_empty_constraint(::Nothing) = true
_is_empty_constraint(c) = isempty(c.slaves)

"""
    Condensation(constraints, U, V) -> Condensation

The constraints `constraints` (an object with `slaves`, `masters` and `weights`, as `hanging_constraints` gives, or a
tuple with one per field, `nothing` for a field without) in the numbering of the free dofs of `U`. Checks that the
slaves are free dofs in increasing order, that the masters are in range and are not slaves, and that the weights are
real (`ArgumentError` otherwise).
"""
function Condensation(constraints, U, V)
  if U isa MultiFieldFESpace
    style = Gridap.MultiField.MultiFieldStyle(U)
    style isa Gridap.MultiField.ConsecutiveMultiFieldStyle || throw(ArgumentError(
      "HyperFEM: constraints between dofs need the consecutive numbering of the multi-field space " *
      "(not $(typeof(style)))"))
  end
  Us = field_spaces(U)
  cs = _constraint_entries(constraints, length(Us))
  n = num_free_dofs(U)
  n == num_free_dofs(V) || throw(ArgumentError(
    "HyperFEM: constraints need trial and test spaces with the same free dofs ($n and $(num_free_dofs(V)))"))
  slaves, field, slave_of = Int32[], Int32[], zeros(Int32, n)
  franges = UnitRange{Int}[]
  fptrs, fmasters, fweights = Int32[1], Int32[], Float64[]
  dptrs, dmasters, dweights = Int32[1], Int32[], Float64[]
  offset = 0
  for (f, c) in enumerate(cs)
    start = length(slaves) + 1
    nf, nd = num_free_dofs(Us[f]), num_dirichlet_dofs(Us[f])
    if !_is_empty_constraint(c)
      length(c.masters) == length(c.weights) == length(c.slaves) || throw(ArgumentError(
        "HyperFEM: constraints of field $f: `slaves`, `masters` and `weights` have different lengths"))
      previous = 0
      for (k, s) in enumerate(c.slaves)
        1 <= s <= nf || throw(ArgumentError("HyperFEM: constraints of field $f: slave $s is not a free dof (1:$nf)"))
        s > previous || throw(ArgumentError("HyperFEM: constraints of field $f: the slaves must be increasing"))
        previous = s
        ms, ws = c.masters[k], c.weights[k]
        length(ms) == length(ws) || throw(ArgumentError(
          "HyperFEM: constraints of field $f: slave $s has $(length(ms)) masters and $(length(ws)) weights"))
        push!(slaves, offset + s)
        push!(field, f)
        slave_of[offset+s] = length(slaves)
        for (m, w) in zip(ms, ws)
          w isa Real && isfinite(w) || throw(ArgumentError(
            "HyperFEM: constraints of field $f: weights must be real and finite (got $w)"))
          if m > 0
            m <= nf || throw(ArgumentError("HyperFEM: constraints of field $f: master $m out of range (1:$nf)"))
            push!(fmasters, offset + m)
            push!(fweights, w)
          elseif m < 0
            -m <= nd || throw(ArgumentError("HyperFEM: constraints of field $f: Dirichlet master $m out of range"))
            push!(dmasters, -m)
            push!(dweights, w)
          else
            throw(ArgumentError("HyperFEM: constraints of field $f: master 0 of slave $s"))
          end
        end
        push!(fptrs, length(fmasters) + 1)
        push!(dptrs, length(dmasters) + 1)
      end
    end
    push!(franges, start:length(slaves))
    offset += nf
  end
  for m in fmasters
    slave_of[m] == 0 || throw(ArgumentError(
      "HyperFEM: constraints: the master $m is itself a slave (chains of constraints are not supported)"))
  end
  Condensation(slaves, slave_of, field, franges, fptrs, fmasters, fweights, dptrs, dmasters, dweights,
        zeros(length(Us)))
end

"""
    constrained(backend, constraints, U, V) -> backend

The backend of a model with `constraints` (see `Condensation`): `backend` itself when there are none
(`nothing`, or every entry empty), otherwise a `ConstrainedBackend` around it.
"""
constrained(backend::AbstractBackend, ::Nothing, U, V) = backend
function constrained(backend::AbstractBackend, constraints, U, V)
  all(_is_empty_constraint, _constraint_list(constraints)) && return backend
  ConstrainedBackend(backend, constraints, Condensation(constraints, U, V))
end

#*******************************************************************************
#    					 Algebra
#*******************************************************************************

"""
    fill_slaves!(x, backend, U; homogeneous = false) -> x

Sets the slaves of the free values `x` of `U` to the interpolation of their masters: x[s] = Σ w x[m] + Σ w g, with
the Dirichlet values `g` of `U` (left out when `homogeneous`, for an increment). Does nothing for a backend without
constraints.
"""
fill_slaves!(x, ::AbstractBackend, U; homogeneous::Bool=false) = x
fill_slaves!(x, b::ConstrainedBackend, U; homogeneous::Bool=false) = fill_slaves!(x, b.condensation, U; homogeneous)

function fill_slaves!(x::AbstractVector, c::Condensation, U; homogeneous::Bool=false)
  Us = field_spaces(U)
  for f in eachindex(c.franges)
    isempty(c.franges[f]) && continue
    _fill_field!(x, c, c.franges[f], homogeneous ? nothing : get_dirichlet_dof_values(Us[f]))
  end
  x
end

# With the Dirichlet values `g` given per field (a vector of the history: the velocity with its own Dirichlet values,
# the stage unknown with the values of the unknown, which differ from those of the trial space during a stage)
fill_slaves!(x, ::AbstractBackend, g::AbstractVector{<:AbstractVector{<:Real}}) = x
function fill_slaves!(x, b::ConstrainedBackend, g::AbstractVector{<:AbstractVector{<:Real}})
  c = b.condensation
  for f in eachindex(c.franges)
    isempty(c.franges[f]) || _fill_field!(x, c, c.franges[f], g[f])
  end
  x
end

function _fill_field!(x, c::Condensation, range, g)
  @inbounds for k in range
    v = zero(eltype(x))
    for q in c.fptrs[k]:c.fptrs[k+1]-1
      v += c.fweights[q] * x[c.fmasters[q]]
    end
    if g !== nothing
      for q in c.dptrs[k]:c.dptrs[k+1]-1
        v += c.dweights[q] * g[c.dmasters[q]]
      end
    end
    x[c.slaves[k]] = v
  end
  x
end

# The largest violation of the constraints by `x`, relative to max(1, ‖x‖∞).
function constraint_violation(x::AbstractVector, c::Condensation, U)
  Us = field_spaces(U)
  worst, at = 0.0, 0
  for f in eachindex(c.franges)
    e, k = _field_violation(x, c, c.franges[f], get_dirichlet_dof_values(Us[f]))
    e > worst && ((worst, at) = (e, k))
  end
  worst / max(1.0, maximum(abs, x; init=0.0)), at
end

function _field_violation(x, c::Condensation, range, g)
  worst, at = 0.0, 0
  @inbounds for k in range
    v = 0.0
    for q in c.fptrs[k]:c.fptrs[k+1]-1
      v += c.fweights[q] * x[c.fmasters[q]]
    end
    for q in c.dptrs[k]:c.dptrs[k+1]-1
      v += c.dweights[q] * g[c.dmasters[q]]
    end
    e = abs(x[c.slaves[k]] - v)
    e > worst && ((worst, at) = (e, k))
  end
  worst, at
end

# The debug check of the state seen by the constrained operator (HYPERFEM_CHECK_CONSTRAINTS=1)
function check_filled(x, c::Condensation, U)
  get(ENV, "HYPERFEM_CHECK_CONSTRAINTS", "") == "1" || return nothing
  e, k = constraint_violation(x, c, U)
  e <= 1e-10 || error("HyperFEM: the state violates the constraint of the slave dof $(c.slaves[k]) (field " *
    "$(c.field[k])) by $e (relative): something changed the state without filling the slaves (fill_slaves!)")
  nothing
end

"Cᵀ b: the entries of the slave rows moved to their masters, zero at the slaves."
function condense_vector!(b::AbstractVector, c::Condensation)
  @inbounds for k in eachindex(c.slaves)
    s = c.slaves[k]
    bs = b[s]
    for q in c.fptrs[k]:c.fptrs[k+1]-1
      b[c.fmasters[q]] += c.fweights[q] * bs
    end
    b[s] = zero(eltype(b))
  end
  b
end

# The constraints as a sparse matrix C (n×n): the identity on the dofs that are not slaves, the free masters on the
# slave rows (the slave columns are empty).
function constraint_matrix(c::Condensation, n)
  I, J, W = Int[], Int[], Float64[]
  for i in 1:n
    k = c.slave_of[i]
    if k == 0
      push!(I, i); push!(J, i); push!(W, 1.0)
    else
      for q in c.fptrs[k]:c.fptrs[k+1]-1
        push!(I, i); push!(J, c.fmasters[q]); push!(W, c.fweights[q])
      end
    end
  end
  sparse(I, J, W, n, n)
end

"""
    constrained_pattern(A, c) -> SparseMatrixCSC

The pattern of `A` enlarged with the entries the condensation writes (master–master pairs coupled through a slave)
and the slave diagonals, zero values: the matrix the lazy backend assembles into and condenses in place.
"""
function constrained_pattern(A::SparseMatrixCSC{Float64}, c::Condensation)
  # the pattern of Cᵀ S C + S (S: the pattern of A with the slave diagonals, C: `constraint_matrix`) without the
  # products: an entry (i, j) of A with a slave i or j adds the pairs of its free masters (or of i, j themselves)
  n = size(A, 1)
  rv, so = rowvals(A), c.slave_of
  I, J = Int[], Int[]
  for j in 1:n, q in nzrange(A, j)
    i = rv[q]
    ki, kj = so[i], so[j]
    (ki == 0 && kj == 0) && continue
    for p in (ki == 0 ? (0:0) : (c.fptrs[ki]:c.fptrs[ki+1]-1)), r in (kj == 0 ? (0:0) : (c.fptrs[kj]:c.fptrs[kj+1]-1))
      push!(I, ki == 0 ? i : Int(c.fmasters[p]))
      push!(J, kj == 0 ? j : Int(c.fmasters[r]))
    end
  end
  for s in c.slaves   # the slave diagonals of S, also where A has no (s, s) (a field without its diagonal block)
    k = so[s]
    push!(I, s)
    push!(J, s)
    for p in c.fptrs[k]:c.fptrs[k+1]-1, r in c.fptrs[k]:c.fptrs[k+1]-1
      push!(I, Int(c.fmasters[p]))
      push!(J, Int(c.fmasters[r]))
    end
  end
  P = SparseMatrixCSC(n, n, copy(A.colptr), copy(A.rowval), ones(nnz(A))) + sparse(I, J, ones(length(I)), n, n)
  SparseMatrixCSC(n, n, P.colptr, P.rowval, zeros(nnz(P)))
end
constrained_pattern(A, c::Condensation) = throw(ArgumentError(
  "HyperFEM: constraints between dofs need a SparseMatrixCSC{Float64} matrix (the assembler gives $(typeof(A)))"))

@inline function _position(A::SparseMatrixCSC, i, j)
  rv = rowvals(A)
  lo, hi = A.colptr[j], A.colptr[j+1] - 1
  p = searchsortedfirst(rv, i, lo, hi, Base.Order.Forward)
  (p <= hi && rv[p] == i) || error("HyperFEM: the matrix has no entry ($i, $j): it was not allocated with the " *
                  "pattern of the constraints (constrained_pattern)")
  p
end

"""
    lift_slaves!(b, A, c, U) -> b

The term of the slaves with Dirichlet masters in an affine system, `b ← b − A x⁰` with x⁰[s] = Σ w g (the Dirichlet
values of `U`) at the slaves and zero elsewhere. Before condensing `A`.
"""
function lift_slaves!(b::AbstractVector, A::SparseMatrixCSC, c::Condensation, U)
  Us = field_spaces(U)
  for f in eachindex(c.franges)
    isempty(c.franges[f]) || _lift_field!(b, A, c, c.franges[f], get_dirichlet_dof_values(Us[f]))
  end
  b
end

function _lift_field!(b, A::SparseMatrixCSC, c::Condensation, range, g)
  rv, nz = rowvals(A), nonzeros(A)
  @inbounds for k in range
    x0 = 0.0
    for q in c.dptrs[k]:c.dptrs[k+1]-1
      x0 += c.dweights[q] * g[c.dmasters[q]]
    end
    iszero(x0) && continue
    for q in nzrange(A, c.slaves[k])
      b[rv[q]] -= nz[q] * x0
    end
  end
  b
end

# Diagonal of the slave rows of field f: the mean of |A[s,s]| over its slaves before condensing; the mean over all the
# slaves for a field whose mean is zero, and 1 when both are.
function slave_scales!(c::Condensation, A::SparseMatrixCSC)
  nz = nonzeros(A)
  total, ntotal = 0.0, 0
  for f in eachindex(c.franges)
    acc = 0.0
    for k in c.franges[f]
      acc += abs(nz[_position(A, c.slaves[k], c.slaves[k])])
    end
    c.scale[f] = isempty(c.franges[f]) ? 0.0 : acc / length(c.franges[f])
    total += acc
    ntotal += length(c.franges[f])
  end
  mean = ntotal > 0 && total > 0 ? total / ntotal : 1.0
  for f in eachindex(c.scale)
    c.scale[f] > 0 || (c.scale[f] = mean)
  end
  c
end

"""
    condense_matrix!(A, c) -> A

Cᵀ A C in place, in a freshly assembled matrix with the pattern of `constrained_pattern` (condensing twice is wrong):
every entry of a slave row or column is
moved to the master pairs with its weights and set to zero; the slave diagonal is then the mean of the slave
diagonals of its field before condensing (`slave_scales!`), so that the solve gives zero at the slaves.
"""
function condense_matrix!(A::SparseMatrixCSC, c::Condensation)
  slave_scales!(c, A)
  rv, nz = rowvals(A), nonzeros(A)
  so = c.slave_of
  @inbounds for j in 1:size(A, 2)
    kj = so[j]
    for q in nzrange(A, j)
      i = rv[q]
      ki = so[i]
      (ki == 0 && kj == 0) && continue
      v = nz[q]
      nz[q] = zero(eltype(nz))
      iszero(v) && continue
      if kj == 0
        for p in c.fptrs[ki]:c.fptrs[ki+1]-1
          nz[_position(A, c.fmasters[p], j)] += c.fweights[p] * v
        end
      elseif ki == 0
        for r in c.fptrs[kj]:c.fptrs[kj+1]-1
          nz[_position(A, i, c.fmasters[r])] += c.fweights[r] * v
        end
      else
        for r in c.fptrs[kj]:c.fptrs[kj+1]-1
          n, wj = c.fmasters[r], c.fweights[r]
          for p in c.fptrs[ki]:c.fptrs[ki+1]-1
            nz[_position(A, c.fmasters[p], n)] += c.fweights[p] * wj * v
          end
        end
      end
    end
  end
  @inbounds for k in eachindex(c.slaves)
    s = c.slaves[k]
    nz[_position(A, s, s)] = c.scale[c.field[k]]
  end
  A
end

#*******************************************************************************
#    					 Skeleton terms
#*******************************************************************************

# Gridap's skeleton does not contain the hanging faces: a jump term on a skeleton whose region is crossed by them
# would silently miss their contribution. A hanging face is inside the region (the cells on both sides of the faces
# of the skeleton) when, for some slave s, the region has a cell with s (the fine side) and a cell that has all the
# masters of s but not s (the coarse side).

# `contributions()` gives the domain contributions of the forms; only called with constraints.
check_skeleton(contributions, ::AbstractBackend, V) = nothing
function check_skeleton(contributions, b::ConstrainedBackend, V)
  for dc in contributions()
    dc isa DomainContribution || continue
    for trian in get_domains(dc)
      D = num_cell_dims(get_background_model(trian))
      glue = Gridap.Geometry.get_glue(trian, Val(D))
      glue isa Gridap.Geometry.SkeletonPair || continue
      region = unique(vcat(glue.plus.tface_to_mface, glue.minus.tface_to_mface))
      hanging_face_inside(b.constraints, V, region) && throw(ArgumentError(
        "HyperFEM: the form integrates on a skeleton (interior faces) of a region crossed by hanging faces. " *
        "Gridap's skeleton does not contain the hanging faces, so their jump terms would be missing; terms " *
        "across hanging faces are not supported yet. Keep the refinement out of the region of that integral."))
    end
  end
  nothing
end

function hanging_face_inside(constraints, V, region)
  Vs = field_spaces(V)
  cs = _constraint_list(constraints)
  any(f -> !_is_empty_constraint(cs[f]) && _hanging_face_inside(cs[f], Vs[f], region), eachindex(cs))
end

function _hanging_face_inside(c, V, region)
  cell_dofs = get_cell_dof_ids(V)
  ns = length(c.slaves)
  index = Dict{Int32,Int}(Int32(s) => k for (k, s) in enumerate(c.slaves))
  by_master = Dict{Int32,Vector{Int}}()          # slaves listed under their first master
  for k in 1:ns
    push!(get!(by_master, Int32(first(c.masters[k])), Int[]), k)
  end
  fine, coarse = falses(ns), falses(ns)
  cache = Gridap.Arrays.array_cache(cell_dofs)
  for cell in region
    dofs = Gridap.Arrays.getindex!(cache, cell_dofs, cell)
    for d in dofs
      k = get(index, Int32(d), 0)
      k != 0 && (fine[k] = true)
      for k in get(by_master, Int32(d), ())
        !(c.slaves[k] in dofs) && all(m -> m in dofs, c.masters[k]) && (coarse[k] = true)
      end
    end
  end
  any(fine .& coarse)
end

#*******************************************************************************
#    					 Operators of the lazy backend
#*******************************************************************************

"""
    ConstrainedOperator(op, condensation, U)

The algebraic operator of the lazy backend with constraints: Gridap's operator `op` on the full space, its residual
condensed (Cᵀ r) and its Jacobian assembled into the enlarged pattern and condensed in place (Cᵀ J C). It evaluates
at `x` as given: the drivers keep the slaves of the state filled, and the Newton fills the slaves of every increment
(`Solvers.fill_increment!`). With `HYPERFEM_CHECK_CONSTRAINTS=1` every residual checks that
`x` satisfies the constraints (with the Dirichlet values of `U`).
"""
struct ConstrainedOperator{O<:NonlinearOperator,S} <: NonlinearOperator
  op::O
  condensation::Condensation
  U::S
end

Algebra.allocate_residual(o::ConstrainedOperator, x::AbstractVector) = allocate_residual(o.op, x)
Algebra.allocate_jacobian(o::ConstrainedOperator, x::AbstractVector) =
  constrained_pattern(allocate_jacobian(o.op, x), o.condensation)
Algebra.zero_initial_guess(o::ConstrainedOperator) = zero_initial_guess(o.op)
function Algebra.residual!(b::AbstractVector, o::ConstrainedOperator, x::AbstractVector)
  check_filled(x, o.condensation, o.U)
  residual!(b, o.op, x)
  condense_vector!(b, o.condensation)
end
function Algebra.jacobian!(A::AbstractMatrix, o::ConstrainedOperator, x::AbstractVector)
  jacobian!(A, o.op, x)
  condense_matrix!(A, o.condensation)
end

Solvers.fill_increment!(o::ConstrainedOperator, dx) = fill_slaves!(dx, o.condensation, o.U; homogeneous=true)

const LazyConstrained = ConstrainedBackend{LazyBackend}

# The functionals read the state, which the drivers keep filled: those of the backend that assembles.
energy_function(b::ConstrainedBackend, e, U, store) = energy_function(b.backend, e, U, store)
injectivity_function(b::ConstrainedBackend, inj, U, V, store) = injectivity_function(b.backend, inj, U, V, store)

assembler(b::ConstrainedBackend, ::Nothing, U, V) = assembler(b.backend, nothing, U, V)
assembler(b::ConstrainedBackend, assem, U, V) = assembler(b.backend, assem, U, V)

build_operator(b::LazyConstrained, res, jac, U, V, assem, previous) =
  ConstrainedOperator(build_operator(b.backend, res, jac, U, V, assem, nothing), b.condensation, U)

function dirichlet_projection!(b::LazyConstrained, A, rhs, res, jac, uh, ∆U, V, assem, previous)
  dirichlet_projection!(b.backend, A, rhs, res, jac, uh, ∆U, V, assem, nothing)
  lift_slaves!(rhs, A, b.condensation, ∆U)
  condense_vector!(rhs, b.condensation)
  condense_matrix!(A, b.condensation)
  nothing
end

function allocate_linear_system(b::LazyConstrained, bf, lf, U, V, assem)
  K, rhs, _ = allocate_linear_system(b.backend, bf, lf, U, V, assem)
  constrained_pattern(K, b.condensation), rhs, nothing
end

function linear_system!(b::LazyConstrained, K, rhs, bf, lf, U, V, assem, op)
  linear_system!(b.backend, K, rhs, bf, lf, U, V, assem, nothing)
  if lf !== nothing
    lift_slaves!(rhs, K, b.condensation, U)
    condense_vector!(rhs, b.condensation)
  end
  condense_matrix!(K, b.condensation)
  nothing
end

function linear_system(b::LazyConstrained, bf, lf, U, V, assem)
  K, rhs, _ = allocate_linear_system(b, bf, lf, U, V, assem)
  linear_system!(b, K, rhs, bf, lf, U, V, assem, nothing)
  K, rhs, nothing
end

function load_vector!(b::LazyConstrained, rhs, lf, U, V, assem, op)
  load_vector!(b.backend, rhs, lf, U, V, assem, nothing)
  condense_vector!(rhs, b.condensation)
  nothing
end

# The Newton that fills the constrained dofs of every increment
check_constrained_solver(::AbstractBackend, nls) = nothing
check_constrained_solver(::ConstrainedBackend, ::NewtonRaphson) = nothing
check_constrained_solver(::ConstrainedBackend, nls) = throw(ArgumentError(
  "HyperFEM: constraints between dofs need HyperFEM's NewtonRaphson (it fills the constrained dofs of every " *
  "increment); got $(typeof(nls))"))

# The mass and damping matrices of the transient driver (rule 4): the slave diagonal zero, so that M w reads the
# masters of w only (Cᵀ M C w); its values before are written into `d` (the slave diagonal of the stage tangent)
zero_slave_diagonal!(d::Vector{Float64}, M, ::AbstractBackend) = (empty!(d); d)
function zero_slave_diagonal!(d::Vector{Float64}, M::SparseMatrixCSC, b::ConstrainedBackend)
  c = b.condensation
  resize!(d, length(c.slaves))
  nz = nonzeros(M)
  for (k, s) in enumerate(c.slaves)
    p = _position(M, s, s)
    d[k] = nz[p]
    nz[p] = zero(eltype(nz))
  end
  d
end

zero_slave_diagonal!(d::Vector{Float64}, M, ::ConstrainedBackend) = throw(ArgumentError(
  "HyperFEM: constraints between dofs need a SparseMatrixCSC mass matrix (got $(typeof(M)))"))

# Positions of the slave diagonals in the stored entries of `A` (none without constraints)
slave_positions(A, ::AbstractBackend) = Int[]
slave_positions(A::SparseMatrixCSC, b::ConstrainedBackend) = [_position(A, s, s) for s in b.condensation.slaves]
slave_positions(A, ::ConstrainedBackend) = throw(ArgumentError(
  "HyperFEM: constraints between dofs need a SparseMatrixCSC tangent (got $(typeof(A)))"))

# The divisor of an explicit stage with a lumped mass: the lumped mass itself, 1 at the slaves (their masses are
# zero; the condensed residual is zero there and the slaves are filled after the stage)
lumped_divisor(m::Vector{Float64}, ::AbstractBackend) = m
function lumped_divisor(m::Vector{Float64}, b::ConstrainedBackend)
  d = copy(m)
  d[b.condensation.slaves] .= 1.0
  d
end

# Rows without a time derivative: the slaves (their value follows the masters)
exclude_slaves!(mask, ::AbstractBackend) = mask
exclude_slaves!(mask, b::ConstrainedBackend) = (mask[b.condensation.slaves] .= false; mask)

# What does not take constraints yet
no_constraints(::AbstractBackend, what) = nothing
no_constraints(::ConstrainedBackend, what) = throw(ArgumentError(
  "HyperFEM: $what does not support constraints between dofs (hanging nodes) yet"))
