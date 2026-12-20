#*******************************************************************************
#    					 Transfer between the meshes of an adaptation
#*******************************************************************************
#
# `Transfer(U_old, U_new, change)`: the `PointLocation` of a `MeshChange` (MeshAdaptation), filled from the relation
# between old and new cells and its reference maps, without any point search. A row of the location is the old
# shape functions at a new node: exact after refinement (the old function is in the new space); after coarsening of a
# continuous Lagrange field the new nodes are old nodes and the transfer is a gather (nodal interpolation).

using HyperFEM.MeshAdaptation: MeshChange, reference_map, num_old_cells
import HyperFEM.MeshAdaptation as MA

_inside(p, ξ; tol=1e-12) = p == TRI ? (ξ[1] >= -tol && ξ[2] >= -tol && ξ[1] + ξ[2] <= 1 + tol) :
  all(k -> -tol <= ξ[k] <= 1 + tol, eachindex(ξ))

_is_discontinuous(V) = MA.is_discontinuous(V, Gridap.Arrays.testitem(Gridap.CellData.get_data(get_fe_dof_basis(V))))

function _check_transfer_space(V, what)
  V isa UnconstrainedFESpace || throw(ArgumentError(
    "HyperFEM: Transfer from a MeshChange: the $what space must be an UnconstrainedFESpace (got $(typeof(V)))"))
  trian = get_triangulation(V)
  MA.covers_model(trian, get_background_model(trian)) || throw(ArgumentError(
    "HyperFEM: Transfer from a MeshChange: the $what space must be built on all the cells of its model"))
  V
end

# Tables of weights: rows = new nodes, columns = old nodes, one per (map, direction). `fine_is_new`: the new cell is
# the old one or one of its children (the new nodes are mapped into the old cell); otherwise the new cell is the parent
# of the old cell (the new nodes inside that child are mapped back into it; the others are not valid).
function _weight_tables(V_old, nodes_new, ldof_old, maps, polytope)
  tables, valid = Matrix{Float64}[], BitVector[]
  for fine_is_new in (true, false), m in maps
    pts = fine_is_new ? map(m, nodes_new) : [MA.inverse_map(m, x) for x in nodes_new]
    push!(tables, _snap.(_scalar_shapefuns(V_old, pts, ldof_old)))
    push!(valid, fine_is_new ? trues(length(pts)) : BitVector([_inside(polytope, p) for p in pts]))
  end
  tables, valid
end

# The new cells must be the images of their old cells: every vertex of the finer cell of every relation is compared
# with the geometry of the coarser cell at the mapped reference vertex (a change of another adaptation, or spaces of
# other meshes, give an error here and not wrong values). First-order geometry: the coarse cell is the combination of
# its vertices with the first-order shape functions.
function _check_change(change, trian_old, trian_new, caller="Transfer")
  polytope = first(Gridap.Geometry.get_polytopes(trian_new))
  ξ = Gridap.ReferenceFEs.get_vertex_coordinates(polytope)
  shapes = Gridap.ReferenceFEs.get_shapefuns(Gridap.ReferenceFEs.LagrangianRefFE(Float64, polytope, 1))
  weights = [evaluate(shapes, map(m, ξ)) for m in change.maps]          # per map: fine vertex × coarse vertex
  # the coordinates materialised: indexing Gridap's lazy arrays allocates at every cell
  xo, xn = collect(get_cell_coordinates(trian_old)), collect(get_cell_coordinates(trian_new))
  cell = _first_mismatch(change, weights, xo, xn)
  cell == 0 || throw(ArgumentError("HyperFEM: $caller: the MeshChange does not relate the two meshes (new cell " *
                                   "$cell)"))
end

function _first_mismatch(change, weights, xo, xn)
  ptrs, data, lcs = change.old_cells.ptrs, change.old_cells.data, change.level_change
  co, cn = Gridap.Arrays.array_cache(xo), Gridap.Arrays.array_cache(xn)
  for cell in eachindex(lcs), q in ptrs[cell]:ptrs[cell+1]-1
    Xn = Gridap.Arrays.getindex!(cn, xn, cell)
    Xo = Gridap.Arrays.getindex!(co, xo, data[q])
    fine, coarse = lcs[cell] >= 0 ? (Xn, Xo) : (Xo, Xn)
    W = weights[change.map_of[q]]
    scale = maximum(norm, coarse)
    for k in eachindex(fine)
      x = sum(W[k, i] * coarse[i] for i in eachindex(coarse))
      norm(x - fine[k]) <= 1e-10 * max(scale, 1.0) || return cell
    end
  end
  0
end

# `dirichlet`: also the location of the Dirichlet dofs of the new space (a second one, from the same tables)
function _location_from_change(U_old::SingleFieldFESpace, U_new::SingleFieldFESpace, change::MeshChange;
                               dirichlet::Bool=false)
  V_old = _check_transfer_space(_base_space(U_old), "old")
  V_new = _check_transfer_space(_base_space(U_new), "new")
  trian_old, trian_new = get_triangulation(V_old), get_triangulation(V_new)
  length(change.level_change) == num_cells(trian_new) && num_old_cells(change) == num_cells(trian_old) ||
    throw(ArgumentError("HyperFEM: Transfer: the MeshChange has $(length(change.level_change)) new and " *
                        "$(num_old_cells(change)) old cells; the spaces have $(num_cells(trian_new)) and " *
                        "$(num_cells(trian_old))"))
  nodes_new, ldof_new, ncomp = _nodal_layout(V_new, "new")
  nodes_old, ldof_old, ncomp_old = _nodal_layout(V_old, "old")
  ncomp == ncomp_old ||
    throw(ArgumentError("HyperFEM: Transfer: the spaces have $ncomp_old and $ncomp components"))
  discontinuous_old, discontinuous_new = _is_discontinuous(V_old), _is_discontinuous(V_new)
  discontinuous_old == discontinuous_new || throw(ArgumentError(
    "HyperFEM: Transfer: the two spaces must be both continuous or both discontinuous"))
  discontinuous_old && any(<(0), change.level_change) && throw(ArgumentError(
    "HyperFEM: Transfer: a discontinuous field cannot be transferred to coarsened cells yet"))
  _check_change(change, trian_old, trian_new)
  polytope = first(Gridap.Geometry.get_polytopes(trian_new))
  tables, valid = _weight_tables(V_old, nodes_new, ldof_old, change.maps, polytope)
  free = _assemble_location(V_old, V_new, change, tables, valid, ldof_new, ldof_old, ncomp, 1)
  dirichlet || return free
  free, _assemble_location(V_old, V_new, change, tables, valid, ldof_new, ldof_old, ncomp, -1)
end

# Every free dof (`sign = 1`; Dirichlet dof: `sign = -1`) of the new space takes one row: from the relation (new cell,
# old cell) whose table row has the fewest nonzeros (a unit row, an exact copy, wins; ties: the first cell). Columns in
# the [free; Dirichlet] numbering of the old space.
function _assemble_location(V_old, V_new, change, tables, valid, ldof_new, ldof_old, ncomp, sign::Int)
  nmaps = length(change.maps)
  rownnz = [[count(!iszero, view(t, n, :)) for n in axes(t, 1)] for t in tables]
  nf = sign > 0 ? num_free_dofs(V_new) : num_dirichlet_dofs(V_new)
  nfo, ndo = num_free_dofs(V_old), num_dirichlet_dofs(V_old)
  ids_new, ids_old = get_cell_dof_ids(V_new), get_cell_dof_ids(V_old)
  cn = Gridap.Arrays.array_cache(ids_new)
  best = fill(typemax(Int32), nf)
  entry, table, node, comp = zeros(Int32, nf), zeros(Int16, nf), zeros(Int16, nf), zeros(Int8, nf)
  ptrs, lcs = change.old_cells.ptrs, change.level_change
  for cell in eachindex(lcs)
    idn = Gridap.Arrays.getindex!(cn, ids_new, cell)
    for q in ptrs[cell]:ptrs[cell+1]-1
      t = (lcs[cell] >= 0 ? 0 : nmaps) + change.map_of[q]
      _rows_of_cell!(best, entry, table, node, comp, idn, ldof_new, valid[t], rownnz[t], q, t, ncomp, sign)
    end
  end
  all(<(typemax(Int32)), best) || error("HyperFEM: Transfer: a new dof is not reached by the MeshChange")
  sum(Int, best; init=0) < typemax(Int32) || throw(ArgumentError("HyperFEM: Transfer: too many nonzeros for Int32 indices"))
  _write_location(ids_old, change.old_cells.data, tables, ldof_old, best, entry, table, node, comp, nfo, ndo)
end

# The rows of the location (behind a function barrier: the cell dofs of a space are an abstract array)
function _write_location(ids_old, data, tables, ldof_old, best, entry, table, node, comp, nfo, ndo)
  nf = length(best)
  co = Gridap.Arrays.array_cache(ids_old)
  column(g) = Int32(g > 0 ? g : nfo - g)
  if all(==(1), best)
    col = Vector{Int32}(undef, nf)
    for g in 1:nf
      ido = Gridap.Arrays.getindex!(co, ids_old, data[entry[g]])
      m = findfirst(!iszero, view(tables[table[g]], node[g], :))
      col[g] = column(ido[ldof_old[m, comp[g]]])
    end
    return PointLocation(Int32[], col, Float64[], nf, nfo, ndo, nf)
  end
  rowptr = Vector{Int32}(undef, nf + 1)
  rowptr[1] = 1
  for g in 1:nf
    rowptr[g+1] = rowptr[g] + best[g]
  end
  col, val = Vector{Int32}(undef, rowptr[end] - 1), Vector{Float64}(undef, rowptr[end] - 1)
  for g in 1:nf
    ido = Gridap.Arrays.getindex!(co, ids_old, data[entry[g]])
    E, p = tables[table[g]], rowptr[g]
    for m in axes(E, 2)
      w = E[node[g], m]
      iszero(w) && continue
      col[p] = column(ido[ldof_old[m, comp[g]]])
      val[p] = w
      p += 1
    end
  end
  PointLocation(rowptr, col, val, nf, nfo, ndo, count(==(1), best))
end

function _rows_of_cell!(best, entry, table, node, comp, idn, ldof_new, valid, rownnz, q, t, ncomp, sign)
  @inbounds for n in eachindex(valid)
    valid[n] || continue
    for c in 1:ncomp
      g = sign * idn[ldof_new[n, c]]
      (g > 0 && rownnz[n] < best[g]) || continue
      best[g], entry[g], table[g], node[g], comp[g] = rownnz[n], q, t, n, c
    end
  end
end

"""
    Transfer(U_old, U_new, change::MeshChange)

Transfer of a field from the mesh before an adaptation to the mesh after it (`adapt_mesh!`), built from the
relation of their cells, without point search: exact after refinement, nodal interpolation after coarsening. Lagrangian
spaces on all the cells of their models; a multi-field space gives one transfer per field. Apply it with
`transfer!(x_new, T, x_old, U_old)` (or with the Dirichlet values of the old field, per field); the Dirichlet dofs of
`U_new` keep their own values. The old vector must satisfy the hanging-node constraints of its mesh; the result
satisfies those of the new mesh after refinement, not after coarsening (the drivers fill them).
"""
Transfer(U_old::SingleFieldFESpace, U_new::SingleFieldFESpace, change::MeshChange) =
  Transfer(_location_from_change(U_old, U_new, change))

# The transfers of the free dofs and, field by field, of the Dirichlet dofs of the new space, with the ranges of the
# free dofs of each old field: the history of the transient driver (velocities and accelerations, whose Dirichlet
# values are not prescribed values that can be evaluated again)
function _free_and_dirichlet_transfers(U_old::SingleFieldFESpace, U_new::SingleFieldFESpace, change::MeshChange)
  free, dir = _location_from_change(U_old, U_new, change; dirichlet=true)
  Transfer(free), [Transfer(dir)], [1:num_free_dofs(U_old)]
end

"""
One transfer per field of a multi-field space, applied on the ranges of free dofs of each field. It only has
`transfer!(y, T, x_free, x_dirichlet)` (Dirichlet values per field) and `transfer!(y, T, x_old, U_old)`.
"""
struct MultiFieldTransfer{T<:Tuple}
  fields::T
  source_ranges::Vector{UnitRange{Int}}
  target_ranges::Vector{UnitRange{Int}}
end

function _field_ranges(U::MultiFieldFESpace)
  Gridap.MultiField.MultiFieldStyle(U) isa Gridap.MultiField.ConsecutiveMultiFieldStyle || throw(ArgumentError(
    "HyperFEM: Transfer needs the consecutive numbering of a multi-field space"))
  n = cumsum([0; map(num_free_dofs, U.spaces)])
  [n[k]+1:n[k+1] for k in eachindex(U.spaces)]
end

function Transfer(U_old::MultiFieldFESpace, U_new::MultiFieldFESpace, change::MeshChange)
  length(U_old.spaces) == length(U_new.spaces) ||
    throw(ArgumentError("HyperFEM: Transfer: the spaces have $(length(U_old.spaces)) and " *
                        "$(length(U_new.spaces)) fields"))
  fields = Tuple(Transfer(Uo, Un, change) for (Uo, Un) in zip(U_old.spaces, U_new.spaces))
  MultiFieldTransfer(fields, _field_ranges(U_old), _field_ranges(U_new))
end

function _free_and_dirichlet_transfers(U_old::MultiFieldFESpace, U_new::MultiFieldFESpace, change::MeshChange)
  length(U_old.spaces) == length(U_new.spaces) ||
    throw(ArgumentError("HyperFEM: Transfer: the spaces have $(length(U_old.spaces)) and " *
                        "$(length(U_new.spaces)) fields"))
  locs = [_location_from_change(Uo, Un, change; dirichlet=true) for (Uo, Un) in zip(U_old.spaces, U_new.spaces)]
  ranges = _field_ranges(U_old)
  MultiFieldTransfer(Tuple(Transfer(l[1]) for l in locs), ranges, _field_ranges(U_new)), [Transfer(l[2]) for l in locs],
    ranges
end

function _checked_transfer!(y, T::Transfer, xf, xd)
  L = T.location
  (length(y), length(xf), length(xd)) == (L.ntargets, L.nfree, L.ndirichlet) || throw(DimensionMismatch(
    "HyperFEM: transfer!: vectors of lengths $((length(y), length(xf), length(xd))), expected " *
    "$((L.ntargets, L.nfree, L.ndirichlet)) (new free, old free, old Dirichlet)"))
  transfer!(y, T, xf, xd)
end

function transfer!(y::AbstractVector, T::MultiFieldTransfer, x_free::AbstractVector, x_dirichlet)
  for (f, Tf) in enumerate(T.fields)
    _checked_transfer!(view(y, T.target_ranges[f]), Tf, view(x_free, T.source_ranges[f]), x_dirichlet[f])
  end
  y
end

"""
    transfer!(y, T, x_old, U_old)

`transfer!(y, T, x_free, x_dirichlet)` with the Dirichlet values of the space `U_old` (of every field, for a
multi-field transfer).
"""
transfer!(y::AbstractVector, T::Transfer, x::AbstractVector, U_old::SingleFieldFESpace) =
  _checked_transfer!(y, T, x, get_dirichlet_dof_values(U_old))
transfer!(y::AbstractVector, T::MultiFieldTransfer, x::AbstractVector, U_old::MultiFieldFESpace) =
  transfer!(y, T, x, map(get_dirichlet_dof_values, U_old.spaces))
