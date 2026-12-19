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

# The new cells must be the images of their old cells: a few vertices are compared (a change of another adaptation, or
# spaces of other meshes, give an error here and not wrong values).
function _check_change(change, trian_old, trian_new)
  xo, xn = get_cell_coordinates(trian_old), get_cell_coordinates(trian_new)
  mo, mn = Gridap.Geometry.get_cell_map(trian_old), Gridap.Geometry.get_cell_map(trian_new)
  ξ = Gridap.ReferenceFEs.get_vertex_coordinates(first(Gridap.Geometry.get_polytopes(trian_new)))
  ptrs, data, lcs = change.old_cells.ptrs, change.old_cells.data, change.level_change
  ncells = length(lcs)
  for cell in unique((1, (ncells + 1) ÷ 2, ncells)), q in ptrs[cell]:ptrs[cell+1]-1
    m, old = reference_map(change, q), data[q]
    fine, coarse, xfine = lcs[cell] >= 0 ? (cell, old, xn) : (old, cell, xo)
    images = evaluate(lcs[cell] >= 0 ? mo[coarse] : mn[coarse], map(m, ξ))
    scale = maximum(norm, xfine[fine])
    all(k -> norm(images[k] - xfine[fine][k]) <= 1e-10 * max(scale, 1.0), eachindex(ξ)) || throw(ArgumentError(
      "HyperFEM: Transfer: the MeshChange does not relate the meshes of the two spaces (new cell $cell)"))
  end
end

function _location_from_change(U_old::SingleFieldFESpace, U_new::SingleFieldFESpace, change::MeshChange)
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
  if any(<(0), change.level_change)
    db = Gridap.Arrays.testitem(Gridap.CellData.get_data(get_fe_dof_basis(V_old)))
    MA.is_discontinuous(V_old, db) && throw(ArgumentError(
      "HyperFEM: Transfer: a discontinuous field cannot be transferred to coarsened cells yet"))
  end
  _check_change(change, trian_old, trian_new)
  polytope = first(Gridap.Geometry.get_polytopes(trian_new))
  tables, valid = _weight_tables(V_old, nodes_new, ldof_old, change.maps, polytope)
  _assemble_location(V_old, V_new, change, tables, valid, ldof_new, ldof_old, ncomp)
end

# Every free dof of the new space takes one row: from the relation (new cell, old cell) whose table row has the fewest
# nonzeros (a unit row, an exact copy, wins; ties: the first cell). Columns in the [free; Dirichlet] numbering of the
# old space.
function _assemble_location(V_old, V_new, change, tables, valid, ldof_new, ldof_old, ncomp)
  nmaps = length(change.maps)
  rownnz = [[count(!iszero, view(t, n, :)) for n in axes(t, 1)] for t in tables]
  nf, nfo, ndo = num_free_dofs(V_new), num_free_dofs(V_old), num_dirichlet_dofs(V_old)
  ids_new, ids_old = get_cell_dof_ids(V_new), get_cell_dof_ids(V_old)
  cn, co = Gridap.Arrays.array_cache(ids_new), Gridap.Arrays.array_cache(ids_old)
  best = fill(typemax(Int32), nf)
  entry, table, node, comp = zeros(Int32, nf), zeros(Int16, nf), zeros(Int16, nf), zeros(Int8, nf)
  ptrs, lcs = change.old_cells.ptrs, change.level_change
  for cell in eachindex(lcs)
    idn = Gridap.Arrays.getindex!(cn, ids_new, cell)
    for q in ptrs[cell]:ptrs[cell+1]-1
      t = (lcs[cell] >= 0 ? 0 : nmaps) + change.map_of[q]
      _rows_of_cell!(best, entry, table, node, comp, idn, ldof_new, valid[t], rownnz[t], q, t, ncomp)
    end
  end
  all(<(typemax(Int32)), best) || error("HyperFEM: Transfer: a new dof is not reached by the MeshChange")
  column(g) = Int32(g > 0 ? g : nfo - g)
  data = change.old_cells.data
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

function _rows_of_cell!(best, entry, table, node, comp, idn, ldof_new, valid, rownnz, q, t, ncomp)
  @inbounds for n in eachindex(valid)
    valid[n] || continue
    for c in 1:ncomp
      g = idn[ldof_new[n, c]]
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

"One transfer per field of a multi-field space, applied on the ranges of free dofs of each field."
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

function transfer!(y::AbstractVector, T::MultiFieldTransfer, x_free::AbstractVector, x_dirichlet)
  for (f, Tf) in enumerate(T.fields)
    transfer!(view(y, T.target_ranges[f]), Tf, view(x_free, T.source_ranges[f]), x_dirichlet[f])
  end
  y
end

"""
    transfer!(y, T, x_old, U_old)

`transfer!(y, T, x_free, x_dirichlet)` with the Dirichlet values of the space `U_old` (of every field, for a
multi-field transfer).
"""
transfer!(y::AbstractVector, T::Transfer, x::AbstractVector, U_old::SingleFieldFESpace) =
  transfer!(y, T, x, get_dirichlet_dof_values(U_old))
transfer!(y::AbstractVector, T::MultiFieldTransfer, x::AbstractVector, U_old::MultiFieldFESpace) =
  transfer!(y, T, x, map(get_dirichlet_dof_values, U_old.spaces))
