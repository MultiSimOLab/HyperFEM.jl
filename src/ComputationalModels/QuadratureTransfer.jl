#*******************************************************************************
#    					 States at quadrature points after an adaptation
#*******************************************************************************
#
# `QuadratureTransfer(dΩ_old, dΩ_new, change)`: every new quadrature point takes the state of the nearest old point
# of the old cell it lies in (nearest in the reference coordinates of the coarser cell of the relation). Built once
# from the `MeshChange`, without point search; applied as a gather `new[i] = old[source[i]]`, so every new value is an
# old value (pointwise constraints of the state survive: det = 1, positivity, history maxima of the cell read).

"""
    QuadratureTransfer(dΩ_old, dΩ_new, change::MeshChange)

Transfer of states at quadrature points (`CellState`, `KernelState`, tuples of them) from the measure before an
adaptation to the measure after it. Each new point takes the state of the nearest old point, in the reference
coordinates of the coarser cell, of the old cell it lies in; ties go to the lowest index, and a point on the boundary
between two children takes the first. Piecewise constant: every new value is an old value. The measures are on all
the cells of their models or on cells selected by tag; their degrees may differ. Apply with `transfer!(new, Q, old)`.
"""
struct QuadratureTransfer{VI<:AbstractVector{<:Integer}}
  source::VI                 # per new point: linear index of the old point in the (points per cell) × cells layout
  old_size::NTuple{2,Int}    # points per cell and cells of the old measure
  new_size::NTuple{2,Int}
end

function QuadratureTransfer(dΩ_old::Measure, dΩ_new::Measure, change::MeshChange)
  old, new = get_cell_points(dΩ_old), get_cell_points(dΩ_new)
  model_old = get_background_model(get_triangulation(old))
  model_new = get_background_model(get_triangulation(new))
  length(change.level_change) == num_cells(model_new) && num_old_cells(change) == num_cells(model_old) ||
    throw(ArgumentError("HyperFEM: QuadratureTransfer: the MeshChange has $(length(change.level_change)) new " *
                        "and $(num_old_cells(change)) old cells; the models of the measures have " *
                        "$(num_cells(model_new)) and $(num_cells(model_old))"))
  _check_change(change, Triangulation(model_old), Triangulation(model_new), "QuadratureTransfer")
  _quadrature_transfer(old, new, change)
end

# Points of a measure: the reference points (the same in every cell) and the cells of the model they are on
function _quadrature_layout(points, what)
  trian = get_triangulation(points)
  model = get_background_model(trian)
  D = num_cell_dims(model)
  num_cell_dims(trian) == D || throw(ArgumentError(
    "HyperFEM: QuadratureTransfer: the $what measure must be on cells of the model (a subdomain), not on faces"))
  ref = points.cell_ref_point
  x = Gridap.Arrays.testitem(ref)
  uniform = (ref isa Gridap.Arrays.CompressedArray && length(ref.values) == 1) || all(==(x), ref)
  uniform || throw(ArgumentError(
    "HyperFEM: QuadratureTransfer: the $what measure has different quadrature points in different cells"))
  (; points=collect(x), cells=Gridap.Geometry.get_glue(trian, Val(D)).tface_to_mface, ncells=num_cells(model))
end

# Unchecked construction from the points of the two measures (a state carries its points: D1 builds it from them)
function _quadrature_transfer(old_points, new_points, change::MeshChange)
  old, new = _quadrature_layout(old_points, "old"), _quadrature_layout(new_points, "new")
  polytope = first(Gridap.Geometry.get_polytopes(get_background_model(get_triangulation(new_points))))
  npo, npn = length(old.points), length(new.points)
  npo * length(old.cells) <= typemax(Int32) ||
    throw(ArgumentError("HyperFEM: QuadratureTransfer: too many old quadrature points for Int32 indices"))
  tables, valid = _nearest_tables(old.points, new.points, change.maps, polytope)
  old_position = zeros(Int32, old.ncells)                    # cell of the old model -> cell of the old measure
  old_position[old.cells] .= 1:length(old.cells)
  source = Vector{Int32}(undef, npn * length(new.cells))
  _fill_sources!(source, change, tables, valid, old_position, new.cells, npo, npn)
  QuadratureTransfer(source, (npo, length(old.cells)), (npn, length(new.cells)))
end

# Per (map, direction): the nearest old point of each new point (in the reference of the coarser cell, ties to the
# lowest index) and whether the new point lies in the old cell of the relation (always, when the new cell is finer).
function _nearest_tables(old_points, new_points, maps, polytope)
  tables, valid = Vector{Int32}[], BitVector[]
  for fine_is_new in (true, false), m in maps
    if fine_is_new
      push!(tables, [_nearest(old_points, m(x)) for x in new_points])
      push!(valid, trues(length(new_points)))
    else
      coarse = map(m, old_points)
      push!(tables, [_nearest(coarse, x) for x in new_points])
      push!(valid, BitVector([_inside(polytope, MA.inverse_map(m, x)) for x in new_points]))
    end
  end
  tables, valid
end

function _nearest(xs, x)
  best = 1
  for i in 2:length(xs)
    norm(xs[i] - x) < norm(xs[best] - x) - 1e-12 && (best = i)
  end
  Int32(best)
end

function _fill_sources!(source, change, tables, valid, old_position, new_cells, npo, npn)
  ptrs, data, lcs, nmaps = change.old_cells.ptrs, change.old_cells.data, change.level_change, length(change.maps)
  i = 0
  for cell in new_cells, q in 1:npn
    i += 1
    found = false
    for e in ptrs[cell]:ptrs[cell+1]-1
      t = (lcs[cell] >= 0 ? 0 : nmaps) + change.map_of[e]
      valid[t][q] || continue
      old = old_position[data[e]]
      old == 0 && throw(ArgumentError("HyperFEM: QuadratureTransfer: cell $cell of the new mesh comes from cell " *
                                      "$(data[e]) of the old mesh, which is not in the old measure"))
      source[i] = tables[t][q] + (old - 1) * npo
      found = true
      break
    end
    found || error("HyperFEM: QuadratureTransfer: a new quadrature point is not in any old cell of its relation")
  end
  source
end

# Application on the two storages: a dense matrix (points × cells) and Gridap's vector of vectors
function _gather_states!(new::Matrix, Q::QuadratureTransfer, old::Matrix)
  new === old && throw(ArgumentError("HyperFEM: transfer!: the old and the new state must be different objects"))
  (size(old), size(new)) == (Q.old_size, Q.new_size) || throw(DimensionMismatch(
    "HyperFEM: transfer!: states of sizes $(size(old)) and $(size(new)) (points × cells), expected $(Q.old_size) " *
    "and $(Q.new_size)"))
  source = Q.source
  @inbounds for i in eachindex(source)
    new[i] = old[source[i]]
  end
  new
end

function _gather_states!(new::Vector{<:Vector}, Q::QuadratureTransfer, old::Vector{<:Vector})
  new === old && throw(ArgumentError("HyperFEM: transfer!: the old and the new state must be different objects"))
  (npo, nco), (npn, ncn) = Q.old_size, Q.new_size
  length(old) == nco && length(new) == ncn && all(v -> length(v) == npo, old) && all(v -> length(v) == npn, new) ||
    throw(DimensionMismatch("HyperFEM: transfer!: the states do not have the points of the QuadratureTransfer"))
  source, i = Q.source, 0
  @inbounds for cell in 1:ncn
    values = new[cell]
    for q in 1:npn
      i += 1
      c, p = divrem(source[i] - 1, npo)
      values[q] = old[c+1][p+1]
    end
  end
  new
end

function _cell_values(s::CellState{T}) where {T}
  v = s.values                                              # an abstract field of Gridap's CellState: read once
  v isa Vector{Vector{T}} ? v : throw(ArgumentError("HyperFEM: transfer!: unsupported CellState storage $(typeof(v))"))
end

"""
    transfer!(new_state, Q::QuadratureTransfer, old_state) -> new_state

Fill `new_state` (built on the new measure, e.g. `CellState(model, dΩ_new)`) with the values of `old_state`. States,
tuples of states (one per viscous branch) and `nothing` are accepted, as `CellState(model, dΩ)` returns them.
"""
function transfer!(new::CellState, Q::QuadratureTransfer, old::CellState)
  _gather_states!(_cell_values(new), Q, _cell_values(old))
  new
end
function transfer!(new::NTuple{N,Any}, Q::QuadratureTransfer, old::NTuple{N,Any}) where {N}
  map((n, o) -> transfer!(n, Q, o), new, old)
  new
end
transfer!(::Nothing, ::QuadratureTransfer, ::Nothing) = nothing
