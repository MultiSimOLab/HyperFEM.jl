"""
    MeshChange

Relation between the active mesh before and after [`adapt_mesh!`](@ref). Each new cell is equal to, a descendant of
or the parent of old cells, and each relation carries the affine map from the reference of the finer cell to that of
the coarser one: the change is all that `Transfer(U_old, U_new, change)` needs. `isempty(change)` is `true` when the
mesh did not change.
"""
struct MeshChange{D}
  old_cells::Table{Int32,Vector{Int32},Vector{Int32}} # per new cell, the old cells it comes from
  level_change::Vector{Int8}                          # new level - old level: 0 equal, > 0 child, < 0 parent
  map_of::Vector{Int16}                               # per entry of old_cells.data: its map in `maps`
  maps::Vector{ReferenceMap{D}}                       # finer reference -> coarser reference; maps[1] is the identity
end

"The affine map from the finer to the coarser reference cell of the relation `entry` (an index of `old_cells.data`)."
reference_map(change::MeshChange, entry::Integer) = change.maps[change.map_of[entry]]
num_old_cells(change::MeshChange) = Int(maximum(change.old_cells.data; init=Int32(0)))

Base.isempty(change::MeshChange) = all(iszero, change.level_change)

function Base.show(io::IO, change::MeshChange)
  ncells = length(change.level_change)
  nchanged = count(!iszero, change.level_change)
  print(io, "MeshChange: ", ncells, " cells, ", nchanged, " changed")
end

identity_change(forest, ncells) =
  MeshChange(Table(collect(Int32(1):Int32(ncells)), collect(Int32(1):Int32(ncells + 1))), zeros(Int8, ncells),
             ones(Int16, ncells), reference_maps(forest.rule, forest.shape))

# `old_cell_of_node`: active cell of each node before the change; a merged parent holds -(its first child).
function MeshChange(forest::MeshForest, old_cell_of_node::Vector{Int32})
  (; nodes, active) = forest
  nchildren = num_children(forest.rule, forest.shape)
  old_cell(node) = node <= length(old_cell_of_node) ? old_cell_of_node[node] : Int32(0)
  ptrs, data, map_of = Int32[1], Int32[], Int16[]
  level_change = zeros(Int8, length(active.cells))
  for (cell, node) in enumerate(active.cells)
    ancestor = node
    while old_cell(ancestor) == 0
      ancestor = nodes.parent[ancestor]
      level_change[cell] += Int8(1)
    end
    level_change[cell] <= 1 || error("MeshChange: more than one level in one change is not supported")
    old = old_cell(ancestor)
    first_map = 2 + nchildren * (split_variant(nodes, ancestor) - 1)   # of the children (1: the identity)
    if old > 0
      push!(data, old)
      push!(map_of, level_change[cell] == 0 ? 1 : first_map + node - nodes.first_child[ancestor])
    else
      level_change[cell] = Int8(-1)
      append!(data, (old_cell_of_node[child] for child in -old:-old+nchildren-1))
      append!(map_of, first_map:first_map+nchildren-1)
    end
    push!(ptrs, length(data) + 1)
  end
  MeshChange(Table(data, ptrs), level_change, map_of, reference_maps(forest.rule, forest.shape))
end
