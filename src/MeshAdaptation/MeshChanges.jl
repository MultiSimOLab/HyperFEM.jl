"""
    MeshChange

Relation between the active mesh before and after [`adapt_mesh!`](@ref). Each new cell is equal to, a descendant of
or the parent of old cells. `isempty(change)` is `true` when the mesh did not change.
"""
struct MeshChange
  old_cells::Table{Int32,Vector{Int32},Vector{Int32}} # per new cell, the old cells it comes from
  level_change::Vector{Int8}                          # new level - old level: 0 equal, > 0 child, < 0 parent
end

Base.isempty(change::MeshChange) = all(iszero, change.level_change)

function Base.show(io::IO, change::MeshChange)
  ncells = length(change.level_change)
  nchanged = count(!iszero, change.level_change)
  print(io, "MeshChange: ", ncells, " cells, ", nchanged, " changed")
end

identity_change(ncells) = MeshChange(Table(collect(Int32(1):Int32(ncells)), collect(Int32(1):Int32(ncells + 1))),
                                     zeros(Int8, ncells))

# `old_cell_of_node`: active cell of each node before the change; a merged parent holds -(its first child).
function MeshChange(forest::MeshForest, old_cell_of_node::Vector{Int32})
  (; nodes, active) = forest
  nchildren = num_children(forest.rule, forest.shape)
  old_cell(node) = node <= length(old_cell_of_node) ? old_cell_of_node[node] : Int32(0)
  ptrs, data = Int32[1], Int32[]
  level_change = zeros(Int8, length(active.cells))
  for (cell, node) in enumerate(active.cells)
    ancestor = node
    while old_cell(ancestor) == 0
      ancestor = nodes.parent[ancestor]
      level_change[cell] += Int8(1)
    end
    old = old_cell(ancestor)
    if old > 0
      push!(data, old)
    else
      level_change[cell] = Int8(-1)
      append!(data, (old_cell_of_node[child] for child in -old:-old+nchildren-1))
    end
    push!(ptrs, length(data) + 1)
  end
  MeshChange(Table(data, ptrs), level_change)
end
