# Splitting, merging, 2:1 balance and the public `adapt_mesh!`.

function acquire_vertex!(forest::MeshForest, key::PointKey)
  vertices, vertex_level = forest.vertices, forest.active.vertex_level
  vertex = get(vertices.lookup, key, Int32(0))
  if vertex == 0
    x = mean_coordinates(vertices.coordinates, key)
    if isempty(vertices.free)
      push!(vertices.coordinates, x)
      push!(vertices.owners, 0)
      push!(vertex_level, -1)
      vertex = Int32(length(vertices.coordinates))
    else
      vertex = pop!(vertices.free)
      vertices.coordinates[vertex] = x
    end
    vertices.lookup[key] = vertex
  end
  vertices.owners[vertex] += 1
  vertex
end

function release_vertex!(forest::MeshForest, key::PointKey)
  vertices = forest.vertices
  vertex = vertices.lookup[key]
  vertices.owners[vertex] -= 1
  if vertices.owners[vertex] == 0
    delete!(vertices.lookup, key)
    push!(vertices.free, vertex)
    forest.active.vertex_level[vertex] = -1
  end
  nothing
end

function allocate_family!(nodes::TreeNodes, nchildren)
  isempty(nodes.free_families) || return pop!(nodes.free_families)
  first = Int32(length(nodes.parent) + 1)
  n = length(nodes.parent) + nchildren
  resize!(nodes.parent, n)
  resize!(nodes.first_child, n)
  resize!(nodes.level, n)
  resize!(nodes.vertices, n)
  first
end

function split!(forest::MeshForest, node)
  (; rule, shape, nodes) = forest
  vertex_level = forest.active.vertex_level
  nodes.level[node] < typemax(Int8) || error("MeshForest: maximum refinement level $(typemax(Int8)) reached")
  corners, level = nodes.vertices[node], nodes.level[node] + Int8(1)
  created = map(point -> acquire_vertex!(forest, point_key(corners, point)), new_points(rule, shape))
  points = (corners..., created...)
  first = allocate_family!(nodes, num_children(rule, shape))
  for (i, child_vertices) in enumerate(child_points(rule, shape))
    child = first + i - 1
    nodes.parent[child], nodes.first_child[child], nodes.level[child] = node, 0, level
    nodes.vertices[child] = map(k -> points[k], child_vertices)
    for vertex in nodes.vertices[child]
      vertex_level[vertex] = max(vertex_level[vertex], level)
    end
  end
  nodes.first_child[node] = first
  nothing
end

function merge!(forest::MeshForest, node)
  (; rule, shape, nodes) = forest
  first = nodes.first_child[node]
  for point in new_points(rule, shape)
    release_vertex!(forest, point_key(nodes.vertices[node], point))
  end
  for child in first:first+num_children(rule, shape)-1
    nodes.parent[child] = -1
  end
  push!(nodes.free_families, first)
  nodes.first_child[node] = 0
  forest.active.cell_of_node[node] = -first   # read by MeshChange: the family the parent comes from
  nothing
end

# A leaf of level l breaks the 2:1 balance if a leaf of level >= l+2 touches it (by an edge or a vertex). It is
# enough to look at its vertices and at the new points of its boundary that exist.
function is_unbalanced(forest::MeshForest, node)
  (; rule, shape, nodes, vertices) = forest
  vertex_level = forest.active.vertex_level
  corners, limit = nodes.vertices[node], nodes.level[node] + 2
  any(vertex -> vertex_level[vertex] >= limit, corners) && return true
  for point in new_points(rule, shape)
    vertex = get(vertices.lookup, point_key(corners, point), Int32(0))
    vertex != 0 && vertex_level[vertex] >= limit && return true
  end
  false
end

# Sweeps over the nodes until none changes; a sweep also visits the nodes created in it. Each leaf is split at most
# once, so the result (the smallest balanced refinement) does not depend on the order of the marks.
function balance!(forest::MeshForest)
  nodes = forest.nodes
  changed = true
  while changed
    changed = false
    node = 1
    while node <= length(nodes.parent)
      if is_leaf(nodes, node) && is_unbalanced(forest, node)
        split!(forest, node)
        changed = true
      end
      node += 1
    end
  end
  forest
end

const KEEP, COARSEN, REFINE = Int8(0), Int8(1), Int8(2)

function cell_marks(forest::MeshForest, refine, coarsen)
  marks = fill(KEEP, num_active_cells(forest))
  marks[coarsen] .= COARSEN
  marks[refine] .= REFINE
  marks
end

# Families whose children are all leaves marked for coarsening and whose parent, as a leaf, would keep the balance.
# Decided on the mesh before any merge, so the result does not depend on the order.
function mergeable_families(forest::MeshForest, marks)
  (; nodes, active) = forest
  nchildren = num_children(forest.rule, forest.shape)
  families = Int32[]
  for (cell, node) in enumerate(active.cells)
    parent = nodes.parent[node]
    (marks[cell] == COARSEN && parent > 0 && nodes.first_child[parent] == node) || continue
    all(child -> is_leaf(nodes, child) && marks[active.cell_of_node[child]] == COARSEN, node:node+nchildren-1) ||
      continue
    is_unbalanced(forest, parent) || push!(families, parent)
  end
  families
end

"""
    adapt_mesh!(forest::MeshForest; refine = Int32[], coarsen = Int32[]) -> MeshChange

Refine the active cells in `refine` and coarsen those in `coarsen` (any index of a vector of active cells: integers,
a range, `:` or a `Bool` mask). Refining wins over coarsening; a family is coarsened only if all its children are
marked; one level per call, never below the base mesh. The 2:1 balance is kept by refining or not coarsening.
"""
function adapt_mesh!(forest::MeshForest; refine=Int32[], coarsen=Int32[])
  marks = cell_marks(forest, refine, coarsen)
  ncells = num_active_cells(forest)
  any(==(REFINE), marks) || any(==(COARSEN), marks) || return identity_change(ncells)
  for (cell, node) in enumerate(copy(forest.active.cells))   # first split, then merge: no slot is reused
    marks[cell] == REFINE && split!(forest, node)              # within a call, so old ids stay valid
  end
  any(==(REFINE), marks) && balance!(forest)
  families = mergeable_families(forest, marks)
  if isempty(families) && !any(==(REFINE), marks)
    return identity_change(ncells)
  end
  foreach(parent -> merge!(forest, parent), families)
  old_cell_of_node = copy(forest.active.cell_of_node)
  update_active!(forest)
  MeshChange(forest, old_cell_of_node)
end
