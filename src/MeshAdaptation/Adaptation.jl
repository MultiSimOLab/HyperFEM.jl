# Splitting, merging, 2:1 balance and the public `adapt_mesh!`.

function acquire_vertex!(forest::MeshForest, key, x)
  vertices, vertex_level = forest.vertices, forest.active.vertex_level
  vertex = get(vertices.lookup, key, Int32(0))
  if vertex == 0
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

function release_vertex!(forest::MeshForest, key)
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
  first_child = Int32(length(nodes.parent) + 1)
  n = length(nodes.parent) + nchildren
  resize!(nodes.parent, n)
  resize!(nodes.first_child, n)
  resize!(nodes.level, n)
  resize!(nodes.vertices, n)
  first_child
end

function split_cell!(forest::MeshForest, node)
  (; rule, shape, nodes) = forest
  vertex_level = forest.active.vertex_level
  corners, level = nodes.vertices[node], nodes.level[node] + Int8(1)
  corner_coordinates = map(v -> forest.vertices.coordinates[v], corners)
  created = map(new_points(rule, shape)) do point
    acquire_vertex!(forest, point_key(corners, point), point_coordinates(corner_coordinates, point))
  end
  points = (corners..., created...)
  first_child = allocate_family!(nodes, num_children(rule, shape))
  for (i, child_vertices) in enumerate(child_points(rule, shape, split_variant(nodes, node)))
    child = first_child + i - 1
    nodes.parent[child], nodes.first_child[child], nodes.level[child] = node, 0, level
    nodes.vertices[child] = map(k -> points[k], child_vertices)
    for vertex in nodes.vertices[child]
      vertex_level[vertex] = max(vertex_level[vertex], level)
    end
  end
  nodes.first_child[node] = first_child
  nothing
end

function merge_family!(forest::MeshForest, node)
  (; rule, shape, nodes) = forest
  first_child = nodes.first_child[node]
  for point in new_points(rule, shape)
    release_vertex!(forest, point_key(nodes.vertices[node], point))
  end
  for child in first_child:first_child+num_children(rule, shape)-1
    nodes.parent[child] = -1
  end
  push!(nodes.free_families, first_child)
  nodes.first_child[node] = 0
  forest.active.cell_of_node[node] = -first_child   # read by MeshChange: the family the parent comes from
  nothing
end

# A leaf of level l breaks the 2:1 balance if a leaf of level >= l+2 touches it (by a face, an edge or a vertex). It is
# enough to look at its vertices and at the new points it would create that already exist. A finer leaf at a new
# point raises the level of all the corners the point is the mean of, so only those points are looked up.
function is_unbalanced(forest::MeshForest, node)
  (; rule, shape, nodes, vertices) = forest
  vertex_level = forest.active.vertex_level
  corners, level = nodes.vertices[node], nodes.level[node]
  limit = level + 2
  any(vertex -> vertex_level[vertex] >= limit, corners) && return true
  any(vertex -> vertex_level[vertex] > level, corners) || return false
  for point in new_points(rule, shape)
    all(k -> k == 0 || vertex_level[corners[k]] > level, point) || continue
    vertex = get(vertices.lookup, point_key(corners, point), Int32(0))
    vertex != 0 && vertex_level[vertex] >= limit && return true
  end
  false
end

# Sweeps over the nodes, from the last to the first, until none changes. Coarse leaves usually have lower ids than
# the fine ones that unbalance them, so a descending sweep handles most cascades in one pass. Each leaf is split at
# most once, so the result (the smallest balanced refinement) does not depend on the order of the marks.
function balance!(forest::MeshForest)
  nodes = forest.nodes
  changed = true
  while changed
    changed = false
    for node in length(nodes.parent):-1:1
      if is_leaf(nodes, node) && is_unbalanced(forest, node)
        split_cell!(forest, node)
        changed = true
      end
    end
  end
  forest
end

const KEEP, COARSEN, REFINE = Int8(0), Int8(1), Int8(2)

function cell_marks(forest::MeshForest, refine, coarsen)
  marks = fill(KEEP, num_active_cells(forest))
  view(marks, coarsen) .= COARSEN
  view(marks, refine) .= REFINE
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

# Leaves can be split up to level typemax(Int8); check the marked ones before changing anything, so that an error
# leaves the forest as it was (the balance only splits leaves at least two levels below an existing one).
function check_max_level(forest::MeshForest, marks)
  levels = forest.nodes.level
  for (cell, node) in enumerate(forest.active.cells)
    marks[cell] == REFINE && levels[node] == typemax(Int8) &&
      throw(ArgumentError("adapt_mesh!: cell $cell is at the maximum level $(typemax(Int8))"))
  end
  nothing
end

"""
    adapt_mesh!(forest::MeshForest; refine = Int32[], coarsen = Int32[]) -> MeshChange

Refine the active cells in `refine` and coarsen those in `coarsen` (any index of a vector of active cells: an integer,
integers, a range, `:` or a `Bool` mask). Refining wins; a family is coarsened only if all its children are marked;
one level per call, never below the base mesh. The 2:1 balance may refine more cells or keep some. The active cells
are renumbered after each call. Levels above about 50 exhaust the `Float64` precision of the coordinates.
"""
function adapt_mesh!(forest::MeshForest; refine=Int32[], coarsen=Int32[])
  marks = cell_marks(forest, refine, coarsen)
  ncells = num_active_cells(forest)
  any_refine = any(==(REFINE), marks)
  any_refine || any(==(COARSEN), marks) || return identity_change(forest, ncells)
  check_max_level(forest, marks)
  for (cell, node) in enumerate(forest.active.cells)   # first split, then merge: no slot is reused within a call,
    marks[cell] == REFINE && split_cell!(forest, node)  # so the old ids stay valid for the MeshChange
  end
  any_refine && balance!(forest)
  families = mergeable_families(forest, marks)
  isempty(families) && !any_refine && return identity_change(forest, ncells)
  foreach(parent -> merge_family!(forest, parent), families)
  old_cell_of_node = copy(forest.active.cell_of_node)
  update_active!(forest)
  MeshChange(forest, old_cell_of_node)
end
