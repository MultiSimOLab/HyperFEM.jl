# Data of the forest, in flat arrays. Internal ids (tree nodes, tree vertices) depend on the history because freed
# slots are reused; what is visible outside (the active mesh) depends only on the set of leaves.

struct TreeNodes{NV}
  parent::Vector{Int32}              # 0: root (base cell); -1: free slot
  first_child::Vector{Int32}         # 0: leaf; siblings are contiguous
  level::Vector{Int8}
  vertices::Vector{NTuple{NV,Int32}} # tree vertices, in Gridap's local order
  free_families::Vector{Int32}       # freed blocks of siblings, reused by later splits
  num_roots::Int                     # the roots are nodes 1:num_roots, in the order of the base mesh
  root_variant::Vector{Int8}         # variant of `child_points` that splits each root
end

split_variant(nodes::TreeNodes, node) = node <= nodes.num_roots ? nodes.root_variant[node] : Int8(1)

struct TreeVertices{P,K}
  coordinates::Vector{P}
  owners::Vector{Int32}              # number of split nodes that have the vertex as a new point
  lookup::Dict{K,Int32}              # key of the parents -> created vertex
  free::Vector{Int32}
  num_base::Int                      # vertices 1:num_base are those of the base mesh and are never freed
end

# The current cut of the tree, rebuilt after every change.
struct ActiveMesh
  cells::Vector{Int32}               # active cell -> node (leaves depth-first by root)
  cell_of_node::Vector{Int32}        # node -> active cell (0 if not a leaf)
  vertex_level::Vector{Int8}         # highest level of the leaves that have the vertex (-1: unused)
  vertex_number::Vector{Int32}       # tree vertex -> active vertex (0: unused)
end

# Labels of the base mesh: entity of every local face (vertices, edges, cell, in Gridap's local order) of each base
# cell, and a copy of the tags. Faces of the active mesh inherit the entity of the base face they lie on.
struct BaseLabels
  face_entity::Matrix{Int32}              # local face x base cell
  tag_to_entities::Vector{Vector{Int32}}
  tag_to_name::Vector{String}
end

function BaseLabels(model::DiscreteModel)
  topology, labels = get_grid_topology(model), get_face_labeling(model)
  D = num_cell_dims(model)
  polytope = only(get_polytopes(topology))
  nfaces = [num_faces(polytope, d) for d in 0:D]
  face_entity = Matrix{Int32}(undef, sum(nfaces), num_cells(model))
  offset = 0
  for d in 0:D
    cell_faces, entity = get_faces(topology, D, d), get_face_entity(labels, d)
    for cell in 1:num_cells(model), (k, face) in enumerate(cell_faces[cell])
      face_entity[offset+k, cell] = entity[face]
    end
    offset += nfaces[d+1]
  end
  BaseLabels(face_entity, deepcopy(labels.tag_to_entities), copy(labels.tag_to_name))
end

# Without a model: every face in entity 1 and no tags.
BaseLabels(shape::CellShape, ncells) =
  BaseLabels(ones(Int32, num_faces(cell_polytope(shape)), ncells), Vector{Int32}[], String[])

"""
    MeshForest(model::DiscreteModel; rule = RedRefinement())

Refinement forest over a base mesh of triangles, quadrilaterals, tetrahedra or hexahedra (one cell type, first-order
geometry, no periodic faces). Each base cell is the root of a tree; the active mesh is the set of leaves, numbered
depth-first by root, and keeps the labels of the base mesh. Change it with [`adapt_mesh!`](@ref);
[`discrete_model`](@ref) gives its Gridap model and [`cell_level`](@ref) the level of each active cell.
"""
struct MeshForest{R<:ForestRule,S<:CellShape,NV,P,K}
  rule::R
  shape::S
  nodes::TreeNodes{NV}
  vertices::TreeVertices{P,K}
  active::ActiveMesh
  labels::BaseLabels
end

function MeshForest(rule::ForestRule, shape::CellShape, coordinates::AbstractVector{P},
                    cell_vertices::AbstractVector{NTuple{NV,Int32}},
                    labels::BaseLabels=BaseLabels(shape, length(cell_vertices))) where {P,NV}
  ncells, nvertices = length(cell_vertices), length(coordinates)
  root_variant = [choose_variant(rule, shape, map(v -> coordinates[v], corners)) for corners in cell_vertices]
  nodes = TreeNodes{NV}(zeros(Int32, ncells), zeros(Int32, ncells), zeros(Int8, ncells), collect(cell_vertices),
                        Int32[], ncells, root_variant)
  K = point_key_type(rule, shape)
  vertices = TreeVertices{P,K}(collect(coordinates), zeros(Int32, nvertices), Dict{K,Int32}(), Int32[], nvertices)
  forest = MeshForest(rule, shape, nodes, vertices, ActiveMesh(Int32[], Int32[], Int8[], Int32[]), labels)
  update_active!(forest)
end

function MeshForest(model::DiscreteModel; rule::ForestRule=RedRefinement())
  grid, topology = get_grid(model), get_grid_topology(model)
  polytopes = get_polytopes(topology)
  length(polytopes) == 1 || throw(ArgumentError("MeshForest: the base mesh must have a single cell type"))
  all(reffe -> get_order(reffe) == 1, get_reffes(grid)) ||
    throw(ArgumentError("MeshForest: the base mesh must have first-order geometry"))
  num_nodes(grid) == num_vertices(topology) ||
    throw(ArgumentError("MeshForest: the base mesh must not have periodic faces"))
  shape = cell_shape(only(polytopes))
  cell_to_vertices = get_faces(topology, num_cell_dims(model), 0)
  nvertices = length(get_vertex_coordinates(only(polytopes)))
  cell_vertices = table_to_tuples(cell_to_vertices, Val(nvertices))
  MeshForest(rule, shape, get_vertex_coordinates(topology), cell_vertices, BaseLabels(model))
end

function table_to_tuples(table::Table, ::Val{NV}) where NV
  data, ptrs = table.data, table.ptrs
  [ntuple(i -> Int32(data[ptrs[cell]+i-1]), Val(NV)) for cell in 1:length(ptrs)-1]
end

is_leaf(nodes::TreeNodes, node) = nodes.first_child[node] == 0 && nodes.parent[node] >= 0
num_active_cells(forest::MeshForest) = length(forest.active.cells)
Gridap.Geometry.num_cells(forest::MeshForest) = num_active_cells(forest)

"""
    cell_level(forest::MeshForest) -> Vector{Int8}

Refinement level of each active cell (0 for a base cell), in the numbering of the active mesh.
"""
cell_level(forest::MeshForest) = forest.nodes.level[forest.active.cells]

# Active mesh: connectivity and vertex coordinates, in the canonical numbering (base vertices keep their number,
# created vertices are numbered by first appearance in the depth-first traversal).
active_cell_vertices(forest::MeshForest) =
  [map(v -> forest.active.vertex_number[v], forest.nodes.vertices[node]) for node in forest.active.cells]

function active_vertex_coordinates(forest::MeshForest)
  number = forest.active.vertex_number
  coordinates = similar(forest.vertices.coordinates, maximum(number))
  for vertex in eachindex(number)
    number[vertex] > 0 && (coordinates[number[vertex]] = forest.vertices.coordinates[vertex])
  end
  coordinates
end

function update_active!(forest::MeshForest)
  (; nodes, vertices, active) = forest
  (; cells, cell_of_node, vertex_level, vertex_number) = active
  empty!(cells)
  resize!(cell_of_node, length(nodes.parent)); fill!(cell_of_node, 0)
  resize!(vertex_level, length(vertices.coordinates)); fill!(vertex_level, -1)
  resize!(vertex_number, length(vertices.coordinates)); fill!(vertex_number, 0)
  vertex_number[1:vertices.num_base] .= 1:vertices.num_base
  nvertices = vertices.num_base
  nchildren = num_children(forest.rule, forest.shape)
  stack = Int32[]
  for root in 1:nodes.num_roots
    push!(stack, root)
    while !isempty(stack)
      node = pop!(stack)
      first_child = nodes.first_child[node]
      if first_child != 0
        append!(stack, first_child+nchildren-1:-1:first_child)
        continue
      end
      push!(cells, node)
      cell_of_node[node] = length(cells)
      for vertex in nodes.vertices[node]
        vertex_level[vertex] = max(vertex_level[vertex], nodes.level[node])
        vertex_number[vertex] == 0 && (vertex_number[vertex] = (nvertices += 1))
      end
    end
  end
  forest
end

function Base.show(io::IO, forest::MeshForest)
  levels = cell_level(forest)
  print(io, "MeshForest(", nameof(typeof(forest.shape)), ", ", nameof(typeof(forest.rule)), "): ",
        length(levels), " active cells, levels ", extrema(levels))
end
