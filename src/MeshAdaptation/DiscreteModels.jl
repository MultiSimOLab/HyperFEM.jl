# Gridap model of the active mesh, with the labels of the base mesh.

"""
    discrete_model(forest::MeshForest) -> UnstructuredDiscreteModel

Gridap model of the active mesh: cell `i` is active cell `i`, and faces inherit the entity of the base face they lie
on, with the tags of the base model. The type does not change with the mesh. Build it again after
[`adapt_mesh!`](@ref). The mesh has hanging nodes: use [`hanging_constraints`](@ref) for continuous spaces, and
select the boundary by tag. On a hanging interface the coarse face (an edge in 2D) and the fine ones on it each
have one cell: they are in `Boundary(model)` without tags, not in `SkeletonTriangulation(model)`, and an interior tag
counts that stretch twice when integrated. Tags are those of the base model when the forest was created: add tags
there first.
"""
function discrete_model(forest::MeshForest{R,S,NV}) where {R,S,NV}
  connectivity, cell_root, vertex_masks = active_connectivity(forest)
  coordinates = active_vertex_coordinates(forest)
  ncells = length(cell_root)
  cells = Table(connectivity, collect(Int32(1):Int32(NV):Int32(NV * ncells + 1)))
  cell_types = fill(Int8(1), ncells)
  polytope = cell_polytope(forest.shape)
  grid = UnstructuredGrid(coordinates, cells, [cell_reffe(forest.shape)], cell_types, NonOriented())
  topology = UnstructuredGridTopology(coordinates, cells, cell_types, [polytope], NonOriented())
  labels = active_labels(forest.labels, topology, polytope, cell_root, vertex_masks)
  UnstructuredDiscreteModel(grid, topology, labels)
end

# Depth-first traversal in the order of `update_active!`, carrying for each vertex of a node a mask of the local
# vertices of its base cell whose mean it is (the mask of a new point is the union of those of its parents).
function active_connectivity(forest::MeshForest{R,S,NV}) where {R,S,NV}
  (; rule, shape, nodes, active) = forest
  ncells = num_active_cells(forest)
  connectivity = Vector{Int32}(undef, NV * ncells)
  cell_root = Vector{Int32}(undef, ncells)
  vertex_masks = Vector{NTuple{NV,UInt8}}(undef, ncells)
  nchildren = num_children(rule, shape)
  stack = Tuple{Int32,NTuple{NV,UInt8}}[]
  cell = 0
  for root in 1:nodes.num_roots
    push!(stack, (Int32(root), ntuple(i -> UInt8(1) << (i - 1), Val(NV))))
    while !isempty(stack)
      node, masks = pop!(stack)
      first_child = nodes.first_child[node]
      if first_child != 0
        points = (masks..., map(point -> point_mask(masks, point), new_points(rule, shape))...)
        children = child_points(rule, shape, split_variant(nodes, node))
        for i in nchildren:-1:1
          push!(stack, (Int32(first_child + i - 1), map(k -> points[k], children[i])))
        end
        continue
      end
      cell += 1
      cell_root[cell], vertex_masks[cell] = root, masks
      for (i, vertex) in enumerate(nodes.vertices[node])
        connectivity[NV*(cell-1)+i] = active.vertex_number[vertex]
      end
    end
  end
  connectivity, cell_root, vertex_masks
end

point_mask(masks, point) = mapreduce(k -> k == 0 ? 0x00 : masks[k], |, point)

# For each mask of local vertices, the smallest local face of the polytope that contains them (faces are listed by
# increasing dimension).
function mask_to_face(polytope)
  faces, nvertices = get_faces(polytope), num_vertices(polytope)
  map(1:2^nvertices-1) do mask
    Int8(findfirst(face -> all(v -> (mask >> (v - 1)) & 1 == 0 || v in face, 1:nvertices), faces))
  end
end

# The faces of one dimension: each takes the entity of the smallest base face that has all its vertices.
function inherit_entities!(face_entity, base, face_of_mask, local_faces, cell_faces, cell_root, vertex_masks)
  cache = array_cache(cell_faces)
  for cell in eachindex(cell_root)
    masks, faces = vertex_masks[cell], getindex!(cache, cell_faces, cell)
    for (k, local_vertices) in enumerate(local_faces)
      mask = mapreduce(i -> masks[i], |, local_vertices)
      face_entity[faces[k]] = base.face_entity[face_of_mask[mask], cell_root[cell]]
    end
  end
  face_entity
end

function active_labels(base::BaseLabels, topology, polytope, cell_root, vertex_masks)
  D = num_cell_dims(polytope)
  labels = FaceLabeling([num_faces(topology, d) for d in 0:D])
  face_of_mask = mask_to_face(polytope)
  for d in 0:D-1
    inherit_entities!(get_face_entity(labels, d), base, face_of_mask, get_faces(polytope, d, 0),
                      get_faces(topology, D, d), cell_root, vertex_masks)
  end
  get_face_entity(labels, D) .= view(base.face_entity, size(base.face_entity, 1), cell_root)
  append!(labels.tag_to_entities, deepcopy(base.tag_to_entities))
  append!(labels.tag_to_name, base.tag_to_name)
  labels
end
