# Linear constraints of the degrees of freedom on hanging nodes.

"""
    DofConstraints{T}

Linear constraints between the dofs of a space: `x[slaves[k]] = Σⱼ weights[k][j] * x[masters[k][j]]`. `slaves` are
free dofs in increasing order; `masters` follow Gridap's sign convention (negative: Dirichlet dof) and none of them
is a slave. `isempty(c)` when there are no constraints. `hanging_faces` are the pairs (coarse cell, fine cell) on both
sides of a hanging face (an edge in 2D), for the check of the skeleton terms; empty for a discontinuous space.
"""
struct DofConstraints{T}
  slaves::Vector{Int32}
  masters::Table{Int32,Vector{Int32},Vector{Int32}}
  weights::Table{T,Vector{T},Vector{Int32}}      # shares `ptrs` with `masters`
  hanging_faces::Vector{NTuple{2,Int32}}
end

DofConstraints(slaves, masters, weights) = DofConstraints(slaves, masters, weights, NTuple{2,Int32}[])

Base.isempty(c::DofConstraints) = isempty(c.slaves)
Base.show(io::IO, c::DofConstraints) = print(io, "DofConstraints: ", length(c.slaves), " slave dofs")

function DofConstraints(slaves::Vector{Int32}, ptrs::Vector{Int32}, masters::Vector{Int32},
                        weights::Vector{T}, hanging_faces) where T
  order = sortperm(slaves)
  sorted_ptrs, sorted_masters, sorted_weights = Int32[1], Int32[], T[]
  for row in order
    range = ptrs[row]:ptrs[row+1]-1
    append!(sorted_masters, view(masters, range))
    append!(sorted_weights, view(weights, range))
    push!(sorted_ptrs, length(sorted_masters) + 1)
  end
  DofConstraints(slaves[order], Table(sorted_masters, sorted_ptrs), Table(sorted_weights, copy(sorted_ptrs)),
                 hanging_faces)
end

"""
    hanging_constraints(forest::MeshForest, V::SingleFieldFESpace) -> DofConstraints

Constraints that make a continuous Lagrangian space `V` of any order, built on all the cells of
[`discrete_model(forest)`](@ref), conforming: each dof on a hanging face or edge is the interpolation of the dofs of
the coarse one. Dirichlet dofs are not constrained (Dirichlet wins); an error if one of them would depend on a free dof.
Empty, with the same type, on a conforming mesh or a discontinuous space. Other continuous spaces (Raviart-Thomas,
Nédélec) are accepted on a mesh without hanging faces only (an error otherwise).
`FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V)` gives the constrained space.
`hanging_constraints(forest)` is the function `V -> hanging_constraints(forest, V)`, for a space built elsewhere
(the `constraints` of `L2Projector`, `Transfer`, `Coupling`).
"""
function hanging_constraints(forest::MeshForest{R,S,NV}, V::SingleFieldFESpace) where {R,S,NV}
  triangulation = get_triangulation(V)
  model = get_background_model(triangulation)
  covers_model(triangulation, model) && is_active_model(forest, model) ||
    throw(ArgumentError("hanging_constraints: V must be built on all the cells of discrete_model(forest)"))
  dof_basis = testitem(get_data(get_fe_dof_basis(V)))
  rows = (Int32[], Int32[1], Int32[], Float64[])   # slaves, ptrs, masters, weights
  hanging_faces = NTuple{2,Int32}[]
  continuous = !is_discontinuous(V, dof_basis)
  if continuous && !(dof_basis isa LagrangianDofBasis)
    has_hanging_faces(forest) && throw(ArgumentError("hanging_constraints: the mesh has hanging faces and V is not a " *
      "Lagrangian space: the constraints of other spaces (Raviart-Thomas, Nédélec) are not available, and V is not " *
      "conforming without them. Use a mesh without hanging faces (all the cells refined the same number of times)"))
  elseif continuous
    shapes = testitem(get_data(get_fe_basis(V)))
    shapes_cache = return_cache(shapes, first(get_vertex_coordinates(cell_polytope(forest.shape))))
    add_hanging_faces!(rows, hanging_faces, constraint_context(forest, model, V, dof_basis, shapes, shapes_cache))
  end
  check_no_chains(rows[1], rows[3])
  DofConstraints(rows..., unique!(hanging_faces))
end

# hanging_constraints(forest): the constraints of a space given later
struct ForestConstraints{F<:MeshForest}
  forest::F
end
(c::ForestConstraints)(V) = hanging_constraints(c.forest, V)
hanging_constraints(forest::MeshForest) = ForestConstraints(forest)

"""
    hanging_constraints(forest::MeshForest, V::MultiFieldFESpace) -> Tuple

The constraints of every field of `V` (empty for a discontinuous field), in a tuple: the `constraints` of a
multi-field model.
"""
hanging_constraints(forest::MeshForest, V::Gridap.MultiField.MultiFieldFESpace) =
  Tuple(hanging_constraints(forest, Vf) for Vf in V.spaces)

# A leaf has a hanging face (or edge) when one of its new points already exists: the cell on the other side is split.
has_hanging_faces(forest::MeshForest) = any(forest.active.cells) do node
  corners = forest.nodes.vertices[node]
  any(point -> haskey(forest.vertices.lookup, point_key(corners, point)), new_points(forest.rule, forest.shape))
end

# The cells of the triangulation are the cells of the model, in the same order.
function covers_model(triangulation, model)
  glue = get_glue(triangulation, Val(num_cell_dims(model)))
  glue === nothing && return false                              # a triangulation of faces
  cells = glue.tface_to_mface
  length(cells) == num_cells(model) && cells == 1:length(cells)
end

# A discontinuous space has every local dof of every cell as a global dof.
is_discontinuous(V, dof_basis) =
  num_free_dofs(V) + num_dirichlet_dofs(V) == num_cells(get_triangulation(V)) * length(dof_basis) &&
  num_cells(get_triangulation(V)) > 1

# The face of the reference cell that has each node in its interior (the smallest one with every vertex whose
# first-order shape function does not vanish at the node), and the affine coordinates t of the node on it:
# node = ξ[v₀] + Σₖ t[k] (ξ[vₖ] - ξ[v₀]), with v₀…v_d the first d+1 vertices of the face. A node inside the cell is
# never a slave: no coordinates.
function node_positions(nodes, polytope)
  ξ, dims = get_vertex_coordinates(polytope), get_facedims(polytope)
  vertex_shapes = get_shapefuns(LagrangianRefFE(Float64, polytope, 1))
  face_of_mask = mask_to_face(polytope)
  map(nodes) do x
    values = evaluate(vertex_shapes, x)
    face = face_of_mask[sum(i -> abs(values[i]) > 1e-12 ? 1 << (i - 1) : 0, eachindex(values))]
    d = face == num_faces(polytope) ? 0 : dims[face]
    v = get_faces(polytope)[face][1:d+1]                                   # vertices come first in the closure
    axes = [ξ[v[k+1]] - ξ[v[1]] for k in 1:d]
    gram = [a ⋅ b for a in axes, b in axes]
    (; face=Int(face), vertices=v, t=gram \ [a ⋅ (x - ξ[v[1]]) for a in axes])
  end
end

# Local dofs owned by each face of the reference cell, in the order of `get_faces(polytope)`.
function face_own_dofs(dof_basis, polytope, positions)
  own = [Int[] for _ in 1:num_faces(polytope)]
  for (l, node) in enumerate(dof_basis.dof_to_node)
    push!(own[positions[node].face], l)
  end
  own
end

# The space must be built on the model of the current active mesh, not on one of a previous mesh.
function is_active_model(forest::MeshForest, model)
  cell_vertices = get_cell_node_ids(get_grid(model))
  length(cell_vertices) == num_active_cells(forest) || return false
  number = forest.active.vertex_number
  cache = array_cache(cell_vertices)
  for (cell, node) in enumerate(forest.active.cells)
    vertices = getindex!(cache, cell_vertices, cell)
    all(i -> vertices[i] == number[forest.nodes.vertices[node][i]], eachindex(vertices)) || return false
  end
  true
end

# Row of a table without a copy (the dofs of the cells may be a lazy array).
row(table::Table, i) = view(table.data, table.ptrs[i]:table.ptrs[i+1]-1)
row(table, i) = table[i]

# Everything the constraint builder reads, computed once.
struct ConstraintContext{F,D,B,C,E,N,O,T}
  forest::F
  dof_basis::D
  shapes::B
  shapes_cache::C
  cell_dofs::E
  node_positions::N
  own_dofs::O
  topology::T          # per dimension d < D of the faces: cell -> faces, vertex -> faces, face -> vertices and cells
  visited::BitVector   # free dofs, then Dirichlet dofs: a dof has the row of its first visit
end

function constraint_context(forest, model, V, dof_basis, shapes, shapes_cache)
  topology = get_grid_topology(model)
  D = num_cell_dims(model)
  polytope = cell_polytope(forest.shape)
  positions = node_positions(dof_basis.nodes, polytope)
  faces = [(cell_faces=get_faces(topology, D, d), vertex_faces=get_faces(topology, 0, d),
            face_vertices=get_faces(topology, d, 0), face_cells=get_faces(topology, d, D)) for d in 0:D-1]
  own_dofs = face_own_dofs(dof_basis, polytope, positions)
  visited = falses(num_free_dofs(V) + num_dirichlet_dofs(V))
  ConstraintContext(forest, dof_basis, shapes, shapes_cache, get_cell_dof_ids(V), positions, own_dofs, faces, visited)
end

# Behind a function barrier: the fields of `context` are concrete here.
function add_hanging_faces!(rows, hanging_faces, context::ConstraintContext)
  for (cell, node) in enumerate(context.forest.active.cells)
    add_hanging_faces!(rows, hanging_faces, context, cell, node)
  end
  nothing
end

# A face of the leaf (edges, and faces in 3D) is coarse when new points of the leaf on it exist: the other side is
# split. Every active face whose vertices are corners or new points of the coarse one, with at least one new, hangs on
# it: its own dofs are slaves of the dofs of the closure of the coarse face. Edges go first; a dof reached again (from
# another leaf, or from a face that has the edge) keeps its first row.
function add_hanging_faces!(rows, hanging_faces, context, cell, node)
  (; forest, own_dofs, topology) = context
  (; rule, shape, nodes, vertices, active) = forest
  polytope = cell_polytope(shape)
  ξ = get_vertex_coordinates(polytope)
  faces, dims = get_faces(polytope), get_facedims(polytope)
  facet_dim = num_dims(polytope) - 1
  level, corners = nodes.level[node], nodes.vertices[node]
  any(v -> active.vertex_level[v] > level, corners) || return nothing
  coarse_dofs = row(context.cell_dofs, cell)
  for f in length(ξ)+1:length(faces)-1
    face = filter(<=(length(ξ)), faces[f])                     # its vertices; `faces[f]` is its closure
    all(i -> active.vertex_level[corners[i]] > level, face) || continue
    # active vertex => its position in the coarse cell, first the corners of the face and then its new points
    points = [active.vertex_number[corners[i]] => ξ[i] for i in face]
    for point in new_points(rule, shape)
      all(k -> k == 0 || k in face, point) || continue
      vertex = get(vertices.lookup, point_key(corners, point), Int32(0))
      vertex == 0 || push!(points, active.vertex_number[vertex] => point_coordinates(ξ, point))
    end
    length(points) == length(face) && continue
    master_dofs = reduce(vcat, (own_dofs[g] for g in faces[f]))
    for (hanging, _) in view(points, length(face)+1:length(points)), d in 0:dims[f]
      for fine_face in row(topology[d+1].vertex_faces, hanging)
        all(v -> any(p -> first(p) == v, points), row(topology[d+1].face_vertices, fine_face)) || continue
        fine_cell = first(row(topology[d+1].face_cells, fine_face))
        d == facet_dim && push!(hanging_faces, (cell, fine_cell))
        local_face = get_offset(polytope, d) + findfirst(==(fine_face), row(topology[d+1].cell_faces, fine_cell))
        add_slaves!(rows, context, fine_cell, own_dofs[local_face], points, master_dofs, coarse_dofs)
      end
    end
  end
  nothing
end

function add_slaves!(rows, context, fine_cell, slave_dofs, points, master_dofs, coarse_dofs)
  (; dof_basis, shapes, shapes_cache, node_positions, topology, visited) = context
  slaves, ptrs, masters, weights = rows
  fine_vertices = row(topology[1].cell_faces, fine_cell)
  fine_dofs = row(context.cell_dofs, fine_cell)
  position(i) = last(points[findfirst(p -> first(p) == fine_vertices[i], points)])   # of a fine vertex
  for s in slave_dofs
    dof = fine_dofs[s]
    visit = dof > 0 ? dof : length(visited) + 1 + dof
    visited[visit] && continue
    visited[visit] = true
    (; vertices, t) = node_positions[dof_basis.dof_to_node[s]]
    origin = position(vertices[1])
    x = origin
    for k in eachindex(t)
      x += t[k] * (position(vertices[k+1]) - origin)
    end
    values = evaluate!(shapes_cache, shapes, x)
    component = dof_basis.dof_to_comp[s]
    for l in master_dofs
      dof_basis.dof_to_comp[l] == component || continue
      w = Gridap.TensorValues.indep_comp_getindex(values[l], component)   # Lagrangian numbering of components
      abs(w) < 1e-12 && continue                                  # zero up to round-off
      dof > 0 || coarse_dofs[l] < 0 || throw(ArgumentError(
        "hanging_constraints: a hanging Dirichlet dof (cell $fine_cell, component $component) depends on a free dof on " *
        "the border of its Dirichlet face. Either the tag is not closed (tag the edges and vertices of the face too, in " *
        "the base model), or an edge shared by two tags with different masks took the mask of the first one: give the " *
        "edge its own tag and put its condition, with both masks, before those of the faces."))
      dof > 0 || continue                                         # Dirichlet wins
      push!(masters, coarse_dofs[l])
      push!(weights, w)
    end
    dof > 0 || continue
    push!(slaves, dof)
    push!(ptrs, length(masters) + 1)
  end
  nothing
end

# With the full 2:1 balance no master is a slave (a vertex of a coarse face cannot hang on a coarser one).
function check_no_chains(slaves, masters)
  isdisjoint(Set(slaves), masters) ||
    error("hanging_constraints: chained constraints (the mesh is not 2:1 balanced)")
  nothing
end
