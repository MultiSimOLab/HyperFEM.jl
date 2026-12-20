# Linear constraints of the degrees of freedom on hanging nodes.

"""
    DofConstraints{T}

Linear constraints between the dofs of a space: `x[slaves[k]] = Σⱼ weights[k][j] * x[masters[k][j]]`. `slaves` are
free dofs in increasing order; `masters` follow Gridap's sign convention (negative: Dirichlet dof) and none of them
is a slave. `isempty(c)` when there are no constraints.
"""
struct DofConstraints{T}
  slaves::Vector{Int32}
  masters::Table{Int32,Vector{Int32},Vector{Int32}}
  weights::Table{T,Vector{T},Vector{Int32}}      # shares `ptrs` with `masters`
end

Base.isempty(c::DofConstraints) = isempty(c.slaves)
Base.show(io::IO, c::DofConstraints) = print(io, "DofConstraints: ", length(c.slaves), " slave dofs")

function DofConstraints(slaves::Vector{Int32}, ptrs::Vector{Int32}, masters::Vector{Int32},
                        weights::Vector{T}) where T
  order = sortperm(slaves)
  sorted_ptrs, sorted_masters, sorted_weights = Int32[1], Int32[], T[]
  for row in order
    range = ptrs[row]:ptrs[row+1]-1
    append!(sorted_masters, view(masters, range))
    append!(sorted_weights, view(weights, range))
    push!(sorted_ptrs, length(sorted_masters) + 1)
  end
  DofConstraints(slaves[order], Table(sorted_masters, sorted_ptrs), Table(sorted_weights, copy(sorted_ptrs)))
end

"""
    hanging_constraints(forest::MeshForest, V::SingleFieldFESpace) -> DofConstraints

Constraints that make a continuous Lagrangian space `V` of any order, built on all the cells of
[`discrete_model(forest)`](@ref), conforming: each dof on a hanging edge is the interpolation of the dofs of the
coarse edge. Dirichlet dofs are not constrained (Dirichlet wins). Empty, with the same type, on a conforming mesh or a
discontinuous space. `FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V)` gives the constrained space.
`hanging_constraints(forest)` is the function `V -> hanging_constraints(forest, V)`, for a space built elsewhere
(the `constraints` of `L2Projector`, `Transfer`, `Coupling`).
"""
function hanging_constraints(forest::MeshForest{R,S,NV}, V::SingleFieldFESpace) where {R,S,NV}
  triangulation = get_triangulation(V)
  model = get_background_model(triangulation)
  covers_model(triangulation, model) && is_active_model(forest, model) ||
    throw(ArgumentError("hanging_constraints: V must be built on all the cells of discrete_model(forest)"))
  dof_basis = testitem(get_data(get_fe_dof_basis(V)))
  dof_basis isa LagrangianDofBasis ||
    throw(ArgumentError("hanging_constraints: only Lagrangian (nodal) spaces are supported"))
  polytope = cell_polytope(forest.shape)
  rows = (Int32[], Int32[1], Int32[], Float64[])   # slaves, ptrs, masters, weights
  if !is_discontinuous(V, dof_basis)
    shapes = testitem(get_data(get_fe_basis(V)))
    shapes_cache = return_cache(shapes, first(get_vertex_coordinates(polytope)))
    own_dofs = face_own_dofs(dof_basis, polytope)
    add_hanging_edges!(rows, constraint_context(forest, model, V, dof_basis, own_dofs, shapes, shapes_cache))
  end
  check_no_chains(rows[1], rows[3])
  DofConstraints(rows...)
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

# The cells of the triangulation are the cells of the model, in the same order.
function covers_model(triangulation, model)
  cells = get_glue(triangulation, Val(num_cell_dims(model))).tface_to_mface
  length(cells) == num_cells(model) && cells == 1:length(cells)
end

# A discontinuous space has every local dof of every cell as a global dof.
is_discontinuous(V, dof_basis) =
  num_free_dofs(V) + num_dirichlet_dofs(V) == num_cells(get_triangulation(V)) * length(dof_basis.dof_to_node) &&
  num_cells(get_triangulation(V)) > 1

# Local dofs owned by each vertex and each edge of the reference cell, found from the position of their nodes.
function face_own_dofs(dof_basis, polytope)
  ξ = get_vertex_coordinates(polytope)
  edges = get_faces(polytope, 1, 0)
  own = [Int[] for _ in 1:length(ξ)+length(edges)]
  close(x, y) = (x - y) ⋅ (x - y) < 1e-24
  for (l, node) in enumerate(dof_basis.dof_to_node)
    x = dof_basis.nodes[node]
    i = findfirst(v -> close(x, v), ξ)
    if i === nothing
      e = findfirst(((a, b),) -> on_segment(x, ξ[a], ξ[b]), edges)
      e === nothing || push!(own[length(ξ)+e], l)
    else
      push!(own[i], l)
    end
  end
  own
end

function on_segment(x, a, b)
  d = b - a
  t = ((x - a) ⋅ d) / (d ⋅ d)
  r = x - a - t * d
  0 < t < 1 && r ⋅ r < 1e-24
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

# Everything the constraint builder reads, computed once.
struct ConstraintContext{F,D,B,C,E,O,T}
  forest::F
  dof_basis::D
  shapes::B
  shapes_cache::C
  cell_dofs::E
  own_dofs::O
  topology::T     # (cell -> vertices, cell -> edges, vertex -> edges, edge -> vertices, edge -> cells)
end

function constraint_context(forest, model, V, dof_basis, own_dofs, shapes, shapes_cache)
  topology = get_grid_topology(model)
  D = num_cell_dims(model)
  faces = (get_faces(topology, D, 0), get_faces(topology, D, 1), get_faces(topology, 0, 1), get_faces(topology, 1, 0),
           get_faces(topology, 1, D))
  ConstraintContext(forest, dof_basis, shapes, shapes_cache, get_cell_dof_ids(V), own_dofs, faces)
end

# Behind a function barrier: the fields of `context` are concrete here.
function add_hanging_edges!(rows, context::ConstraintContext)
  for (cell, node) in enumerate(context.forest.active.cells)
    add_hanging_edges!(rows, context, cell, node)
  end
  nothing
end

# For each edge of the leaf whose midpoint exists (a hanging edge, seen from its coarse side), the dofs owned by the
# two halves and by the midpoint are slaves of the dofs of the coarse edge (its two vertices and itself).
function add_hanging_edges!(rows, context, cell, node)
  (; forest, own_dofs) = context
  vertex_to_edges, edge_to_vertices = context.topology[3], context.topology[4]
  polytope = cell_polytope(forest.shape)
  NV = num_vertices(polytope)
  ξ = get_vertex_coordinates(polytope)
  level, vertex_level = forest.nodes.level[node], forest.active.vertex_level
  corners = forest.nodes.vertices[node]
  for (edge, (i, j)) in enumerate(get_faces(polytope, 1, 0))
    vertex_level[corners[i]] > level && vertex_level[corners[j]] > level || continue
    midpoint = get(forest.vertices.lookup, point_key(corners, (i, j, 0, 0)), Int32(0))
    midpoint == 0 && continue
    a, b = forest.active.vertex_number[corners[i]], forest.active.vertex_number[corners[j]]
    m = forest.active.vertex_number[midpoint]
    reference(v) = v == a ? ξ[i] : v == b ? ξ[j] : (ξ[i] + ξ[j]) / 2     # position in the coarse cell
    master_dofs = vcat(own_dofs[i], own_dofs[j], own_dofs[NV+edge])
    coarse_dofs = collect(context.cell_dofs[cell])
    for half in vertex_to_edges[m]
      p, q = edge_to_vertices[half]
      other = p == m ? q : p
      (other == a || other == b) || continue
      add_half_edge!(rows, context, half, other == a, m, reference, master_dofs, coarse_dofs)
    end
  end
  nothing
end

function add_half_edge!(rows, context, half, with_midpoint, m, reference, master_dofs, coarse_dofs)
  (; dof_basis, shapes, shapes_cache, own_dofs) = context
  slaves, ptrs, masters, weights = rows
  cell_to_vertices, cell_to_edges, _, _, edge_to_cells = context.topology
  polytope = cell_polytope(context.forest.shape)
  NV = num_vertices(polytope)
  ξ = get_vertex_coordinates(polytope)
  fine_cell = only(edge_to_cells[half])
  local_edge = findfirst(==(half), cell_to_edges[fine_cell])
  li, lj = get_faces(polytope, 1, 0)[local_edge]
  fine_vertices = cell_to_vertices[fine_cell]
  fine_dofs = context.cell_dofs[fine_cell]
  slave_dofs = own_dofs[NV+local_edge]
  with_midpoint && (slave_dofs = vcat(slave_dofs, own_dofs[fine_vertices[li] == m ? li : lj]))
  start, stop = reference(fine_vertices[li]), reference(fine_vertices[lj])
  direction = ξ[lj] - ξ[li]
  for s in slave_dofs
    fine_dofs[s] > 0 || continue                                   # Dirichlet wins
    x = dof_basis.nodes[dof_basis.dof_to_node[s]]
    t = ((x - ξ[li]) ⋅ direction) / (direction ⋅ direction)
    values = evaluate!(shapes_cache, shapes, start + t * (stop - start))
    component = dof_basis.dof_to_comp[s]
    push!(slaves, fine_dofs[s])
    for l in master_dofs
      dof_basis.dof_to_comp[l] == component || continue
      w = Gridap.TensorValues.indep_comp_getindex(values[l], component)   # Lagrangian numbering of components
      abs(w) < 1e-12 && continue                                  # zero up to round-off
      push!(masters, coarse_dofs[l])
      push!(weights, w)
    end
    push!(ptrs, length(masters) + 1)
  end
  nothing
end

# With the full 2:1 balance no master is a slave (a vertex of a coarse edge cannot hang on a coarser one).
function check_no_chains(slaves, masters)
  allunique(slaves) && isdisjoint(Set(slaves), masters) ||
    error("hanging_constraints: chained or repeated constraints (the mesh is not 2:1 balanced)")
  nothing
end
