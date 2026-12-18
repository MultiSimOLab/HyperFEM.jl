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
    hanging_constraints(forest::MeshForest, V::SingleFieldFESpace; tol = 1e-12) -> DofConstraints

Constraints that make a continuous Lagrangian space `V` on [`discrete_model(forest)`](@ref) conforming: each dof on a
hanging edge is the interpolation of the dofs of the coarse edge. Dirichlet dofs are not constrained (Dirichlet wins).
Empty, with the same type, on a conforming mesh or a discontinuous space. Weights below `tol` are dropped.
"""
function hanging_constraints(forest::MeshForest{R,S,NV}, V::SingleFieldFESpace; tol::Real=1e-12) where {R,S,NV}
  model = get_background_model(get_triangulation(V))
  num_cells(get_triangulation(V)) == num_active_cells(forest) && is_active_model(forest, model) ||
    throw(ArgumentError("hanging_constraints: V must be built on the whole of discrete_model(forest)"))
  dof_basis = testitem(get_data(get_fe_dof_basis(V)))
  dof_basis isa LagrangianDofBasis ||
    throw(ArgumentError("hanging_constraints: only Lagrangian (nodal) spaces are supported"))
  own_dofs = only(cell_own_dofs(V))
  rows = (Int32[], Int32[1], Int32[], Float64[])   # slaves, ptrs, masters, weights
  shapes = testitem(get_data(get_fe_basis(V)))
  shapes_cache = return_cache(shapes, first(get_vertex_coordinates(cell_polytope(forest.shape))))
  context = constraint_context(forest, model, V, dof_basis, own_dofs, shapes, shapes_cache, tol)
  for (cell, node) in enumerate(forest.active.cells)
    add_hanging_edges!(rows, context, cell, node)
  end
  check_no_chains(rows[1], rows[3])
  DofConstraints(rows...)
end

function cell_own_dofs(V)
  conformity = try
    Gridap.FESpaces.get_cell_conformity(V)
  catch
    throw(ArgumentError("hanging_constraints: V has no cell conformity (use a plain Lagrangian FE space)"))
  end
  conformity.ctype_lface_own_ldofs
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
  tol::Float64
end

function constraint_context(forest, model, V, dof_basis, own_dofs, shapes, shapes_cache, tol)
  topology = get_grid_topology(model)
  D = num_cell_dims(model)
  faces = (get_faces(topology, D, 0), get_faces(topology, D, 1), get_faces(topology, 0, 1), get_faces(topology, 1, 0),
           get_faces(topology, 1, D))
  ConstraintContext(forest, dof_basis, shapes, shapes_cache, get_cell_dof_ids(V), own_dofs, faces, Float64(tol))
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
  (; dof_basis, shapes, shapes_cache, own_dofs, tol) = context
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
      w = values[l][component]
      abs(w) < tol && continue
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
