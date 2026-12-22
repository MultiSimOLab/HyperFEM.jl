# Bases in 3D where every cell has its own local numbering, as an unstructured mesh would have it.
using Gridap.Geometry, Gridap.ReferenceFEs, Gridap.Arrays

function cube_rotations()
  ξ = get_vertex_coordinates(HEX)
  permutations = ((1, 2, 3), (2, 3, 1), (3, 1, 2), (1, 3, 2), (2, 1, 3), (3, 2, 1))   # the first three are even
  [map(x -> findfirst(==(Point(ntuple(k -> flips[k] ? 1 - x[p[k]] : x[p[k]], 3))), ξ), ξ)
   for (i, p) in enumerate(permutations) for flips in Iterators.product(ntuple(_ -> (false, true), 3)...)
   if iseven(count(flips)) == (i <= 3)]
end

# The model of `cells` (tuples of nodes) on the nodes X, with the tag "side" (x = 0, with its edges and vertices)
function labelled_model(X, cells, reffe)
  grid = UnstructuredGrid(X, Table(cells), [reffe], fill(Int8(1), length(cells)))
  topology = UnstructuredGridTopology(grid)
  model = UnstructuredDiscreteModel(grid, topology, FaceLabeling(topology))
  add_tag_from_vertex_filter!(get_face_labeling(model), "side", model, x -> x[1] == 0)
  model
end
cartesian_cube(n) = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (n, n, n))
cube_nodes(model) = vec(collect(Gridap.Geometry.get_node_coordinates(model)))

# n³ hexahedra, each turned by one of the 24 rotations; `warp` moves the inner points, so that the faces are not plane
function rotated_cube(n; warp=0.0)
  bubble(x) = prod(t -> t * (1 - t), x.data)
  X = map(x -> x + warp * bubble(x) * VectorValue(1.0, -2.0, 1.5), cube_nodes(cartesian_cube(n)))
  rotations = cube_rotations()
  cells = get_cell_node_ids(cartesian_cube(n))
  labelled_model(X, [Int32.(c[rotations[mod1(7i, 24)]]) for (i, c) in enumerate(cells)], HEX8)
end

# 6n³ tetrahedra, each with one of the 24 orders of its vertices (both orientations)
function shuffled_tetrahedra(n)
  model = simplexify(cartesian_cube(n))
  orders = [[a, b, c, d] for a in 1:4 for b in 1:4 for c in 1:4 for d in 1:4 if allunique((a, b, c, d))]
  cells = get_cell_node_ids(model)
  labelled_model(cube_nodes(model), [Int32.(c[orders[mod1(7i, 24)]]) for (i, c) in enumerate(cells)], TET4)
end
