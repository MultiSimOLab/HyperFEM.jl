# Cube of n³ hexahedra where every cell has its own local numbering, turned by one of the 24 rotations of the cube (as
# an unstructured mesh would have it); `warp` moves the inner points, so that the faces are not plane.
using Gridap.Geometry, Gridap.ReferenceFEs, Gridap.Arrays

function cube_rotations()
  ξ = get_vertex_coordinates(HEX)
  permutations = ((1, 2, 3), (2, 3, 1), (3, 1, 2), (1, 3, 2), (2, 1, 3), (3, 2, 1))   # the first three are even
  [map(x -> findfirst(==(Point(ntuple(k -> flips[k] ? 1 - x[p[k]] : x[p[k]], 3))), ξ), ξ)
   for (i, p) in enumerate(permutations) for flips in Iterators.product(ntuple(_ -> (false, true), 3)...)
   if iseven(count(flips)) == (i <= 3)]
end

function rotated_cube(n; warp=0.0)
  cartesian = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (n, n, n))
  bubble(x) = prod(t -> t * (1 - t), x.data)
  X = map(x -> x + warp * bubble(x) * VectorValue(1.0, -2.0, 1.5),
          vec(collect(Gridap.Geometry.get_node_coordinates(cartesian))))
  rotations = cube_rotations()
  cells = Table([Int32.(c[rotations[mod1(7i, 24)]]) for (i, c) in enumerate(get_cell_node_ids(cartesian))])
  grid = UnstructuredGrid(X, cells, [HEX8], fill(Int8(1), length(cells)))
  topology = UnstructuredGridTopology(grid)
  model = UnstructuredDiscreteModel(grid, topology, FaceLabeling(topology))
  labels = get_face_labeling(model)
  add_tag_from_vertex_filter!(labels, "side", model, x -> x[1] == 0)   # closed: with its edges and vertices
  model
end
