# Refinement rules: how a cell is split into children. A rule is a type without fields; everything that depends on
# it comes from two tables per cell shape (`new_points` and `child_points`).

abstract type ForestRule end

"""
    RedRefinement()

Regular (red) refinement: a triangle is split into 4 children by the midpoints of its edges, a quadrilateral into 4
and a hexahedron into 8, also by the centres of their faces and their own.
"""
struct RedRefinement <: ForestRule end

abstract type CellShape end
struct TriangleCell <: CellShape end
struct QuadrilateralCell <: CellShape end
struct HexahedronCell <: CellShape end

cell_shape(polytope) =
  polytope == TRI ? TriangleCell() :
  polytope == QUAD ? QuadrilateralCell() :
  polytope == HEX ? HexahedronCell() :
  throw(ArgumentError("MeshForest: cell type $polytope is not supported (only TRI, QUAD and HEX)"))

cell_polytope(::TriangleCell) = TRI
cell_polytope(::QuadrilateralCell) = QUAD
cell_polytope(::HexahedronCell) = HEX
cell_reffe(::TriangleCell) = TRI3
cell_reffe(::QuadrilateralCell) = QUAD4
cell_reffe(::HexahedronCell) = HEX8

# New points of a split cell: local vertices of the parent whose mean is the point (padded with 0), in Gridap's local
# order of the face, so that (1,4) and (2,3) are the diagonals of a point of four vertices.
new_points(::RedRefinement, ::TriangleCell) = ((1, 2, 0, 0), (1, 3, 0, 0), (2, 3, 0, 0))
new_points(::RedRefinement, ::QuadrilateralCell) =
  ((1, 2, 0, 0), (3, 4, 0, 0), (1, 3, 0, 0), (2, 4, 0, 0), (1, 2, 3, 4))

# Vertices of each child, as indices into (parent vertices..., new points...), in Gridap's local order. Corner child
# i contains parent vertex i; the central triangle keeps the orientation of its parent.
child_points(::RedRefinement, ::TriangleCell) = ((1, 4, 5), (4, 2, 6), (5, 6, 3), (6, 5, 4))
child_points(::RedRefinement, ::QuadrilateralCell) = ((1, 5, 7, 9), (5, 2, 9, 8), (7, 9, 3, 6), (9, 8, 6, 4))

# Hexahedron: a new point per edge, face and cell, in the order of `get_faces(HEX)` (the mean of its vertices, in
# Gridap's local order, padded with 0), and child i has as vertex j the mean of the smallest face with the parent
# vertices i and j. The same construction gives the tables of the quadrilateral above.
const HEX_FACES = Tuple(Tuple(face) for d in 0:3 for face in get_faces(HEX, d, 0))
const HEX_NEW_POINTS = map(face -> ntuple(k -> k <= length(face) ? face[k] : 0, 8), HEX_FACES[9:end])
const HEX_CHILD_POINTS = ntuple(i -> ntuple(j -> findfirst(face -> i in face && j in face, HEX_FACES), 8), 8)
new_points(::RedRefinement, ::HexahedronCell) = HEX_NEW_POINTS
child_points(::RedRefinement, ::HexahedronCell) = HEX_CHILD_POINTS

num_children(rule, shape) = length(child_points(rule, shape))

# Affine map between reference cells, from a finer cell to a coarser one: ξ_coarse = origin + jacobian ⋅ ξ_fine.
struct ReferenceMap{D}
  origin::Point{D,Float64}
  jacobian::TensorValue{D,D,Float64}
end

(m::ReferenceMap)(ξ) = m.origin + m.jacobian ⋅ ξ
inverse_map(m::ReferenceMap, x) = inv(m.jacobian) ⋅ (x - m.origin)

# The maps of a rule: the identity, then child k into its parent. The first vertex of a child is the image of the
# origin and the vertices on the axes (the reference vertices with one coordinate 1) give the columns of the jacobian;
# the other vertices follow, as the new points are means of vertices.
reference_maps(rule, shape) = reference_maps(rule, shape, get_vertex_coordinates(cell_polytope(shape)))

function reference_maps(rule, shape, ξ::Vector{Point{D,Float64}}) where D
  axis_vertices = ntuple(k -> findfirst(==(Point(ntuple(i -> Float64(i == k), D))), ξ), D)
  points = (ξ..., map(p -> point_coordinates(ξ, p), new_points(rule, shape))...)
  maps = [ReferenceMap(zero(first(ξ)), one(TensorValue{D,D,Float64}))]
  for child in child_points(rule, shape)
    columns = map(k -> points[child[k]] - points[child[1]], axis_vertices)
    jacobian = TensorValue{D,D,Float64}(ntuple(i -> columns[fld1(i, D)][mod1(i, D)], D * D))
    push!(maps, ReferenceMap(points[child[1]], jacobian))
  end
  maps
end

# Identity of a created vertex: the sorted vertices it is the mean of, padded with 0 at the front: 2 for an edge, 4
# for a quadrilateral, 8 for a hexahedron. No geometry and no tolerances are involved.
point_key_type(rule, shape) = NTuple{length(first(new_points(rule, shape))),Int32}

point_key(vertices, point::NTuple{8}) = sort(map(k -> k == 0 ? Int32(0) : vertices[k], point))

function point_key(vertices, point::NTuple{4})
  a, b = minmax(vertices[point[1]], vertices[point[2]])
  point[3] == 0 && return (Int32(0), Int32(0), a, b)
  c, d = minmax(vertices[point[3]], vertices[point[4]])
  a, c = minmax(a, c)
  b, d = minmax(b, d)
  b, c = minmax(b, c)
  (a, b, c, d)
end

# Coordinates of a new point from the corners of the cell, in local order. The sum of two terms is commutative, and
# the mean of four sums the two diagonals of the face, which are the same from every cell that has the face (and the
# centre of a hexahedron its four): the bits do not depend on the history (the internal ids do).
function point_coordinates(corners, point::NTuple{8})
  point[3] == 0 && return (corners[point[1]] + corners[point[2]]) / 2
  point[5] == 0 && return ((corners[point[1]] + corners[point[4]]) + (corners[point[2]] + corners[point[3]])) / 4
  (((corners[point[1]] + corners[point[8]]) + (corners[point[2]] + corners[point[7]])) +
   ((corners[point[3]] + corners[point[6]]) + (corners[point[4]] + corners[point[5]]))) / 8
end

function point_coordinates(corners, point::NTuple{4})
  point[3] == 0 && return (corners[point[1]] + corners[point[2]]) / 2
  ((corners[point[1]] + corners[point[4]]) + (corners[point[2]] + corners[point[3]])) / 4
end
