# Refinement rules: how a cell is split into children. A rule is a type without fields; everything that depends on
# it comes from tables per cell shape: `new_points` and `child_points`, which may have variants (tetrahedra).

abstract type ForestRule end

"""
    RedRefinement()

Regular (red) refinement by the midpoints of the edges: 4 children for a triangle and 8 for a tetrahedron (Bey).
Quadrilaterals (4 children) and hexahedra (8) also take the centres of their faces and of the cell.
"""
struct RedRefinement <: ForestRule end

abstract type CellShape end
struct TriangleCell <: CellShape end
struct QuadrilateralCell <: CellShape end
struct HexahedronCell <: CellShape end
struct TetrahedronCell <: CellShape end

cell_shape(polytope) =
  polytope == TRI ? TriangleCell() :
  polytope == QUAD ? QuadrilateralCell() :
  polytope == HEX ? HexahedronCell() :
  polytope == TET ? TetrahedronCell() :
  throw(ArgumentError("MeshForest: cell type $polytope is not supported (only TRI, QUAD, HEX and TET)"))

cell_polytope(::TriangleCell) = TRI
cell_polytope(::QuadrilateralCell) = QUAD
cell_polytope(::HexahedronCell) = HEX
cell_polytope(::TetrahedronCell) = TET
cell_reffe(::TriangleCell) = TRI3
cell_reffe(::QuadrilateralCell) = QUAD4
cell_reffe(::HexahedronCell) = HEX8
cell_reffe(::TetrahedronCell) = TET4

# New points of a split cell: local vertices of the parent whose mean is the point (padded with 0), in Gridap's local
# order of the face, so that (1,4) and (2,3) are the diagonals of a point of four vertices.
new_points(::RedRefinement, ::TriangleCell) = ((1, 2, 0, 0), (1, 3, 0, 0), (2, 3, 0, 0))
new_points(::RedRefinement, ::QuadrilateralCell) =
  ((1, 2, 0, 0), (3, 4, 0, 0), (1, 3, 0, 0), (2, 4, 0, 0), (1, 2, 3, 4))

# Vertices of each child, as indices into (parent vertices..., new points...), in Gridap's local order. Corner child
# i contains parent vertex i (not in the variants 2 and 3 of the tetrahedron); the central triangle keeps the
# orientation of its parent.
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

# Tetrahedron (Bey): the four corner children and the octahedron of the midpoints cut by the diagonal between the
# midpoints of the edges (1,3) and (2,4). The order of the vertices of each child is part of the rule: applied again to
# the children it gives at most three shapes per base cell, at any level.
new_points(::RedRefinement, ::TetrahedronCell) =
  ((1, 2, 0, 0), (1, 3, 0, 0), (2, 3, 0, 0), (1, 4, 0, 0), (2, 4, 0, 0), (3, 4, 0, 0))
child_points(::RedRefinement, ::TetrahedronCell) =
  ((1, 5, 6, 8), (5, 2, 7, 9), (6, 7, 3, 10), (8, 9, 10, 4), (5, 6, 8, 9), (5, 6, 7, 9), (6, 8, 9, 10), (6, 7, 9, 10))

# Bey's rule cuts the octahedron by the diagonal that the numbering of the cell fixes. The three rotations of the first
# three vertices give the three diagonals: `TET_CHILD_POINTS[i]` are the children of a cell taken with its corners in
# the order `TET_ROTATIONS[i]`, written with the points of the cell as it is numbered. A base cell keeps its numbering
# and is split with the variant of its diagonal (`choose_variant`); every other cell with the first one.
const TET_ROTATIONS = ((1, 2, 3, 4), (2, 3, 1, 4), (3, 1, 2, 4))
const TET_CHILD_POINTS = map(TET_ROTATIONS) do corners
  edges = map(e -> (e[1], e[2]), new_points(RedRefinement(), TetrahedronCell()))
  midpoint((a, b)) = 4 + findfirst(==(minmax(corners[a], corners[b])), edges)
  points = (corners..., map(midpoint, edges)...)
  map(child -> map(k -> points[k], child), child_points(RedRefinement(), TetrahedronCell()))
end
child_points(rule, shape, variant) = child_points(rule, shape)
child_points(::RedRefinement, ::TetrahedronCell, variant) = TET_CHILD_POINTS[variant]
num_variants(rule, shape) = 1
num_variants(::RedRefinement, ::TetrahedronCell) = length(TET_CHILD_POINTS)

# The variant of a base cell. The diagonal joins the midpoints of two opposite edges, and the longer they are (p and q,
# squared), the shorter it is. That is not enough: in a box cut into tetrahedra two of them always measure the same.
# With min(p, q), the largest value is the diagonal whose worst inner child has the best shape: the smallest sum of
# squared edges, as the four have the same volume. Exact ties are left to the floating-point comparison.
const TET_OPPOSITE_EDGES = map(c -> ((c[1], c[3]), (c[2], c[4])), TET_ROTATIONS)      # of the diagonal of each variant
choose_variant(rule, shape, corners) = Int8(1)
function choose_variant(::RedRefinement, ::TetrahedronCell, corners)
  squared_length((a, b)) = (corners[b] - corners[a]) ⋅ (corners[b] - corners[a])
  Int8(argmax(map(TET_OPPOSITE_EDGES) do edges
    p, q = map(squared_length, edges)
    2(p + q) + min(p, q)
  end))
end

num_children(rule, shape) = length(child_points(rule, shape))

# Affine map between reference cells, from a finer cell to a coarser one: ξ_coarse = origin + jacobian ⋅ ξ_fine.
struct ReferenceMap{D}
  origin::Point{D,Float64}
  jacobian::TensorValue{D,D,Float64}
end

(m::ReferenceMap)(ξ) = m.origin + m.jacobian ⋅ ξ
inverse_map(m::ReferenceMap, x) = inv(m.jacobian) ⋅ (x - m.origin)

# The maps of a rule: the identity, then child k into its parent, for each variant. The first vertex of a
# child is the image of the origin and the vertices on the axes (the reference vertices with one coordinate 1) give the
# columns of the jacobian; the other vertices follow, as the new points are means of vertices.
reference_maps(rule, shape) = reference_maps(rule, shape, get_vertex_coordinates(cell_polytope(shape)))

function reference_maps(rule, shape, ξ::Vector{Point{D,Float64}}) where D
  axis_vertices = ntuple(k -> findfirst(==(Point(ntuple(i -> Float64(i == k), D))), ξ), D)
  points = (ξ..., map(p -> point_coordinates(ξ, p), new_points(rule, shape))...)
  maps = [ReferenceMap(zero(first(ξ)), one(TensorValue{D,D,Float64}))]
  for variant in 1:num_variants(rule, shape), child in child_points(rule, shape, variant)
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
