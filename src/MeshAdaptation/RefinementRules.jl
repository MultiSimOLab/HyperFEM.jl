# Refinement rules: how a cell is split into children. A rule is a type without fields; everything that depends on
# it comes from two tables per cell shape (`new_points` and `child_points`).

abstract type ForestRule end

"""
    RedRefinement()

Regular (red) refinement: every cell is split into 4 children by the midpoints of its edges (triangles and
quadrilaterals, the latter also by its centre). Children are similar to their parent.
"""
struct RedRefinement <: ForestRule end

abstract type CellShape end
struct TriangleCell <: CellShape end
struct QuadrilateralCell <: CellShape end

cell_shape(polytope) =
  polytope == TRI ? TriangleCell() :
  polytope == QUAD ? QuadrilateralCell() :
  throw(ArgumentError("MeshForest: cell type $polytope is not supported (only TRI and QUAD)"))

cell_polytope(::TriangleCell) = TRI
cell_polytope(::QuadrilateralCell) = QUAD
cell_reffe(::TriangleCell) = TRI3
cell_reffe(::QuadrilateralCell) = QUAD4

# New points of a split cell: local vertices of the parent whose mean is the point (padded with 0). A point of four
# vertices lists them in Gridap's local order of the face, so that (1,4) and (2,3) are its diagonals.
new_points(::RedRefinement, ::TriangleCell) = ((1, 2, 0, 0), (1, 3, 0, 0), (2, 3, 0, 0))
new_points(::RedRefinement, ::QuadrilateralCell) =
  ((1, 2, 0, 0), (3, 4, 0, 0), (1, 3, 0, 0), (2, 4, 0, 0), (1, 2, 3, 4))

# Vertices of each child, as indices into (parent vertices..., new points...), in Gridap's local order. Corner child
# i contains parent vertex i; the central triangle keeps the orientation of its parent.
child_points(::RedRefinement, ::TriangleCell) = ((1, 4, 5), (4, 2, 6), (5, 6, 3), (6, 5, 4))
child_points(::RedRefinement, ::QuadrilateralCell) = ((1, 5, 7, 9), (5, 2, 9, 8), (7, 9, 3, 6), (9, 8, 6, 4))

num_children(rule, shape) = length(child_points(rule, shape))

# Affine map between reference cells, from a finer cell to a coarser one: ξ_coarse = origin + jacobian ⋅ ξ_fine.
struct ReferenceMap{D}
  origin::Point{D,Float64}
  jacobian::TensorValue{D,D,Float64}
end

(m::ReferenceMap)(ξ) = m.origin + m.jacobian ⋅ ξ
inverse_map(m::ReferenceMap, x) = inv(m.jacobian) ⋅ (x - m.origin)

# The maps of a rule: the identity, then child k into its parent. A child's vertices 1, 2 and 3 (in Gridap's local
# order, the reference vertices (0,0), (1,0) and (0,1) of both shapes) are the images of the parent's reference
# vertices under the affine map; for a quadrilateral the fourth vertex follows, as the new points are midpoints and
# the centre.
function reference_maps(rule, shape)
  ξ = get_vertex_coordinates(cell_polytope(shape))
  points = (ξ..., map(p -> point_coordinates(ξ, p), new_points(rule, shape))...)
  maps = [ReferenceMap(zero(first(ξ)), one(TensorValue{2,2,Float64}))]
  for child in child_points(rule, shape)
    o, a, b = points[child[1]], points[child[2]] - points[child[1]], points[child[3]] - points[child[1]]
    push!(maps, ReferenceMap(o, TensorValue(a[1], a[2], b[1], b[2])))
  end
  maps
end

# Identity of a created vertex: the sorted vertices it is the mean of. Edge midpoint: (0, 0, a, b), a < b; cell
# centre: its four vertices sorted. No geometry and no tolerances are involved.
const PointKey = NTuple{4,Int32}

function point_key(vertices, point)
  a, b = minmax(vertices[point[1]], vertices[point[2]])
  point[3] == 0 && return (Int32(0), Int32(0), a, b)
  c, d = minmax(vertices[point[3]], vertices[point[4]])
  a, c = minmax(a, c)
  b, d = minmax(b, d)
  b, c = minmax(b, c)
  (a, b, c, d)
end

# Coordinates of a new point from the corners of the cell, in local order. The sum of two terms is commutative, and
# the mean of four sums the two diagonals of the face, which are the same from every cell that has the face: the bits
# do not depend on the history (the internal ids do).
function point_coordinates(corners, point)
  point[3] == 0 && return (corners[point[1]] + corners[point[2]]) / 2
  ((corners[point[1]] + corners[point[4]]) + (corners[point[2]] + corners[point[3]])) / 4
end
