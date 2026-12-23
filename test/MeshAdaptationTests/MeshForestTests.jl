using HyperFEM.MeshAdaptation: num_active_cells, active_cell_vertices, active_vertex_coordinates, RedRefinement,
  TriangleCell

# Independent oracles, exact on dyadic coordinates.
cross2(a, b) = a[1] * b[2] - a[2] * b[1]
function cell_area(x)                    # vertices in Gridap's local order
  length(x) == 3 && return abs(cross2(x[2] - x[1], x[3] - x[1])) / 2
  abs(cross2(x[2] - x[1], x[3] - x[1])) / 2 + abs(cross2(x[2] - x[4], x[3] - x[4])) / 2
end
cell_coordinates(f) = (X = active_vertex_coordinates(f); [map(v -> X[v], c) for c in active_cell_vertices(f)])
ring(x) = length(x) == 3 ? (x[1], x[2], x[3]) : (x[1], x[2], x[4], x[3])
function inside(p, x)                    # p in the closure of the convex polygon x
  r = ring(x)
  s = [cross2(r[mod1(i + 1, length(r))] - r[i], p - r[i]) for i in eachindex(r)]
  all(>=(0), s) || all(<=(0), s)
end
cells_touch(x, y) = any(p -> inside(p, y), x) || any(p -> inside(p, x), y)
function is_balanced(f)
  xs, levels = cell_coordinates(f), cell_level(f)
  all(abs(levels[i] - levels[j]) <= 1 for i in eachindex(xs) for j in i+1:length(xs) if cells_touch(xs[i], xs[j]))
end
cell_edges(c) = length(c) == 3 ? ((c[1], c[2]), (c[1], c[3]), (c[2], c[3])) :
                                 ((c[1], c[2]), (c[3], c[4]), (c[1], c[3]), (c[2], c[4]))
# Conformity: no edge is used by more than two leaves; an interior edge used once is either a coarse edge with a
# hanging midpoint or one of its two halves; an edge used twice has no midpoint.
function is_conforming(f, on_boundary)
  X = active_vertex_coordinates(f)
  uses = Dict{Tuple{Int32,Int32},Int}()
  for c in active_cell_vertices(f), e in cell_edges(c)
    k = minmax(e...)
    uses[k] = get(uses, k, 0) + 1
  end
  position = Dict(X[v].data => v for v in eachindex(X))
  has_midpoint(k) = haskey(position, ((X[k[1]] + X[k[2]]) / 2).data)
  once = [k for (k, n) in uses if n == 1 && !on_boundary(X[k[1]], X[k[2]])]
  coarse = count(has_midpoint, once)
  maximum(values(uses)) <= 2 && length(once) == 3coarse && !any(k -> uses[k] == 2 && has_midpoint(k), keys(uses))
end
distance(a, b) = sqrt(sum(abs2, (a - b).data))
cells_near(f, p, r) = findall(x -> distance(sum(x) / length(x), p) < r, cell_coordinates(f))
active_mesh(f) = (active_cell_vertices(f), active_vertex_coordinates(f), cell_level(f))
table_sizes(f) = (length(f.nodes.parent), length(f.vertices.coordinates), length(f.nodes.free_families),
                  length(f.vertices.free))
# Every old cell appears; equal cells have the same vertices, a child lies in its old cell, a parent covers its old
# cells, and the areas match cell by cell.
function is_consistent(change, xs_old, xs)
  unique(sort(change.old_cells.data)) == 1:length(xs_old) || return false
  all(eachindex(xs)) do c
    olds, dlevel = change.old_cells[c], change.level_change[c]
    contained = dlevel == 0 ? (length(olds) == 1 && xs[c] == xs_old[olds[1]]) :
                dlevel > 0 ? (length(olds) == 1 && all(p -> inside(p, xs_old[olds[1]]), xs[c])) :
                all(o -> all(p -> inside(p, xs[c]), xs_old[o]), olds)
    contained && cell_area(xs[c]) * 4.0^max(dlevel, 0) == sum(cell_area(xs_old[o]) for o in olds)
  end
end

on_unit_square(a, b) = any(d -> a[d] == b[d] && a[d] in (0.0, 1.0), 1:2)
cartesian = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
# Hand-written fan of four triangles around a vertex of valence 4, with mixed orientations.
fan = MeshForest(RedRefinement(), TriangleCell(),
                 [Point(0.0, 0.0), Point(1.0, 0.0), Point(1.0, 1.0), Point(0.0, 1.0), Point(0.5, 0.5)],
                 [Int32.((1, 2, 5)), Int32.((2, 5, 3)), Int32.((3, 4, 5)), Int32.((5, 4, 1))])
bases = (("QUAD", () -> MeshForest(cartesian)), ("TRI", () -> MeshForest(simplexify(cartesian))),
         ("fan", () -> deepcopy(fan)))
centre = Point(0.3, 0.3)

@testset "MeshForest $name" for (name, new_forest) in bases
  f = new_forest()
  base = active_mesh(f)

  @testset "refinement keeps area, 2:1 balance and conformity" begin
    for step in 1:5
      xs_old = cell_coordinates(f)
      change = adapt_mesh!(f; refine=cells_near(f, centre, 0.5^step))
      xs = cell_coordinates(f)
      @test sum(cell_area, xs) == 1.0
      @test is_balanced(f)
      @test is_conforming(f, on_unit_square)
      @test is_consistent(change, xs_old, xs)
    end
    @test maximum(cell_level(f)) == 5
  end

  refined = active_mesh(f)

  @testset "the result depends only on the marks" begin
    g = new_forest()
    for step in 1:5
      cells = cells_near(g, centre, 0.5^step)
      adapt_mesh!(g; refine=vcat(reverse(cells), cells))
    end
    @test active_mesh(g) == refined
    g, h = new_forest(), new_forest()
    a, b = Point(0.2, 0.2), Point(0.8, 0.8)
    for p in (a, b), step in 1:3
      adapt_mesh!(g; refine=cells_near(g, p, 0.25 * 0.5^step))
    end
    for p in (b, a), step in 1:3
      adapt_mesh!(h; refine=cells_near(h, p, 0.25 * 0.5^step))
    end
    @test active_mesh(g) == active_mesh(h)
  end

  @testset "refine and coarsen in one call" begin
    xs_old = cell_coordinates(f)
    change = adapt_mesh!(f; refine=cells_near(f, Point(0.9, 0.1), 0.2), coarsen=:)
    xs = cell_coordinates(f)
    @test any(<(0), change.level_change) && any(>(0), change.level_change)
    @test is_balanced(f) && sum(cell_area, xs) == 1.0
    @test is_consistent(change, xs_old, xs)
  end

  @testset "coarsening returns to the base mesh" begin
    while !isempty(adapt_mesh!(f; coarsen=:)) end
    @test active_mesh(f) == base
    function round_trip!(f)
      for step in 1:4
        adapt_mesh!(f; refine=cells_near(f, centre, 0.5^step))
      end
      ncalls, max_level = 0, maximum(cell_level(f))
      while !isempty(adapt_mesh!(f; coarsen=:))
        ncalls += 1
        @test is_balanced(f)
      end
      ncalls == max_level
    end
    @test round_trip!(f)
    sizes = table_sizes(f)
    @test active_mesh(f) == base && isempty(f.vertices.lookup)
    @test all(_ -> round_trip!(f), 1:2)
    @test table_sizes(f) == sizes && active_mesh(f) == base
  end
end

@testset "MeshForest coarsens complete families only" begin
  f = MeshForest(cartesian)
  adapt_mesh!(f; refine=[1])            # cell 1 becomes the family 1:4
  @test isempty(adapt_mesh!(f; coarsen=1:3))
  @test !isempty(adapt_mesh!(f; coarsen=1:4))
end

@testset "MeshForest coordinates do not depend on the history" begin
  base = CartesianDiscreteModel((0, 1.1, 0, 0.7), (3, 3))   # non-dyadic coordinates
  steps(f) = for step in 1:3
    adapt_mesh!(f; refine=cells_near(f, Point(0.4, 0.3), 0.4 * 0.5^step))
  end
  f, g = MeshForest(base), MeshForest(base)
  steps(f)
  while !isempty(adapt_mesh!(f; coarsen=:)) end
  steps(f)                              # same leaves, reusing freed slots
  steps(g)
  @test active_mesh(f) == active_mesh(g)
end

@testset "MeshForest is unchanged after a maximum-level error" begin
  f = MeshForest(CartesianDiscreteModel((0, 1, 0, 1), (2, 1)))
  for _ in 1:typemax(Int8)
    levels = cell_level(f)
    adapt_mesh!(f; refine=findlast(==(maximum(levels)), levels))
  end
  deepest = findlast(==(typemax(Int8)), cell_level(f))
  before, sizes = active_mesh(f), table_sizes(f)
  @test_throws ArgumentError adapt_mesh!(f; refine=[1, deepest])
  @test active_mesh(f) == before && table_sizes(f) == sizes
end


# Hexahedra: every leaf of the cube is a box, so its volume and its neighbours are exact.
@testset "MeshForest HEX, every cell with its own local numbering" begin
  base, centre = rotated_cube(4), Point(0.3, 0.3, 0.3)
  box(x) = (reduce((a, b) -> min.(a, b), map(p -> p.data, x)), reduce((a, b) -> max.(a, b), map(p -> p.data, x)))
  touch((a, b), (c, d)) = all(a .<= d) && all(c .<= b)
  function check(f)
    boxes, levels = map(box, cell_coordinates(f)), cell_level(f)
    @test sum(((a, b),) -> prod(b .- a), boxes) == 1.0
    @test all(abs(levels[i] - levels[j]) <= 1 for i in eachindex(boxes) for j in 1:i-1 if touch(boxes[i], boxes[j]))
  end
  f, g = MeshForest(base), MeshForest(base)
  start = active_mesh(f)
  for step in 1:4
    adapt_mesh!(f; refine=cells_near(f, centre, 0.5^step))
    adapt_mesh!(g; refine=reverse(cells_near(g, centre, 0.5^step)))
    check(f)
  end
  @test maximum(cell_level(f)) == 4 && active_mesh(f) == active_mesh(g)
  change = adapt_mesh!(f; refine=cells_near(f, Point(0.9, 0.1, 0.9), 0.25), coarsen=:)
  @test any(<(0), change.level_change) && any(>(0), change.level_change)
  check(f)
  while !isempty(adapt_mesh!(f; coarsen=:)) end
  @test active_mesh(f) == start && isempty(f.vertices.lookup)
end

# Tetrahedra: the signs that place a point are exact (determinants of dyadic coordinates).
@testset "MeshForest TET, every cell with its own local numbering" begin
  base, centre = shuffled_tetrahedra(2), Point(0.3, 0.3, 0.3)
  volume((a, b, c, d)) = det(TensorValue((b - a)..., (c - a)..., (d - a)...)) / 6
  function contains(x, p)                              # p in the closed tetrahedron x
    v = [volume(ntuple(i -> i == k ? p : x[i], 4)) for k in 1:4]
    all(>=(0), v) || all(<=(0), v)
  end
  squared_edges(x) = sum((x[i] - x[j]) ⋅ (x[i] - x[j]) for i in 1:4 for j in i+1:4)
  worst_shape(xs) = minimum(x -> 12cbrt(3abs(volume(x)))^2 / squared_edges(x), xs)     # 1 for a regular one
  function check(f)
    xs, levels = cell_coordinates(f), cell_level(f)
    @test sum(x -> abs(volume(x)), xs) ≈ 1.0
    @test !any(contains(xs[i], p) for i in eachindex(xs) for j in eachindex(xs) if levels[j] >= levels[i] + 2
               for p in xs[j])
    # Bey's order and the diagonal of each base cell: here the children are as good as the base, at any level
    @test worst_shape(xs) ≈ worst_shape(cell_coordinates(MeshForest(base)))
  end
  f, g = MeshForest(base), MeshForest(base)
  start = active_mesh(f)
  @test start[1] == [Tuple(c) for c in get_cell_node_ids(base)]                        # the numbering of the user
  for step in 1:4
    adapt_mesh!(f; refine=cells_near(f, centre, 0.4 * 0.5^step))
    adapt_mesh!(g; refine=reverse(cells_near(g, centre, 0.4 * 0.5^step)))
    check(f)
  end
  @test maximum(cell_level(f)) >= 3 && active_mesh(f) == active_mesh(g)
  change = adapt_mesh!(f; refine=cells_near(f, Point(0.9, 0.1, 0.9), 0.25), coarsen=:)
  @test any(<(0), change.level_change) && any(>(0), change.level_change)
  check(f)
  while !isempty(adapt_mesh!(f; coarsen=:)) end
  @test active_mesh(f) == start && isempty(f.vertices.lookup)
end
