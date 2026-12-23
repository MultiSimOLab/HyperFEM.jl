using HyperFEM.MeshAdaptation: active_cell_vertices, active_vertex_coordinates
using Gridap.Geometry, Gridap.FESpaces, Gridap.ReferenceFEs

centroids(model) = map(x -> sum(x) / length(x), get_cell_coordinates(model))
cells_close(model, p, r) = findall(x -> sqrt(sum(abs2, (x - p).data)) < r, centroids(model))

# Cartesian 4x4 (or its simplexify) with a cell tag "left" (x <= 0.5) and an interior edge tag "interface" (x = 0.5).
function labelled_base(simplex)
  model = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
  simplex && (model = simplexify(model))
  labels = get_face_labeling(model)
  add_tag_from_vertex_filter!(labels, "left", model, x -> x[1] <= 0.5)
  add_tag_from_vertex_filter!(labels, "interface", model, x -> x[1] == 0.5)
  model
end

# Refine towards a point inside, towards the boundary and across the interface.
function adapted_forest(base)
  f = MeshForest(base)
  for step in 1:3
    adapt_mesh!(f; refine=cells_close(discrete_model(f), Point(0.3, 0.3), 0.5^step))
  end
  adapt_mesh!(f; refine=cells_close(discrete_model(f), Point(0.0, 0.6), 0.15))
  adapt_mesh!(f; refine=cells_close(discrete_model(f), Point(0.5, 0.8), 0.15))
  f
end

edge_measure(model, tag) = sum(∫(1)Measure(BoundaryTriangulation(model; tags=tag), 2))
cell_measure(model, tag) = sum(∫(1)Measure(Triangulation(model; tags=tag), 2))
label_measures(model) = (map(tag -> edge_measure(model, tag), ("boundary", "tag_5", "tag_6", "tag_7", "tag_8")),
                         cell_measure(model, "left"))

# On a hanging interface both the coarse edge and its halves are faces, so the interior tag is checked edge by edge.
function interface_is_x_half(model)
  X = Gridap.Geometry.get_node_coordinates(model)
  on_line = [all(v -> X[v][1] == 0.5, e) for e in get_faces(get_grid_topology(model), 1, 0)]
  get_face_mask(get_face_labeling(model), "interface", 1) == on_line
end

# Each side tag holds, in dimension 0, exactly the vertices strictly inside its side (corners have their own tags).
function side_vertices_on_their_line(model, base)
  X, X0 = Gridap.Geometry.get_node_coordinates(model), Gridap.Geometry.get_node_coordinates(base)
  labels = get_face_labeling(model)
  corner = reduce(.|, (get_face_mask(labels, tag, 0) for tag in ("tag_1", "tag_2", "tag_3", "tag_4")))
  all(("tag_5", "tag_6", "tag_7", "tag_8")) do tag
    a, b = X0[findall(get_face_mask(get_face_labeling(base), tag, 0))][[1, end]]
    on_line = [abs((b - a)[1] * (x - a)[2] - (b - a)[2] * (x - a)[1]) < 1e-14 for x in X]
    get_face_mask(labels, tag, 0) == (on_line .& .!corner)
  end
end

@testset "discrete_model $name" for (name, simplex) in (("QUAD", false), ("TRI", true))
  base = labelled_base(simplex)
  f = adapted_forest(base)
  model = discrete_model(f)

  @testset "the model is the active mesh" begin
    @test [Tuple(c) for c in get_cell_node_ids(model)] == active_cell_vertices(f)
    @test Gridap.Geometry.get_node_coordinates(model) == active_vertex_coordinates(f)
    @test num_cells(f) == num_cells(model) && maximum(cell_level(f)) > 0
    @test typeof(model) == typeof(discrete_model(MeshForest(base))) ==
          typeof(discrete_model(MeshForest(labelled_base(!simplex))))
  end

  @testset "labels keep their measure" begin
    @test all(map((a, b) -> all(isapprox.(a, b; atol=1e-14)), label_measures(model), label_measures(base)))
    @test interface_is_x_half(model) && side_vertices_on_their_line(model, base)
  end

  @testset "coarsening returns the labels of the base" begin
    while !isempty(adapt_mesh!(f; coarsen=:)) end
    base_entities = get_face_labeling(base).d_to_dface_to_entity
    @test get_face_labeling(discrete_model(f)).d_to_dface_to_entity == base_entities
  end
end

@testset "discrete_model 3D: vertices, edges and faces inherit the labels" for base in (rotated_cube(2),
                                                                                        shuffled_tetrahedra(2))
  f = MeshForest(base)
  for step in 1:3
    adapt_mesh!(f; refine=cells_close(discrete_model(f), Point(0.0, 0.3, 0.6), 0.6 * 0.5^step))
  end
  model = discrete_model(f)
  X, labels, topology = Gridap.Geometry.get_node_coordinates(model), get_face_labeling(model), get_grid_topology(model)
  for d in 0:2
    on(test) = [test(X[v]) for v in get_faces(topology, d, 0)]
    @test get_face_mask(labels, "side", d) == on(xs -> all(x -> x[1] == 0, xs))
    @test get_face_mask(labels, "boundary", d) == on(xs -> any(k -> any(b -> all(x -> x[k] == b, xs), (0, 1)), 1:3))
  end
end
