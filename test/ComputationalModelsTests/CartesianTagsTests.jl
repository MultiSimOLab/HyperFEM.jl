using Gridap.Geometry: get_face_mask, get_vertex_coordinates, get_grid_topology

@testset "CartesianTags in 2D" begin
  model = CartesianDiscreteModel((0, 2, 0, 1), (4, 2))
  labels = get_face_labeling(model)
  X = get_vertex_coordinates(get_grid_topology(model))
  # vertices of each tag against their coordinates (⁺: with the corners; without ⁺: only inside the side)
  on(f) = [f(x) for x in X]
  inner(f, g) = on(x -> f(x) && 0 < g(x))
  sides = ((CartesianTags.edge0Y, CartesianTags.edge0Y⁺, x -> x[1] == 0, x -> x[2] * (1 - x[2])),
           (CartesianTags.edge1Y, CartesianTags.edge1Y⁺, x -> x[1] == 2, x -> x[2] * (1 - x[2])),
           (CartesianTags.edgeX0, CartesianTags.edgeX0⁺, x -> x[2] == 0, x -> x[1] * (2 - x[1])),
           (CartesianTags.edgeX1, CartesianTags.edgeX1⁺, x -> x[2] == 1, x -> x[1] * (2 - x[1])))
  for (side, sideplus, f, g) in sides
    @test get_face_mask(labels, side, 0) == inner(f, g)
    @test get_face_mask(labels, sideplus, 0) == on(f)
  end
  for (c, p) in ((CartesianTags.corner00, (0, 0)), (CartesianTags.corner10, (2, 0)),
                 (CartesianTags.corner01, (0, 1)), (CartesianTags.corner11, (2, 1)))
    @test get_face_mask(labels, c, 0) == on(x -> Tuple(x) == p)
  end
end
