
"""
Create a new tag from a geometry and a coordinate-based filter function.
The filter function takes in vertex coordinates and returns a boolean values. A geometrical 
entity is tagged if all its vertices pass the filter.

Works with any `DiscreteModel` (Cartesian, unstructured, or adapted models returned by
`Gridap.Adaptivity.refine`). Throws an `ArgumentError` if `tag` already exists in `labels`.
Returns `labels`.

# See also
- `Gridap.Geometry.face_labeling_from_vertex_filter`
- `Base.merge!(::Gridap.Geometry.FaceLabeling, ::Gridap.Geometry.FaceLabeling)`
"""
function add_tag_from_vertex_filter!(
            labels::Gridap.Geometry.FaceLabeling,
            tag::String,
            geometry::Gridap.Geometry.DiscreteModel,
            filter::Function)
  if tag in Gridap.Geometry.get_tag_name(labels)
    throw(ArgumentError("tag \"$tag\" already exists in the face labeling"))
  end
  # The labeling of a model returned by `Gridap.Adaptivity.refine` shares the per-tag entity
  # vectors with the labeling of its parent model (shallow copy), and `merge!` pushes into
  # them. Own them first so that tagging one model never changes the tags of the other.
  tag_to_entities = labels.tag_to_entities
  for i in eachindex(tag_to_entities)
    tag_to_entities[i] = copy(tag_to_entities[i])
  end
  topo = Gridap.Geometry.get_grid_topology(geometry)
  new_labels = Gridap.Geometry.face_labeling_from_vertex_filter(topo, tag, filter)
  merge!(labels, new_labels)
end


