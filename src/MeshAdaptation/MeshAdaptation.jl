"""
Adaptive refinement and coarsening of meshes with hanging nodes.

A [`MeshForest`](@ref) keeps one refinement tree per cell of a base mesh. The active mesh is the set of leaves;
[`adapt_mesh!`](@ref) refines and coarsens it, keeping neighbouring leaves at most one level apart (2:1 balance).
"""
module MeshAdaptation

using Gridap
using Gridap.Geometry
using Gridap.ReferenceFEs
using Gridap.Arrays: Table

export MeshForest
export MeshChange
export adapt_mesh!
export cell_level

public RedRefinement

include("RefinementRules.jl")
include("MeshForests.jl")
include("MeshChanges.jl")
include("Adaptation.jl")

end
