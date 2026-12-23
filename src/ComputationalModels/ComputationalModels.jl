module ComputationalModels
using HyperFEM.Backends
using HyperFEM.Backends: ConstrainedBackend, matrix_free
using HyperFEM.PhysicalModels
using HyperFEM.Solvers
using HyperFEM.Solvers: update_setup!

using Gridap
using Gridap.Helpers
using Gridap.TensorValues, Gridap.FESpaces, Gridap.Algebra
using Gridap.CellData, Gridap.Fields
import Gridap.ODEs: ∂t, ∂tt
using SparseArrays
using SparseArrays: getcolptr
using Gridap: createvtk
using Gridap.MultiField
using Gridap.FESpaces: get_assembly_strategy
import Gridap: solve!

using BlockArrays

using LinearAlgebra
using Printf
using WriteVTK

using HyperFEM.DiscreteModeling

include("BoundaryConditions.jl")
export Prescription
export Separable
export NonSeparable
export Coupling
export StageBlend
export BoundaryCondition
export BoundaryConditions
export MultiFieldBoundaryConditions
export get_tags
export get_masks
export get_space_functions
export get_time_derivative
export central_difference
export get_Neumann_dΓ
export NothingBC
export MultiFieldBC
export residual_Neumann
export NeumannConditions
export add_tag_from_vertex_filter!
export update_displacements!
export update_velocity!


include("DirichletApplicator.jl")
export dirichlet_applicator
export DirichletApplicator
include("FESpaces.jl")
export TrialFESpace
export TrialFESpace!
export TestFESpace
export level_spaces
include("MeshHierarchy.jl")
export MeshHierarchy
export num_levels
export level_model
export fine_model
export level_glue
export prolongation
export prolongations
include("Transfer.jl")
export PointLocation
export Transfer
export transfer!
export transfer_transpose!
export is_gather
include("MeshTransfer.jl")
include("QuadratureTransfer.jl")
export QuadratureTransfer

include("GridapExtras.jl")
export evaluate!

include("Drivers.jl")
include("Constraints.jl")
include("TimeStepping.jl")
include("LoadStepping.jl")
include("StaggeredModel.jl")
include("TimeSchemes.jl")
include("TransientModel.jl")
include("HarmonicModel.jl")
include("AdaptiveModels.jl")
export AdaptiveModel
export MeshAdaptivity
export get_cell_states
export HarmonicModel
export sweep!
export get_matrix
export get_vector
export TransientModel
export TimeScheme
export QuasiStatic
export BDF
export Theta
export GeneralizedAlpha
export Newmark
export HHT
export Midpoint
export CentralDifference
export SDIRK
export TimeContext
export field
export ∂t
export ∂tt
export at
export δfield
export δ∂t
export δ∂tt
export δat
export get_velocity
export get_previous_state
export get_energies
export get_acceleration
export TimeStepping
export AdaptiveStepping
export TimeStep
export LoadStepping
export LoadStep
export step!
export StaggeredModel
export StaggeredStepping
export StaggeredStep
export StaggeredLog
export Aitken
export IQNILS
export get_log
export StaticNonlinearModel
export StaticLinearModel
export NonlinearStepCache
export LinearSystemCache
export solve!
export dirichlet_preconditioning!
export get_state
export get_measure
export get_spaces
export get_applicators
export get_assemblers
export get_trial_space
export get_test_space

include("FieldWriters.jl")
export FieldWriter
export write_fields
export complex_fields
export level_db
public FieldNode, plan_field, field_key, node_values!, field_cells, NotFast

include("L2Projectors.jl")
export L2Projector
export L2_projection!
include("PostProcessors.jl")
export PostProcessor
export vtk_save
export get_pvd
export reset!
export get_step
export get_time
export get_history
export write_step
export is_write_step
export Every
export At
public WriteSchedule, due, PVDCollection
export interpolate_L2_field
export L2_projection
export component_LInf

end
