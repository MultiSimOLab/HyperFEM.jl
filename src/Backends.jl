"""
Assembly backends of HyperFEM: who evaluates and assembles the weak forms in the drivers (the state variables
are stored and updated as their type says: `CellState` or `KernelState`). [`LazyBackend`](@ref) (`:lazy`, the
default) is Gridap's lazy cell-by-cell evaluation; [`CompiledBackend`](@ref) (`:compiled`) the compiled,
threaded kernels of HyperFEMKernels, enabled by its extension (`using HyperFEMKernels`). Every `backend`
keyword accepts the symbol or the backend itself (`as_backend`).
"""
module Backends

export AbstractBackend, LazyBackend, CompiledBackend, as_backend, backend_name

"Supertype of the assembly backends; a backend is a singleton the drivers dispatch on."
abstract type AbstractBackend end

"Gridap's lazy evaluation of the weak forms (`FEOperator`, `SparseMatrixAssembler`); `backend = :lazy`."
struct LazyBackend <: AbstractBackend end

"""
    CompiledBackend(; jacobian = :assembled, nthreads = Threads.nthreads(), linear_maps = true)

The weak forms compiled into fused, threaded kernels by HyperFEMKernels (`KernelOperator`); `backend = :compiled`.
Needs `using HyperFEMKernels` (extension HyperFEMKernelsExt); without it every use fails with a clear error.

- `jacobian = :matrixfree`: the nonlinear drivers (and their Dirichlet projection) hand the Newton a matrix-free
  tangent that only a solver of the operator accepts (`HyperFEMKernels.MatrixFreeSolver`), with constraints too
  (condensed on the fly); the linear drivers and the structured level of `TransientModel` assemble.
- `nthreads`: threads of the assembly.
- `linear_maps = false`: dual numbers everywhere instead of the linear-map shortcut (to locate a difference
  with `:lazy`).
"""
struct CompiledBackend <: AbstractBackend
  jacobian::Symbol
  nthreads::Int
  linear_maps::Bool
  function CompiledBackend(; jacobian::Symbol=:assembled, nthreads::Int=Threads.nthreads(), linear_maps::Bool=true)
    jacobian in (:assembled, :matrixfree) ||
      error("HyperFEM: CompiledBackend: jacobian must be :assembled or :matrixfree (got :$jacobian)")
    nthreads >= 1 || error("HyperFEM: CompiledBackend: nthreads must be at least 1 (got $nthreads)")
    new(jacobian, nthreads, linear_maps)
  end
end

"""
    as_backend(b) -> AbstractBackend

The backend named by the symbol `:lazy` or `:compiled`, or `b` itself when it is already a backend.
"""
as_backend(b::AbstractBackend) = b
as_backend(s::Symbol) = s === :lazy ? LazyBackend() : s === :compiled ? CompiledBackend() :
    error("HyperFEM: unknown backend :$s (use :lazy or :compiled)")
as_backend(b) = error("HyperFEM: `backend` must be :lazy, :compiled or an AbstractBackend; got $(typeof(b))")

"Name of a backend as the symbol of its keyword (`:lazy`, `:compiled`)."
backend_name(::LazyBackend) = :lazy
backend_name(::CompiledBackend) = :compiled
backend_name(b::AbstractBackend) = nameof(typeof(b))

"""
    ConstrainedBackend(backend, constraints, condensation)

The backend of a model with constraints between dofs (hanging nodes, keyword `constraints` of the static drivers):
`backend` assembles on the full space, and the system is condensed with the constraints. `constraints` is what the
user gave (one object or a tuple per field); `condensation` the same in the numbering of the free dofs of the model.
Built by the drivers, not by the user.
"""
struct ConstrainedBackend{B<:AbstractBackend,C,K} <: AbstractBackend
  backend::B
  constraints::C
  condensation::K
end
backend_name(b::ConstrainedBackend) = backend_name(b.backend)
# whether the tangent is applied without assembling it
matrix_free(b::CompiledBackend) = b.jacobian === :matrixfree
matrix_free(b::ConstrainedBackend) = matrix_free(b.backend)
matrix_free(::AbstractBackend) = false
not_available(b::ConstrainedBackend, what::String) = not_available(b.backend, what)

"Error of a backend whose implementation is not loaded or does not cover `what`."
not_available(b::AbstractBackend, what::String) =
    error("HyperFEM: backend :$(backend_name(b)) is not available for $what")
not_available(::CompiledBackend, what::String) =
    error("HyperFEM: the compiled backend is not loaded for $what; `using HyperFEMKernels` enables it")

end # module
