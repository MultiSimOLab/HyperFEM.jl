abstract type AbstractPostProcessor end
get_pvd(::AbstractPostProcessor) = @abstractmethod
vtk_save(::AbstractPostProcessor) = @abstractmethod

# ---------------------------------------------------------------------------------------------------------------
# ParaView collection

"""
    PVDCollection(path)

ParaView collection (`.pvd`), what `get_pvd(post)` returns, written again (under a temporary name, then renamed) after
every entry: it can be opened while the simulation runs and stays valid if the run stops. `c[t] = createvtk(…)` saves
the file and adds it at time `t`; `c[t] = "file"` adds a file written by other means. Several entries at the same time
are parts of that time.
"""
mutable struct PVDCollection
  path::String
  times::Vector{Float64}
  files::Vector{String}
  parts::Vector{Int}
  lock::ReentrantLock             # entries may come from the tasks of asynchronous writers
end

PVDCollection(path::AbstractString) = PVDCollection(String(path), Float64[], String[], Int[], ReentrantLock())

Base.length(c::PVDCollection) = length(c.times)

function Base.setindex!(c::PVDCollection, file::AbstractString, t::Real)
  lock(() -> _add!(c, file, t), c.lock)
  c
end

function _add!(c::PVDCollection, file, t)
  tf = Float64(t)
  rel = relpath(abspath(file), dirname(abspath(c.path)))
  any(i -> c.times[i] == tf && c.files[i] == rel, eachindex(c.times)) &&
    throw(ArgumentError("HyperFEM: the collection already has $rel at time $(_fmt(tf)): give each file its own name"))
  push!(c.parts, count(==(tf), c.times))
  push!(c.times, tf)
  push!(c.files, rel)
  try
    _save(c)
  catch
    pop!(c.parts); pop!(c.times); pop!(c.files)       # an entry that is not on disk is not in the collection
    rethrow()
  end
end

function Base.setindex!(c::PVDCollection, vtk, t::Real)
  files = WriteVTK.vtk_save(vtk)
  files isa AbstractString && (files = [files])
  par = filter(f -> endswith(f, ".pvtu"), files)
  for f in (isempty(par) ? files : par)
    c[t] = f
  end
  c
end

_fmt(t::Float64) = isinteger(t) && abs(t) < 2.0^53 ? string(Int(t)) : string(t)
_escape(f) = replace(f, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;")

function _save(c::PVDCollection)
  tmp = c.path * ".tmp"
  open(tmp, "w") do io
    println(io, "<?xml version=\"1.0\" encoding=\"utf-8\"?>")
    println(io, "<VTKFile type=\"Collection\" version=\"1.0\" byte_order=\"LittleEndian\">")
    println(io, "  <Collection>")
    for (t, part, f) in zip(c.times, c.parts, c.files)
      println(io, "    <DataSet timestep=\"", _fmt(t), "\" part=\"", part, "\" file=\"", _escape(f), "\"/>")
    end
    println(io, "  </Collection>")
    println(io, "</VTKFile>")
  end
  mv(tmp, c.path; force=true)
  c
end

# ---------------------------------------------------------------------------------------------------------------
# Post-processor

"""
    PostProcessor(f, model; filepath=nothing, name="Results")
    PostProcessor()

Calls `f(post)` after every converged step of `solve!(model; post)`; a `NamedTuple` returned by `f` is recorded
(see [`get_history`](@ref)). With `filepath`, `get_pvd(post)` is the ParaView collection `<filepath>/<name>.pvd`,
written again after every entry. `get_state`, `get_step` and `get_time` give the state, the number and the stage
(or time) of the step; `post.Λ` holds the stages of the steps. `PostProcessor()` does nothing. Inside a
`StaggeredModel`, the post-processor of an inner model starts again in every pass (output per step: `on_step`).
"""
struct PostProcessor{M,F} <: AbstractPostProcessor
  model::M
  callback::F
  filepath::Union{Nothing,String}
  name::String
  pvd::Base.RefValue{Union{Nothing,PVDCollection}}
  Λ::Vector{Float64}
  records::Vector{Tuple{Int,NamedTuple}}         # (step, value returned by the callback)
end

_new_post(model, f, filepath, name) = PostProcessor(model, f, filepath, String(name),
  Ref{Union{Nothing,PVDCollection}}(nothing), Float64[], Tuple{Int,NamedTuple}[])

PostProcessor() = _new_post(nothing, Returns(nothing), nothing, "Results")

function PostProcessor(f, model::ComputationalModel; filepath::Union{Nothing,AbstractString}=nothing,
                       name::AbstractString="Results")
  (isempty(name) || occursin('/', name) || occursin('\\', name)) &&
    throw(ArgumentError("HyperFEM: `name` must be a file name without path separators (got \"$name\")"))
  # absolute: a change of directory during the run does not move the output
  _new_post(model, f, filepath === nothing ? nothing : abspath(filepath), name)
end

PostProcessor(::ComputationalModel, f; kwargs...) = throw(ArgumentError(
  "HyperFEM: `PostProcessor(model, f; is_vtk, filepath)` was replaced by `PostProcessor(f, model; filepath, name)`"))

# the default post-processor of `solve!`: it keeps no state, so one object serves every solve
const _NO_POST = PostProcessor()

(::PostProcessor{Nothing})(Λ) = nothing

function (p::PostProcessor)(Λ)
  push!(p.Λ, Λ)
  _record!(p, p.callback(p))
  nothing
end

function _record!(p::PostProcessor, r::NamedTuple)
  (haskey(r, :step) || haskey(r, :time)) &&
    throw(ArgumentError("HyperFEM: `step` and `time` are columns of `get_history`: rename them in the callback"))
  push!(p.records, (get_step(p), r))
  nothing
end
_record!(p::PostProcessor, r) = nothing

"""
    reset!(post::PostProcessor)

Empties the stages and the records of `post` and starts its collection again (called by `solve!`).
"""
reset!(p::PostProcessor{Nothing}) = p

function reset!(p::PostProcessor)
  empty!(p.Λ)
  empty!(p.records)
  if p.filepath !== nothing
    mkpath(p.filepath)
    p.pvd[] = _save(PVDCollection(joinpath(p.filepath, p.name * ".pvd")))
  end
  p
end

"""
    get_pvd(post::PostProcessor)

The ParaView collection of `post` (with `filepath`): `get_pvd(post)[t] = createvtk(…)` writes a file and adds it at
time `t`.
"""
function get_pvd(p::PostProcessor)
  c = p.pvd[]
  c === nothing && throw(ArgumentError("HyperFEM: the post-processor has no collection " *
    "(it needs `filepath`, and it is started by `solve!`)"))
  c
end

"`vtk_save(post)`: nothing to do, the collection of `post` is written after every entry (called by `solve!`)."
vtk_save(::PostProcessor) = nothing

get_state(p::PostProcessor) = get_state(p.model)

"Number of the current step of the post-processor (1 at the first converged step)."
get_step(p::PostProcessor) = length(p.Λ)

"Stage Λ (or time t) of the current step of the post-processor."
get_time(p::PostProcessor) = p.Λ[end]

"""
    get_history(post::PostProcessor) -> NamedTuple

The values returned by the callback as columns, with the step and the stage (or time) of each one:
`(; step, time, λx, σΓ)` for a callback that returns `(; λx, σΓ)`.
"""
function get_history(p::PostProcessor)
  steps = Int[first(r) for r in p.records]
  base = (; step=steps, time=p.Λ[steps])
  isempty(p.records) && return base
  ks = keys(last(first(p.records)))
  all(r -> keys(last(r)) == ks, p.records) ||
    throw(ArgumentError("HyperFEM: the callback of the post-processor returned NamedTuples with different keys"))
  merge(base, NamedTuple{ks}(map(k -> [last(r)[k] for r in p.records], ks)))
end

function _get_cell_field_type(f::CellField, dΩ::Measure)
  pts = get_cell_points(dΩ)
  f_x = f(pts)
  T = eltype(Gridap.Arrays.testitem(f_x))
  return T
end

function _get_triangulation(dΩ::Measure)
  get_triangulation(Gridap.CellData.get_cell_quadrature(dΩ))
end

"""
    interpolate_L2_field(x, dΩ, [Ω₂], [T]; [order=1])

Projects `x` onto a discontinuous space of order `order-1` over the triangulation of `dΩ` and interpolates the result
into a continuous space of order `order` (over `Ω₂` if given); the type `T` is inferred from `x`. At a node shared by
several cells the value is that of one of them (the last visited), not an average: for fields that jump between
elements use [`L2_projection`](@ref) onto a continuous space; for scalar metrics integrate `x` directly.
"""
function interpolate_L2_field(x, dΩ::Measure, Ω₂::Triangulation=_get_triangulation(dΩ), T::Type=_get_cell_field_type(x, dΩ); order::Int=1)
  order ≥ 1 || throw(ArgumentError("The order must be greater or equal than 1. Got $order"))
  Ω₁ = get_triangulation(Gridap.CellData.get_cell_quadrature(dΩ))
  refL2 = ReferenceFE(lagrangian, T, order - 1)
  reffe = ReferenceFE(lagrangian, T, order)
  VL2 = FESpace(Ω₁, refL2, conformity=:L2)
  VH1 = FESpace(Ω₂, reffe, conformity=:H1)
  interpolate_everywhere(L2_projection(x, VL2, dΩ), VH1)
end

"""
    L2_projection(u, V, dΩ)

Perform an L2 projection of a field `u` onto a finite element
space `V` defined over the domain `Ω` with measure `dΩ`.
"""
function L2_projection(u, V, dΩ::Measure)
  a(w, v) = ∫(w ⊙ v) * dΩ
  l(v)    = ∫(v ⊙ u) * dΩ
  op      = AffineFEOperator(a, l, V, V)
  solve(op)
end

"""
    component_LInf(u, direction, [Ω])::Float64

Calculate the maximum absolute value of a component of a vector-valued field `u`.
The `direction` can be a symbol (`:x`, `:y` or `:z`), a component index or a `VectorValue`.
The field is evaluated at the nodes of a first order discontinuous space over `Ω`,
so for higher order fields this is an approximation of the L-inf norm.
By default, Ω is the triangulation where the function is defined.
It could be useful to find the maximum displacement.

# Examples
    x_max = component_LInf(uh, :x)
    y_max = component_LInf(uh, 2)
    d_max = component_LInf(uh, VectorValue(1.0, 1.0, 0.0) / √2)
"""
function component_LInf(u, n::VectorValue, Ω::Triangulation=get_triangulation(u))
  reffe = ReferenceFE(lagrangian, Float64, 1)
  V = FESpace(Ω, reffe, conformity=:L2)
  un = interpolate_everywhere(u ⋅ n, V)
  norm(get_free_dof_values(un), Inf)
end

function component_LInf(u, i::Integer, Ω::Triangulation=get_triangulation(u))
  D = num_point_dims(Ω)
  1 ≤ i ≤ D || throw(ArgumentError("Component must be in 1:$D. Got $i"))
  n = VectorValue(ntuple(j -> Float64(j == i), D))
  component_LInf(u, n, Ω)
end

function component_LInf(u, direction::Symbol, Ω::Triangulation=get_triangulation(u))
  i = findfirst(==(direction), (:x, :y, :z))
  isnothing(i) && throw(ArgumentError("Direction must be either :x, :y or :z. Got $direction"))
  component_LInf(u, i, Ω)
end
