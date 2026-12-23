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
are parts of that time. Public: another driver (HyperShape's `OptPostProcessor`) can keep its own collection and pass
it to a [`FieldWriter`](@ref) as `collection`.
"""
mutable struct PVDCollection
  path::String
  times::Vector{Float64}
  files::Vector{String}
  lock::ReentrantLock             # entries may come from the tasks of asynchronous writers
end

PVDCollection(path::AbstractString) = PVDCollection(String(path), Float64[], String[], ReentrantLock())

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
  push!(c.times, tf)
  push!(c.files, rel)
  try
    _save(c)
  catch
    pop!(c.times); pop!(c.files)       # an entry that is not on disk is not in the collection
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
    order = sortperm(collect(zip(c.times, c.files)))   # parts of a time by file name, whatever order they came in
    for (k, i) in enumerate(order)
      t, f = c.times[i], c.files[i]
      part = count(j -> c.times[order[j]] == t, 1:k-1)
      println(io, "    <DataSet timestep=\"", _fmt(t), "\" part=\"", part, "\" file=\"", _escape(f), "\"/>")
    end
    println(io, "  </Collection>")
    println(io, "</VTKFile>")
  end
  mv(tmp, c.path; force=true)
  c
end

# ---------------------------------------------------------------------------------------------------------------
# When to write

"""
    WriteSchedule

Steps at which [`write_step`](@ref) writes: [`Every`](@ref), [`At`](@ref), or a tuple of them (any). A new schedule
is a subtype with a method `due(s, post) -> Bool`.
"""
abstract type WriteSchedule end

"`Every(n)`: write at the steps n, 2n, 3n, ..."
struct Every <: WriteSchedule
  n::Int
  Every(n::Integer) = n >= 1 ? new(n) : throw(ArgumentError("HyperFEM: Every(n) needs n >= 1"))
end

"""
    At(times)

Write at the first step that reaches each of `times` (stage Λ or time t): `(Every(5), At(1.0))` also writes the
last step of a load stepping that reaches Λ = 1 (`At(t_end)` in time).
"""
struct At <: WriteSchedule
  times::Vector{Float64}
  function At(ts)
    v = ts isa Real ? [Float64(ts)] : all(x -> x isa Real, ts) ? collect(Float64, ts) : Float64[NaN]
    all(isfinite, v) && !isempty(v) || throw(ArgumentError("HyperFEM: At needs finite times (got $ts)"))
    new(v)
  end
end

due(s::Every, p) = get_step(p) % s.n == 0
function due(s::At, p)                              # without state: robust to bisection and to rounding of Λ
  now = get_time(p)
  prev = get_step(p) == 1 ? -Inf : p.Λ[end-1]
  any(t -> (tol = 1e-9 * abs(t); prev < t - tol <= now), s.times)   # relative: also for small times
end
due(s::Tuple, p) = any(x -> due(x, p), s)

"`due(s::WriteSchedule, post) -> Bool`: whether the schedule `s` selects the current step of `post`."
due

const _WRITER_OPTIONS = (:format, :precision, :compress, :async, :maxpending)

# a wrong schedule or writer option is an error when the post-processor is built, not after the first steps
_check_when(w::WriteSchedule) = w
_check_when(w::Tuple{WriteSchedule,Vararg{WriteSchedule}}) = w
_check_when(w) = throw(ArgumentError("HyperFEM: `when` is Every(n), At(times) or a tuple of them (got $w)"))
function _check_writer(o::NamedTuple)
  all(in(_WRITER_OPTIONS), keys(o)) ||
    throw(ArgumentError("HyperFEM: the options of `writer` are $(join(_WRITER_OPTIONS, ", ")) (got $(keys(o)))"))
  get(o, :format, :vtu) in (:vtu, :vtkhdf) && get(o, :precision, Float64) in (Float32, Float64) &&
    get(o, :compress, false) isa Bool && get(o, :async, false) isa Bool && get(o, :maxpending, 2) isa Integer ||
    throw(ArgumentError("HyperFEM: wrong value of an option of `writer` (got $o)"))
  o
end

struct _StepOutput{S,O<:NamedTuple}                 # schedule, options and writers of `write_step`
  when::S
  options::O
  writers::Dict{String,FieldWriter}
end

# ---------------------------------------------------------------------------------------------------------------
# Post-processor

"""
    PostProcessor(f, model; filepath=nothing, name="Results", when=Every(1), writer=(;))
    PostProcessor()

Calls `f(post)` after every converged step of `solve!(model; post)`; a `NamedTuple` returned by `f` is recorded
(see [`get_history`](@ref)). `get_state`, `get_step` and `get_time` give the state, the number and the stage (or
time) of the step. With `filepath`, [`write_step`](@ref) writes fields at the steps selected by `when` (`Every`,
`At`) with the options `writer` of [`FieldWriter`](@ref) (`format`, `precision`, `compress`, `async`, `maxpending`),
and `get_pvd(post)` is the ParaView collection `<filepath>/<name>.pvd`. `PostProcessor()` does nothing. Inside a
`StaggeredModel`, give the post-processor to its `solve!`: those of the inner models run in every pass.
"""
struct PostProcessor{M,F} <: AbstractPostProcessor
  model::M
  callback::F
  filepath::Union{Nothing,String}
  name::String
  pvd::Base.RefValue{Union{Nothing,PVDCollection}}
  Λ::Vector{Float64}
  records::Vector{Tuple{Int,NamedTuple}}         # (step, value returned by the callback)
  output::_StepOutput
end

function _new_post(model, f, filepath, name, when, writer)
  pvd = filepath === nothing ? nothing : PVDCollection(joinpath(filepath, name * ".pvd"))   # saved by `reset!`
  PostProcessor(model, f, filepath, String(name), Ref{Union{Nothing,PVDCollection}}(pvd), Float64[],
                Tuple{Int,NamedTuple}[], _StepOutput(when, writer, Dict{String,FieldWriter}()))
end

PostProcessor() = _new_post(nothing, Returns(nothing), nothing, "Results", Every(1), (;))

function PostProcessor(f, model::ComputationalModel; filepath::Union{Nothing,AbstractString}=nothing,
                       name::AbstractString="Results", when=Every(1), writer::NamedTuple=(;))
  (isempty(name) || occursin('/', name) || occursin('\\', name)) &&
    throw(ArgumentError("HyperFEM: `name` must be a file name without path separators (got \"$name\")"))
  _check_when(when); _check_writer(writer)
  # absolute: a change of directory during the run does not move the output
  _new_post(model, f, filepath === nothing ? nothing : abspath(filepath), name, when, writer)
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
  _close_writers(p; quiet=true)                     # left by a previous run that did not finish
  empty!(p.Λ)
  empty!(p.records)
  c = p.pvd[]
  if c !== nothing
    mkpath(p.filepath)
    lock(c.lock) do
      empty!(c.times); empty!(c.files)
      _save(c)
    end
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
  c === nothing && throw(ArgumentError("HyperFEM: the post-processor has no collection (it needs `filepath`)"))
  c
end

"""
    vtk_save(post::PostProcessor)

Finishes the output of `post`: closes the writers of [`write_step`](@ref), waiting for pending writes, and throws the
error of a failed write (called by `solve!`; the collection is written after every entry).
"""
vtk_save(::PostProcessor{Nothing}) = nothing
_close_writers(::AbstractPostProcessor; quiet::Bool) = nothing
vtk_save(p::PostProcessor) = _close_writers(p; quiet=false)

# on failure or interruption the writers are closed without hiding the original exception
function _close_writers(p::PostProcessor; quiet::Bool)
  ws = p.output.writers
  isempty(ws) && return nothing
  err = nothing
  for w in values(ws)
    try
      close(w)
    catch e
      e isa InterruptException && rethrow()        # the writers left are closed by the `finally` or by `reset!`
      if quiet || err !== nothing
        @error "HyperFEM: a write of the post-processor failed" exception = e
      else
        err = e
      end
    end
  end
  empty!(ws)
  err === nothing || throw(err)
  nothing
end

"""
    write_step(post, Ω, "u" => uh, ...; name=post.name)
    write_step(post, w::FieldWriter, "u" => uh, ...)

Writes the fields at the current step of `post` when the step is selected by its `when` (see
[`is_write_step`](@ref)): file `<filepath>/<name>_<step>.vtu`, added to `get_pvd(post)` at the stage or time of
the step, or a new step of `<filepath>/<name>.vtkhdf`. The writer of `name` is built at the first call on `Ω`, with
the options `writer` of `post`, and closed by `solve!`; a writer of the user (`w`) is closed by the user.
"""
function write_step(p::PostProcessor, Ω::Triangulation, fields::Pair...; name::AbstractString=p.name)
  is_write_step(p) || return nothing
  w = get!(p.output.writers, String(name)) do
    opts = p.output.options
    collection = _collection(Val(get(opts, :format, :vtu)), p)
    FieldWriter(Ω, joinpath(p.filepath, name); opts..., collection)
  end
  _same_cells(w.Ω, Ω) || throw(ArgumentError("HyperFEM: \"$name\" is written on another triangulation: give it its own `name`"))
  write_fields(w, get_time(p), fields...; index=get_step(p))
end

# the same cells of the background model, in the same order: a triangulation built again at every step (`tags=…`)
function _same_cells(a::Triangulation, b::Triangulation)
  a === b && return true
  D = num_cell_dims(a)
  (num_cell_dims(b) == D && num_cells(a) == num_cells(b) && get_background_model(a) === get_background_model(b)) ||
    return false
  ga, gb = get_glue(a, Val(D)), get_glue(b, Val(D))
  ga !== nothing && gb !== nothing && ga.tface_to_mface == gb.tface_to_mface
end

function write_step(p::PostProcessor, w::FieldWriter, fields::Pair...)
  is_write_step(p) || return nothing
  write_fields(w, get_time(p), fields...; index=get_step(p))
end

_collection(::Val{:vtkhdf}, p) = nothing                  # every step in one file
_collection(::Val, p) = get_pvd(p)

"`is_write_step(post)`: whether `write_step` writes at this step (`filepath` given and the step selected by `when`)."
is_write_step(p::PostProcessor) = p.filepath !== nothing && get_step(p) > 0 && due(p.output.when, p)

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
    interpolate_L2_field(x, dΩ, [Ω₂], [T]; [order=1], [mass], [backend=:lazy], [constraints])

Projects `x` onto the continuous space of order `order` over the triangulation of `dΩ` with an [`L2Projector`](@ref)
(by default lumped mass for `order = 1`: the value at a node is the average of `x` weighted by its shape function;
consistent mass for `order > 1`; `mass`, `backend` and `constraints` as in [`L2Projector`](@ref)), and interpolates the result into the continuous space of `Ω₂` if given; the type `T` is
inferred from `x`. Each call builds the projector again: to project at every step, build an
[`L2Projector`](@ref) once and call [`L2_projection`](@ref).
"""
function interpolate_L2_field(x, dΩ::Measure, Ω₂::Triangulation=_get_triangulation(dΩ), T::Type=_get_cell_field_type(x, dΩ); order::Int=1,
                              mass::Symbol=order == 1 ? :lumped : :consistent, backend=:lazy, constraints=nothing)
  order ≥ 1 || throw(ArgumentError("The order must be greater or equal than 1. Got $order"))
  P = L2Projector(dΩ; order, mass, backend, constraints)
  x = _as_cellfield(x, dΩ)
  xh = _project(P, x, isconcretetype(T) ? T : _get_cell_field_type(x, dΩ))
  Ω₂ === _get_triangulation(dΩ) && return xh
  interpolate_everywhere(xh, FESpace(Ω₂, ReferenceFE(lagrangian, T, order), conformity=:H1))
end

"""
    L2_projection(u, V, dΩ)

Perform an L2 projection of a field `u` onto a finite element
space `V` defined over the domain `Ω` with measure `dΩ`. It assembles and factorises the mass at each call: to
project at every step, build an [`L2Projector`](@ref) once.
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
