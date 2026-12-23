# Fast field writer: the mesh is built once (one point per vertex of the grid, not one per cell and vertex as
# createvtk) and the values are read from the degrees of freedom. VTU: one file per step, optionally added to a
# collection (the `.pvd` of `get_pvd(post)`). VTKHDF: one file with every step (ext/HyperFEMHDF5Ext.jl).

using Gridap.ReferenceFEs: num_dims, is_n_cube, num_vertices, get_vertex_coordinates, get_polytope
using Gridap.Geometry: get_background_model, get_glue, num_cell_dims, num_point_dims, get_grid, get_reffes,
  get_node_coordinates, get_cell_node_ids
using Gridap.Arrays: array_cache, getindex!
using Gridap.FESpaces: get_fe_dof_basis, get_cell_dof_ids, get_dirichlet_dof_values, get_fe_space
using Gridap.TensorValues: MultiValue, num_indep_components

"""
    NotFast(msg)

Thrown by [`plan_field`](@ref) when a field has no fast path: the writer then evaluates it with Gridap.
"""
struct NotFast <: Exception
  msg::String
end

# ---------------------------------------------------------------------------------------------------------------
# Mesh

struct WriterMesh{C<:AbstractVector{<:WriteVTK.MeshCell},V}
  points::Matrix{Float64}          # 3 × np (always Float64)
  cn::Matrix{Int32}                # nv × nc: writer point of each vertex of each cell, in Gridap's vertex order
  nv::Int
  cells::C                         # concrete element type: WriteVTK is slow with an abstract one
  verts::V                         # reference coordinates of the vertices (Gridap order)
end

npoints(m::WriterMesh) = size(m.points, 2)
ncells(m::WriterMesh) = size(m.cn, 2)

const _VTK = WriteVTK.VTKCellTypes

# Gridap vertex order -> VTK order (n-cubes are numbered lexicographically in Gridap)
function _vtk_order(p)
  D = num_dims(p)
  if is_n_cube(p)
    D == 1 && return [1, 2], _VTK.VTK_LINE
    D == 2 && return [1, 2, 4, 3], _VTK.VTK_QUAD
    D == 3 && return [1, 2, 4, 3, 5, 6, 8, 7], _VTK.VTK_HEXAHEDRON
  else
    D == 2 && return [1, 2, 3], _VTK.VTK_TRIANGLE
    D == 3 && return [1, 2, 3, 4], _VTK.VTK_TETRA
  end
  throw(ArgumentError("FieldWriter: cell type not supported (use createvtk)"))
end

function WriterMesh(Ω::Triangulation)
  grid = get_grid(Ω)
  reffes = get_reffes(grid)
  length(reffes) == 1 ||
    throw(ArgumentError("FieldWriter: one cell type per triangulation (use createvtk for mixed meshes)"))
  num_cell_dims(Ω) == num_point_dims(Ω) ||
    throw(ArgumentError("FieldWriter: the cells of Ω must have the dimension of the space (createvtk on boundaries)"))
  p = get_polytope(only(reffes))
  perm, wt = _vtk_order(p)
  cn, pts = _mesh_arrays(get_node_coordinates(grid), get_cell_node_ids(grid), num_vertices(p))
  nv = size(cn, 1)
  cells = _mesh_cells(wt, cn, perm, Val(nv))
  WriterMesh(pts, cn, nv, cells, get_vertex_coordinates(p))
end

# function barrier (the cell type is only known at run time)
_mesh_cells(wt, cn, perm, ::Val{N}) where {N} =
  [WriteVTK.MeshCell(wt, ntuple(a -> Int(cn[perm[a], c]), Val(N))) for c in 1:size(cn, 2)]

function _mesh_arrays(X::AbstractArray{<:VectorValue{D}}, cnl, nv) where {D}
  nc = length(cnl)
  g2w = zeros(Int32, length(X))
  cn = zeros(Int32, nv, nc)
  np = 0
  cache = array_cache(cnl)
  for c in 1:nc
    ids = getindex!(cache, cnl, c)
    for a in 1:nv                                   # the vertices are the first nodes of a Lagrangian cell
      g = ids[a]
      g2w[g] == 0 && (np += 1; g2w[g] = np)
      cn[a, c] = g2w[g]
    end
  end
  pts = zeros(3, np)
  for (g, w) in enumerate(g2w)
    w == 0 && continue
    x = X[g]
    for d in 1:D
      pts[d, w] = x[d]
    end
  end
  cn, pts
end

# ---------------------------------------------------------------------------------------------------------------
# Evaluation plans: how to get the values of a field at the points (or cells) of the writer mesh

"""
    FieldNode{T}

Plan to evaluate one field on the mesh of a [`FieldWriter`](@ref): values of type `T` at its points (field
`loc = :point`) or cells (`loc = :cell`), or a constant (`loc = :any`). Built by [`plan_field`](@ref), evaluated by
[`node_values!`](@ref). A package adds a kind of field with a subtype and methods of these two and of
[`field_key`](@ref); it can read `w.Ω` and `w.mesh.cn` (writer point of each vertex of each cell).
"""
abstract type FieldNode{T} end

Base.eltype(::FieldNode{T}) where {T} = T

struct _Leaf{F,T,S} <: FieldNode{T}  # values gathered from the dof vectors of an FE function
  f::F
  ids::Matrix{Int32}               # ncomp × n; >0 free dof, <0 Dirichlet dof, 0 outside the triangulation of the field
  loc::Symbol                      # :point or :cell
  buf::Matrix{S}                   # Float64, or ComplexF64 for a complex-valued space
end

struct _ConstNode{T} <: FieldNode{T}   # a constant in an operation (`1 - ρ`, `2ρ`)
  v::T
  loc::Symbol                      # :any
end

struct _OpNode{O,A<:Tuple,T} <: FieldNode{T}   # a pointwise operation on fast nodes
  op::O
  args::A
  loc::Symbol
  buf::Vector{T}
end

struct _LazyNode{F,P,T} <: FieldNode{T}   # any CellField: evaluated by Gridap at the vertices, averaged at the points
  f::F
  pts::P
  cn::Matrix{Int32}
  cnt::Vector{Int32}
  loc::Symbol
  buf::Vector{T}
end

"""
    field_key(f) -> UInt

Key of a field: when a field written under the same name has the key of the previous step, its plan is reused. The
same FE functions, operations and constants give the same key, also when `E ∘ uh` is built again at every step.
"""
field_key(f::Gridap.FESpaces.SingleFieldFEFunction) = hash(objectid(f))
field_key(f::Gridap.CellData.OperationCellField) =
  hash(objectid(_op(f)), foldl((h, a) -> hash(field_key(a), h), f.args; init=hash(:op)))
field_key(f) = (c = _constant(f); c === nothing ? hash(objectid(f)) : hash(c, hash(:const)))

_op(f::Gridap.CellData.OperationCellField) = f.op isa Operation ? f.op.op : f.op

# the value of a constant CellField (a number in an operation), or nothing
function _constant(f)
  f isa CellField || return nothing
  d = get_data(f)
  d isa Gridap.Arrays.Fill || return nothing
  v = d.value
  v isa Gridap.Fields.ConstantField ? v.value : nothing
end

function _basis_valtype(::Gridap.ReferenceFEs.LagrangianDofBasis{P,V}) where {P,V}
  V <: MultiValue && return _concrete(Gridap.TensorValues.change_eltype(V, Float64))
  V <: Real || throw(NotFast("values of type $V"))
  Float64
end

# a tensor type declared without its number of components (`SymTensorValue{2,Float64}`): Gridap keeps it so in
# the dof basis of order 0
function _concrete(T)
  isconcretetype(T) && return T
  C = try
    typeof(zero(T))
  catch
    throw(NotFast("values of type $T"))
  end
  isconcretetype(C) || throw(NotFast("values of type $T"))
  C
end
_dof_component(x::MultiValue, k) = x.data[k]
_dof_component(x, k) = x

function _dof_ids(w, V, allow_outside)
  mesh = w.mesh
  V isa Gridap.FESpaces.FESpaceWithLinearConstraints && throw(NotFast("a space with linear constraints"))
  c2f = field_cells(w, get_triangulation(V))
  b = get_data(get_fe_dof_basis(V))[1]
  b isa Gridap.ReferenceFEs.LagrangianDofBasis || throw(NotFast("not a Lagrangian space"))
  T = _basis_valtype(b)
  K = num_indep_components(T)
  v2n = length(b.nodes) == 1 ? nothing : [findfirst(x -> sum(abs, Tuple(x - v)) < 1e-12, b.nodes) for v in mesh.verts]
  v2n !== nothing && any(isnothing, v2n) && throw(NotFast("the space has no nodes at the vertices"))
  cd, n2d = get_cell_dof_ids(V), b.node_and_comp_to_dof
  ids = v2n === nothing ? _cell_ids(mesh, cd, n2d, Val(K), c2f, allow_outside) :
                          _point_ids(mesh, cd, n2d, Int.(v2n), Val(K), c2f, allow_outside)
  ids, v2n === nothing ? :cell : :point, T
end

const _MAX_SPACES = 16

const _OUTSIDE = "FieldWriter: a field is not defined on every cell of Ω; write it on its own triangulation"

function _cell_ids(mesh, cd, n2d, ::Val{K}, c2f, allow_outside) where {K}
  nc = ncells(mesh)
  ids = zeros(Int32, K, nc)
  cache = array_cache(cd)
  for c in 1:nc
    fc = c2f === nothing ? c : c2f[c]
    fc == 0 && (allow_outside ? continue : throw(ArgumentError(_OUTSIDE)))
    d = getindex!(cache, cd, fc)
    for k in 1:K
      ids[k, c] = d[_dof_component(n2d[1], k)]
    end
  end
  ids
end

function _point_ids(mesh, cd, n2d, v2n, ::Val{K}, c2f, allow_outside) where {K}
  nc, nv = ncells(mesh), mesh.nv
  ids = zeros(Int32, K, npoints(mesh))
  cache = array_cache(cd)
  for c in 1:nc
    fc = c2f === nothing ? c : c2f[c]
    fc == 0 && (allow_outside ? continue : throw(ArgumentError(_OUTSIDE)))
    d = getindex!(cache, cd, fc)
    for a in 1:nv, k in 1:K
      i = d[_dof_component(n2d[v2n[a]], k)]
      j = mesh.cn[a, c]
      ids[k, j] == 0 || ids[k, j] == i || throw(NotFast("discontinuous space"))
      ids[k, j] = i
    end
  end
  ids
end

# cell of the background model of Ωd covered by each cell of Ω (0 outside Ωd)
function _cell_map(Ωd, Ω)
  D = num_cell_dims(Ω)
  num_cell_dims(Ωd) == D || throw(ArgumentError("FieldWriter: a field and Ω have different dimensions"))
  gd, g = get_glue(Ωd, Val(D)), get_glue(Ω, Val(D))
  m2d = zeros(Int32, num_cells(get_background_model(Ω)))
  m2d[gd.tface_to_mface] .= 1:num_cells(Ωd)
  m2d[g.tface_to_mface]
end

"""
    field_cells(w::FieldWriter, Ωf)

Cell of `Ωf` under each cell of the triangulation of `w` (0 outside `Ωf`), or `nothing` when they are the same cells.
"""
function field_cells(w, Ωf)
  Ω = w.Ω
  Ωf === Ω && return nothing
  get_background_model(Ωf) === get_background_model(Ω) ||
    throw(ArgumentError("FieldWriter: a field is on another background model than Ω"))
  m = _cell_map(Ωf, Ω)
  m == 1:length(m) && num_cells(Ωf) == length(m) && return nothing
  m
end

"""
    plan_field(w::FieldWriter, f, allow_outside=false) -> FieldNode

Plan to evaluate `f` from its degrees of freedom on the mesh of `w`. Throws [`NotFast`](@ref) when there is no fast
path. With `allow_outside`, cells of `w` outside the triangulation of `f` are left at zero instead of an error.
A new kind of field defines the method with the three arguments (operations call it with `allow_outside`).
"""
function plan_field(w, f::Gridap.FESpaces.SingleFieldFEFunction, allow_outside=false)
  V = get_fe_space(f)
  cache = w.plans.dof_ids
  key = (objectid(V), allow_outside)
  haskey(cache, key) || length(cache) < _MAX_SPACES || empty!(cache)   # a new space at every step: no growth
  ids, loc, T = get!(() -> _dof_ids(w, V, allow_outside), cache, key)
  S = eltype(get_free_dof_values(f)) <: Complex ? ComplexF64 : Float64
  S === Float64 || (T = T <: MultiValue ? Gridap.TensorValues.change_eltype(T, S) : S)
  _Leaf{typeof(f),T,S}(f, ids, loc, zeros(S, size(ids)))
end

function plan_field(w, f::Gridap.CellData.OperationCellField, allow_outside=false)
  args = map(a -> plan_field(w, a, allow_outside), f.args)
  locs = unique(a.loc for a in args if a.loc !== :any)
  length(locs) == 1 || throw(NotFast("operation on fields at different locations (cell and point)"))
  loc = only(locs)
  op = _op(f)
  T = try                                           # type of the values, from the operation at zero
    typeof(op(map(a -> zero(eltype(a)), args)...))
  catch
    throw(NotFast("the operation cannot be evaluated at zero"))
  end
  _OpNode{typeof(op),typeof(args),T}(op, args, loc, Vector{T}(undef, loc === :cell ? ncells(w.mesh) : npoints(w.mesh)))
end

const _STATE = "FieldWriter: a CellState holds values at integration points: project it to an FE space first " *
               "(L2Projector, L2_projection or interpolate_L2_field)"
field_key(::Gridap.CellData.CellState) = throw(ArgumentError(_STATE))
plan_field(w, ::Gridap.CellData.CellState, allow_outside=false) = throw(ArgumentError(_STATE))

function plan_field(w, f, allow_outside=false)
  c = _constant(f)
  c === nothing || return _ConstNode(c, :any)
  throw(NotFast("no fast path for $(nameof(typeof(f)))"))
end

function _lazy_plan(w, f)
  f isa CellField || (f = CellField(f, w.Ω))        # a function of x, as createvtk accepts
  m = w.mesh
  pts = Gridap.CellData.CellPoint(Gridap.Arrays.Fill(m.verts, ncells(m)), w.Ω, ReferenceDomain())
  T0 = typeof(first(f(pts))[1])
  T = T0 <: Real ? float(T0) : T0                   # averages of integers (material ids) are not integers
  cnt = zeros(Int32, npoints(m))
  for j in m.cn
    cnt[j] += 1
  end
  _LazyNode{typeof(f),typeof(pts),T}(f, pts, m.cn, cnt, :point, Vector{T}(undef, npoints(m)))
end

function _gather!(buf, ids, free, dir)
  @inbounds for i in eachindex(ids)
    d = ids[i]
    buf[i] = d > 0 ? free[d] : d < 0 ? dir[-d] : zero(eltype(buf))
  end
end

"""
    node_values!(node::FieldNode) -> AbstractVector

Values of the field of `node` at the points or cells of the mesh (see [`FieldNode`](@ref)), in a buffer of the node.
"""
function node_values!(n::_Leaf{F,T}) where {F,T}
  _gather!(n.buf, n.ids, get_free_dof_values(n.f), get_dirichlet_dof_values(n.f))
  T <: MultiValue ? reinterpret(reshape, T, n.buf) : vec(n.buf)
end
node_values!(n::_OpNode) = map!(n.op, n.buf, map(a -> _args_values(a, length(n.buf)), n.args)...)
node_values!(n::_LazyNode) = _scatter!(n.buf, n.f(n.pts), n.cn, n.cnt)
_args_values(a::_ConstNode, len) = Gridap.Arrays.Fill(a.v, len)
_args_values(a, len) = node_values!(a)

function _scatter!(buf::Vector{T}, cv, cn, cnt) where T
  fill!(buf, zero(T))
  cache = array_cache(cv)
  @inbounds for c in 1:size(cn, 2)
    v = getindex!(cache, cv, c)
    for a in 1:size(cn, 1)
      buf[cn[a, c]] += v[a]
    end
  end
  @inbounds for i in eachindex(buf)
    buf[i] = buf[i] / cnt[i]
  end
  buf
end

_ncomp_out(::Type{T}) where {T<:Real} = 1
_ncomp_out(::Type{T}) where {T<:VectorValue} = 3                    # VTK vectors have three components
_ncomp_out(::Type{T}) where {T<:MultiValue} = num_indep_components(T)

function _fill_out!(out::Matrix, v::AbstractVector{T}) where {T<:Real}
  @inbounds for i in eachindex(v)
    out[1, i] = v[i]
  end
end
function _fill_out!(out::Matrix, v::AbstractVector{T}) where {T<:MultiValue}
  K = num_indep_components(T)
  size(out, 1) > K && fill!(out, 0)
  @inbounds for i in eachindex(v), k in 1:K
    out[k, i] = v[i].data[k]
  end
end

# ---------------------------------------------------------------------------------------------------------------
# Writer

struct _Job{R}                     # the values of one step
  index::Int
  time::Float64
  names::Vector{String}
  locs::Vector{Symbol}
  arrays::Vector{Matrix{R}}
end

struct _Plans                      # plans of the fields, reused while their key does not change
  dof_ids::Dict{Tuple{UInt,Bool},Tuple{Matrix{Int32},Symbol,DataType}}   # per FE space
  nodes::Dict{String,Tuple{UInt,FieldNode}}                               # per field name
  slow::Vector{String}                                                    # names already warned about
end
_Plans() = _Plans(Dict{Tuple{UInt,Bool},Tuple{Matrix{Int32},Symbol,DataType}}(), Dict{String,Tuple{UInt,FieldNode}}(),
                  String[])

struct _VTUSink{C}                 # one file `<base>_<index>.vtu` per step, added to `collection` if any
  base::String
  compress::Bool
  collection::C
end

mutable struct _Queue{R}           # asynchronous writes: a task writes the jobs of the channel
  chan::Channel{_Job{R}}
  task::Task
  pool::Channel{Vector{Matrix{R}}} # arrays of written jobs, reused
  pending::Threads.Atomic{Int}
  lock::ReentrantLock              # guards err
  err::Any                         # first error of a write, thrown by the next call
end

# where the values of a step go: a VTU file (here) or a VTKHDF file (ext/HyperFEMHDF5Ext.jl)
_make_sink(::Val{:vtu}, base, compress, collection, mesh, resume_upto) =
  resume_upto === nothing ? _VTUSink(base, compress, collection) :
                            throw(ArgumentError("FieldWriter: resume_upto is for format = :vtkhdf"))
_make_sink(::Val{:vtkhdf}, args...) = throw(ArgumentError("FieldWriter: format = :vtkhdf needs `using HDF5`"))
_make_sink(::Val{F}, args...) where {F} = throw(ArgumentError("FieldWriter: format must be :vtu or :vtkhdf, not :$F"))
_first_step(sink) = 0                               # steps already in the file (a resumed VTKHDF file)
_check_step!(sink, t, names, locs, arrays) = nothing   # VTKHDF: the same fields at every step, increasing times

"""
    FieldWriter(Ω, base; format=:vtu, precision=Float64, compress=false, collection=nothing, async=false,
                maxpending=2, resume_upto=nothing)

Writes fields on `Ω` (one cell type, cells of the dimension of the space) with [`write_fields`](@ref): one file
`<base>_<index>.vtu` per step (added to `collection` as `collection[t] = file`, e.g. `get_pvd(post)`), or every step in
`<base>.vtkhdf` (`format = :vtkhdf`, needs `using HDF5`; `resume_upto = t` keeps the steps up to `t` and appends).
FE functions and pointwise operations on them are read from their dofs; other fields are averaged at the vertices
(with a warning). `precision = Float32` gives smaller files; `compress` uses zlib. With `async` a task writes the files
(the error of a write is thrown by the next call; at most `maxpending` steps queued). `close(w)` when done.
"""
mutable struct FieldWriter{R,T<:Triangulation,M<:WriterMesh,S,Q<:Union{Nothing,_Queue{R}}}
  Ω::T
  mesh::M
  sink::S
  plans::_Plans
  buffers::Vector{Matrix{R}}       # values of the last step, reused (without queue)
  queue::Q
  step::Int
  closed::Bool
end

function FieldWriter(Ω::Triangulation, base::AbstractString; format::Symbol=:vtu, precision::Type=Float64,
                     compress::Bool=false, collection=nothing, async::Bool=false, maxpending::Integer=2,
                     resume_upto=nothing)
  precision in (Float32, Float64) || throw(ArgumentError("FieldWriter: precision must be Float32 or Float64"))
  maxpending >= 1 || throw(ArgumentError("FieldWriter: maxpending must be at least 1"))
  base = abspath(base)
  mkpath(dirname(base))
  mesh = WriterMesh(Ω)
  sink = _make_sink(Val(format), String(base), compress, collection, mesh, resume_upto)
  queue = async ? _start_queue(precision, sink, mesh, maxpending) : nothing
  W = FieldWriter{precision,typeof(Ω),typeof(mesh),typeof(sink),typeof(queue)}
  W(Ω, mesh, sink, _Plans(), Matrix{precision}[], queue, _first_step(sink), false)
end

function _start_queue(::Type{R}, sink, mesh, maxpending) where {R}
  chan = Channel{_Job{R}}(maxpending)
  pool = Channel{Vector{Matrix{R}}}(Inf)
  q = _Queue{R}(chan, Task(() -> nothing), pool, Threads.Atomic{Int}(0), ReentrantLock(), nothing)   # task: below
  q.task = Threads.@spawn _writer_loop(q, sink, mesh)
  q
end

function _writer_loop(q::_Queue, sink, mesh)
  for job in q.chan
    try
      _get_err(q) === nothing && _write(sink, mesh, job)   # after an error, later steps are not written
    catch e
      _set_err!(q, e)
    end
    put!(q.pool, job.arrays)
    Threads.atomic_sub!(q.pending, 1)
  end
end

_get_err(q::_Queue) = lock(() -> q.err, q.lock)
_set_err!(q::_Queue, e) = lock(() -> (q.err === nothing && (q.err = e)), q.lock)

_throw_pending!(::Nothing) = nothing
function _throw_pending!(q::_Queue)
  e = lock(q.lock) do
    e = q.err
    q.err = nothing
    e
  end
  e === nothing || throw(e)
end

# arrays for the values of a step: the writer's own without queue, a free set of the pool with it
_step_arrays(w, ::Nothing) = w.buffers
_step_arrays(w, q::_Queue{R}) where {R} = isready(q.pool) ? take!(q.pool) : Matrix{R}[]

_submit!(w, ::Nothing, job) = _write(w.sink, w.mesh, job)
function _submit!(w, q::_Queue, job)
  Threads.atomic_add!(q.pending, 1)
  try
    put!(q.chan, job)
  catch
    Threads.atomic_sub!(q.pending, 1)            # interrupted while waiting for the queue
    rethrow()
  end
  nothing
end

Base.show(io::IO, w::FieldWriter{R}) where {R} =
  print(io, "FieldWriter(", R, w.queue === nothing ? "" : ", async", ", ", npoints(w.mesh), " points, ",
        ncells(w.mesh), " cells, ", w.step, " steps",
        w.closed ? ", closed" : "", ")")

"""
    write_fields(w::FieldWriter, t, fields::Pair...; index=<step counter>)

Writes `fields` (`"name" => field`, distinct names) at time `t`: to `<base>_<index>.vtu` (4 digits at least), or as a
new step of `<base>.vtkhdf`, which needs the same fields at every step and increasing times (`index` is not used).
"""
function write_fields(w::FieldWriter{R}, t::Real, fields::Pair...; index::Integer=w.step) where {R}
  w.closed && throw(ArgumentError("write_fields: the writer is closed"))
  _throw_pending!(w.queue)
  names = String[String(f.first) for f in fields]
  allunique(names) || throw(ArgumentError("write_fields: repeated field names $(names)"))
  locs = Symbol[]
  arrays = _step_arrays(w, w.queue)
  for (i, (name, f)) in enumerate(zip(names, (p.second for p in fields)))
    node = _node!(w, name, f)
    v = node_values!(node)
    eltype(eltype(v)) <: Complex && throw(ArgumentError("write_fields: field \"$name\" has complex values " *
      "($(eltype(v))); write its parts with complex_fields(\"$name\", f)"))
    sz = (_ncomp_out(eltype(v)), length(v))
    length(arrays) < i && push!(arrays, Matrix{R}(undef, sz))
    size(arrays[i]) == sz || (arrays[i] = Matrix{R}(undef, sz))
    _fill_out!(arrays[i], v)
    push!(locs, node.loc)
  end
  length(arrays) > length(fields) && resize!(arrays, length(fields))
  _check_step!(w.sink, t, names, locs, arrays)
  w.step += 1
  _submit!(w, w.queue, _Job{R}(Int(index), Float64(t), names, locs, arrays))
  nothing
end

# the plan of field `f` written as `name`: the previous one while the key of the field does not change
function _node!(w::FieldWriter, name, f)
  p = w.plans
  key = field_key(f)
  id, node = get(p.nodes, name, (UInt(0), nothing))
  (node !== nothing && id == key) && return node
  node = try
    plan_field(w, f)
  catch e
    e isa NotFast || rethrow()
    if !(name in p.slow)
      push!(p.slow, name)
      @warn "FieldWriter: field \"$name\" is evaluated by Gridap at the vertices ($(e.msg)); slower than the fast path"
    end
    _lazy_plan(w, f)
  end
  node isa _ConstNode && (node = _lazy_plan(w, f))
  p.nodes[name] = (key, node)
  node
end

function Base.close(w::FieldWriter)
  w.closed && return w
  q = w.queue
  if q !== nothing
    close(q.chan)
    wait(q.task)                                   # if interrupted here, closed stays false: close again waits
  end
  w.closed = true
  _throw_pending!(q)
  w
end

function Base.wait(w::FieldWriter)
  q = w.queue
  q === nothing && return w
  while q.pending[] > 0
    sleep(0.001)
  end
  _throw_pending!(q)
  w
end

function _write(s::_VTUSink, mesh::WriterMesh, job::_Job)
  file = string(s.base, "_", lpad(job.index, 4, '0'))
  vtk = WriteVTK.vtk_grid(file, mesh.points, mesh.cells; append=true, compress=s.compress)
  for (n, l, a) in zip(job.names, job.locs, job.arrays)
    vtk[n, l === :point ? WriteVTK.VTKPointData() : WriteVTK.VTKCellData()] = size(a, 1) == 1 ? vec(a) : a
  end
  files = WriteVTK.vtk_save(vtk)
  s.collection === nothing || (s.collection[job.time] = only(files))
  nothing
end

# ---------------------------------------------------------------------------------------------------------------
# Complex-valued fields

"""
    complex_fields(name, f) -> Tuple{Vararg{Pair}}

Parts of a complex-valued field `f` (a `CellField`: an FE function or an operation on them) to write with
[`write_fields`](@ref): `name_re`, `name_im` and `name_abs` (the modulus; for vectors and tensors the norm
`√(f ⊙ conj(f))`) and, for scalars, `name_phase` (radians).
Written as `write_fields(w, ω, complex_fields("p", ph)...)`.
"""
function complex_fields(name, f::CellField)
  n = String(name)
  parts = (n * "_re" => real ∘ f, n * "_im" => imag ∘ f, n * "_abs" => _modulus ∘ f)
  _value_type(f) <: MultiValue ? parts : (parts..., n * "_phase" => angle ∘ f)
end
complex_fields(name, f) = throw(ArgumentError("complex_fields: \"$name\" must be a CellField (an FE function or " *
                                              "an operation on FE functions), got $(typeof(f))"))

"""
    level_db(f, reference) -> CellField

Level in decibels of the field `f` of peak amplitudes (complex or real) relative to the root-mean-square value
`reference`: `20 log10(|f| / (√2 reference))`; the sound pressure level with `reference = 20e-6` Pa in air or
`1e-6` Pa in water. Where `f` vanishes (homogeneous Dirichlet values) the level is `-Inf`.
"""
function level_db(f::CellField, reference::Real)
  reference > 0 || throw(ArgumentError("level_db: the reference must be positive, got $reference"))
  _LevelDB(Float64(reference)) ∘ f
end

struct _LevelDB <: Function
  reference::Float64
end
(l::_LevelDB)(v) = 20 * log10(_modulus(v) / (sqrt(2) * l.reference))

_modulus(v::Number) = abs(v)
_modulus(v::MultiValue) = sqrt(real(inner(v, conj(v))))

_value_type(f::CellField) = eltype(Gridap.Arrays.testitem(f(get_cell_points(get_triangulation(f)))))
