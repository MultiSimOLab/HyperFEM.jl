# VTKHDF output of FieldWriter (format = :vtkhdf): a temporal UnstructuredGrid (VTKHDF 2.0, ParaView 5.12 or later)
# with the mesh written once and the fields appended at every step.
module HyperFEMHDF5Ext

using HDF5
using HyperFEM.ComputationalModels: WriterMesh, _Job, npoints, ncells
import HyperFEM.ComputationalModels: _make_sink, _first_step, _check_step!, _write

mutable struct VTKHDFSink
  file::String
  compress::Bool
  created::Bool
  schema::Any                      # sorted (name, loc, size) of the fields of the first step
  last_time::Float64
  kept::Int                        # steps of a resumed file
end

function _make_sink(::Val{:vtkhdf}, base::String, compress::Bool, collection, mesh::WriterMesh, resume_upto)
  collection === nothing || throw(ArgumentError("FieldWriter: collection is for format = :vtu"))
  file = base * ".vtkhdf"
  if resume_upto !== nothing && isfile(file)        # keep the steps up to the checkpoint and append after them
    n, schema, last = _truncate(file, resume_upto, npoints(mesh), ncells(mesh))
    return VTKHDFSink(file, compress, true, n == 0 ? nothing : schema, last, n)
  end
  isfile(file) && rm(file)
  VTKHDFSink(file, compress, false, nothing, -Inf, 0)
end

_first_step(s::VTKHDFSink) = s.kept

function _check_step!(s::VTKHDFSink, t, names, locs, arrays)
  t > s.last_time || throw(ArgumentError("write_fields: VTKHDF needs increasing times (got $t after $(s.last_time))"))
  schema = sort!(collect(zip(names, locs, map(size, arrays))))
  s.schema === nothing && (s.schema = schema)
  schema == s.schema || throw(ArgumentError("write_fields: VTKHDF needs the same fields (names, kind and size) " *
                                            "at every step: first $(first.(s.schema)), now $(sort(names))"))
  s.last_time = Float64(t)
  nothing
end

function _write(s::VTKHDFSink, mesh::WriterMesh, job::_Job)
  if !s.created
    _create(s.file, mesh, job, s.compress)
    s.created = true
  end
  _append(s.file, job)
end

function _fixed_string_attr(g, name, str)
  dt = HDF5.Datatype(HDF5.API.h5t_copy(HDF5.API.H5T_C_S1))
  HDF5.API.h5t_set_size(dt, length(str))
  HDF5.API.h5t_set_cset(dt, HDF5.API.H5T_CSET_ASCII)
  a = create_attribute(g, name, dt, HDF5.dataspace(HDF5.API.h5s_create(HDF5.API.H5S_SCALAR)))
  HDF5.API.h5a_write(a, dt, Vector{UInt8}(str))
  close(a)
end

_ext1(g, name, T, chunk; kw...) =
  create_dataset(g, name, datatype(T), dataspace((0,), max_dims=(-1,)); chunk=(chunk,), kw...)
_ext2(g, name, T, K, chunk; kw...) =
  create_dataset(g, name, datatype(T), dataspace((K, 0), max_dims=(K, -1)); chunk=(K, chunk), kw...)

function _append1!(d, v)
  n = length(d)
  HDF5.set_extent_dims(d, (n + length(v),))
  d[n+1:n+length(v)] = v
  n
end

function _append2!(d, v)
  n = size(d, 2)
  HDF5.set_extent_dims(d, (size(d, 1), n + size(v, 2)))
  d[:, n+1:n+size(v, 2)] = v
  n
end

_grp(l) = l === :point ? "PointData" : "CellData"

function _create(file, m::WriterMesh, job::_Job{R}, compress) where {R}
  np, nc = npoints(m), ncells(m)
  conn = reduce(vcat, (collect(c.connectivity) .- 1 for c in m.cells))   # 0-based, VTK order
  kw = compress ? (; deflate=4, shuffle=true) : (;)
  h5open(file, "w") do h
    g = create_group(h, "VTKHDF")
    attributes(g)["Version"] = [2, 0]
    _fixed_string_attr(g, "Type", "UnstructuredGrid")
    g["NumberOfPoints"] = [np]
    g["NumberOfCells"] = [nc]
    g["NumberOfConnectivityIds"] = [length(conn)]
    g["Points"] = m.points                          # always Float64
    g["Connectivity"] = conn
    g["Offsets"] = collect(0:m.nv:length(conn))
    g["Types"] = fill(UInt8(first(m.cells).ctype.vtk_id), nc)
    pd, cd = create_group(g, "PointData"), create_group(g, "CellData")
    s = create_group(g, "Steps")
    attributes(s)["NSteps"] = 0
    _ext1(s, "Values", Float64, 64)
    for n in ("PartOffsets", "NumberOfParts", "PointOffsets")
      _ext1(s, n, Int, 64)
    end
    for n in ("CellOffsets", "ConnectivityIdOffsets")
      _ext2(s, n, Int, 1, 64)
    end
    po, co = create_group(s, "PointDataOffsets"), create_group(s, "CellDataOffsets")
    for (n, l, a) in zip(job.names, job.locs, job.arrays)
      K, N = size(a)
      grp = l === :point ? pd : cd
      K == 1 ? _ext1(grp, n, R, N; kw...) : _ext2(grp, n, R, K, N; kw...)
      _ext1(l === :point ? po : co, n, Int, 64)
    end
  end
  nothing
end

# one step, all or nothing: if a write fails, every dataset goes back to its size before the step
function _append(file, job::_Job)
  h5open(file, "r+") do h
    g = h["VTKHDF"]
    s = g["Steps"]
    k = read(attributes(s)["NSteps"])
    touched = Tuple{Any,Tuple}[]
    grow!(d) = push!(touched, (d, size(d)))
    try
      for (n, l, a) in zip(job.names, job.locs, job.arrays)
        d = g[_grp(l)*"/"*n]
        grow!(d)
        off = size(a, 1) == 1 ? _append1!(d, vec(a)) : _append2!(d, a)
        o = s[_grp(l)*"Offsets/"*n]
        grow!(o)
        _append1!(o, [off])
      end
      for nm in ("Values", "PartOffsets", "NumberOfParts", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets")
        grow!(s[nm])
      end
      _append1!(s["Values"], [job.time])
      _append1!(s["PartOffsets"], [0])
      _append1!(s["NumberOfParts"], [1])
      _append1!(s["PointOffsets"], [0])
      _append2!(s["CellOffsets"], reshape([0], 1, 1))
      _append2!(s["ConnectivityIdOffsets"], reshape([0], 1, 1))
      HDF5.delete_attribute(s, "NSteps")
      attributes(s)["NSteps"] = k + 1
    catch
      for (d, dims) in touched
        try
          HDF5.set_extent_dims(d, dims)
        catch
        end
      end
      rethrow()
    end
  end
  nothing
end

# a resumed run: the file must be of this mesh; keeps the steps with time up to `upto` and returns their number, the
# fields (sorted (name, loc, size per step)) and the last time kept
function _truncate(file, upto, np, nc)
  h5open(file, "r+") do h
    g = h["VTKHDF"]
    (read(g["NumberOfPoints"])[1] == np && read(g["NumberOfCells"])[1] == nc) ||
      throw(ArgumentError("FieldWriter: $(file) is of another mesh; remove it or write elsewhere"))
    s = g["Steps"]
    vals = read(s["Values"])
    issorted(vals) || throw(ArgumentError("FieldWriter: the times of $(file) are not increasing"))
    n = count(<=(upto), vals)
    schema = Tuple{String,Symbol,Tuple{Int,Int}}[]
    for (grpname, N, loc) in (("PointData", np, :point), ("CellData", nc, :cell)), name in keys(g[grpname])
      d = g[grpname*"/"*name]
      dims = size(d)
      K = length(dims) == 1 ? 1 : dims[1]
      push!(schema, (name, loc, (K, N)))
      HDF5.set_extent_dims(d, length(dims) == 1 ? (n * N,) : (K, n * N))
      HDF5.set_extent_dims(s[grpname*"Offsets/"*name], (n,))
    end
    for nm in ("Values", "PartOffsets", "NumberOfParts", "PointOffsets")
      HDF5.set_extent_dims(s[nm], (n,))
    end
    for nm in ("CellOffsets", "ConnectivityIdOffsets")
      HDF5.set_extent_dims(s[nm], (1, n))
    end
    HDF5.delete_attribute(s, "NSteps")
    attributes(s)["NSteps"] = n
    n, sort!(schema), n == 0 ? -Inf : vals[n]
  end
end

end
