# Output

The results of a simulation are written from its post-processor: a function called after every converged step of
`solve!`. It receives the post-processor `post`, which gives the state (`get_state(post)`), the number of the step
(`get_step(post)`) and its stage Λ or time t (`get_time(post)`).

```julia
post = PostProcessor(comp_model; filepath="results/stretch", name="stretch", when=(Every(5), At(1.0))) do post
  uh = get_state(post)
  write_step(post, Ω, "u" => uh, "J" => J∘F∘∇(uh)')   # J: slow path, with a warning (see below)
  (; ux = component_LInf(uh, :x))           # a NamedTuple is kept: get_history(post).ux
end
solve!(comp_model; stepping=(nsteps=20, maxbisec=10), post)
h = get_history(post)                       # (; step, time, ux)
```

`write_step` writes the fields at the steps selected by `when`: files `stretch_0005.vtu`, `stretch_0010.vtu`, ...
named by step (a bisection never overwrites a file), collected in `stretch.pvd` with the stage or time of each step,
which ParaView opens as a time series, also while the run goes on. `solve!` closes the files at the end, also when
the run fails. Without `filepath` nothing is written, so `filepath = writevtk ? simdir : nothing` turns the output
on and off.

## When to write

- `Every(n)`: steps n, 2n, 3n, ...
- `At(times)`: the first step that reaches each time (stage Λ or time t). In a transient run, give the same times as
  `tstops` of `TimeStepping` to hit them exactly.
- A tuple, any of them: `(Every(10), At(1.0))` also writes the last step of a load stepping (Λ = 1).

The schedule selects the steps written, not the callback: `get_history` keeps every step. A field that is costly to
compute (an L2 projection) can be skipped on the other steps with `is_write_step(post)`:

```julia
proj = L2Projector(dΩ)          # once: the mass of the projection (see below)
post = PostProcessor(comp_model; filepath=simdir, when=Every(10)) do post
  is_write_step(post) || return
  σh = L2_projection(σ ∘ (F∘∇(get_state(post))'), proj)
  write_step(post, Ω, "σ" => σh)
end
```

A new schedule is a subtype of `HyperFEM.ComputationalModels.WriteSchedule` with a method of
`HyperFEM.ComputationalModels.due(s, post)`. A driver of another package can keep its own `.pvd` with
`HyperFEM.ComputationalModels.PVDCollection(path)` (`c[t] = file`, or `collection = c` of a `FieldWriter`).

## What is written, and how fast

The writer reads FE functions straight from their degrees of freedom on a mesh built once, with one point per
vertex (`createvtk` builds a discontinuous mesh and evaluates every field at every call):

- P0 fields as cell data; P1/Q1 fields (and the vertices of higher orders) as point data, scalar, vector or tensor,
  with their Dirichlet values; components of multi-field functions;
- pointwise operations on them and on constants (`E ∘ ρh`, `1 - ρh`, `2uh`).

Any other field (a gradient, `J∘F∘∇(uh)'`, a function of x) is evaluated by Gridap at the vertices and averaged,
with a warning the first time: correct for continuous fields, an average of the cells around each point for
discontinuous ones. To write it exactly, project it first; internal variables (`CellState`, `KernelState`) must be
projected too.

## Complex-valued fields

The solutions of harmonic problems live on complex-valued spaces. A complex field is written by parts, which keep
the fast path:

```julia
write_fields(w, ω, complex_fields("p", ph)..., "SPL" => level_db(ph, 1e-6), complex_fields("u", uh)...)
```

`complex_fields(name, f)` gives `name_re`, `name_im`, `name_abs` (the modulus; the norm for vectors and tensors)
and, for scalars, `name_phase` (radians); `level_db(f, reference)` is the level in decibels of the peak amplitudes
`f` relative to the root-mean-square value `reference` (20 µPa in air, 1 µPa in water), `-Inf` where `f` vanishes.
The amplitudes are peak values and the phase follows the time convention ``e^{+i\omega t}`` of the harmonic
problems. A complex field written as it is throws an error that names `complex_fields`.

## Projecting fields

`L2Projector(dΩ; order=1, mass=:lumped, backend=:lazy, constraints=nothing)` projects a field known at the integration points of `dΩ`
(a stress, an internal variable) onto the continuous space of order `order`. The mass is assembled once; each
`L2_projection(x, proj)` (or `L2_projection!(xh, x, proj)`) only integrates `x` against the shape functions, with the
backend given (`:compiled` with HyperFEMKernels loaded).

- `mass = :lumped`: the value at a node is the average of `x` over the cells around it, weighted by its shape
  function. It never leaves the range of `x`, so it draws no false peaks where `x` jumps (between materials), but
  it smooths the boundary nodes towards the interior. Order 1 only.
- `mass = :consistent`: the L2 projection, exact for the fields of the space and valid for any order; it overshoots
  where `x` jumps.

`interpolate_L2_field(x, dΩ)` does the same in one call (lumped for order 1, consistent for higher orders) and builds
the projector each time; `L2_projection(x, V, dΩ)` projects onto any space `V`, assembling its mass each time.
On a mesh with hanging nodes, `constraints = hanging_constraints(forest)` projects onto the conforming space (a
continuous field), in both functions.

Measured per step with this writer (in HyperShape, issue #257; the same figures within 20 % here) on an Apple M5
Max (Julia 1.13, 4 threads), three fields (P0, projected P1, P1 vector):

| | 150×50 quadrilaterals | 64^3 hexahedra |
|---|---|---|
| `createvtk` | 4.4 ms, 2.0 MB | 195 ms, 139 MB |
| `write_step`, VTU | 0.22 ms, 0.76 MB | 5.5 ms, 35 MB |
| `write_step`, VTKHDF, Float32 | 0.58 ms, 0.22 MB | 2.4 ms, 8.7 MB |

## Options of the writer

`PostProcessor(...; writer=(; format, precision, compress, async, maxpending))`:

- `format = :vtu` (default; one file per step) or `:vtkhdf`: every step in one file `<name>.vtkhdf` with the mesh
  written once, read by ParaView 5.12 or later. It needs `using HDF5` (without it, the first written step fails),
  and the same fields at every step.
- `precision = Float32` writes the values in single precision (the points stay in Float64): about 40 % smaller
  VTKHDF files, 15 % smaller VTU files.
- `compress = true` (zlib): smaller files, slower writes.
- `async = true`: another task writes the files while the run goes on; `maxpending` steps at most are queued. It
  pays with compression or large 3D meshes. Without them it saves under 1 ms per written step (measured with the
  `:compiled` backend), and with compression the writer task takes one of the threads of the assembly. An error of
  a write is thrown at the next step or at the end of `solve!`.

## Several meshes, own writers and own files

Each `name` is written on one triangulation (built again at every step on the same cells is fine); fields on another
one take another name, and both are parts of the same time in the `.pvd`:

```julia
write_step(post, Ωs, "u" => uh; name="solid")
write_step(post, Ωv, "φ" => φh; name="vacuum")
```

A writer built by the user, with its own options or folder, follows the schedule of the post-processor
(`write_step(post, w, "u" => uh)`, with `w = FieldWriter(Ω, base; collection=get_pvd(post))` to list its files in
the `.pvd`); it writes only when the post-processor has a `filepath`, and is closed by the user (`close(w)`). A
file written by any other means is added to the collection with `get_pvd(post)[get_time(post)] = file` (or
`= createvtk(Ω, file; cellfields=...)` for a field the writer does not support, such as a boundary).

`FieldWriter` and `write_fields` can also be used without a post-processor:

```julia
w = FieldWriter(Ω, "results/run"; format=:vtkhdf)
for (t, uh) in steps
  write_fields(w, t, "u" => uh)
end
close(w)
```

## Staggered models

A post-processor of the `StaggeredModel` itself is called after every accepted step, at its stage τ; the state is
the tuple of fields:

```julia
post = PostProcessor(staggered_model; filepath=simdir, when=(Every(5), At(1.0))) do post
  uh, φh = get_state(post)
  write_step(post, Ω, "u" => uh, "φ" => φh)
end
solve!(staggered_model; stepping, kargsolve, post)
```

The post-processors of the inner models run in every pass, also in the passes of a rejected step: they are not
the place for output per step.

## Output of adaptive runs

In a run of an [`AdaptiveModel`](@ref) the mesh changes between steps. Build the post-processor once, on the adaptive
model, and read the mesh of the step from the state: `uh = get_state(post)`, `Ω = get_triangulation(uh)`. At a mesh
change the writers of the old mesh are closed and `write_step` opens them on the new one, so every step is written
on its own mesh, in one collection, with the history and the step numbers continuous. Measures of the callback are
built from `Ω` at every written step (cheap). VTKHDF (one file, one mesh) is not available in an adaptive run. For a
staggered model `get_state(post)` is the tuple of the states; the post-processors of the inner models (in `kargsolve`)
would stay on the first mesh. See [Adaptive runs](@ref).
