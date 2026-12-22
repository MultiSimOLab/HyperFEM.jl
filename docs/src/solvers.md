# Load stepping and solvers

## Load stepping

The keyword `stepping` of `solve!` (e.g. `solve!(comp_model; stepping=(nsteps=5, maxbisec=5))`) controls the
load increments: the stage Λ goes from 0 to 1 starting with `ΔΛ = 1/nsteps`; a failed
increment is bisected (`maxbisec` consecutive bisections at most). With `LoadStepping` the increment can also grow
after easy increments: `LoadStepping(nsteps=1000, maxbisec=5, grow=1.5, easy=4, ΔΛmax=0.016, neasy=2)` starts with
ΔΛ = 0.001 and multiplies it by 1.5 after every two consecutive increments converged in at most 4 Newton iterations,
up to ΔΛ = 0.016. By default (`grow = 1`, `ΔΛmax = 1/nsteps`, `neasy = 1`) the increment never exceeds the initial one.
A small initial increment with a larger `ΔΛmax` gets through a hard start and speeds up where the problem allows it;
`neasy = 2` (Abaqus' rule) makes a large `ΔΛmax` safer.

## The static model

`StaticNonlinearModel(res, jac, U, V, dirichlet; …)` solves the incremental problem with `res(Λ)` and `jac(Λ)`,
functions of the stage Λ. `dirichlet` are the `BoundaryConditions` of `U`; `neumann`, if any, the
`NeumannConditions` added to the residual by the driver at the load of every step. The model owns the Dirichlet
applicators of its spaces (`get_applicators`: those of `U`, `∆U` and the space of `xh⁻`). `backend` (`:lazy`,
`:compiled` or an `AbstractBackend`) selects who evaluates and assembles the forms (see `build_operator`);
`assem_U` is a custom Gridap assembler for the lazy backend only (see `assembler`).

Hooks of the Newton solver, all optional. The solver receives the operator of the backend wrapped in a
`ModelOperator` with them.

- `injectivity`: the measure whose quadrature points must keep `det F > 0` (`dΩ`, or `(dΩ, i)` when the
  displacement is the field `i` of a multi-field space). It gives the injectivity step of `InjectivityLS` and the
  safe load factor of the Dirichlet projection (see `injectivity_step`).
- `energy(τ) = u -> ∫(…)dΩ + …`: the total potential energy of the model whose first variation is `res(τ)`, i.e.
  the stored energy of every subdomain (`energy(model, km, u, dΩ)` of `WeakForms`) plus the regularisation terms;
  the driver adds the work of the Neumann loads. It is the energy of the Armijo line search
  (`InjectivityLS(armijo = true)`), for minimisation problems only.
- `tangent_switch`: the `TangentSwitch` shared by the `HessianRegularization` wrappers of the models in `jac`,
  which the hybrid Newton (`HybridTangent`) flips between the consistent and the projected tangent.

`state_updater(xh, xh⁻)` updates the physics of the model: it is called after every converged load step, after
the post-processing and before `xh⁻` takes the new state, with the FE functions `xh` and `xh⁻` of the model; never
after a failed attempt. It is the place to update the internal variables of the material (`update_state!`), as the
keyword of the same name of `TransientModel`. It needs `xh⁻` on a trial space of its own: on the space of `xh` it
would hold the Dirichlet values of the new step, not those of the previous one. Without it (the default), nothing
is updated.

A material whose response depends on the time step (visco-elasticity, visco-plasticity) takes `physics` and
`t_end`, the time the load takes from Λ = 0 to Λ = 1 (from t = 0): the driver calls `update_time_step!(physics,
t_end ΔΛ)` before every attempt, also after a bisection or a cut of the Dirichlet projection, so a bisected step
lasts half the time (set an initial time step anyway, as in `TransientModel`: the model is assembled once when it is
built). A time step set by hand before `solve!` alone would stay the same in a bisected step. Inner models
of a `StaggeredModel` cannot take `physics` (their load is not the physical time): set the time step in the
`presolver` of the staggered `solve!`.

`solve!(m; on_converged)` takes a hook of the loop with the same arguments, called after `state_updater` in every
converged step: for what is not the physics of the model (the update of a coupled 0D model, a log...). Without a
`xh⁻` on a trial space of its own, the `xh⁻` it receives has the free values of the previous step but the Dirichlet
values of the new one.

```julia
Un  = TrialFESpace(V, D_bc, 0.0)
unh = FEFunction(Un, zero_free_values(Un))
state_updater(xh, xh⁻) = update_state!(cons_model, A, F∘∇(xh)', F∘∇(xh⁻)')
m = StaticNonlinearModel(res, jac, U, V, D_bc; nls, xh=uh, xh⁻=unh, state_updater)
solve!(m; stepping=(nsteps=20, maxbisec=4), post)
```

## Meshes with hanging nodes

On a mesh refined with `MeshForest` and `adapt_mesh!` (see `HyperFEM.MeshAdaptation`), the continuous spaces of
`discrete_model(forest)` are not conforming: the dofs on a hanging edge (or face, in 3D) must be the interpolation of
the dofs of the coarse one. The base mesh has triangles, quadrilaterals, tetrahedra or hexahedra.
`hanging_constraints(forest, V)` gives these constraints and the keyword `constraints` of `StaticNonlinearModel` and
`StaticLinearModel` imposes them. The model keeps the full space of Gridap, where the dofs on hanging edges and faces
(slaves) are ordinary free dofs, and solves the condensed system `Cᵀ A C`, `Cᵀ r` (`C` the matrix of the constraints),
assembled into the full-size matrix: the rows and columns of the slaves hold only a diagonal (the matrix and vector of
the model, `m.caches.K` and `m.caches.b`, are this condensed system). The state is filled after every change (`x[s] =
Σ w x[m] + Σ w g`, with the Dirichlet values `g`), so the energy, the line searches, `post`, `state_updater`,
`on_converged` and `get_state` always see a conforming function. `xh⁻` is conforming when it has a trial space of its
own; on the space of `xh` (the default) its slaves follow the Dirichlet values of the previous step while the space
already holds the new ones.

```julia
forest = MeshForest(base)                  # tags of `base` first: the refined models inherit them
adapt_mesh!(forest; refine = cells)
model = discrete_model(forest)
# ... spaces V, U on `model` ...
c = hanging_constraints(forest, V)         # one per field (a tuple) for a multi-field V
m = StaticNonlinearModel(res, jac, U, V, bc; nls, constraints = c)
x, flag = solve!(m; stepping = (nsteps = 10, maxbisec = 5))
```

- Both backends: `:lazy` condenses Gridap's assembly in place; `:compiled` (`using HyperFEMKernels`) hands the
  constraints to the kernel operators, which condense while assembling. They give the same system. With
  `CompiledBackend(jacobian = :matrixfree)` the nonlinear drivers apply the condensed tangent without assembling it
  (`MatrixFreeSolver`; HyperFEMKernels 0.3.3): precondition it with `LaggedAssembled`, which assembles the condensed
  matrix; `BlockJacobi`, `Chebyshev` and `PMultigrid` do not take constraints yet and say so. The linear drivers and
  the structured level of `TransientModel` (a `mass` form) always assemble.
- HyperFEM's `NewtonRaphson` only, which fills the slaves of every increment. Any linear solver runs on the
  condensed matrix. For AMG, give the near null space of the conforming space: `near_nullspace(U; constraints = c)`,
  or `constraints = c` in `PETScSolver(U; …)` and `AMGSolver(U; …)` of a multi-field space (zero modes on the
  slaves; AlgebraicMultigrid gives the same iterations without it, PETSc's AMG has not been measured). The
  geometric multigrid of a refined hierarchy (`HMultigridSolver`) is not for meshes with hanging nodes.
- Terms on a skeleton (jumps across interior faces) are rejected when their region has cells on both sides of a
  hanging face: Gridap's skeleton does not contain these faces. The region is the triangulation the skeleton was built
  from, or the model. For a skeleton of selected faces (`tags`) it is the cells next to them: an interface refined on
  one side only is not detected, and one that crosses the border of the refined zone is rejected even if its own faces
  are conforming. The check needs the constraints of `hanging_constraints` (not made by hand) and a continuous field:
  with discontinuous fields alone nothing is checked. The forms (and the energy) are checked at Λ = 1: a skeleton term
  that only appears at other stages is not detected.
- Dirichlet tags must be closed: a face with its edges and vertices under the same name (a Gmsh physical surface alone
  does not have them). Otherwise a hanging Dirichlet node would depend on a free node of the border, and
  `hanging_constraints` gives an error when the refinement reaches it. The same happens on the edge shared by two
  faces with different masks (symmetry planes), which takes only the mask of the first one: give the edge its own tag
  in the base model and put it first, with both masks:

  ```julia
  Gridap.Geometry.add_tag_from_tags_intersection!(get_face_labeling(base), "x0_y0", ["x0", "y0"])
  bc = BoundaryConditions(BoundaryCondition("x0_y0", g; mask = (true, true, false)),
                          BoundaryCondition("x0", g; mask = (true, false, false)),
                          BoundaryCondition("y0", g; mask = (false, true, false)))
  ```

- Raviart-Thomas and Nédélec spaces: ask Gridap (0.20.11 or later) for the element with `change_dof = false`, as in
  `ReferenceFE(raviart_thomas, Float64, 0; change_dof = false)`; the default one needs cells numbered in increasing
  order, and the refined ones are not (`BoundsError`). For Nédélec of order 1 or more on tetrahedra use `trimmed_pλ`,
  which in Gridap loses accuracy with non-zero Dirichlet values. They have no constraints for hanging faces, so refine
  all the cells the same number of times: with hanging faces `hanging_constraints(forest, V)` gives an error, but
  **without that call the result is wrong and only an `AdaptiveModel` warns**. An adaptive run stops at the first mesh change (these
  fields cannot be transferred).
- A `StaticLinearModel` with constraints solves its own linear forms (`solve!(m)`); `solve!(m, b)` and the functors
  (solve with the matrix, L2 projection) are not available yet, nor is `HarmonicModel`; the transfer between the
  meshes of an adaptation is below.
- `TransientModel(...; constraints)`: the state, the velocity and the acceleration stay conforming; the mass and
  damping matrices have empty slave rows, and the lumped mass of an explicit scheme is that of the conforming
  space (order 1). The skeleton check looks at the forms of the first stage at t = 0 and at the mass and damping.
- `L2Projector(dΩ; constraints = hanging_constraints(forest))` projects onto the conforming space (a continuous
  field). The search of points (`Transfer(U_src, V_dst)`, `Coupling`) finds the points next to hanging nodes; with a
  source of order 2, `constraints` (those of the source) tell a hanging node on a coarse node from a duplicated one.
  An `Interpolable` of Gridap used directly still uses Gridap's search, which misses such points.
- `HYPERFEM_CHECK_CONSTRAINTS=1` (environment) checks at every residual of the lazy backend that the state
  satisfies the constraints: for code that changes the state of a model by hand. The compiled operators evaluate at
  a filled copy of the state, so their residual does not depend on the slaves of `x`.

### Fields after an adaptation

`change = adapt_mesh!(forest; …)` relates the cells before and after the call, with the affine maps between their
reference cells. `Transfer(U_old, U_new, change)` builds from it, without point search, the transfer of a field of
the old space to the free dofs of the new one (a multi-field space gives one per field), applied with
`transfer!(x_new, T, x_old, U_old)`. It is exact after refinement and the nodal interpolation after coarsening (the
new nodes are old nodes); the Dirichlet dofs of `U_new` keep the values of the space. The old vector must satisfy the
constraints of its mesh, and after coarsening the slaves of the result must be filled before use (the drivers do it
at the start of `solve!`). A discontinuous field cannot be transferred to coarsened cells yet.

`QuadratureTransfer(dΩ_old, dΩ_new, change)` does the same for states at quadrature points (`CellState`,
`KernelState`, a tuple of them as `CellState(model, dΩ)` returns for several viscous branches):
`transfer!(new_state, Q, old_state)` fills a state built on the new measure. Each new point takes the state of the
nearest old point, in the reference coordinates of the coarser cell, of the old cell it lies in; a point on the
boundary between children takes the first child, so with few points a coarsened cell does not read every child. The
result is piecewise constant and first order: every new value is an old value, so pointwise constraints of the state
hold, but the state is not in equilibrium with the transferred field, and coarsening loses history (a maximum over
the children is not kept). The measures may be on a subdomain selected by tag and have different degrees.

## Adaptive runs

An [`AdaptiveModel`](@ref) runs the load loop on a mesh that changes during the run (adaptive mesh refinement, AMR).
The problem is written as a function of the mesh, `amr_setup(forest)`: the script of a fixed mesh, inside a function,
returning the model. At a mesh change the driver calls it again on the new mesh and carries over the state of the
run: the last accepted state, the stage Λ and the increment, and the states at quadrature points declared with
`cell_states`. The Dirichlet values are evaluated again on the new mesh.

```julia
forest = MeshForest(GmshDiscreteModel("plate_with_hole.msh"))
# material, conditions bc, Newton solver nls… as on a fixed mesh

m = AdaptiveModel(forest) do forest                     # the model on the current mesh
  model = discrete_model(forest)
  Ω  = Triangulation(model)
  dΩ = Measure(Ω, 4)
  V  = TestFESpace(model, reffe, bc, conformity = :H1)
  U, Un = TrialFESpace(V, bc, 0.0), TrialFESpace(V, bc, 0.0)
  uh, unh = FEFunction(U, zero_free_values(U)), FEFunction(Un, zero_free_values(Un))
  ψmax = CellState(0.0, dΩ)                             # history: largest energy density seen at each point
  state_updater(uh, unh) = update_state!((h, ψ) -> (true, max(h, ψ)), ψmax, energy_density(uh))
  res(Λ) = (u, v) -> residual(material, k, u, v, dΩ)
  jac(Λ) = (u, du, v) -> jacobian(material, k, u, du, v, dΩ)
  StaticNonlinearModel(res, jac, U, V, bc; nls, xh = uh, xh⁻ = unh, state_updater,
                       cell_states = ψmax, constraints = hanging_constraints(forest, V))
end

post = PostProcessor(m; filepath = "results", name = "plate") do p
  uh = get_state(p)                                     # the state on the current mesh
  Ω  = get_triangulation(uh)
  write_step(p, Ω, "u" => uh)
  (; cells = num_cells(Ω), energy = sum(∫(energy_density(uh))Measure(Ω, 4)))
end

function mark_cells(forest, m, Λ)                       # the marking: the user's decision
  uh = get_state(m)
  dΩ = Measure(get_triangulation(uh), 4)
  ψ  = get_array(∫(energy_density(uh))dΩ) ./ get_array(∫(1.0)dΩ)    # mean energy density of each cell
  level = cell_level(forest)
  (; refine = findall(i -> ψ[i] > 0.5maximum(ψ) && level[i] < 3, eachindex(ψ)))
end

x, flag = solve!(m; post, adaptivity = mark_cells, stepping = (nsteps = 20,), ProjectDirichlet = true)
uh = get_state(m)                                       # the solution on the final mesh
```

`mark_cells(forest, m, Λ)` is called when a step has converged, with the model of the current mesh at the stage of
the step, and returns `nothing` or the cells to refine and to coarsen; HyperFEM gives no indicator. What follows a
mesh change is set by `adaptivity = MeshAdaptivity(mark_cells; stabilize, maxchanges)`:

- `stabilize = :step` (the default, the predictor–corrector of adaptive phase-field fracture): the converged step is
  not accepted; it is solved again on the new mesh, and `mark_cells` is asked again, until it marks nothing. The
  repeated attempt starts from the converged solution carried to the new mesh (exact after refinement) when the path
  from the last accepted state to it keeps the injectivity bound of the line search (`InjectivityLS`); otherwise from
  the last accepted state, with the Dirichlet projection. Every accepted step is a solution on the mesh it is written
  on, and the states at quadrature points are updated once per step, on that mesh.
- `stabilize = :none`: the step is accepted on the old mesh and the next one starts on the new mesh from the carried
  state, which is not in equilibrium there. Cheaper; with a history that only grows (damage, plastic strain) the
  error of the step on the coarse mesh stays in the history.
- `maxchanges` (10) is a safety limit on the mesh changes between two accepted steps; the limit of the refinement
  level belongs in the marking. The mesh is not adapted before the first step: refine it by hand before `solve!`
  where it must be fine from the start.

Rules of the function and of the run:

- Everything that depends on the mesh is built inside the function (spaces, measures, states, forms, Neumann terms,
  the `injectivity` measure, the `state_updater`); the function uses its argument, not an outer variable. The keyword
  hooks of `solve!` (`presolver`, `on_bisection`, `on_converged`, `on_substep`, `on_step`, and those in the
  entries of `kargsolve` of a staggered model) must not capture objects of a mesh.
- Declare in `cell_states` every state the `state_updater` changes: an undeclared state starts again from its initial
  value at every mesh change (a warning says so). [`get_cell_states`](@ref) gives them, for the marking or the post.
  With `:step`, `mark_cells` sees the states of the last accepted step (the converged attempt has not updated them);
  with `:none`, those of the step it is asked after, and it is not asked after the last step.
- The transferred states are piecewise constant (see [Fields after an adaptation](@ref)): coarsening then refining
  loses history, so the marking needs a margin between the two thresholds, and should not coarsen where a history
  is active.
- The adaptive model owns the forest: change it only through `solve!` (a forest changed by hand is an error at the
  next `solve!`). After the run the forest is the final mesh. Objects taken from the model before the run (spaces,
  states) belong to an older mesh: ask the model again. If the function fails after a mesh change, the forest is
  already the new mesh and the model the old one.
- Build the post-processor on the adaptive model; it writes one VTU file per step, on the mesh of the step, in one
  collection. VTKHDF files hold one mesh and are not available in an adaptive run.
- Build the Newton solver outside the function, so that its log and the summary of the run cover every mesh. A refined Gmsh mesh keeps the
  boundary of the base mesh (new vertices are midpoints).
- Adaptive runs are available for `StaticNonlinearModel`, `StaggeredModel` and `TransientModel`; without
  `adaptivity`, `solve!(m)` is the solve of the current model.
- A continuous field without `constraints` on a mesh with hanging nodes gives a wrong result there: the adaptive model
  warns once, with the list of fields. It checks the fields built on all the cells of the mesh. The models used
  without an `AdaptiveModel` do not know the forest and cannot warn.

### Cost of a mesh change

Every stage grows linearly with the number of cells. Seconds for about 1 million cells of order 1, when a refined ring
moves (Apple M5 Max, Julia 1.13, one thread, `backend = :compiled`, hyperelasticity):

| | quadrilaterals | triangles | tetrahedra | hexahedra |
|:--|--:|--:|--:|--:|
| degrees of freedom | 1.9 M | 1.0 M | 0.5 M | 2.9 M |
| new mesh and `hanging_constraints` | 0.20 | 0.17 | 1.0 | 1.3 |
| `Transfer` of one field (build) | 0.47 | 0.49 | 0.47 | 0.64 |
| model on the new mesh | 2.1 | 1.4 | 4.3 | 16 |
| one residual and tangent | 0.72 | 0.57 | 1.3 | 3.4 |

Most of the cost of a change is the new model, as on a new fixed mesh, and with `stabilize = :step` the step that is
solved again. The constraints add at most 8 % to the residual and tangent on meshes of 25 000 cells or more; building
the model of quadratic hexahedra takes 1.6 times as long with them.

### Staggered models

The function may return a [`StaggeredModel`](@ref): the whole coupled problem on the current mesh, with every field
on the forest and one `constraints = hanging_constraints(forest, V)` per inner model. The keywords of `solve!` are
those of the staggered solve (`stepping`, `kargsolve`, …). The mesh changes only between steps of the staggered loop,
never between its passes: `mark_cells(forest, m, τ)` gets the staggered model and the stage τ of the step, and
`get_state(m)` is the tuple of the states. At a mesh change every field is carried over, and so are the
`cell_states` of the staggered model and of its inner models. The history of the problem is updated by the
`state_updater` of the staggered model (see [Staggered (partitioned) models](staggered.md)), once per accepted step:
a step that is solved again does not update it.

```julia
m = AdaptiveModel(forest) do forest
  # spaces Vu, Vd, trial spaces and their lagged copies, states uh⁺, uh⁻, dh⁺, dh⁻, history H on the forest…
  m_u = StaticNonlinearModel(res_u, jac_u, Uu, Vu, bc_u; nls = nls_u, xh = uh⁺,
                             constraints = hanging_constraints(forest, Vu))
  m_d = StaticNonlinearModel(res_d, jac_d, Ud, Vd, bc_d; nls = nls_d, xh = dh⁺,
                             constraints = hanging_constraints(forest, Vd))
  state_updater(xh, xh⁻) = update_state!((H, e) -> (true, drive(H, e)), H, ε(xh[1]))
  StaggeredModel((m_u, m_d), (uh⁺, dh⁺), (uh⁻, dh⁻); state_updater, cell_states = H)
end

function mark_cells(forest, m, τ)                       # refine where the damage exceeds 0.5, up to level 4
  _, dh = get_state(m)
  dΩ = Measure(get_triangulation(dh), 2)
  d = get_array(∫(dh)dΩ) ./ get_array(∫(1.0)dΩ)
  level = cell_level(forest)
  (; refine = findall(i -> d[i] > 0.5 && level[i] < 4, eachindex(d)))
end

inner = (stepping = (nsteps = 1, maxbisec = 0),)
x, flag = solve!(m; post, adaptivity = MeshAdaptivity(mark_cells; maxchanges = 20), kargsolve = (inner, inner),
                 stepping = StaggeredStepping(nsteps = 100, max_substeps = 200, coupling_tol = 1e-4))
```

With `stabilize = :step` the repeated step starts from the converged state of every field carried to the new mesh
when the loop has a coupling tolerance and `norm = :increment` (the passes then measure the change from it), and when
the models with an `injectivity` measure keep their bound on the path from the last accepted state; otherwise from
the last accepted state. With a coupling tolerance the passes re-establish the coupling on the new mesh, so
`max_substeps` must leave room for it: a carried state is not in equilibrium on the new mesh, and a smaller increment
does not reduce that; a step repeated from the carried converged state does not count for the growth of the
increment. A refinement of one level per mesh change means several changes at the step where a crack
runs; raise `maxchanges` with the maximum level. The fixed loop accepts its steps whatever the convergence; it does not
ask `mark_cells` after a step whose inner solve failed. The relaxation history (`:aitken`, `IQNILS`) starts again on
every mesh, and the log of the run, `get_log(m)`, covers every mesh. Fields on part of the forest, as the vacuum
around a solid, are not supported in an adaptive run.

### Transient models

The function may return a [`TransientModel`](@ref) (see [Transient problems](transient.md)), always with the same
scheme. `mark_cells(forest, m, t)` gets the time t of the step. At a mesh change the whole history of the scheme is
carried over at the last accepted time tₙ: the state, the velocity and the acceleration (or the rate of a first-order
scheme), the earlier states of the multistep schemes and the last time increments, each vector with its own
Dirichlet values. The prescribed values are evaluated again at their times on the new mesh (they must be a function
of the position and the time); those of the velocity and the acceleration are carried. The model is not initialised
again: no new initial acceleration, and the energies of `track_energies` go on (a mesh change adds a small jump to
the balance). The time control goes on as well: the next increment of `AdaptiveStepping` is the one it proposed on the
old mesh. The function is called again at every mesh change: an initial state that is expensive to build (an initial
acceleration solved, a field read from a file) is built once, outside it, and carried, not built again.

```julia
m = AdaptiveModel(forest) do forest                     # here the boundary values do not depend on time
  model = discrete_model(forest)
  dΩ = Measure(Triangulation(model), 2)
  V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1), bc, conformity = :H1)
  U = TrialFESpace(V, bc, 0.0)
  res(t) = (u, v) -> ∫(c^2 * (∇(u) ⋅ ∇(v)))dΩ
  jac(t) = (u, du, v) -> ∫(c^2 * (∇(du) ⋅ ∇(v)))dΩ
  mass(a, v) = ∫(a * v)dΩ
  TransientModel(res, jac, U, V, bc; scheme = Newmark(), mass, nls, xh = interpolate(u0, U),
                 vh = interpolate(v0, U), constraints = hanging_constraints(forest, V))
end

mark_cells(forest, m, t) = round(Int, t / Δt) % 5 == 0 ? marks_at_the_front(forest, get_state(m)) : nothing
x, flag = solve!(m; stepping = TimeStepping(Δt = Δt, t_end = 10.0),
                 adaptivity = MeshAdaptivity(mark_cells; stabilize = :none))
```

With `stabilize = :step` a step that changes the mesh is solved again from tₙ with the same increment, starting from
the predictor of the scheme on the carried history; the discarded attempt is neither a bisection nor a rejection of
`AdaptiveStepping`. `mark_cells` is asked at tₙ₊₁ with the converged state of the attempt, and the velocity and the
acceleration of the model are still those of tₙ. With `stabilize = :none` (the usual choice for waves, half the cost)
the step is kept and the next one starts on the new mesh; `mark_cells` sees the state, velocity and acceleration of
tₙ₊₁, and after a change it is asked again at the same time on the new mesh (a marking that counts its calls counts
these too; one that decides by `t`, as above, does not). Some remarks:

- The vectors of the history are carried as fields (exact after refinement, nodal interpolation after coarsening):
  coarsening behind a wave removes what the coarse mesh cannot hold, so the marking should leave a margin around the
  front, and coarsen only where the solution is flat. A margin also avoids a mesh that changes back and forth
  between two levels at every step (hysteresis is a matter of the marking).
- An explicit scheme (`CentralDifference`) on a refined mesh is limited by the critical increment of its smallest
  cells (the CFL condition, h/c for the wave equation): choose Δt for the finest level that the marking allows. The
  driver does not check it, and a too large increment makes the solution grow without bound.
- `vh` gives the initial velocity on the boundary too: with prescribed values that move, its Dirichlet values must be
  the time derivative of those values at t = 0, not the values themselves.
- `get_velocity`, `get_acceleration`, `get_previous_state` and `get_energies` of the adaptive model give those of
  the current model. A user `history` object of the model starts again at every mesh change (a warning says so).

## Solvers for large problems

`NewtonRaphson` accepts any Gridap `LinearSolver`. Beyond ~100k degrees of freedom in 3D the LU factorisation
dominates the time and the memory of every Newton iteration; HyperFEM then provides, with `using GridapPETSc`
(PETSc through GridapPETSc, serial), Krylov solvers preconditioned by algebraic multigrid on the assembled
tangent, and the direct solver MUMPS:

```julia
using GridapPETSc

# Multi-field problems (u, φ): GMRES with a block (fieldsplit) preconditioner, one AMG per field with
# rigid-body modes on the displacement block, rebuilt every 3 Newton iterations (reuse), and an inexact
# Newton (forcing): every linear solve only as tight as the Newton needs. The production configuration for
# electro- and magneto-mechanics.
nls = NewtonRaphson(PETScSolver(U; reuse=3); maxiter=20, rtol=1.e-8, forcing=EisenstatWalker())

# Mechanics (single vector field, P1/Q1): CG + GAMG with the rigid-body modes of the space.
nls = NewtonRaphson(PETScSolver(:cg, :gamg; nullspace=near_nullspace(U)); rtol=1.e-8)

# Direct solver with a fraction of the memory of LU: the reference, and the solver for thin structures
# (few elements across the thickness), where algebraic multigrid does not converge.
nls = NewtonRaphson(PETScSolver(:preonly, :mumps); rtol=1.e-8)
```

Krylov tolerances (`rtol`, `atol = 0`) are relative to the right-hand side; `reuse = n` keeps the
preconditioner for `n` Newton iterations; `forcing = EisenstatWalker()` lets the Newton choose the tolerance of
every linear solve (loose far from the solution, tight near it). Neither is the default, because both change
the Newton trajectory (a few more Newton iterations, far fewer Krylov iterations and preconditioner builds):
on electro- and magneto-mechanical benchmarks of 100k–240k dofs the configuration above solved ×1.9–2.2
faster than `PETScSolver(U)` with exact linear solves. The pure-Julia counterpart `AMGSolver(U)` (with
`using AlgebraicMultigrid`) runs the same block preconditioners without PETSc and is what the test suite
uses. Assembly can be delegated to compiled, threaded kernels with `backend=:compiled` in the drivers
(`using HyperFEMKernels`); with an iterative solver this is what makes the assembly negligible.
`CompiledBackend(nthreads = 4)` limits the threads of the assembly and of the energy and injectivity functionals (the
update of internal variables keeps all threads), for instance to leave threads to the linear solver.
`linear_maps = false` takes dual numbers everywhere: if a run differs from `backend = :lazy`, repeating it with that
option tells whether the linear-map shortcut is the cause.

With several Julia threads, set `OPENBLAS_THREAD_TIMEOUT=20` before starting Julia (`export OPENBLAS_THREAD_TIMEOUT=20`
in `~/.zshrc`, or `OPENBLAS_THREAD_TIMEOUT=20 julia -t 4 ...`). After every multithreaded BLAS call (the LU of a Newton
step, for example) OpenBLAS keeps its threads spinning for about 0.27 s, and while they spin the assembly that follows
runs slower, with either backend; with the variable they go to sleep after 1 ms and the LU is as fast. OpenBLAS reads it
when it is loaded, so it cannot be set from inside Julia. It also applies to the separate OpenBLAS that PETSc and MUMPS
use (GridapPETSc). Our measurement (Apple M5 Max, Julia 1.13, 4 threads, `backend = :compiled`): a Newton step of a
P1–P1 aorta flow (16.7k dofs) takes 152 ms instead of 260 with Julia's LU, and 145 ms instead of 243 with MUMPS.

On macOS, start Julia with `MallocLargeCache=0 julia ...` if the memory of a run with `LUSolver` matters. The Newton
solver frees the old factors at every iteration, but the memory allocator of macOS keeps tens of the freed blocks unless
this variable (not documented by Apple) is set. Our measurement (macOS 26, Julia 1.13, Q2 hexahedra, 27k dofs, seven
models solved one after another): a peak of 3.0 GB instead of 18.3, in the same time and with the same result.

With `backend = CompiledBackend(jacobian = :matrixfree)` the nonlinear drivers never assemble the tangent
for the Krylov solver: HyperFEMKernels applies it matrix-free and `MatrixFreeSolver` (GMRES, FGMRES or CG
from Krylov.jl) solves the Newton systems on that operator. The preconditioner is a slot;
`LaggedAssembled(solver; every = k)` assembles and factorises the tangent only every `k` Newton iterations
and preconditions with it in between, so the Newton keeps the exact tangent (same trajectory as a direct
solver) with a fraction of the factorisations:

```julia
using HyperFEMKernels, GridapPETSc
using HyperFEMKernels: MatrixFreeSolver, LaggedAssembled

ls  = MatrixFreeSolver(; krylov = :gmres, rtol = 1e-10,
                       preconditioner = LaggedAssembled(PETScSolver(:preonly, :mumps); every = 3))
nls = NewtonRaphson(ls; maxiter = 20, rtol = 1e-8)
m   = StaticNonlinearModel(res, jac, U, V, D; nls, backend = CompiledBackend(jacobian = :matrixfree))
```

On a thin electro-mechanical Q2 hexahedral benchmark, where algebraic multigrid does not converge and MUMPS
is the reference, this configuration took the same 20 Newton iterations as MUMPS and solved ×2.3 (57k dofs)
and ×5.0 (218k dofs) faster (our measurement: Mac, 6 Julia threads, PETSc serial). On simplices the
matrix-free product is slower than the assembled one; there the assembled configurations above remain the
choice.

### Geometric multigrid on a refined mesh hierarchy

For Q1/P1 models whose geometry a coarse mesh can describe, `MeshHierarchy` refines it uniformly (Gridap's
`refine`, tetrahedra and hexahedra; the Dirichlet tags must be closed sets — face, edges and vertices — so
that every level has the same Dirichlet boundary) and `HMultigridSolver` preconditions CG with one geometric
V-cycle (Galerkin coarse operators, Chebyshev smoothing on the nodal blocks, any linear solver on the coarsest
level). `FieldSplitSolver` applies one V-cycle per block of a multi-field saddle point. Both are pure Julia
(threads); the coarsest level is the only place PETSc enters:

```julia
using GridapPETSc

h  = MeshHierarchy(coarse_model, 4)                      # 3 uniform refinements: the Newton sees fine_model(h)
Vh(m) = TestFESpace(m, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1), D, conformity=:H1)
Uc = TrialFESpace(Vh(level_model(h, 1)))
# mechanics: CG + one V-cycle, the coarse levels rebuilt every 3 Newton iterations (the fine smoother always
# follows the current tangent), the coarsest level one GAMG cycle with the rigid-body modes
ls  = HMultigridSolver(h, Vh; krylov=:cg, reuse=3,
                       coarse=PETScSolver(:preonly, :gamg; nullspace=near_nullspace(Uc), blocksize=3))
nls = NewtonRaphson(ls; maxiter=20, rtol=1e-8, forcing=EisenstatWalker())

# electro-mechanics (u, φ): GMRES with one V-cycle per block (Schur split), the same recommendation
ls  = FieldSplitSolver(U, (HMultigridSolver(h, Vu; krylov=:cg, reuse=3, coarse=…),
                           HMultigridSolver(h, Vφ; krylov=:cg, reuse=3, coarse=…)); split=:schur)
nls = NewtonRaphson(ls; maxiter=20, rtol=1e-8, forcing=EisenstatWalker())
```

The CG iterations are independent of the mesh (17 on Q1 hexahedra, 32 on P1 tetrahedra, from 100k to 900k
dofs). Against CG + GAMG on the same assembled tangent the Newton iteration is ×5 faster at 800k–900k dofs,
and ×3 against the PETSc fieldsplit on the electro-mechanical plate at 555k; with `forcing = EisenstatWalker()`
(the recommended configuration, as above; the defaults keep the exact Newton) the Krylov iterations drop by
×4–5 and the whole simulation of the 893k-dof tetrahedral cube takes 86 s against 815 s with CG + GAMG (our
measurement: Mac, 6 Julia threads, PETSc serial). With `tangent = HybridTangent(…)` an indefinite tangent
reported by these solvers (a limit point, pull-in, buckling) switches the Newton to the projected tangent at
the same state instead of bisecting the load step.
