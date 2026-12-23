# Harmonic problems

A time-harmonic problem is solved one frequency at a time on complex-valued spaces. `HarmonicModel` keeps
the system between frequencies: the first solve builds it (the sparsity pattern and, with `backend = :compiled`,
the compiled operator) and every later frequency re-assembles it in place and updates the factorisation. The
pattern is fixed at the first frequency: the terms of the forms must not change with the frequency.

## Conventions

- Time dependence ``e^{+i\omega t}``: a field ``u(x, t) = \mathrm{Re}\,(\hat u(x)\, e^{i\omega t})``. A wave
  travelling towards ``+x_1`` is ``e^{-ikx_1}``, and a dissipative material has ``\mathrm{Im}\,k < 0`` (a complex
  modulus ``E(1 + i\eta)`` with ``\eta > 0``).
- The forms are bilinear, not sesquilinear: neither the trial nor the test function is conjugated.
- Amplitudes are peak values (root-mean-square values are ``|\hat u| / \sqrt 2``).
- The model does not interpret ``\omega``: the forms and the conditions fix its units. We recommend rad/s, the unit
  that material properties written as functions of the frequency (relaxation times, resonances) assume.

## Writing a problem

The spaces take `vector_type = Vector{ComplexF64}`. The forms are functions of the frequency that return
the forms of Gridap, and the Dirichlet conditions take the frequency as their load:

```julia
using Gridap, HyperFEM

geometry = CartesianDiscreteModel((0, 1, 0, 1), (40, 40))
Ω = Triangulation(geometry)
dΩ = Measure(Ω, 4)

c, η = 1.0, 0.01
k(ω) = ω / c * (1 - im * η / 2)
bc = BoundaryConditions(BoundaryCondition("boundary", NonSeparable((x, ω) -> exp(-im * k(ω) * x[1]))))
V = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 2), bc; conformity=:H1, vector_type=Vector{ComplexF64})
U = TrialFESpace(V, bc, 1.0)

a(ω) = (u, v) -> ∫(∇(u) ⋅ ∇(v) - k(ω)^2 * (u * v))dΩ
l(ω) = v -> ∫(0.0 * v)dΩ

model = HarmonicModel(l, a, U, V, bc; backend=:compiled)   # backend=:compiled needs `using HyperFEMKernels`
for ω in range(2π, 8π; length=50)       # the mesh resolves the shortest wavelength
    solve!(model, ω)
    uh = get_state(model)        # the FE function over the free values of this frequency
    # ... quantities of interest of uh
end
```

A complex field is written by parts: `write_fields(w, ω, complex_fields("p", uh)..., "SPL" => level_db(uh, 1e-6))`
(see [Complex-valued fields](@ref)).

A separable condition writes its dependence on the frequency as the load: `BoundaryCondition("inlet", p₀,
ω -> exp(-im * ω * t₀))`.

`solve!(model, ω)` returns the free values of the model, overwritten by the next frequency: copy them to keep
them. A model holds the state of its last frequency (the matrix and the vectors), and its trial space `U` the
Dirichlet values of that frequency: a sweep split between tasks or processes builds one model, with its own
spaces, in each of them.

`get_matrix(model)` and `get_vector(model)` are the system of the last frequency, and `solve!(x, model, b)` solves
it for another right-hand side with the same factorisation: several loads at one frequency (sources, or incident waves
that enter as loads) cost one factorisation. The right-hand side of another linear form `l2` with the same Dirichlet
values adds the Dirichlet lift of the model:

```julia
solve!(model, ω)                                          # linear form l
lift = get_vector(model) - assemble_vector(l(ω), V)       # zero with homogeneous Dirichlet values
x2 = solve!(similar(get_free_dof_values(get_state(model))), model, assemble_vector(l2(ω), V) + lift)
uh2 = FEFunction(U, x2)
```

## Materials

A material in a harmonic problem is any function of the frequency that returns its complex coefficients, called
inside the forms:

```julia
rubber(ω) = (; λ=2.0e9 * (1 + 0.1im), μ=1.0e6 + im * ω * 50.0, ρ=1100.0 + 0im)   # μ: Kelvin–Voigt
a(ω) = (u, v) -> (p = rubber(ω); ∫(p.λ * (tr(ε(u)) * tr(ε(v))) + 2p.μ * (ε(u) ⊙ ε(v)) - ω^2 * p.ρ * (u ⋅ v))dΩ)
```

With the convention ``e^{+i\omega t}`` a dissipative modulus has a non-negative imaginary part. The function returns
complex numbers at every frequency (see [Cost](@ref)).

The hyperelastic models of HyperFEM give the small vibration about a deformed state `u0` (the solution of a static
problem): the tangent of the model at `u0` with a loss factor, minus the inertia.

```julia
mat = NeoHookean3D(λ=10.0, μ=1.0, ρ=1.0)
km = Kinematics(Mechano, Solid)
η = 0.05
a(ω) = (u, v) -> (1 + im * η) * jacobian(mat, km, u0, u, v, dΩ) - mass_term(u, v, complex(ω^2 * mat.ρ), dΩ)
```

## Frequency sweeps

`sweep!(model, ωs; post)` solves the frequencies `ωs` in order and calls a [`PostProcessor`](@ref) after each one:
its history has one row per frequency, with `ω` in the column `time`.

```julia
power(uh) = sum(∫(abs2 ∘ uh)dΩ)
post = PostProcessor(p -> (; e=power(get_state(p))), model)
sweep!(model, range(2π, 8π; length=50); post)
get_history(post)             # (; step, time, e)
```

A frequency whose matrix cannot be factorised or whose solution is not finite (a coefficient such as `1/ω` at
`ω = 0`) leaves `NaN` in its row, with a warning, and the sweep goes on; a resonance without damping is not detected.
`when = At(ωs)` writes at the first frequency of the sweep that reaches each listed value, and assumes increasing
frequencies, as the format `:vtkhdf` does.

## Cost

The first frequency pays the construction of the system: with `:compiled`, the compilation of the kernels and
the sparsity pattern; later frequencies rebind the coefficients of the forms without compiling again. After the
first frequency the factorisation of the matrix dominates: `LUSolver` (the default) keeps its symbolic analysis
between frequencies and only factorises again. A coefficient whose type changes with the frequency (real at some
frequencies, complex at others) compiles the kernels again: write the coefficients of the forms as complex
numbers at every frequency.
