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
- The model does not interpret ``\omega``: the forms and the conditions fix its units (rad/s or Hz).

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

`FieldWriter` and `write_step` do not write complex-valued fields yet; until they do, write the parts with Gridap:
`writevtk(Ω, "p"; cellfields=["p_re" => real(uh), "p_im" => imag(uh), "p_abs" => abs ∘ uh])`.

A separable condition writes its dependence on the frequency as the load: `BoundaryCondition("inlet", p₀,
ω -> exp(-im * ω * t₀))`.

`solve!(model, ω)` returns the free values of the model, overwritten by the next frequency: copy them to keep
them. A model holds the state of its last frequency (the matrix and the vectors), and its trial space `U` the
Dirichlet values of that frequency: a sweep split between tasks or processes builds one model, with its own
spaces, in each of them.

## Cost

The first frequency pays the construction of the system: with `:compiled`, the compilation of the kernels and
the sparsity pattern; later frequencies rebind the coefficients of the forms without compiling again. After the
first frequency the factorisation of the matrix dominates: `LUSolver` (the default) keeps its symbolic analysis
between frequencies and only factorises again. A coefficient whose type changes with the frequency (real at some
frequencies, complex at others) compiles the kernels again: write the coefficients of the forms as complex
numbers at every frequency.
