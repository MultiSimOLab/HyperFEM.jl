# Contributing to HyperFEM

Conventions for everyone who writes code in HyperFEM, people and AI agents alike. Agent-specific instructions are in
[`AGENTS.md`](AGENTS.md).

## Code style

- Indent with 2 spaces. Keep lines under 120 characters in new code.
- Follow the layout of the surrounding file: one concept per file, grouped by module (`PhysicalModels`,
  `ComputationalModels`, `Solvers`, `TensorAlgebra`, ...).
- Prefer small functions with one responsibility over long functions with many branches.
- No dead code, commented-out blocks or debugging prints in merged code.

## Naming

- Names must say what the thing is: `load_factor`, `max_iterations`, `residual_norm`, not `lf`, `mi`, `rn`, `tmp2`.
  Short names are fine only for loop indices and well-known math symbols in a local scope.
- Types in `CamelCase`, functions and variables in `snake_case`, constants in `UPPER_CASE`.
- Greek letters are welcome for established physical symbols (`λ`, `μ`, `Ψ`, `θ`, `Λ`), matching the formulas in the
  docs.
- **No accents or diacritics in identifiers, without exception**: no `F̄`, `ẋ`, `ũ`, `Ĥ`, `á`, `ñ`, whether
  precomposed or combining. They render differently across editors, terminals and fonts, and some are visually
  indistinguishable from other characters. Write `Fbar`, `xdot`, `utilde`, `Hhat` instead.
- **Unicode subscripts and superscripts only under an allowed convention.** Adding a new kind of sub/superscript
  requires adding its convention to the list below first. Conventions may be removed in the future.

### Allowed sub/superscript conventions

1. **Tensor algebra operators**: index sub/superscripts that define the operation, e.g. `⊗ᵢₖʲˡ`, `×ᵢ⁴`, `δᵢⱼ`.
2. **Load/time step state**: `⁻` for the state at the start of the step and `⁺` for the state at its end, e.g.
   `uh⁻`, `uh⁺`, `t⁻`.

## Design

- **Group related data into structs with hierarchy.** A struct with 20 flat fields is a sign that it mixes several
  concepts. Split it into smaller structs (e.g. material parameters, solver settings, output options) and compose them.
- **Prefer types and dispatch over keyword flags and conditionals.** If a function takes options like
  `method=:a`, `use_x=true` and branches on them with `if/elseif`, define one struct per variant and dispatch on it.
  Keyword arguments are for optional scalar settings with sensible defaults, not for selecting behaviour.
- **Separate responsibilities.** Building the problem, solving it and post-processing are different steps; a function
  should not do all three.
- **No type piracy.** Do not add methods to `Base` or Gridap functions for types you do not own; define your own
  function instead.
- Reuse what exists before adding something new: check `TensorAlgebra`, `Kinematics` and the existing drivers first.
- Constitutive models provide analytical derivatives, and every new model needs a derivative-consistency test against
  a numerical derivative (see `test/ConstitutiveModelsTests/DerivativeConsistencyTests.jl`).

## Docstrings

- Every exported function and type has a docstring.
- **Keep them short: 10 lines at most**, including the signature. Signature, one sentence on what it does, the
  formula if it is a model, and the meaning of non-obvious arguments.
- Long explanations, tutorials and examples go in `docs/src`, not in docstrings. Link to the docs page instead.

## Tests

The test suite protects what would silently give wrong results. A suite full of minor tests hides the critical ones,
so not every test written during development belongs in the repository.

- **Commit tests for critical behaviour**: correctness of constitutive models and their derivatives, convergence of
  solvers, comparison against reference or analytical solutions, and regressions of bugs that produced wrong results.
- **Do not commit tests for API plumbing**: constructors, getters, argument forwarding, error messages, printing. If the
  API breaks it fails loudly and is fixed; such tests only add noise. Run them locally if they help you, then discard
  them.
- Prefer extending an existing test over adding a new file. Every new test in a PR should say which critical behaviour
  it protects.
- Run the tests locally before opening a PR: `julia --project -e 'using Pkg; Pkg.test()'`.

## Pull requests

- One topic per PR. Split unrelated changes, refactors and features into separate PRs.
- **Keep the description short**: what changes and why, in a few lines, plus anything the reviewer should look at
  closely. No long summaries of every file touched; the diff shows that.
- Breaking changes must be stated explicitly in the description.

## Working with AI agents

Agents follow everything above plus [`AGENTS.md`](AGENTS.md). In short:

- **Push back before implementing**: raise conflicts with the design, ambiguities and better alternatives before
  writing code.
- **Stay in scope**: split large features into small PRs, no unrelated refactors, no new dependencies without asking,
  no version bump in work branches, and no push or PR unless asked.
- **Tests**: test locally as much as needed, but commit only tests for critical behaviour (no tests of constructors,
  getters, error messages or API plumbing). Scratch tests go in the git-ignored scratch folder, `Claude outputs/`.
  Never delete, skip or weaken an existing test to make it pass. The PR says which tests were run and lists any test
  deleted or changed.

## Administrators

### Publishing a new release

1. Update the project version in `Project.toml`. Make a PR and merge it, once the tests have passed.
2. Open an issue or go to the previous commit. Create a comment and type the following:
```
@JuliaRegistrator register
```

The registrator will open a PR in the Julia registry. Once the package is published, the tag bot will create a release
and generate the changelog. The documentation will be updated as well.

#### ⚠️ Breaking changes (increase first non-zero digit, e.g. `0.0.1 -> 0.0.2`)

If so, you will need to tell the registrator the list of breaking changes:
```
@JuliaRegistrator register

Release notes:

## Breaking changes

- blah
```

### TagBot

Thanks to this action, the changelog file is not required. However, the tag bot needs special write permissions, so
make sure the `ssh-key` granting permissions to tag bot is valid within the repo settings.
You may need the package `DocumenterTools` to create the `ssh-key` for the tag bot.

### Documentation

Documentation is generated by `docs/make.jl` and triggered by `workflows/docs.yml` after a PR is closed (dev) or a tag
is created (stable).
