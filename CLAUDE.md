# Instructions for AI agents

Read [`DEVELOPMENT.md`](DEVELOPMENT.md) first: its style, naming, design, docstring and PR rules apply to you. This
file adds what only concerns agents.

## Question before you implement

You are expected to push back. A task that fits badly with the existing design is worse implemented than not
implemented.

- If the request conflicts with the architecture, duplicates something that exists, or would need flags,
  conditionals or a flat struct to fit in, **stop and say so before writing code**. Propose an alternative.
- If the request is ambiguous, ask. Do not guess and build on the guess.
- If you see a better approach than the one asked for, say it, briefly, with the trade-off.
- Disagreeing is fine; silently doing something different from what was asked is not.

## Plan non-trivial work

- For anything beyond a small local fix, present a short plan first: which files, which new types or functions, how
  it fits the existing modules, and how it will be tested. Wait for approval.
- Large features are split into several small PRs. Propose the split and the order.

## Stay in scope

- Change only what the task needs. No drive-by refactors, renames or reformatting of unrelated code.
- If you find a problem outside the scope, report it in one line instead of fixing it.
- Do not add dependencies without asking.

## Before opening a PR

- Run the relevant tests and say which ones you ran and whether they passed. If you could not run them, say so.
- Review your own diff against `DEVELOPMENT.md`: names, struct design, docstring length, no dead code.
- Use the PR template. The description is a few lines, not a report. State what you are unsure about.

## Common mistakes to avoid

- Structs with many flat fields and cryptic names. Compose smaller structs with descriptive names.
- Behaviour selected through keyword arguments and `if/elseif` chains. Use a type per variant and dispatch.
- Docstrings longer than 10 lines. Move detail to `docs/src`.
- Adding methods to `Base` or Gridap functions for types HyperFEM does not own.
- Accents or diacritics in identifiers (`F̄`, `ẋ`, `ũ`): never allowed.
- Sub/superscripts in identifiers outside the conventions listed in `DEVELOPMENT.md`. If you need a new one, propose
  the convention instead of using it.
