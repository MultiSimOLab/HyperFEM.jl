# Instructions for AI agents

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) first: its style, naming, design, docstring, test and PR rules apply to you.
This file adds what only concerns agents.

This file is shared by everyone working on the repository and is read by any agent (`CLAUDE.md` only imports it, for
Claude Code). Personal preferences (language, level of detail, your own workflow) do not go here: with Claude Code use
`CLAUDE.local.md` at the repository root, which is git-ignored, or `~/.claude/CLAUDE.md` for all your projects; with
other agents use their own personal configuration. Personal instructions may adjust how you work with that person, but
not the rules of this file or of `CONTRIBUTING.md`.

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
- Do not bump the package version in work branches; releases are done by the administrators.
- Do not push or open a PR unless asked.

## Before opening a PR

- Run the relevant tests and say which ones you ran and whether they passed. If you could not run them, say so.
- Never delete, skip or weaken an existing test to make it pass. List in the PR any test you deleted or changed, and
  why.
- Test as much as you need locally, but commit only tests for critical behaviour (see `CONTRIBUTING.md`). Keep scratch
  tests in `Claude outputs/`, which is git-ignored, and do not add API plumbing tests to `test/`.
- Review your own diff against `CONTRIBUTING.md`: names, struct design, docstring length, no dead code.
- Use the PR template. The description is a few lines, not a report. State what you are unsure about.

## Common mistakes to avoid

- Structs with many flat fields and cryptic names. Compose smaller structs with descriptive names.
- Behaviour selected through keyword arguments and `if/elseif` chains. Use a type per variant and dispatch.
- Docstrings longer than 10 lines. Move detail to `docs/src`.
- A test for every small change. Tests of constructors, getters or error messages bury the tests that matter.
- Adding methods to `Base` or Gridap functions for types HyperFEM does not own.
- Accents or diacritics in identifiers (`F̄`, `ẋ`, `ũ`): never allowed.
- Sub/superscripts in identifiers outside the conventions listed in `CONTRIBUTING.md`. If you need a new one, propose
  the convention instead of using it.
