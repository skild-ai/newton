# Newton Development Guidelines

Read and follow the canonical [source code and public API guidelines](CODING_GUIDELINES.rst) before changing or reviewing Newton code. This file contains agent-specific workflow instructions; the linked guide is authoritative for coding and API design.
For reviews, also read and apply the [review guidelines](REVIEW_GUIDELINES.rst) and follow `.agents/skills/code-review-newton/SKILL.md`.

- Create a feature branch on your fork before committing—never commit directly to `main`. Give the pull request a concise, descriptive title.
- Use imperative mood in commit messages ("Fix X", not "Fixed X"), with a roughly 50-character subject and a body wrapped at 72 characters that explains what and why.
- Verify regression tests fail without the fix before committing.
- Never add solver-specific code to `Model`, `ModelBuilder`, or other core types: no solver imports, no special cases keyed on solver attribute names such as `mujoco:*`, and no solver attribute registration in core code. Express solver data and its merge, collapse, and finalize behavior through custom attributes and frequencies registered by the solver, with any callbacks implemented in the solver package. If the generic mechanism lacks a capability, or cannot do it efficiently, extend it (for example with a batched callback) instead of adding a special case. See [Keep the core model solver-agnostic](CODING_GUIDELINES.rst#keep-the-core-model-solver-agnostic).

Run `uvx pre-commit run -a` to lint and format before committing. Use `uv` for all commands; fall back to `venv` or `conda` only if `uv` is unavailable.

```bash
# Examples
uv sync --extra examples
uv run -m newton.examples basic_pendulum
```

## Fork branches

Downstream projects pin exact commits of this fork's `main` and of some of its other
branches. That changes the branch rules:

- New solver work branches off `main` (`<username>/<feature-desc>` per the rule above)
  and lands on `main` through a pull request.
- **Push before pinning.** Push a branch to this repository before anything pins one of
  its commits; otherwise fresh checkouts of the pinning project cannot fetch it.
- **Never force-push, rewrite or delete a branch whose commits are pinned.** Remote GC
  can prune orphaned SHAs and break every checkout pinned to them. When splitting
  history for upstream PRs, create *new* branches and leave the pinned ones intact.
- **Validation gates before a commit may be pinned**: the Steel test modules pass
  (`uv run --extra dev python -m unittest newton.tests.steel.test_articulation`), and
  regression-first discipline holds (tests verified failing without the change).
- **Warp kernel cache when bisecting generated-source edits** (e.g. the Steel sweep-phase
  filters): stale caches in `~/.cache/warp` silently run the old kernels — clear the
  cache between bisection steps.

## Tests

Follow the canonical [test organization and runtime guidelines](CODING_GUIDELINES.rst#test-organization-and-runtime) when changing or reviewing tests.

```bash
uv run --extra dev -m newton.tests
uv run --extra dev -m newton.tests -k test_viewer_log_shapes           # specific test
uv run --extra dev -m newton.tests -k test_basic.example_basic_shapes  # example test
uv run --extra dev --extra torch-cu12 -m newton.tests                  # with PyTorch
```

```bash
# Benchmarks
uvx --with virtualenv asv run --launch-method spawn main^!
```

## PR Instructions

- If opening a pull request on GitHub, use the template in `.github/PULL_REQUEST_TEMPLATE.md`.
- Follow `changelog/README.md`: add a Towncrier fragment for user-facing changes instead of editing `CHANGELOG.md` directly. A `.skip` reason is optional for changes without user-facing impact.
- Preview fragments with `uvx --from towncrier==25.8.0 towncrier build --draft --version X.Y.Z --date YYYY-MM-DD`.

## Examples

- Follow the `Example` class format.
  - Implement `test_final()` or `test_post_step()`; an example may implement both.
  - In test mode, `test_post_step()` runs after each simulation step and `test_final()` runs after the example completes.
- Register the example in `README.md` with its `python -m newton.examples <name>` command and a 320x320 JPEG screenshot.
- Include a module docstring with a general description, success criteria, and run commands, as described in `docs/guide/development.rst` (Embedded success criteria). CI checks every registered example.
