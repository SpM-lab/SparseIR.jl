# Changelog

All notable changes to SparseIR.jl. This file starts with the 2.5.0 release;
2.4.1 and 2.4.2 are recorded here as well because they were merged on `main`
but superseded by 2.5.0.

## 2.5.0

Everything on `main` since v2.4.0, including the 2.4.1 and 2.4.2 changes.

### Added

- `fit_matrix(sampling)` for `TauSampling` and `MatsubaraSampling`: the matrix
  of the linear map applied by `fit` (#188). For `positive_only = false` it has
  size `(length(basis), npoints(sampling))`; with `positive_only = true` it is
  real with size `(length(basis), 2 * npoints(sampling))`, mapping the real and
  imaginary parts of the data in separate column blocks.
- `size(::PiecewiseLegendrePoly, d)`, `size(::PiecewiseLegendrePolyVector, d)`,
  `size(::PiecewiseLegendreFT, d)` and `size(::PiecewiseLegendreFTVector, d)`,
  so `size(basis.u, 1)` (and the same for `basis.v` and `basis.uhat`) works
  again (#188).
- A `PrecompileTools` workload (`src/precompile.jl`) that precompiles the
  sampling workflow for both statistics, real and complex coefficients, and
  vector and matrix data along `dim = 1` (#184). Adds the `PrecompileTools`
  dependency with compat `"1"`.
- A "Precompilation" section in `REPOSITORY_RULES.md` describing the workload
  and its `__init__()` call (#184).
- The "From v1 to v2" migration guide (`docs/src/migration.md`) (#188), with
  the removed `fence` keyword and the removed DLR fields `dlr.matrix` /
  `dlr.fitmat`, the `cond(sampling)` import and explanation, and consistent
  `sampling` names in the README table.

### Changed

- The CI workflow now also runs on `v*` tags so the documentation of a
  release is deployed and `stable` moves (#189).
- Local development builds now compile the `sparse-gf-capi` crate
  (`cargo build --release -p sparse-gf-capi --features system-blas`) after the
  Rust C API crate rename, and `utils/generate_C_API.jl` follows the new
  layout (#185). Updated `deps/build.jl`, `utils/generate_C_API.jl`,
  `deps/README.md`, `development.md`, and `REPOSITORY_RULES.md`.
- `AGENTS.md`: added the Authoritative Rules section with the exact `gh api`
  command for the shared rules, the offline fallback to sibling checkouts, and
  the precedence rule that the SpM-lab rules win for this repository (#186).
- Documentation follows `libsparseir_jll` compat `0.16`: the README FMA note
  and the compat value quoted in `REPOSITORY_RULES.md` (#179).
- `crate-ci/typos` workflow action updated from 1.52.2 to 1.53.0 (#180).

### Fixed

- The "From v1 to v2" links in `README.md` and `llms.txt` point to the
  published `dev/migration/` page instead of the not-yet-published
  `stable/migration/` page.

## 2.4.2

### Changed

- Fix local Rust backend builds after the C API crate rename: `deps/build.jl`
  builds `-p sparse-gf-capi` and `utils/generate_C_API.jl` writes the bindings
  from the renamed crate; documentation updated (#185).

## 2.4.1

### Added

- `PrecompileTools` workload for the sampling workflow, with `PrecompileTools`
  compat `"1"`, and the "Precompilation" section in `REPOSITORY_RULES.md`
  (#184).
