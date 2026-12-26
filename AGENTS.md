# AGENTS.md

SparseIR.jl is a Julia wrapper over the `libsparseir` C API built from
[sparse-ir-rs](https://github.com/SpM-lab/sparse-ir-rs), accessed via `ccall`. It exposes the sparse intermediate representation
(IR) of many-body Green's functions: IR basis construction, sparse sampling in
imaginary time and Matsubara frequency, and the discrete Lehmann
representation (DLR).

## Authoritative Rules

The authoritative rule set for this project is
[`tensor4all-agent-rules`](https://github.com/tensor4all/tensor4all-agent-rules),
read with:

```sh
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

This repository's governing language rule file is `julia.md` (`rules/julia.md`
in `spm-agent-rules`, alongside `rules/julia/index.md` in
`tensor4all-agent-rules`).

If the command fails (for example, no `gh` or no network), read the sibling
checkouts instead: `../tensor4all-agent-rules/rules/index.md` for the shared
rules and `../spm-agent-rules/rules/index.md` for the SpM-lab rules, including
the language file. Say that you used a local copy, which may be stale. If a
rule file you need is not available from either source, stop and say so; do not
guess a rule.

## Shared Rules

Read the SpM-lab shared agent rules before making changes:
<https://github.com/SpM-lab/spm-agent-rules> — start at
[`rules/index.md`](https://github.com/SpM-lab/spm-agent-rules/blob/main/rules/index.md)
and load only the rule files the current task needs.

If network access is unavailable, look for a sibling checkout at
`../spm-agent-rules`.

For this repository, the routing table in `rules/index.md` typically resolves to:

- [`common.md`](https://github.com/SpM-lab/spm-agent-rules/blob/main/rules/common.md) — cross-language repository policy
- [`ffi-boundary.md`](https://github.com/SpM-lab/spm-agent-rules/blob/main/rules/ffi-boundary.md) — the C boundary crossed by every `ccall`
- [`numerical-conventions.md`](https://github.com/SpM-lab/spm-agent-rules/blob/main/rules/numerical-conventions.md) — the physics contracts (statistics, `tau`, dtype, `eps`)
- [`testing.md`](https://github.com/SpM-lab/spm-agent-rules/blob/main/rules/testing.md) — what the test suite must cover
- [`julia.md`](https://github.com/SpM-lab/spm-agent-rules/blob/main/rules/julia.md) — `SparseIR.jl`- and `ccall`-specific rules

Do not bulk-load the whole shared-rules repository; load only what the task needs.

## Repository-Specific Rules

See [`REPOSITORY_RULES.md`](REPOSITORY_RULES.md) for facts specific to this
repository: source layout, how to run the test suite, the local-`libsparseir`
override used for development against an unreleased C API, and CI entry
points.

## Releases

For any release work — regenerating `src/C_API.jl` for a new backend, changing
the `libsparseir_jll` compat, bumping the version, or registering — follow the
shared [`sparse-ir-release`](https://github.com/SpM-lab/spm-agent-rules/blob/main/skills/sparse-ir-release/SKILL.md) skill (offline:
`../spm-agent-rules/skills/sparse-ir-release/SKILL.md`). This repository is
step 5 of it (`julia.md`): it starts only after the new `libsparseir_jll` is
served by the Julia package server, not merely merged into General.

## Precedence

Repository-local rules in `REPOSITORY_RULES.md` override the shared rules
above when they are more specific. Note any such override in the pull request
description when it affects review. When `tensor4all-agent-rules` and
`spm-agent-rules` disagree for this repository, the SpM-lab file wins — the
repository's own canon wins over the shared rule set.
