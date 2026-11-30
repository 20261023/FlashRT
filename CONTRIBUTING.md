# Contributing

This fork is a VLA onboarding and autotuning platform. Its rules exist so
that every reported number can be traced and reproduced. Read
[AGENTS.md](AGENTS.md) too: it holds the same rules in the form coding
agents follow.

## What lives where

| Path | Holds |
|---|---|
| `flash_rt/vla/` | Backend, model declarations (`specs/*.json`), per-model adapters, author adapters, onboarding |
| `flash_rt/vla/autotune/` | The measurement harness: ledger, controller, worker, snapshots, stages, tools, decisions |
| `flash_rt/{frontends,models,hardware,core,...}` | Model code the declared models execute |
| `csrc/`, `CMakeLists.txt`, `cmake/` | Native kernels and their build |
| `examples/vla_autotune/` | Author baselines, validators, profilers, workloads |
| `.agents/skills/vla-*` | Agent procedures; `.claude/skills/` are symlinks to these |
| `third_party/agent-skills/` | Verbatim vendored skills with provenance |
| `docs/vla_*`, `docs/reports/` | Contracts, guides and the evidence behind every number |
| `devlocal/<feature>/` | Scratch reports, probes, logs, site-specific notes. Git-ignored; never force-add |

## Hard rules

### 1. The harness is pinned

Never modify `flash_rt/vla/autotune/` from a candidate patch. The snapshot
channel rejects such patches. Changing the harness itself is a separate,
reviewed change, after which every affected baseline is re-measured.

### 2. Source changes go through the snapshot channel

Any optimization or port that changes source — a kernel, a fusion, a
cache, quantization, an attention swap, a compile mode — is made in its
own git worktree, stored as a content-addressed patch, materialized as a
ready snapshot, and measured in a schema 3 plan alongside its baseline in
the same allocation: reference → candidate → bookend. Only an existing
config knob on unchanged source may use the config channel. See
`.agents/skills/vla-patch-candidate/SKILL.md`.

`csrc/`, `CMakeLists.txt`, `cmake/` and `scripts/build_gemm_plan.py` are
native inputs to the snapshot identity. Editing them changes every
snapshot fingerprint; do it deliberately.

### 3. Quality gates do not move

Every candidate must pass both gates on every fixed request: against the
project baseline and against the author implementation, worst-case
relative L2 ≤ 0.05 and lowest cosine ≥ 0.999. A gate is never loosened to
let a candidate through. A failure is recorded as NR with its inputs,
reference and thresholds kept.

### 4. Record who decided

Every optimization decision is logged:

```bash
python -m flash_rt.vla.autotune.decisions add --actor <human|agent|human+agent|search> ...
```

An agent may record `keep` on the working branch. It never records
`accept` or `merge` on its own; those, and changes to defaults, are a
human decision.

### 5. Account for tokens as you work

Open a segment in `docs/vla_autotune_token_segments.jsonl` when work on a
model, phase or stage begins, and close it before switching. One open
segment per session. An unclosed segment's usage cannot be attributed.

### 6. Measure only where the GPU is

Model computation runs only in a process that actually holds the GPU. An
import or a run on a machine without one — a scheduler's login node, a
laptop — is not evidence. How you obtain the GPU is up to your
environment; see [running it](docs/vla_autotune_running.zh-CN.md).

### 7. Third-party code keeps its provenance

Vendored code and skills keep their upstream bytes, `LICENSE.txt` and
`NOTICE`. After touching `third_party/agent-skills/`, run:

```bash
python third_party/agent-skills/verify_vendor.py
```

## Adding a model

Follow [onboarding](docs/vla_onboarding.zh-CN.md). A model is onboarded
when its declaration, fixed requests, author baseline and both gates are
verified on real hardware — a declaration that parses, weights that are
found or CPU tests that pass do not count. File layout for model code
follows [adding_new_model.md](docs/adding_new_model.md).

## Tests

The CPU tests need only numpy and pytest:

```bash
python -m pytest -q tests/test_vla_campaign_*.py tests/test_vla_experiment_*.py tests/test_vla_autotune_*.py tests/test_vla_agent_skills.py
```

New code needs a test. Do not claim the whole repository passes: some
tests need compiled extensions or a GPU and are collected only where those
exist.

## Reporting numbers

A reported number states its hardware and software, whether it is steady
state or includes preparation, what it is compared against, and the gate
it passed. Implementation-against-implementation ratios are not kernel
speedups. Missing measurements are NR, not zero. Publish aggregates only;
raw inputs, actions, weights and session records stay private.

## Commits

Small, conventional commits in English (`feat(pi0): ...`,
`fix(autotune): ...`, `docs(report): ...`). A commit that changes
measured behaviour cites the job and the evidence.
