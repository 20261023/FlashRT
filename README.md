<p align="center">
  <img src="FlashRT.png" alt="FlashRT" width="640">
</p>

# FlashRT — VLA onboarding and stage-aware autotuning

This fork is **not** the general-purpose FlashRT inference engine. It is a
platform for one job: bring a vision-language-action model in behind a
single declaration, find where its latency goes, and lower that latency
without losing numerical fidelity — with every number traceable to frozen
source, fixed inputs and a confirmed run.

For the upstream engine, its model zoo and its hardware matrix, see
[flashrt-project/FlashRT](https://github.com/flashrt-project/FlashRT).

## What it does

```text
model declaration + author entry point + fixed requests
  → stage profile (where does the time actually go)
  → pick one tool for one stage (config knob, patch, port, generated kernel)
  → one allocation: reference → candidate → bookend
  → two quality gates, then keep or reject
  → decision log: who decided, what it cost
```

Two gates gate every candidate, on every fixed request:

- against the project's own baseline, and
- against the original author's implementation,

both requiring worst-case relative L2 ≤ 0.05 and lowest cosine ≥ 0.999.
A candidate that fails is recorded as NR — never as zero, never
interpolated.

## Declared models

| Model | Upstream |
|---|---|
| π0 | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) |
| π0.5 | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) |
| Hy-Embodied-0.5-VLA | [Tencent-Hunyuan/Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA) |
| DM0.5 | [dexmal/opendm](https://github.com/dexmal/opendm) |
| FastWAM | [yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM) |
| SmolVLA | [huggingface/lerobot](https://github.com/huggingface/lerobot) |

## Hardware

**Validated on NVIDIA A800 (SM80) only.** Every latency number in this
repository was measured there. Another GPU needs its own baseline, its own
gate run and its own stage profile before any of these numbers mean
anything — see
[running it on your own machine](docs/vla_autotune_running.zh-CN.md).

FP8 and NVFP4 paths need SM89/SM90/SM100 or newer and are untested here.

## Results

Measured on one A800, BF16, steady-state median of the full request
(model load, compilation, graph capture and warmup excluded):

| Model | This project | Author's implementation | Both gates |
|---|---:|---:|---|
| π0 | 26.1 ms (Euler 2) | 69.0 ms (Euler 10) | pass |
| π0.5 | 38.4 ms (Euler 8) | 59.4 ms (Euler 10) | **fail — no qualified winner** |
| Hy | 97.4 ms (Euler 8 + SM80 fusion) | 787.0 ms (Euler 10) | pass |
| DM0.5 | 96.8 ms (compiled + graph) | 277.7 ms | pass |
| FastWAM | 128.1 ms (compiled + text KV cache) | 141.9 ms | pass |
| SmolVLA | 378–383 ms (eager) | 377.8 ms | pass, not yet optimized |

Read these as implementation-against-implementation ratios, not as kernel
speedups: step counts, preprocessing, Torch versions and caching differ
between the two columns. π0's figure includes taking eight fewer steps.

**These are numerical and implementation probes. No robot task-success
rate and no representative evaluation suite was run.** Passing the gates
does not mean a robot completes its task.

Full evidence: [closeout report](docs/reports/2026-11-30-vla-closeout.zh-CN.md) ·
[per-request quality table](docs/reports/2026-11-25-vla-regression.zh-CN.md) ·
[decision log](docs/vla_autotune_decisions.jsonl)

## Getting started

```bash
pip install -e .
```

The compiled half is built locally for the models you run; four
extensions matter on SM80 (`flash_rt_kernels`, `flash_rt_fa2`,
`flash_rt_hyvla_sm80`, `flash_rt_gemm_plan`):

```bash
cmake -B build -S . -DFLASHRT_ENABLE_HYVLA=ON && cmake --build build -j$(nproc)
```

Then:

| I want to | Read |
|---|---|
| Run a round on my own machine | [running it](docs/vla_autotune_running.zh-CN.md) |
| Understand the loop | [pipeline](docs/vla_autotune_pipeline.zh-CN.md) · [autotune](docs/vla_autotune.md) |
| Onboard a new model | [onboarding](docs/vla_onboarding.zh-CN.md) · [model specs](docs/vla_model_specs.md) |
| Understand the backend source | [backend guide (中文)](docs/vla_backend_learning.zh-CN.md) |
| See where the project stands | [closeout report](docs/reports/2026-11-30-vla-closeout.zh-CN.md) · [status briefing](docs/reports/2026-11-30-vla-status-briefing.zh-CN.md) |

Agent procedures live in `.agents/skills/vla-*`, starting at
`.agents/skills/vla-autotune/SKILL.md`. Contributors: see
[CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).

## Credit

Upstream FlashRT and its contributors:
[COMMUNITY_AND_CREDIT.md](docs/COMMUNITY_AND_CREDIT.md). Each declared
model's authors are credited in its spec under `identity.source`, with the
exact upstream commit and license. Vendored third-party code keeps its
own `LICENSE`, `NOTICE` and provenance record.

## License

Apache 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
