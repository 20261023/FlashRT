# Pi0.5 FlashRT + ProbeFlow (dev, opt-in BF16)

For the experimental multi-model execution interface, see
[VLA backend](vla_backend.md). It reuses this Pi0.5 implementation and the shared
`flash_rt.sampling` policy; the direct frontend interface below is unchanged.

ProbeFlow reduces Action Expert evaluations using the initial/lookahead velocity
direction. FlashRT still executes the neural model; the sampler and backend are
orthogonal choices. This adaptation requires no training or checkpoint edits.

## Frontend interface

```python
from flash_rt.frontends.jax.pi05_rtx import Pi05JaxFrontendRtx
from flash_rt.models.pi05.probeflow import ProbeFlowConfig

model = Pi05JaxFrontendRtx(
    checkpoint_dir,
    num_views=2,
    chunk_size=50,
    use_fp8=False,
    sampler="probeflow",
    probeflow_config=ProbeFlowConfig(
        epsilon=0.008, probe_horizon=0.5, max_steps=20, step_increment=2,
    ),
)
model.set_prompt(prompt)
model.calibrate_with_real_data([observation])
result = model.infer(observation, noise=initial_noise)
print(result["sampler_metadata"])
```

The Torch safetensors frontend accepts the same sampling parameters. Omit both
new options to retain the previous fixed-Euler path. `num_steps` still controls
Euler; ProbeFlow's integration budget is controlled by its config, not that
fixed-step parameter. The top-level `load_model` dispatcher is not extended in
this first dev version: choose the RTX frontend explicitly.

Robot-specific input/tokenization/action decoding must remain with the robot
adapter. The standard frontend returns its existing LIBERO output schema; do
not call that schema UR5 actions. The existing UR5 adapter's norm/tokenizer and
30x7 public action conversion remain authoritative.

## Execution and counters

- OpenPI model time is t=1-s, and the progress velocity is -v. The opt-in output
  projection is scaled by -1 rather than baking a fixed -1/num_steps into it.
- The two-probe branch reuses both evaluations. A denser N-step branch restarts
  from the original noise, reuses the first velocity, and discards the lookahead
  velocity: NFE=2 for N=2, otherwise NFE=N+1.
- Actual time embeddings/styles are precomputed for the union of the supported
  schedules. N is never implemented as a truncation of a fixed ten-step table.
  Time-table and lookup keys use the exact same float expressions as runtime;
  positive near-endpoint probe times are not rounded to zero.
- Prefix and per-time velocity graphs are captured separately. The host makes
  a fresh routing decision each invocation; that scalar synchronization and
  Torch vector operations are part of latency, not excluded accounting.
- Every call recomputes the full visual/language prefix. No cross-frame K/V
  reuse is enabled by this sampler.

Initial limits: single-sample BF16, existing cublaslt decoder; no OSC,
quantization, SDE, fixed denoise trace, CFG/batching, hot reload or native-runtime
export. Unsupported combinations raise instead of silently selecting Euler.
Exact/fixed state-prompt execution remains owned by the existing frontend.
Both batching entry points (`set_batched_mode` and `select_batch_size`) reject
ProbeFlow before changing the active pipeline, backend or prompt state.

## Checks

CPU analytic/reference and routing checks:

```bash
python -m unittest discover -s tests -p test_pi05_probeflow_math.py -v
python -m pytest tests/test_pi05_probeflow_math.py \
  tests/test_pi05_probeflow_frontend.py tests/test_pi05_probeflow_runtime.py
```

The UR5 fixture smoke check (`pi05_probeflow_smoke.py`) and the recorded-episode
comparison harness (`pi05_probeflow_episode_benchmark.py`) belong to upstream
FlashRT and are not carried in this fork. Their results are fixture timings,
not matched latency, closed-loop outcome or task success.

## Attribution

An independent implementation of the equations in [ProbeFlow v3, Algorithm 1](https://arxiv.org/html/2603.17850v3#S3).
The authors' [Evo-1 reference](https://github.com/zfan00666/probeflow/blob/bc0037d4745b15c8f3ff39c700dc98921c5bb313/probeflow/model/action_head/flow_matching.py)
was used to verify routing/NFE semantics. No Evo-1 network, dependencies or
weights are imported.
