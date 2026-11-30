"""Hardware-specific attention backends used by the VLA frontends.

Only the SM80 path is kept: ``backend`` defines the attention backend
interface and ``rtx`` holds the FlashAttention-2 implementations the
pi0, pi0.5 and DM0.5 frontends import directly. Model dispatch lives in
``flash_rt.vla`` (model declarations plus per-model adapters), not here.
"""
