"""FlashAttention-2 attention backends for the VLA frontends.

    attn_backend.py              — pi0 / pi0.5 attention backend
                                    (:class:`RtxFlashAttnBackend`)
    attn_backend_batched_pi05.py — batched pi0.5 variant

Both wrap the vendored Flash-Attention 2 kernels
(:mod:`flash_rt.flash_rt_fa2`) and are framework-neutral: the torch and
jax frontends use the same classes.
"""

from .attn_backend import AttnBackend, RtxFlashAttnBackend

__all__ = ["AttnBackend", "RtxFlashAttnBackend"]
