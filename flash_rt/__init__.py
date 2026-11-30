"""
FlashRT — VLA model onboarding and stage-aware autotuning.

The public entry point is :mod:`flash_rt.vla`: a model/sampler backend
that loads one of the declared models, runs it, and is driven by the
autotune loop in :mod:`flash_rt.vla.autotune`.

Declared models: pi0, pi0.5, Hy-Embodied-0.5-VLA, DM0.5, FastWAM,
SmolVLA. Validated hardware: NVIDIA A800 (SM80). Other GPUs need their
own baseline, quality gate and profile; see
``docs/vla_autotune_running.zh-CN.md``.

Adding a model: ``docs/vla_onboarding.zh-CN.md``.
"""

__version__ = "0.2.0"

# ── Windows: register CUDA / cuDNN DLL search paths ──
# Python 3.8+ on Windows ignores PATH for C-extension dependencies
# (security hardening). The compiled .pyd needs cudart64_*.dll,
# cublas64_*.dll, cublasLt, cudnn — we add their canonical install
# directories to the secure DLL loader so `import flash_rt` works
# without the user pre-loading them. Linux is unaffected: this whole
# block is skipped via the sys.platform guard.
import os as _os
import sys as _sys
if _sys.platform == 'win32':
    _cuda_roots = [
        _os.environ.get('CUDA_PATH'),
        _os.environ.get('CUDA_PATH_V13_0'),
        _os.environ.get('CUDA_PATH_V12_9'),
        _os.environ.get('CUDA_PATH_V12_8'),
        _os.environ.get('CUDA_PATH_V12_4'),
        r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0',
        r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9',
        r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8',
        _os.environ.get('CUDNN_PATH'),
    ]
    _seen = set()
    for _root in filter(None, _cuda_roots):
        for _sub in ('bin', r'extras\CUPTI\lib64', ''):
            _p = _os.path.join(_root, _sub) if _sub else _root
            if _p in _seen:
                continue
            _seen.add(_p)
            if _os.path.isdir(_p):
                try:
                    _os.add_dll_directory(_p)
                except (OSError, ValueError):
                    pass
    del _root, _sub, _p, _seen, _cuda_roots
del _os, _sys

from flash_rt import _extensions as _ext  # noqa: E402

__all__ = ["vla"]


def __getattr__(name):
    """PEP 562. ``import flash_rt`` stays free of torch and of the
    compiled extensions; naming ``flash_rt.vla`` loads what it needs.

    An extension name reaching here means the import machinery did not
    find it beside the package — this distribution ships no ``.so`` — so
    answer with the build instructions rather than an AttributeError.
    """
    if name == "vla":
        import importlib
        return importlib.import_module("flash_rt.vla")
    if name in _ext.EXTENSIONS:
        return _ext.require(name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(set(globals()) | set(__all__))
