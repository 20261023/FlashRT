"""FlashRT VLA fork — pip install support.

Usage:
    pip install -e .              # editable, recommended
    pip install -e ".[torch]"     # PyTorch frontends (all six models)
    pip install -e ".[jax]"       # JAX frontends for pi0 / pi0.5
    pip install -e ".[all]"

CUDA kernels are built separately; CMake writes the .so files straight
into ``flash_rt/``:

    cmake -B build -S . -DFLASHRT_ENABLE_HYVLA=ON
    cmake --build build -j

On SM80 this yields ``flash_rt_kernels``, ``flash_rt_fa2``,
``flash_rt_hyvla_sm80`` and ``flash_rt_gemm_plan``.
"""

from setuptools import setup

if __name__ == "__main__":
    setup()
