"""Pi0 frontend policy, separate from model-independent registry mechanics."""

from . import frontend_kwargs


#: Euler steps when the caller does not ask for a count. The measured
#: winner on A800 is two steps (26.1 ms against 40.1 ms at ten), passing
#: both the project and the author gate on seven fixed requests; see
#: docs/reports/2026-11-25-vla-regression.zh-CN.md. The frontend constant
#: NUM_STEPS_DEFAULT stays at ten: pi0.5 shares the name and has no
#: qualified winner, and the constant also marks pi0's legacy
#: output-scale branch.
NUM_STEPS_DEFAULT = 2


def binding(config, hardware):
    kwargs = frontend_kwargs(config)
    kwargs.update(use_fp8=False, use_fp8_decoder=False)
    kwargs.setdefault('num_steps', NUM_STEPS_DEFAULT)
    module = f'flash_rt.frontends.{config.framework}.pi0_rtx'
    name = 'Pi0' + ('TorchFrontendRtx' if config.framework == 'torch' else 'JaxFrontendRtx')
    return module, name, kwargs
