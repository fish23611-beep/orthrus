"""Optional CPython CPU catalogue extension, loaded only when requested."""
import os


def backend():
    name = os.environ.get("MSTC_RCD_SAMPLER_BACKEND", "python")
    if name == "python":
        return None
    if name == "native":
        from . import _rcd_native

        return _rcd_native
    raise ValueError("MSTC_RCD_SAMPLER_BACKEND must be python or native")
