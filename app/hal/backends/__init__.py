from app.hal.backends.base import Backend, BackendUnavailable, Capabilities, CpuBackend
from app.hal.backends.cuda import CudaBackend
from app.hal.backends.directml import DirectMLBackend
from app.hal.backends.openvino import OpenVINOBackend

REGISTRY = {
    "cpu": CpuBackend,
    "cuda": CudaBackend,
    "directml": DirectMLBackend,
    "openvino": OpenVINOBackend,
}
BUILTIN_CANDIDATES = (CudaBackend, DirectMLBackend)

__all__ = ["Backend", "BackendUnavailable", "Capabilities", "CpuBackend", "REGISTRY", "BUILTIN_CANDIDATES"]
