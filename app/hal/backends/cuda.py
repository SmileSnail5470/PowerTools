import logging
import os
import sys
from app.hal.backends.base import Backend, BackendUnavailable, CPU_EP
from app.hal.paths import probe_model_path


logger = logging.getLogger("hal.cuda")

CUDA_EP = "CUDAExecutionProvider"
MIN_PLUGIN_CORE = (1, 26)


def _version_tuple(text):
    out = []
    for part in str(text).split(".")[:2]:
        out.append(int(part) if part.isdigit() else 0)
    return tuple(out)


class CudaBackend(Backend):
    impl = "cuda"
    ep_name = CUDA_EP
    device_class = "gpu"
    display_name = "NVIDIA CUDA"

    def __init__(self, record=None, mode="plugin", layout=None):
        super().__init__(record, mode, layout)
        self.caps.io_device = "cuda"
        self.caps.supports_cupy = True
        self.caps.supports_cuda_graph = True
        self.caps.arena_shrink_key = "gpu:0"
        memory_mb = self.device.get("dedicated_mb") or 0
        self.caps.device_memory_bytes = int(memory_mb) * 1024 * 1024

    def activate(self, ort):
        if self.mode == "plugin":
            if _version_tuple(ort.__version__) < MIN_PLUGIN_CORE:
                raise BackendUnavailable(f"CUDA plugin EP needs onnxruntime >= 1.26, found {ort.__version__}")
            self.preload_component_dlls()
            self.register_plugin(ort)
        else:
            if sys.platform == "win32":
                try:
                    ort.preload_dlls(directory="")
                except Exception as exc:
                    logger.info(f"preload_dlls failed: {exc}")
            if CUDA_EP not in ort.get_available_providers():
                raise BackendUnavailable("onnxruntime build has no CUDAExecutionProvider")
            self._verify_builtin(ort)
        self.active = True

    def _verify_builtin(self, ort):
        model = probe_model_path()
        if not model:
            return
        try:
            session = ort.InferenceSession(model, providers=[CUDA_EP])
        except Exception as exc:
            raise BackendUnavailable(f"CUDA session creation failed: {exc}") from exc
        if CUDA_EP not in session.get_providers():
            raise BackendUnavailable("CUDA EP not used by the test session (CUDA/cuDNN libraries missing?)")

    def register_env_allocators(self, ort):
        if self.mode != "builtin":
            return
        try:
            cuda_info = ort.OrtMemoryInfo("Cuda", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
            arena_cfg = ort.OrtArenaCfg(
                0,   # no explicit limit
                1,   # kSameAsRequested avoids next-power-of-two over-reservation
                0,   # initial chunk size is unused by kSameAsRequested
                -1,
            )
            ort.create_and_register_allocator_v2(CUDA_EP, cuda_info, {}, arena_cfg)
        except Exception as exc:
            logger.warning(f"Unable to register bounded CUDA arena: {exc}")

    def provider_list(self, enable_cuda_graph=False):
        options = {
            "device_id": "0",
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": "1",
        }
        if os.getenv("POWERTOOLS_REDUCE_WORKSPACE") == "1":
            options["cudnn_conv_use_max_workspace"] = "0"
            options["cudnn_conv_algo_search"] = "DEFAULT"
        if enable_cuda_graph:
            options["enable_cuda_graph"] = "1"
        for key, value in (self.options.get("provider_options") or {}).items():
            options.setdefault(key, str(value))
        return [CUDA_EP, CPU_EP], [options, {}]

    def prepare_session(self, ort, sess_options, providers, provider_options):
        if self.mode == "plugin" and sess_options is not None and providers and providers[0] == CUDA_EP:
            opts = (provider_options or [{}])[0] or {}
            if str(opts.get("enable_cuda_graph", "0")) == "1":
                # The CUDA plugin rejects CUDA graph capture together with environment allocators.
                sess_options.add_session_config_entry("session.use_env_allocators", "0")
        return providers, provider_options
