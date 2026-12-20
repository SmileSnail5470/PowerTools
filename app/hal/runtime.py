import fnmatch
import logging
import os
import platform
import sys
import threading
from app.hal.bootstrap import bootstrap_info
from app.hal.backends import BUILTIN_CANDIDATES, REGISTRY, BackendUnavailable, CpuBackend
from app.hal.paths import accel_choice


logger = logging.getLogger("hal.runtime")

CPU_EP = "CPUExecutionProvider"


_EXTERNAL_DATA_DIR_KEY = "session.model_external_initializers_file_folder_path"


def _apply_graph_compat(compat, model, sess_options):
    patched, count = compat.rewrite(model)
    if count and isinstance(model, (str, os.PathLike)):
        # The rewritten model is passed as bytes, so external weights must be located explicitly.
        sess_options.add_session_config_entry(_EXTERNAL_DATA_DIR_KEY, os.path.dirname(os.path.abspath(model)))
    if count:
        logger.info(f"graph_compat: patched {count} node(s) for the device")
    return patched, count


def _install_session_shim(ort, backend=None):
    """Let session-options providers (``add_provider_for_devices``) take effect.

    _model_loader.load_model_auto always passes a non-empty providers list
    (ort.get_available_providers() when given None), and ORT ignores the providers
    attached to SessionOptions whenever providers is non-empty. This subclass drops
    the explicit list only when the session options already carry providers, so every other
    caller behaves exactly as before.

    Sessions bound to the device this way also get the backend's in-memory graph
    compatibility rewrites (``backend.graph_compat``); a device compile error that names a
    known kernel gap adds a rule and the session is retried.
    """
    base = ort.InferenceSession
    if getattr(base, "_powertools_hal_shim", False):
        return

    class HalInferenceSession(base):
        _powertools_hal_shim = True

        def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kwargs):
            compat = None
            if sess_options is not None and sess_options.has_providers():
                providers, provider_options = None, None
                compat = getattr(backend, "graph_compat", None)
            if compat is None:
                super().__init__(path_or_bytes, sess_options=sess_options, providers=providers, provider_options=provider_options, **kwargs)
                return
            original = path_or_bytes
            model, count = _apply_graph_compat(compat, original, sess_options)
            for attempt in range(compat.max_retries + 1):
                try:
                    super().__init__(model, sess_options=sess_options, providers=providers, provider_options=provider_options, **kwargs)
                    return
                except Exception as exc:
                    if attempt >= compat.max_retries or not compat.learn(exc, original):
                        raise
                    retried, new_count = _apply_graph_compat(compat, original, sess_options)
                    if new_count <= count:
                        raise
                    model, count = retried, new_count

    HalInferenceSession.__name__ = "InferenceSession"
    HalInferenceSession.__qualname__ = "InferenceSession"
    ort.InferenceSession = HalInferenceSession


def _nvidia_device_facts():
    try:
        from app.hal.hardware import VENDOR_NVIDIA, detect
        hw = detect()
        gpus = [g for g in hw.hardware_gpus() if g.vendor_id == VENDOR_NVIDIA]
        if gpus:
            gpu = max(gpus, key=lambda g: g.memory_mb)
            return {
                "vendor": "nvidia", 
                "name": gpu.name, 
                "cc": gpu.compute_capability,
                "dedicated_mb": gpu.memory_mb, 
                "index": gpu.index, 
                "vendor_id": gpu.vendor_id,
                "device_id": gpu.device_id
            }
    except Exception:
        pass
    return {"vendor": "nvidia", "name": "NVIDIA GPU"}


def _primary_device_facts():
    try:
        from app.hal.hardware import detect
        gpu = detect().primary_gpu()
        if gpu:
            return {
                "vendor": gpu.vendor, 
                "name": gpu.name, 
                "dedicated_mb": gpu.memory_mb,
                "index": gpu.index, 
                "vendor_id": gpu.vendor_id, 
                "device_id": gpu.device_id
            }
    except Exception:
        pass
    return {}


class RuntimeContext:
    def __init__(self):
        self._backend = None
        self._lock = threading.RLock()
        self.fallback_reason = None

    @property
    def backend(self):
        if self._backend is None:
            with self._lock:
                if self._backend is None:
                    self._backend = self._resolve()
        return self._backend

    def _resolve(self):
        import onnxruntime as ort

        info = bootstrap_info()
        record = info.get("record")
        backend = None
        if record:
            cls = REGISTRY.get(record.get("impl"))
            if cls is None:
                self.fallback_reason = f"unknown backend type {record.get('impl')}"
            else:
                core_kind = (record.get("core") or {}).get("kind", "shared")
                mode = "replace" if core_kind == "replace" else "plugin"
                candidate = cls(record, mode)
                try:
                    candidate.activate(ort)
                    backend = candidate
                except Exception as exc:
                    self.fallback_reason = f"{candidate.card_id} {candidate.version}: {exc}"
                    logger.error(f"Acceleration backend unavailable, falling back to CPU: {self.fallback_reason}")
        elif self._builtin_allowed(info):
            backend = self._try_builtin(ort)
        if backend is None:
            backend = CpuBackend()
            backend.activate(ort)
        if getattr(backend, "attach_with_devices", False):
            _install_session_shim(ort, backend)
        logger.info(f"Inference backend: {backend.card_id} ({backend.mode}) on {backend.device_name()}")
        return backend

    @staticmethod
    def _builtin_allowed(info):
        if sys.platform == "darwin" and platform.machine() == "arm64":
            return False
        if "cpu selected" in str(info.get("reason", "")):
            return False
        return accel_choice() != "cpu"

    def _try_builtin(self, ort):
        available = ort.get_available_providers()
        for cls in BUILTIN_CANDIDATES:
            if cls.ep_name not in available:
                continue
            facts = _nvidia_device_facts() if cls.impl == "cuda" else _primary_device_facts()
            candidate = cls({"device": facts, "model_variant": "gpu"}, mode="builtin")
            try:
                candidate.activate(ort)
                return candidate
            except BackendUnavailable as exc:
                logger.info(f"Built-in {cls.ep_name} unavailable: {exc}")
        return None

    def is_gpu(self):
        return self.backend.is_accelerated()

    def is_cuda(self):
        return self.backend.impl == "cuda"

    def model_variant(self):
        return self.backend.model_variant

    def arena_shrink_key(self, use_device=True):
        key = self.backend.caps.arena_shrink_key if use_device else None
        return key or "cpu"

    def status(self):
        backend = self.backend
        if backend.is_accelerated():
            return "GPU 运行", backend.device_name()
        return "CPU 运行", ""

    def provider_list(self, enable_cuda_graph=False):
        return self.backend.provider_list(enable_cuda_graph=enable_cuda_graph)

    def _forced_cpu(self, model_path):
        policy = (self.backend.record.get("model_policy") or {}).get("force_cpu") or []
        name = os.path.basename(str(model_path))
        return any(fnmatch.fnmatch(name, pattern) for pattern in policy)

    def prepare_session(self, model_path, sess_options, providers, provider_options):
        import onnxruntime as ort

        backend = self.backend
        providers = list(providers) if providers else providers
        if providers and providers[0] != CPU_EP and self._forced_cpu(model_path):
            logger.info(f"{os.path.basename(str(model_path))} runs on CPU (model_policy of {backend.card_id})")
            return [CPU_EP], [{}]
        return backend.prepare_session(ort, sess_options, providers, provider_options)

    def max_concurrent_runs(self, session_providers):
        if session_providers and session_providers[0] == self.backend.ep_name:
            return self.backend.caps.max_concurrent_runs_per_session
        return 0


_RUNTIME = None
_RUNTIME_LOCK = threading.Lock()


def get_runtime():
    global _RUNTIME
    if _RUNTIME is None:
        with _RUNTIME_LOCK:
            if _RUNTIME is None:
                _RUNTIME = RuntimeContext()
    return _RUNTIME
