import json
import os
from app.hal.backends.base import Backend, BackendUnavailable, CPU_EP
from app.hal.graph_compat import BOOL, INT8, UINT8, GraphCompat
from app.hal.paths import compile_cache_enabled


OPENVINO_EP = "OpenVINOExecutionProvider"
GPU_GRAPH_COMPAT = (("GatherND", (BOOL, UINT8, INT8)),)


class OpenVINOBackend(Backend):
    impl = "openvino"
    ep_name = OPENVINO_EP
    device_class = "gpu"
    display_name = "Intel OpenVINO"
    attach_with_devices = True

    def __init__(self, record=None, mode="plugin", layout=None):
        super().__init__(record, mode, layout)
        self.caps.arena_shrink_key = None
        self.caps.device_memory_bytes = int(self.device.get("dedicated_mb") or 0) * 1024 * 1024
        self._ep_device = None
        self.ov_device = None
        self.graph_compat = None

    def activate(self, ort):
        self.preload_component_dlls()
        devices = self.register_plugin(ort)
        preference = self.options.get("ov_device_preference") or ["GPU", "NPU", "CPU"]
        by_name = {}
        for dev in devices:
            name = str(dict(dev.ep_metadata).get("ov_device", "")).upper()
            by_name.setdefault(name.split(".")[0], dev)
        for name in preference:
            if name in by_name:
                self._ep_device = by_name[name]
                self.ov_device = name
                break
        if self._ep_device is None:
            raise BackendUnavailable("OpenVINO plugin found no preferred device")
        if self.ov_device == "CPU":
            self.device_class = "cpu"
        defaults = GPU_GRAPH_COMPAT if self.ov_device == "GPU" else ()
        self.graph_compat = GraphCompat.from_options(self.options.get("graph_compat"), defaults=defaults)
        self.active = True

    def device_name(self):
        name = super().device_name()
        return f"{name} ({self.ov_device})" if self.ov_device else name

    def _ep_options(self):
        device = self.ov_device or "GPU"
        cache = None
        if compile_cache_enabled():
            cache = os.path.join(self.layout.cache_dir, "openvino")
            os.makedirs(cache, exist_ok=True)
        if cache:
            hints = {"PERFORMANCE_HINT": "LATENCY", "EXECUTION_MODE_HINT": "ACCURACY", "CACHE_DIR": cache}
        else:
            hints = {"PERFORMANCE_HINT": "LATENCY", "EXECUTION_MODE_HINT": "ACCURACY"}
        hints.update(self.options.get("load_config", {}).get(device, {}))
        options = {"load_config": json.dumps({device: hints})}
        return options

    def provider_list(self, enable_cuda_graph=False):
        return [OPENVINO_EP, CPU_EP], [self._ep_options(), {}]

    def _graph_optimization_level(self, ort, requested):
        # https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html#onnxruntime-graph-level-optimization
        # recommends leaving graph optimization to OpenVINO. ORT's basic level (constant folding,
        # redundant node removal) still runs: without it the GPU plugin fails on Split nodes over
        # constant weights ("variadicsplit ... Mismatching dimensions").
        name = str(self.options.get("ort_graph_optimization_level", "basic")).lower()
        levels = {
            "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }
        cap = levels.get(name, levels["basic"])
        return requested if int(requested) < int(cap) else cap

    def prepare_session(self, ort, sess_options, providers, provider_options):
        if sess_options is not None and providers and providers[0] == OPENVINO_EP:
            sess_options.graph_optimization_level = self._graph_optimization_level(ort, sess_options.graph_optimization_level)
            opts = dict((provider_options or [{}])[0] or {})
            self.attach_once(sess_options, [self._ep_device], opts)
        return providers, provider_options
