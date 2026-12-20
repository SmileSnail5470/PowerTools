from app.hal.backends.base import Backend, BackendUnavailable, CPU_EP
from app.hal.graph_compat import GraphCompat


DML_EP = "DmlExecutionProvider"
PLUGIN_GRAPH_FIXES = ("reshape_allowzero",)


class DirectMLBackend(Backend):
    impl = "directml"
    ep_name = DML_EP
    device_class = "gpu"
    display_name = "DirectML"
    attach_with_devices = True

    def __init__(self, record=None, mode="plugin", layout=None):
        super().__init__(record, mode, layout)
        self.caps.max_concurrent_runs_per_session = 1
        self.caps.arena_shrink_key = None
        self.caps.device_memory_bytes = int(self.device.get("dedicated_mb") or 0) * 1024 * 1024
        self._ep_device = None
        self.graph_compat = None
        self.attach_with_devices = mode == "plugin"

    def activate(self, ort):
        if self.mode == "plugin":
            self.preload_component_dlls()
            devices = self.register_plugin(ort, registration_name=DML_EP)
            self._ep_device = self._pick(devices)
            self.graph_compat = GraphCompat.from_options(self.options.get("graph_compat"), fixes=PLUGIN_GRAPH_FIXES)
        elif DML_EP not in ort.get_available_providers():
            raise BackendUnavailable("onnxruntime build has no DmlExecutionProvider")
        self.active = True

    def _pick(self, devices):
        wanted_vendor = self.device.get("vendor_id")
        wanted_device = self.device.get("device_id")
        for dev in devices:
            hw = dev.device
            if wanted_vendor is not None and hw.vendor_id == wanted_vendor and hw.device_id == wanted_device:
                return dev
        return devices[0]

    def provider_list(self, enable_cuda_graph=False):
        options = {}
        if self.mode != "plugin":
            index = self.device.get("index")
            options["device_id"] = str(index if index is not None and index >= 0 else 0)
        options.update({k: str(v) for k, v in (self.options.get("provider_options") or {}).items()})
        return [DML_EP, CPU_EP], [options, {}]

    def prepare_session(self, ort, sess_options, providers, provider_options):
        if sess_options is None:
            return providers, provider_options
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if self.mode == "plugin" and providers and providers[0] == DML_EP:
            # The DirectML plugin crashes with an access violation (0xC0000005) when a session with
            # initializers uses the shared environment allocators, so keep per-session allocators.
            try:
                current = sess_options.get_session_config_entry("session.use_env_allocators")
            except Exception:
                current = None
            if current != "0":
                sess_options.add_session_config_entry("session.use_env_allocators", "0")
            # Callers request "memory.enable_memory_arena_shrinkage=cpu" per run, which needs a CPU
            # arena; without the shared environment arena the session has to own one.
            sess_options.enable_cpu_mem_arena = True
            opts = dict((provider_options or [{}])[0] or {})
            self.attach_once(sess_options, [self._ep_device], opts)
        return providers, provider_options
