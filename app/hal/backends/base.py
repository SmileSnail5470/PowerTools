import ctypes
import logging
import os
import re
import sys
from dataclasses import dataclass
from app.hal.paths import AccelLayout, read_json


logger = logging.getLogger("hal.backend")

CPU_EP = "CPUExecutionProvider"
_ATTACHED_KEY = "powertools.hal.ep_attached"


class BackendUnavailable(Exception):
    pass


_DRIVER_HINTS = {
    "nvcuda.dll": "未找到 NVIDIA 显卡驱动（nvcuda.dll），请安装或更新 NVIDIA 驱动",
    "nvml.dll": "未找到 NVIDIA 显卡驱动（nvml.dll），请安装或更新 NVIDIA 驱动",
}


def describe_load_error(exc):
    text = str(exc)
    missing = re.findall(r'depends on "([^"]+)" which is missing', text)
    for name in missing:
        hint = _DRIVER_HINTS.get(name.lower())
        if hint:
            return hint
    if missing:
        return f"加速组件缺少依赖库 {', '.join(missing)}，请重新下载该组件"
    return f"加载加速组件失败：{text}"


@dataclass
class Capabilities:
    io_device: str | None = None              # "cuda" when OrtValues/IOBinding may live on the device
    supports_cupy: bool = False
    supports_cuda_graph: bool = False
    arena_shrink_key: str | None = None       # value for memory.enable_memory_arena_shrinkage on the device
    max_concurrent_runs_per_session: int = 0  # 0 = unlimited
    device_memory_bytes: int = 0


class Backend:
    impl = "cpu"
    ep_name = CPU_EP
    device_class = "cpu"
    display_name = "CPU"

    def __init__(self, record=None, mode="builtin", layout=None):
        self.record = record or {}
        self.mode = mode  # "plugin" | "builtin" | "replace"
        self.layout = layout or AccelLayout()
        self.caps = Capabilities()
        self.error = None
        self.active = False

    @property
    def card_id(self):
        return self.record.get("card", self.impl if self.mode != "builtin" else f"{self.impl}-builtin")

    @property
    def version(self):
        return self.record.get("version", "")

    @property
    def model_variant(self):
        return self.record.get("model_variant", "gpu" if self.device_class != "cpu" else "cpu")

    @property
    def options(self):
        return dict(self.record.get("options") or {})

    @property
    def device(self):
        return dict(self.record.get("device") or {})

    def device_name(self):
        return self.device.get("name") or self.display_name

    def is_accelerated(self):
        return self.device_class != "cpu"

    def activate(self, ort):
        """Load libraries / register plugins. Raise ``BackendUnavailable`` on failure.
        
        """
        self.active = True

    def register_env_allocators(self, ort):
        """Process-wide shared allocators (called once from ``ORTEnvironment.initialize``).
        
        """

    def provider_list(self, enable_cuda_graph=False):
        return [CPU_EP], [{}]

    def prepare_session(self, ort, sess_options, providers, provider_options):
        """Adjust session options for this EP. Returns ``(providers, provider_options)`` to pass on.
        
        """
        return providers, provider_options

    def plugin_manifest(self):
        plugin = self.record.get("plugin")
        if not plugin:
            raise BackendUnavailable("record has no plugin component")
        base = self.layout.component(plugin)
        manifest = read_json(os.path.join(base, "component.json"), None)
        if not manifest or not manifest.get("entry"):
            raise BackendUnavailable(f"plugin component {plugin} is missing or invalid")
        return base, manifest

    def preload_component_dlls(self):
        if sys.platform != "win32":
            return
        for cid in self.record.get("components", []):
            base = self.layout.component(cid)
            manifest = read_json(os.path.join(base, "component.json"), {}) or {}
            for rel in manifest.get("preload", []):
                path = os.path.join(base, rel)
                if not os.path.exists(path):
                    if manifest.get("preload_optional"):
                        continue
                    raise BackendUnavailable(f"missing library {path}")
                try:
                    ctypes.WinDLL(path)
                except OSError as exc:
                    raise BackendUnavailable(f"failed to load {path}: {exc}") from exc

    def register_plugin(self, ort, registration_name=None):
        base, manifest = self.plugin_manifest()
        library = os.path.join(base, manifest["entry"])
        name = registration_name or manifest.get("ep_name") or self.ep_name
        try:
            ort.register_execution_provider_library(name, library)
        except Exception as exc:
            if "already registered" not in str(exc).lower():
                raise BackendUnavailable(describe_load_error(exc)) from exc
        devices = [d for d in ort.get_ep_devices() if d.ep_name == self.ep_name]
        if not devices:
            raise BackendUnavailable(f"{self.ep_name} registered but no supported device was found")
        return devices

    @staticmethod
    def attach_once(sess_options, ep_devices, ep_options):
        try:
            if sess_options.get_session_config_entry(_ATTACHED_KEY) == "1":
                return False
        except Exception:
            pass
        sess_options.add_provider_for_devices(ep_devices, {k: str(v) for k, v in ep_options.items()})
        sess_options.add_session_config_entry(_ATTACHED_KEY, "1")
        return True


class CpuBackend(Backend):
    impl = "cpu"
    display_name = "CPU"

    @property
    def card_id(self):
        return "cpu"

    @property
    def model_variant(self):
        return "cpu"
