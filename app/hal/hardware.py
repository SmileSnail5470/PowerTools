import ctypes
import functools
import hashlib
import logging
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field, asdict


logger = logging.getLogger("hal.hardware")

VENDOR_NVIDIA = 0x10DE
VENDOR_AMD = 0x1002
VENDOR_INTEL = 0x8086
VENDOR_MICROSOFT = 0x1414
VENDOR_APPLE = 0x106B
VENDOR_QUALCOMM = 0x5143

VENDOR_NAMES = {
    VENDOR_NVIDIA: "nvidia",
    VENDOR_AMD: "amd",
    VENDOR_INTEL: "intel",
    VENDOR_MICROSOFT: "microsoft",
    VENDOR_APPLE: "apple",
    VENDOR_QUALCOMM: "qualcomm",
}

DISCRETE_MIN_DEDICATED_MB = 1024


@dataclass
class GpuDevice:
    index: int                             # DXGI adapter index (DirectML device_id)
    name: str
    vendor_id: int
    device_id: int
    dedicated_mb: int = 0
    shared_mb: int = 0
    is_software: bool = False
    luid: str = ""
    compute_capability: str | None = None  # NVIDIA only, e.g. "8.6"
    nvml_index: int | None = None
    nvml_memory_mb: int | None = None

    @property
    def vendor(self):
        return VENDOR_NAMES.get(self.vendor_id, f"0x{self.vendor_id:04x}")

    @property
    def discrete(self):
        return self.dedicated_mb >= DISCRETE_MIN_DEDICATED_MB

    @property
    def memory_mb(self):
        return self.nvml_memory_mb or self.dedicated_mb


@dataclass
class HardwareInfo:
    platform: str
    os_version: str = ""
    os_build: int = 0
    cpu_name: str = ""
    physical_cores: int = 0
    logical_cores: int = 0
    gpus: list = field(default_factory=list)
    nvidia_driver: str | None = None
    cuda_driver_version: int | None = None
    errors: list = field(default_factory=list)

    def hardware_gpus(self):
        return [g for g in self.gpus if not g.is_software]

    def fingerprint(self):
        parts = [self.platform]
        for gpu in self.hardware_gpus():
            parts.append(f"{gpu.vendor_id:04x}:{gpu.device_id:04x}:{gpu.compute_capability}")
        parts.append(str(self.nvidia_driver))
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]

    def primary_gpu(self):
        gpus = self.hardware_gpus()
        if not gpus:
            return None
        return sorted(gpus, key=lambda g: (g.discrete, g.memory_mb), reverse=True)[0]

    def summary(self):
        items = []
        for gpu in self.hardware_gpus():
            text = gpu.name
            if gpu.memory_mb >= 1024:
                text += f" · {gpu.memory_mb / 1024:.0f} GB"
            items.append(text)
        if self.nvidia_driver:
            cuda = ""
            if self.cuda_driver_version:
                cuda = f"（支持 CUDA {self.cuda_driver_version // 1000}.{(self.cuda_driver_version % 1000) // 10}）"
            items.append(f"NVIDIA 驱动 {self.nvidia_driver}{cuda}")
        return " · ".join(items) if items else (self.cpu_name or "CPU")

    def to_dict(self):
        data = asdict(self)
        return data


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]


class _DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint),
        ("DeviceId", ctypes.c_uint),
        ("SubSysId", ctypes.c_uint),
        ("Revision", ctypes.c_uint),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", ctypes.c_uint),
    ]


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]


_IID_IDXGIFactory1 = _GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
_DXGI_ERROR_NOT_FOUND = 0x887A0002
_DXGI_ADAPTER_FLAG_SOFTWARE = 2


def _com_method(obj, index, restype, *argtypes):
    vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    prototype = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return prototype(vtable[index])


def _release(obj):
    if obj:
        _com_method(obj, 2, ctypes.c_ulong)(obj)


def _dxgi_adapters():
    dxgi = ctypes.WinDLL("dxgi.dll")
    create = dxgi.CreateDXGIFactory1
    create.restype = ctypes.c_long
    create.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    factory = ctypes.c_void_p()
    hr = create(ctypes.byref(_IID_IDXGIFactory1), ctypes.byref(factory))
    if hr != 0:
        raise OSError(f"CreateDXGIFactory1 failed: 0x{hr & 0xFFFFFFFF:08x}")
    adapters = []
    try:
        enum_adapters1 = _com_method(factory, 12, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            hr = enum_adapters1(factory, index, ctypes.byref(adapter))
            if (hr & 0xFFFFFFFF) == _DXGI_ERROR_NOT_FOUND:
                break
            if hr != 0:
                raise OSError(f"EnumAdapters1 failed: 0x{hr & 0xFFFFFFFF:08x}")
            try:
                desc = _DXGI_ADAPTER_DESC1()
                get_desc1 = _com_method(adapter, 10, ctypes.c_long, ctypes.POINTER(_DXGI_ADAPTER_DESC1))
                if get_desc1(adapter, ctypes.byref(desc)) == 0:
                    adapters.append(GpuDevice(
                        index=index,
                        name=desc.Description.strip(),
                        vendor_id=desc.VendorId,
                        device_id=desc.DeviceId,
                        dedicated_mb=int(desc.DedicatedVideoMemory // (1024 * 1024)),
                        shared_mb=int(desc.SharedSystemMemory // (1024 * 1024)),
                        is_software=bool(desc.Flags & _DXGI_ADAPTER_FLAG_SOFTWARE) or desc.VendorId == VENDOR_MICROSOFT,
                        luid=f"{desc.AdapterLuid.HighPart:08x}:{desc.AdapterLuid.LowPart:08x}",
                    ))
            finally:
                _release(adapter)
            index += 1
    finally:
        _release(factory)
    return adapters


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvmlPciInfo(ctypes.Structure):
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


def _load_nvml():
    candidates = ["nvml.dll"]
    program_files = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles") or r"C:\Program Files"
    candidates.append(os.path.join(program_files, "NVIDIA Corporation", "NVSMI", "nvml.dll"))
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    candidates.insert(0, os.path.join(system_root, "System32", "nvml.dll"))
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def _nvml_info():
    nvml = _load_nvml()
    if nvml is None:
        return None, None, []
    init = getattr(nvml, "nvmlInit_v2", None) or nvml.nvmlInit
    if init() != 0:
        return None, None, []
    try:
        buf = ctypes.create_string_buffer(96)
        driver = buf.value.decode() if nvml.nvmlSystemGetDriverVersion(buf, 96) == 0 else None
        cuda_version = ctypes.c_int(0)
        get_cuda = getattr(nvml, "nvmlSystemGetCudaDriverVersion_v2", None) or getattr(nvml, "nvmlSystemGetCudaDriverVersion", None)
        cuda = cuda_version.value if get_cuda and get_cuda(ctypes.byref(cuda_version)) == 0 else None
        count = ctypes.c_uint(0)
        get_count = getattr(nvml, "nvmlDeviceGetCount_v2", None) or nvml.nvmlDeviceGetCount
        devices = []
        if get_count(ctypes.byref(count)) == 0:
            get_handle = getattr(nvml, "nvmlDeviceGetHandleByIndex_v2", None) or nvml.nvmlDeviceGetHandleByIndex
            get_pci = getattr(nvml, "nvmlDeviceGetPciInfo_v3", None) or getattr(nvml, "nvmlDeviceGetPciInfo_v2", None)
            for i in range(count.value):
                handle = ctypes.c_void_p()
                if get_handle(i, ctypes.byref(handle)) != 0:
                    continue
                name_buf = ctypes.create_string_buffer(96)
                name = name_buf.value.decode(errors="replace") if nvml.nvmlDeviceGetName(handle, name_buf, 96) == 0 else ""
                major, minor = ctypes.c_int(0), ctypes.c_int(0)
                cc = None
                if nvml.nvmlDeviceGetCudaComputeCapability(handle, ctypes.byref(major), ctypes.byref(minor)) == 0:
                    cc = f"{major.value}.{minor.value}"
                mem = _NvmlMemory()
                memory_mb = int(mem.total // (1024 * 1024)) if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == 0 else None
                pci_device = None
                if get_pci is not None:
                    pci = _NvmlPciInfo()
                    if get_pci(handle, ctypes.byref(pci)) == 0:
                        pci_device = (pci.pciDeviceId >> 16) & 0xFFFF
                devices.append((i, name, cc, memory_mb, pci_device))
        return driver, cuda, devices
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass


def _merge_nvml(gpus, devices):
    nvidia = [g for g in gpus if g.vendor_id == VENDOR_NVIDIA and not g.is_software]
    used = set()
    for idx, name, cc, memory_mb, pci_device in devices:
        match = None
        for gpu in nvidia:
            if id(gpu) in used:
                continue
            if pci_device is not None and gpu.device_id == pci_device:
                match = gpu
                break
        if match is None:
            match = next((g for g in nvidia if id(g) not in used and g.name == name), None)
        if match is None:
            match = GpuDevice(index=-1, name=name, vendor_id=VENDOR_NVIDIA, device_id=pci_device or 0)
            gpus.append(match)
        used.add(id(match))
        match.compute_capability = cc
        match.nvml_index = idx
        match.nvml_memory_mb = memory_mb


def _cpu_info(info):
    try:
        import psutil
        info.physical_cores = psutil.cpu_count(logical=False) or 0
        info.logical_cores = psutil.cpu_count(logical=True) or 0
    except Exception:
        info.logical_cores = os.cpu_count() or 0
        info.physical_cores = info.logical_cores
    if sys.platform == "darwin":
        try:
            info.cpu_name = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
        except Exception:
            info.cpu_name = platform.processor()
    else:
        info.cpu_name = platform.processor()


def _detect():
    from app.hal.paths import platform_tag

    info = HardwareInfo(platform=platform_tag(), os_version=platform.version())
    _cpu_info(info)
    if sys.platform == "win32":
        try:
            info.os_build = sys.getwindowsversion().build
        except Exception:
            pass
        try:
            info.gpus = _dxgi_adapters()
        except Exception as exc:
            info.errors.append(f"DXGI: {exc}")
        try:
            driver, cuda, devices = _nvml_info()
            info.nvidia_driver = driver
            info.cuda_driver_version = cuda
            _merge_nvml(info.gpus, devices)
        except Exception as exc:
            info.errors.append(f"NVML: {exc}")
    elif sys.platform == "darwin":
        if platform.machine() == "arm64":
            info.gpus = [GpuDevice(index=0, name="Apple GPU", vendor_id=VENDOR_APPLE, device_id=0)]
    for err in info.errors:
        logger.info(f"Hardware detection: {err}")
    return info


@functools.lru_cache(maxsize=1)
def _cached():
    return _detect()


def detect(refresh=False):
    if refresh:
        _cached.cache_clear()
    return _cached()


def primary_gpu_memory_gb():
    try:
        gpu = detect().primary_gpu()
        return int(round(gpu.memory_mb / 1024)) if gpu and gpu.memory_mb else 0
    except Exception:
        return 0
