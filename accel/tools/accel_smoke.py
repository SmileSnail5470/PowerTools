#!/usr/bin/env python3
"""CI smoke test for built component zips (runs on a GPU-less Windows runner).

Checks per component:
- zip is readable, ``component.json`` is valid and every referenced file exists;
- ``ort_core``: the packaged ``onnxruntime`` imports and runs a tiny CPU model;
- ``plugin_ep``:
  1. static check (any OS): every DLL statically imported by the plugin (and, transitively, by the
     DLLs we ship) is either shipped in a built component, a Windows system / VC++ runtime DLL, or
     part of the GPU driver. This is what catches packaging mistakes such as a missing cuBLAS.
  2. runtime check (Windows): the plugin registers with the CPU core. When the only thing missing is
     a GPU driver DLL (e.g. ``nvcuda.dll`` on GitHub's GPU-less runners) the step is reported as
     skipped instead of failed; any other load error fails.
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import zipfile

# Installed by GPU drivers, never redistributed with the app.
DRIVER_DLLS = {
    "nvcuda.dll", "nvml.dll", "nvcudart_hybrid64.dll",   # NVIDIA
    "amdhip64.dll", "amdhip64_6.dll", "amd_comgr.dll",    # AMD (ROCm based EPs)
}
# Always present on supported Windows versions (or installed with the VC++ redistributable,
# which onnxruntime itself already requires).
SYSTEM_DLLS = {
    "kernel32.dll", "user32.dll", "advapi32.dll", "shell32.dll", "ole32.dll", "oleaut32.dll",
    "ws2_32.dll", "winhttp.dll", "crypt32.dll", "bcrypt.dll", "ncrypt.dll", "dbghelp.dll",
    "version.dll", "iphlpapi.dll", "setupapi.dll", "cfgmgr32.dll", "shlwapi.dll", "psapi.dll",
    "dxgi.dll", "d3d12.dll", "d3d11.dll", "dxcore.dll", "gdi32.dll", "comdlg32.dll", "rpcrt4.dll",
    "ntdll.dll", "secur32.dll", "wintrust.dll", "userenv.dll", "powrprof.dll", "winmm.dll",
    "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
    "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll", "concrt140.dll", "ucrtbase.dll",
}

CHILD = r'''
import json, os, re, sys
spec = json.loads(sys.argv[1])
for p in spec["dll_dirs"]:
    if os.path.isdir(p) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(p)
        os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
for p in spec["sys_path"]:
    sys.path.insert(0, p)
import onnxruntime as ort
print("onnxruntime", ort.__version__, ort.__file__)
if spec.get("plugin"):
    try:
        ort.register_execution_provider_library(spec["ep_name"], spec["plugin"])
    except Exception as exc:
        msg = str(exc)
        missing = re.findall(r'depends on "([^"]+)" which is missing', msg)
        if missing and all(m.lower() in spec["driver_dlls"] for m in missing):
            print("SKIP: requires GPU driver library not present on this machine:", ", ".join(missing))
            sys.exit(3)
        raise
    print("devices:", [d.ep_name for d in ort.get_ep_devices()])
else:
    from onnxruntime import InferenceSession
    model = spec.get("model")
    if model:
        s = InferenceSession(model, providers=["CPUExecutionProvider"])
        print("cpu session ok", s.get_providers())
'''

SKIP_EXIT = 3


def pe_imports(path):
    with open(path, "rb") as fp:
        data = fp.read()
    if data[:2] != b"MZ":
        raise ValueError(f"{path} is not a PE file")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", data, opt)[0]
    ddir = opt + (112 if magic == 0x20B else 96)
    sections = [struct.unpack_from("<8sIIII", data, opt + opt_size + i * 40) for i in range(nsec)]

    def offset(rva):
        for _name, vsize, va, rsize, raw in sections:
            if va <= rva < va + max(vsize, rsize):
                return rva - va + raw
        raise ValueError(f"RVA 0x{rva:x} outside sections")

    def cstr(off):
        return data[off:data.index(b"\0", off)].decode("ascii", "replace")

    names = []
    for index, size, name_field in ((1, 20, 3), (13, 32, 1)):
        rva = struct.unpack_from("<I", data, ddir + index * 8)[0]
        if not rva:
            continue
        off = offset(rva)
        while True:
            fields = struct.unpack_from("<5I" if size == 20 else "<8I", data, off)
            if fields[name_field] == 0:
                break
            names.append(cstr(offset(fields[name_field])))
            off += size
    return names


def _is_system(name):
    lower = name.lower()
    if lower in SYSTEM_DLLS or lower.startswith(("api-ms-win-", "ext-ms-")):
        return True
    if sys.platform == "win32":
        system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        return os.path.exists(os.path.join(system32, name))
    return False


def static_check(entry, search_dirs):
    index = {}
    for directory in search_dirs:
        if os.path.isdir(directory):
            for name in os.listdir(directory):
                if name.lower().endswith(".dll"):
                    index.setdefault(name.lower(), os.path.join(directory, name))
    unresolved, driver, seen = set(), set(), set()
    queue = [entry]
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        for dep in pe_imports(path):
            lower = dep.lower()
            if lower in index:
                queue.append(index[lower])
            elif lower in DRIVER_DLLS:
                driver.add(dep)
            elif not _is_system(dep):
                unresolved.add(dep)
    return sorted(unresolved), sorted(driver)



def extract(zip_path, dest):
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
        manifest = json.loads(zf.read("component.json"))
    for rel in [manifest.get("entry")] + list(manifest.get("preload", [])) + list(manifest.get("dll_dirs", [])):
        if rel and not os.path.exists(os.path.join(dest, rel)):
            raise SystemExit(f"{manifest['id']}: missing {rel}")
    return manifest


def _cuda_major(cid):
    match = re.search(r"cu(?:da)?(\d+)", cid)
    return match.group(1) if match else None


def main(dist):
    root = tempfile.mkdtemp(prefix="accel-smoke-")
    manifests = {}
    for name in sorted(os.listdir(dist)):
        if name.endswith(".zip"):
            cid = name[:-4]
            dest = os.path.join(root, cid)
            manifests[cid] = (extract(os.path.join(dist, name), dest), dest)
            print(f"[ok] {cid}: manifest")
    cores = [dest for cid, (m, dest) in manifests.items() if m["kind"] == "ort_core" and "directml" not in cid]
    model = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app", "library", "fusion.onnx")
    failures, skipped = [], []
    for cid, (m, dest) in manifests.items():
        if m["kind"] == "plugin_ep":
            # Only put native libraries of the same CUDA major version on the search path,
            # otherwise a cu13 plugin could pass by picking up cu12 libraries and vice versa.
            major = _cuda_major(cid)
            native_dirs = []
            for other, (om, odest) in manifests.items():
                if om["kind"] == "native_libs" and (major is None or _cuda_major(other) == major):
                    native_dirs += [os.path.join(odest, d) for d in om.get("dll_dirs", [])]
            dll_dirs = native_dirs + [os.path.join(dest, d) for d in m.get("dll_dirs", ["."])]
            unresolved, driver = static_check(os.path.join(dest, m["entry"]), dll_dirs)
            if unresolved:
                print(f"[FAIL] {cid}: unresolved DLL imports {unresolved}")
                failures.append(cid)
                continue
            note = f" (needs GPU driver: {', '.join(driver)})" if driver else ""
            print(f"[ok] {cid}: static imports{note}")
            if sys.platform != "win32":
                continue
            spec = {"sys_path": cores[:1], "dll_dirs": dll_dirs, "plugin": os.path.join(dest, m["entry"]),
                    "ep_name": m.get("ep_name"), "driver_dlls": sorted(DRIVER_DLLS)}
        elif m["kind"] == "ort_core":
            spec = {"sys_path": [dest], "dll_dirs": [], "model": model if os.path.exists(model) else None}
        else:
            continue
        proc = subprocess.run([sys.executable, "-c", CHILD, json.dumps(spec)], capture_output=True, text=True)
        print(proc.stdout.strip())
        if proc.returncode == SKIP_EXIT:
            print(f"[skip] {cid}: runtime (no GPU driver on this machine)")
            skipped.append(cid)
        elif proc.returncode != 0:
            print(proc.stderr.strip())
            failures.append(cid)
        else:
            print(f"[ok] {cid}: runtime")
    if skipped:
        print(f"runtime registration skipped (driver missing): {skipped}")
    if failures:
        raise SystemExit(f"smoke test failed: {failures}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build/accel")
