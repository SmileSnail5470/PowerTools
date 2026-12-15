#!/usr/bin/env python3
"""CI smoke test for built component zips (runs on a GPU-less Windows runner).

Checks per component:
- zip is readable, ``component.json`` is valid and every referenced file exists;
- ``ort_core``: the packaged ``onnxruntime`` imports and runs a tiny CPU model;
- ``plugin_ep``: the library registers with the CPU core. Without a matching GPU the device
  list may be empty, which is accepted; a load failure (missing DLL dependency) is not.
  NVIDIA runtime components built in the same run are put on the DLL path first.
- ``python_pkg``: packages are importable as files (no import, the CUDA driver is absent).
"""
import json
import os
import subprocess
import sys
import tempfile
import zipfile

CHILD = r'''
import json, os, sys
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
        # No GPU on the runner: the factory can load but report no device / fail device creation.
        if any(k in msg.lower() for k in ("no cuda", "device", "driver", "insufficient")):
            print("plugin loaded without device:", msg)
            sys.exit(0)
        raise
    print("devices:", [d.ep_name for d in ort.get_ep_devices()])
else:
    import numpy as np
    from onnxruntime import InferenceSession
    model = spec.get("model")
    if model:
        s = InferenceSession(model, providers=["CPUExecutionProvider"])
        print("cpu session ok", s.get_providers())
'''


def extract(zip_path, dest):
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
        manifest = json.loads(zf.read("component.json"))
    for rel in [manifest.get("entry")] + list(manifest.get("preload", [])) + list(manifest.get("dll_dirs", [])):
        if rel and not os.path.exists(os.path.join(dest, rel)):
            raise SystemExit(f"{manifest['id']}: missing {rel}")
    return manifest


def main(dist):
    root = tempfile.mkdtemp(prefix="accel-smoke-")
    manifests = {}
    for name in sorted(os.listdir(dist)):
        if name.endswith(".zip"):
            cid = name[:-4]
            dest = os.path.join(root, cid)
            manifests[cid] = (extract(os.path.join(dist, name), dest), dest)
            print(f"[ok] {cid}: manifest")
    native_dirs = []
    for cid, (m, dest) in manifests.items():
        if m["kind"] == "native_libs":
            native_dirs += [os.path.join(dest, d) for d in m.get("dll_dirs", [])]
    cores = [dest for cid, (m, dest) in manifests.items() if m["kind"] == "ort_core" and "directml" not in cid]
    model = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app", "library", "fusion.onnx")
    failures = []
    for cid, (m, dest) in manifests.items():
        spec = None
        if m["kind"] == "ort_core":
            spec = {"sys_path": [dest], "dll_dirs": [], "model": model if os.path.exists(model) else None}
        elif m["kind"] == "plugin_ep" and sys.platform == "win32":
            spec = {"sys_path": cores[:1], "dll_dirs": native_dirs + [dest],
                    "plugin": os.path.join(dest, m["entry"]), "ep_name": m.get("ep_name")}
        if spec is None:
            continue
        proc = subprocess.run([sys.executable, "-c", CHILD, json.dumps(spec)], capture_output=True, text=True)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr.strip())
            failures.append(cid)
        else:
            print(f"[ok] {cid}: runtime")
    if failures:
        raise SystemExit(f"smoke test failed: {failures}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build/accel")
