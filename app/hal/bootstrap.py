import importlib.util
import json
import logging
import os
import sys
from app.hal import state as state_mod
from app.hal.paths import AccelLayout, accel_choice, builtin_core_dir, local_cuda_dirs, read_json, read_settings


logger = logging.getLogger("hal.bootstrap")

ENV_BACKEND = "POWERTOOLS_ACCEL_BACKEND"
ENV_PROBE = "POWERTOOLS_ACCEL_PROBE"
_INFO = None
_DLL_HANDLES = []


class BootstrapInfo(dict):
    @property
    def record(self):
        return self.get("record")

    @property
    def card(self):
        record = self.get("record") or {}
        return record.get("card", "cpu")


def _add_sys_path(path):
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)


def _add_dll_dir(path):
    if sys.platform != "win32" or not path or not os.path.isdir(path):
        return
    try:
        _DLL_HANDLES.append(os.add_dll_directory(path))
    except OSError as exc:
        logger.warning(f"add_dll_directory({path}) failed: {exc}")
    current = os.environ.get("PATH", "")
    if path not in current.split(os.pathsep):
        os.environ["PATH"] = path + os.pathsep + current


def resolve_paths(record, layout):
    core_path = None
    python_paths, dll_dirs = [], []
    core = record.get("core") or {}
    if core.get("component") and not core.get("use_builtin"):
        core_path = layout.component(core["component"])
    for cid in record.get("components", []):
        base = layout.component(cid)
        manifest = read_json(os.path.join(base, "component.json"), {}) or {}
        if cid == (core.get("component") or None):
            continue
        for rel in manifest.get("python_path", []):
            python_paths.append(os.path.normpath(os.path.join(base, rel)))
        for rel in manifest.get("dll_dirs", []):
            dll_dirs.append(os.path.normpath(os.path.join(base, rel)))
    if record.get("local_runtime"):
        dll_dirs.extend(local_cuda_dirs())
    return core_path, python_paths, dll_dirs


def _validate(record, state, layout, check_hardware=True):
    if record is None:
        return "not installed"
    for cid in record.get("components", []):
        if not os.path.exists(os.path.join(layout.component(cid), ".complete")):
            return f"component missing: {cid}"
    probe = state_mod.probe_result(state, record["card"], record["version"])
    if not probe or not probe.get("ok"):
        return "self-test not passed"
    if check_hardware and probe.get("fingerprint"):
        try:
            from app.hal.hardware import detect
            if detect().fingerprint() != probe["fingerprint"]:
                return "hardware or driver changed"
        except Exception as exc:
            logger.warning(f"Hardware fingerprint check skipped: {exc}")
    return None


def _choose(layout, settings):
    probe_env = os.environ.get(ENV_PROBE)
    if probe_env:
        target = json.loads(probe_env)
        state = state_mod.load_state(layout)
        record = state_mod.get_record(state, target["card"], target.get("version"))
        if record is None:
            return None, "probe target not installed"
        return record, "probe"
    inherited = os.environ.get(ENV_BACKEND)
    if inherited:
        try:
            data = json.loads(inherited)
            return data.get("record"), "inherited"
        except ValueError:
            pass
    choice = accel_choice(settings)
    if choice == "cpu":
        return None, "cpu selected"
    state = state_mod.load_state(layout)
    if choice == "auto":
        active = state.get("active") or {}
        record = state_mod.get_record(state, active.get("card"), active.get("version")) if active else None
    else:
        active = state.get("active") or {}
        version = active.get("version") if active.get("card") == choice else None
        record = state_mod.get_record(state, choice, version)
    if record is None:
        return None, f"no installed card for '{choice}'"
    error = _validate(record, state, layout)
    if error:
        return None, f"{record['card']} {record['version']}: {error}"
    return record, choice


def bootstrap(force=False):
    global _INFO
    if _INFO is not None and not force:
        return _INFO
    info = BootstrapInfo(record=None, reason="", core_path=None, late=False)
    if "onnxruntime" in sys.modules:
        info["late"] = True
        logger.warning("onnxruntime was imported before hal.bootstrap; the acceleration card cannot change the core.")
    try:
        settings = read_settings()
        layout = AccelLayout()
        info["root"] = layout.root
        record, reason = _choose(layout, settings)
        info["reason"] = reason
        if record is not None:
            core_path, python_paths, dll_dirs = resolve_paths(record, layout)
            if core_path and not info["late"]:
                _add_sys_path(core_path)
                info["core_path"] = core_path
            for path in python_paths:
                _add_sys_path(path)
            for path in dll_dirs:
                _add_dll_dir(path)
            info["record"] = record
            info["dll_dirs"] = dll_dirs
    except Exception as exc:
        logger.exception(f"Acceleration bootstrap failed, using CPU: {exc}")
        info["record"] = None
        info["reason"] = f"bootstrap error: {exc}"
    if info.get("core_path") is None and not info["late"]:
        builtin = builtin_core_dir()
        if builtin:
            _add_sys_path(builtin)
            if os.path.isdir(os.path.join(builtin, "capi")):
                _add_dll_dir(os.path.join(builtin, "capi"))
            # keep the built-in core after any component python paths for CPU fallback
            info["core_path"] = builtin
        else:
            try:
                spec = importlib.util.find_spec("onnxruntime")
            except (ImportError, ValueError):
                spec = None
            if spec and spec.origin:
                builtin = os.path.dirname(spec.origin)
                _add_sys_path(builtin)
                if os.path.isdir(os.path.join(builtin, "capi")):
                    _add_dll_dir(os.path.join(builtin, "capi"))
                info["core_path"] = builtin
    os.environ[ENV_BACKEND] = json.dumps({"record": info["record"], "reason": info["reason"]})
    _INFO = info
    return info


def bootstrap_info():
    return _INFO if _INFO is not None else bootstrap()
