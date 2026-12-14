import json
import os
import pathlib
import platform
import sys
import tempfile


SETTINGS_DIR = os.path.join(pathlib.Path.home(), ".PowerTools")
SETTINGS_FILE = os.path.join(SETTINGS_DIR, "settings.json")
GPU_ENV_CONFIG_FILE = os.path.join(SETTINGS_DIR, "gpu_env_config.json")
DEFAULT_MODEL_DEPS = os.path.join(pathlib.Path.home(), "PowerToolsResources", "resources", "deps")
HF_ACCEL_REPO_ID = "SmailSnail/PowerToolsAccel"
HF_ENDPOINT = "https://huggingface.co"
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
ENV_ACCEL_ROOT = "POWERTOOLS_ACCEL_ROOT"


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except Exception:
        return default


def write_json_atomic(path, data):
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(data, fp, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def read_settings():
    data = read_json(SETTINGS_FILE, {})
    return data if isinstance(data, dict) else {}


def setting(group, key, default=None, settings=None):
    settings = read_settings() if settings is None else settings
    value = settings.get(group, {}).get(key, default) if isinstance(settings.get(group), dict) else default
    return default if value is None else value


def additional_param(key, default=None, settings=None):
    params = setting("AdditionalSettings", "additionalParams", {}, settings)
    if not isinstance(params, dict):
        return default
    return params.get(key, default)


def model_deps_path(settings=None):
    return setting("LocalAISettings", "LocalAIModelDeps", DEFAULT_MODEL_DEPS, settings) or DEFAULT_MODEL_DEPS


def accel_root(settings=None):
    env = os.environ.get(ENV_ACCEL_ROOT)
    if env:
        return env
    custom = setting("LocalAISettings", "AccelComponentsPath", "", settings)
    if custom:
        return custom
    return os.path.join(model_deps_path(settings), "accel")


def accel_choice(settings=None):
    settings = read_settings() if settings is None else settings
    choice = setting("AdvancedSettings", "AccelBackend", None, settings)
    if choice:
        return str(choice)
    legacy = setting("AdvancedSettings", "HardwareOptimizationType", "Auto", settings)
    return "cpu" if legacy == "CPU" else "auto"


def compile_cache_enabled(settings=None):
    return bool(setting("AdvancedSettings", "AccelCompileCache", False, settings))


def use_hf_mirror(settings=None):
    return bool(additional_param("use_hf_mirror", True, settings))


def platform_tag():
    machine = platform.machine().lower()
    if sys.platform == "win32":
        return "win_arm64" if machine in ("arm64", "aarch64") else "win_amd64"
    if sys.platform == "darwin":
        return "macosx_arm64" if machine == "arm64" else "macosx_x86_64"
    return f"linux_{machine}"


def python_abi():
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def project_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def builtin_core_dir():
    path = os.path.join(project_root(), "runtime", "core")
    return path if os.path.isdir(os.path.join(path, "onnxruntime")) else None


def probe_model_path():
    root = os.path.join(project_root(), "app")
    for sub in ("license", "library"):
        path = os.path.join(root, sub, "fusion.onnx")
        if os.path.exists(path):
            return path
    return None


def builtin_catalog_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalog_builtin.json")


def catalog_public_key_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalog_pub.pem")


def app_version():
    try:
        from version import VERSION
        return VERSION
    except Exception:
        return os.environ.get("POWERTOOLS_VERSION", "0.0.0")


def local_cuda_dirs():
    data = read_json(GPU_ENV_CONFIG_FILE, {}) or {}
    dirs = []
    for key in ("cuda_path", "cudnn_path"):
        value = data.get(key)
        if value and os.path.isdir(value):
            dirs.append(os.path.normpath(value))
    return dirs


class AccelLayout:
    def __init__(self, root=None):
        self.root = os.path.abspath(root or accel_root())

    @property
    def store(self):
        return os.path.join(self.root, "store")

    @property
    def backends(self):
        return os.path.join(self.root, "backends")

    @property
    def downloads(self):
        return os.path.join(self.root, "downloads")

    @property
    def catalog_dir(self):
        return os.path.join(self.root, "catalog")

    @property
    def cache_dir(self):
        return os.path.join(self.root, "cache")

    @property
    def state_file(self):
        return os.path.join(self.root, "state.json")

    def component(self, component_id):
        return os.path.join(self.store, component_id)

    def backend_record(self, card_id, version):
        return os.path.join(self.backends, card_id, version, "backend.json")
