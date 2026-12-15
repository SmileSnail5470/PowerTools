import functools
import importlib.util
import os
import re
from app.hal.paths import builtin_core_dir


_VERSION_RE = re.compile(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", re.M)
_PACKAGE_RE = re.compile(r"^package_name\s*=\s*['\"]([^'\"]+)['\"]", re.M)


def _read(path):
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return fp.read()
    except OSError:
        return ""


def core_info_at(package_dir):
    if not package_dir or not os.path.isdir(package_dir):
        return None
    init_text = _read(os.path.join(package_dir, "__init__.py"))
    build_text = _read(os.path.join(package_dir, "capi", "build_and_package_info.py"))
    version = None
    for text in (build_text, init_text):
        match = _VERSION_RE.search(text)
        if match:
            version = match.group(1)
            break
    package = _PACKAGE_RE.search(build_text)
    return {
        "version": version,
        "package": package.group(1) if package else "onnxruntime",
        "path": package_dir,
    }


@functools.lru_cache(maxsize=1)
def builtin_core_info():
    root = builtin_core_dir()
    if root:
        return core_info_at(os.path.join(root, "onnxruntime"))
    try:
        spec = importlib.util.find_spec("onnxruntime")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.origin:
        return None
    return core_info_at(os.path.dirname(spec.origin))


def core_satisfied_by_builtin(core_spec):
    """返回结果说明如下:
        True  : 复用已有核心，不把核心组件列入安装计划
        False : 需要安装目录指定的核心组件
    """
    if not core_spec:
        return True
    if core_spec.get("kind", "shared") != "shared":
        return False
    info = builtin_core_info()
    if not info or info.get("package") != "onnxruntime":
        # A GPU/DirectML build in a dev venv is not the CPU core the plugins were built against.
        return False
    wanted = core_spec.get("version")
    return not wanted or info.get("version") == wanted
