import os
from PySide6.QtCore import QObject
from app.ui.common.config import cfg


def get_file_type(input_file: str):
    if os.path.isdir(input_file):
        input_file = os.path.join(input_file, os.listdir(input_file)[0])
    images_suffix = ["png", "jpg", "jpeg", "bmp", "avif", "webp"]
    videos_sufffix = ["mp4", "avi", "mov", "mkv"]
    ext = os.path.splitext(input_file)[1].lower().lstrip(".")
    if ext in images_suffix:
        return "image"
    if ext in videos_sufffix:
        return "video"
    else:
        return None
    

def verify_gpu_environment():
    try:
        from app.hal.runtime import get_runtime
        return get_runtime().status()
    except Exception:
        return "CPU 运行", ""


class BackendInfoCacheManager(QObject):
    def __init__(self):
        super().__init__()
        self._cache = {}
        cfg.gpuEnvironmentChanged.connect(self._on_gpu_environment_changed)
        if "GPU_ENV_CHANGED" in os.environ and os.environ["GPU_ENV_CHANGED"] != "0":
            self._on_gpu_environment_changed()

    def _on_gpu_environment_changed(self):
        self.clear()
        self.get()

    def get(self, key: str = "backend_info"):
        if key in self._cache:
            return self._cache[key]
        if key not in self._cache:
            self._cache[key] = verify_gpu_environment()
        return self._cache[key]

    def clear(self, key=None):
        if key:
            self._cache.pop(key, None)
        else:
            self._cache.clear()

global_backend_info_cache = BackendInfoCacheManager()
global_backend_info_cache.get()