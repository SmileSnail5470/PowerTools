import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Optional
from urllib.parse import unquote, urlparse
import requests
from packaging.version import InvalidVersion, Version
from PySide6.QtCore import Qt, Signal, Slot, QRunnable, QObject, QPropertyAnimation, QEasingCurve, QThreadPool, QUrl
from PySide6.QtWidgets import(
    QHBoxLayout, QGridLayout, QWidget, QVBoxLayout, QLabel, QFrame, QLineEdit, QPushButton, QFileDialog,
    QSizePolicy, QDialog, QProgressBar, QTextEdit, QButtonGroup
)
from PySide6.QtGui import QFont, QPainter, QPen, QColor, QDesktopServices
from huggingface_hub import hf_hub_download, snapshot_download
from tqdm.auto import tqdm

from app.ui.library.qfluentwidgets import(
    setFont, ScrollArea, TeachingTip, InfoBarIcon, TeachingTipTailPosition, FluentIcon,
    ComboBox, Theme, MessageBox, CheckBox
)
from app.ui.widgets.gradient_header_widget import GradientHeader
from app.ui.widgets.custom_card_group_widget import CustomCardGroupWidget, CustomGroupBox
from app.ui.widgets.toggle_switch_widget import ToggleSwitch
from app.ui.library.qframelesswindow.titlebar import CloseButton
from app.ui.common.config import cfg, Language
from app.ui.common.ai_capabilities import (
    AI_CAPABILITIES, MEDIA_TYPES, MEDIA_LABELS, MODEL_FILE_REQUIREMENTS, MODEL_FILE_SHA256_REQUIREMENTS,
    capability_dirs, default_media_types, estimate_size, model_presentation
)
from app.controllers.task_manager import InternalTaskManager
from app.ui.common.utils import global_backend_info_cache
from app.ui.view.accel_settings import AccelSettingsGroup
from app.utils.logger import get_log_manager
from app.utils.logger.decorators import log_exception, log_function_call
from version import VERSION


def detect_gpu_available() -> bool:
    try:
        from app.hal.runtime import get_runtime
        return get_runtime().model_variant() == "gpu"
    except Exception:
        status, _ = global_backend_info_cache.get()
        return "GPU" in status


HF_REPO_ID = "SmailSnail/PowerToolsEnc"
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
HF_VARIANT_DIRS = {"cpu": "CPU", "gpu": "GPU"}
GITHUB_RELEASES_API_URL = "https://api.github.com/repos/SmileSnail5470/PowerTools/releases/latest"
GITHUB_RELEASES_URL = "https://github.com/SmileSnail5470/PowerTools/releases"
GITHUB_RELEASES_ATOM_URL = "https://github.com/SmileSnail5470/PowerTools/releases.atom"
QUARK_RELEASES_URL = "https://pan.quark.cn/s/82baadea041e"


def model_dir_path(deps_path: str, variant: str, model_dir: str) -> str:
    if not deps_path:
        return ""
    return os.path.join(deps_path, variant, *model_dir.split("/"))


def model_file_path_parts(relative_path: str) -> list:
    parts = relative_path.split("/")
    if "\\" in relative_path or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid model file path: {relative_path}")
    return parts


def sha256_of_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=128)
def _file_matches_sha256(path: str, expected: str, _size: int, _modified_ns: int) -> bool:
    stat = os.stat(path)
    if stat.st_size != _size or stat.st_mtime_ns != _modified_ns:
        return False
    return sha256_of_file(path) == expected


def model_dir_hashes_match(deps_path: str, variant: str, model_dir: str) -> bool:
    expected_hashes = MODEL_FILE_SHA256_REQUIREMENTS.get(variant, {}).get(model_dir, {})
    model_path = model_dir_path(deps_path, variant, model_dir)
    if not model_path:
        return False
    for relative_path, expected_hash in expected_hashes.items():
        file_path = os.path.join(model_path, *model_file_path_parts(relative_path))
        if not os.path.isfile(file_path):
            return False
        try:
            expected_hash = expected_hash.lower()
            expected_bytes = bytes.fromhex(expected_hash)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid SHA-256 configured for {variant}/{model_dir}/{relative_path}") from exc
        if len(expected_hash) != 64 or len(expected_bytes) != 32:
            raise ValueError(f"Invalid SHA-256 configured for {variant}/{model_dir}/{relative_path}")
        
        stat = os.stat(file_path)
        if not _file_matches_sha256(
            file_path,
            expected_hash,
            stat.st_size,
            stat.st_mtime_ns,
        ):
            return False
    return True


def remove_model_dir_if_hash_mismatch(deps_path: str, variant: str, model_dir: str) -> bool:
    model_path = model_dir_path(deps_path, variant, model_dir)
    if not model_path or model_dir_hashes_match(deps_path, variant, model_dir):
        return False
    if os.path.islink(model_path):
        os.remove(model_path)
    elif os.path.isdir(model_path):
        shutil.rmtree(model_path)
    else:
        return False
    _file_matches_sha256.cache_clear()
    return True


def is_model_dir_ready(deps_path: str, variant: str, model_dir: str) -> bool:
    path = model_dir_path(deps_path, variant, model_dir)
    return (
        bool(path)
        and os.path.isdir(path)
        and bool(os.listdir(path))
        and model_dir_hashes_match(deps_path, variant, model_dir)
    )


def missing_model_dirs(deps_path: str, variant: str, model_dirs: list) -> list:
    return [item for item in model_dirs if not is_model_dir_ready(deps_path, variant, item)]


def missing_model_files(deps_path: str, variant: str, model_dirs: list) -> list:
    missing = []
    repo_variant_dir = HF_VARIANT_DIRS[variant]
    for model_dir in model_dirs:
        model_path = model_dir_path(deps_path, variant, model_dir)
        for relative_path in MODEL_FILE_REQUIREMENTS.get(model_dir, []):
            local_path = os.path.join(model_path, *model_file_path_parts(relative_path)) if model_path else ""
            if not local_path or not os.path.isfile(local_path):
                repo_path = f"{repo_variant_dir}/{model_dir}/{relative_path}"
                if repo_path not in missing:
                    missing.append(repo_path)
    return missing


theme_map = {
    "浅色": Theme.LIGHT.value,
    "深色": Theme.DARK.value,
    Theme.LIGHT.value: "浅色",
    Theme.DARK.value: "深色"
}
language_map = {
    "简体中文": Language.CHINESE_SIMPLIFIED,
    "英语": Language.ENGLISH,
    Language.CHINESE_SIMPLIFIED.value.name(): "简体中文",
    Language.ENGLISH.value.name(): "英语"
}
logger = logging.getLogger("UI")

class WorkerSignals(QObject):
    progress = Signal(str)
    download_progress = Signal(str, object, object, str)
    finished = Signal(bool, str)

    def __init__(self, parent=None):
        super().__init__(parent)


class ReleaseCheckSignals(QObject):
    finished = Signal(bool, str, str)


class ReleaseCheckWorker(QRunnable):
    def __init__(self, current_version: str):
        super().__init__()
        self.current_version = current_version
        self.signals = ReleaseCheckSignals()

    def run(self):
        try:
            try:
                tag_name = self._fetch_latest_release_tag_from_api()
            except (requests.RequestException, ValueError) as api_error:
                try:
                    tag_name = self._fetch_latest_release_tag_from_atom()
                except (requests.RequestException, ET.ParseError, ValueError) as atom_error:
                    raise RuntimeError(
                        f"GitHub API request failed ({api_error}); "
                        f"Releases feed request failed ({atom_error})"
                    ) from atom_error
            latest_version = Version(tag_name.lstrip("vV"))
            current_version = Version(self.current_version.lstrip("vV"))
            self.signals.finished.emit(latest_version > current_version, str(latest_version), "")
        except (requests.RequestException, ET.ParseError, ValueError, InvalidVersion, RuntimeError) as error:
            self.signals.finished.emit(False, "", str(error))

    @staticmethod
    def _fetch_latest_release_tag_from_api() -> str:
        response = requests.get(
            GITHUB_RELEASES_API_URL,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "PowerTools"},
            timeout=10,
        )
        response.raise_for_status()
        release = response.json()
        if not isinstance(release, dict):
            raise ValueError("GitHub release response is not a JSON object")
        tag_name = release.get("tag_name")
        if not isinstance(tag_name, str) or not tag_name:
            raise ValueError("GitHub release response does not contain a valid tag_name")
        return tag_name

    @staticmethod
    def _fetch_latest_release_tag_from_atom() -> str:
        response = requests.get(
            GITHUB_RELEASES_ATOM_URL,
            headers={"User-Agent": "PowerTools"},
            timeout=10,
        )
        response.raise_for_status()
        root = ET.fromstring(response.content)
        namespace = "{http://www.w3.org/2005/Atom}"
        for entry in root.findall(f"{namespace}entry"):
            for link in entry.findall(f"{namespace}link"):
                if link.get("rel") != "alternate":
                    continue
                path = urlparse(link.get("href", "")).path
                if "/releases/tag/" in path:
                    tag_name = unquote(path.rsplit("/releases/tag/", 1)[1])
                    if tag_name:
                        return tag_name
        raise ValueError("GitHub Releases feed does not contain a release tag")


class InitWorker(QRunnable):
    def __init__(
            self,
            task_name: str,
            variant: str = "cpu",
            use_mirror: bool = False,
            model_dirs: Optional[list[str]] = None,
            model_files: Optional[list[str]] = None,
            title: str = "",
            parent: QObject = None
        ):
        super().__init__()
        self.task_name = task_name
        self.variant = variant
        self.use_mirror = use_mirror
        self.model_dirs = list(model_dirs or [])
        self.model_files = list(model_files or [])
        self.title = title or task_name
        self.signals = WorkerSignals(parent=parent)
        self.cancelled = False
        self.deps_path = cfg.get(cfg.localAIModelDeps)

    def cancel(self):
        self.cancelled = True

    def _clear_sys_path(self):
        local_settings = cfg.get_local_settings()
        if not local_settings:
            local_deps_path = self.deps_path
        else:
            local_deps_path = local_settings["LocalAISettings"]["LocalAIModelDeps"]
        if local_deps_path != self.deps_path:
            if local_deps_path in sys.path:
                sys.path.remove(local_deps_path)
                logger.info(f"Remove old deps path {local_deps_path} from sys.path success")
                return local_deps_path
        return ""

    def _extract_if_needed(self, file_path: str, output_dir: str):
        lower = file_path.lower()
        if lower.endswith(".zip"):
            with zipfile.ZipFile(file_path, "r") as zf:
                zf.extractall(output_dir)
        elif lower.endswith(".tar.gz") or lower.endswith(".tgz"):
            with tarfile.open(file_path, "r:gz") as tf:
                tf.extractall(output_dir)
        return output_dir

    def _merge_tree(self, src: str, dst: str):
        os.makedirs(dst, exist_ok=True)
        for item in os.listdir(src):
            src_path = os.path.join(src, item)
            dst_path = os.path.join(dst, item)
            if os.path.isdir(src_path):
                self._merge_tree(src_path, dst_path)
                continue
            if os.path.exists(dst_path):
                os.remove(dst_path)
            shutil.move(src_path, dst_path)
        shutil.rmtree(src, ignore_errors=True)

    def _clear_download_temp(self, variant_deps_path: str):
        for item in [".cache", *HF_VARIANT_DIRS.values()]:
            path = os.path.join(variant_deps_path, item)
            if os.path.exists(path):
                shutil.rmtree(path, ignore_errors=True)

    def _download_progress_class(self, repo_path: str):
        signals = self.signals

        class DownloadProgress(tqdm):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._report_progress()

            def update(self, n=1):
                updated = super().update(n)
                self._report_progress()
                return updated

            def _report_progress(self):
                signals.download_progress.emit(repo_path, self.n, self.total or 0, self.unit)

        return DownloadProgress

    @log_function_call(logger=logging.getLogger("UI"), level=logging.INFO)
    def _download_module(self, model_dirs: list):
        logger.info(f"start download {self.task_name} ({self.variant}) modules {model_dirs}, mirror={self.use_mirror}.")
        repo_variant_dir = HF_VARIANT_DIRS[self.variant]
        endpoint = HF_MIRROR_ENDPOINT if self.use_mirror else None
        variant_deps_path = os.path.join(self.deps_path, self.variant)
        os.makedirs(variant_deps_path, exist_ok=True)

        for model_dir in model_dirs:
            if self.cancelled:
                raise RuntimeError("初始化已被用户取消")
            if remove_model_dir_if_hash_mismatch(self.deps_path, self.variant, model_dir):
                logger.info("Removed stale model directory %s/%s because its configured SHA-256 does not match.", self.variant, model_dir)
            repo_dir = f"{repo_variant_dir}/{model_dir}"
            self.signals.progress.emit(f"正在下载: {self.title} · {model_dir} ({self.variant})…")

            try:
                snapshot_download(
                    repo_id=HF_REPO_ID,
                    allow_patterns=f"{repo_dir}/**",
                    local_dir=variant_deps_path,
                    endpoint=endpoint,
                    tqdm_class=self._download_progress_class(repo_dir),
                )
                for variant_dir in HF_VARIANT_DIRS.values():
                    src = os.path.join(variant_deps_path, variant_dir)
                    if os.path.isdir(src):
                        self._merge_tree(src, variant_deps_path)
            except Exception:
                self._clear_download_temp(variant_deps_path)
                raise Exception(f"Download {repo_dir} failed")
            cache_dir = os.path.join(variant_deps_path, ".cache")
            if os.path.exists(cache_dir):
                shutil.rmtree(cache_dir, ignore_errors=True)
            _file_matches_sha256.cache_clear()
            if not is_model_dir_ready(self.deps_path, self.variant, model_dir):
                raise Exception(f"Download {repo_dir} failed: directory is empty or SHA-256 validation failed")
            self.signals.progress.emit(f"下载完成: {model_dir}")
        logger.info(f"download {self.task_name} ({self.variant}) modules success.")

    def _download_model_files(self):
        repo_variant_dir = HF_VARIANT_DIRS[self.variant]
        endpoint = HF_MIRROR_ENDPOINT if self.use_mirror else None
        variant_deps_path = os.path.join(self.deps_path, self.variant)
        os.makedirs(variant_deps_path, exist_ok=True)

        for repo_file in self.model_files:
            if self.cancelled:
                raise RuntimeError("初始化已被用户取消")
            repo_file = "/".join(model_file_path_parts(repo_file))
            if not repo_file.startswith(f"{repo_variant_dir}/"):
                raise ValueError(f"Model file does not match the selected variant: {repo_file}")
            relative_path = repo_file.split("/", 1)[1]
            local_parts = model_file_path_parts(relative_path)
            target_path = os.path.join(variant_deps_path, *local_parts)
            if os.path.isfile(target_path):
                self.signals.progress.emit(f"本地文件已存在，跳过下载: {relative_path}")
                continue
            self.signals.progress.emit(f"正在下载模型文件: {self.title} · {repo_file} ({self.variant})…")
            try:
                downloaded_path = hf_hub_download(
                    repo_id=HF_REPO_ID,
                    filename=repo_file,
                    local_dir=variant_deps_path,
                    endpoint=endpoint,
                    force_download=True,
                    tqdm_class=self._download_progress_class(repo_file),
                )
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                if os.path.abspath(downloaded_path) != os.path.abspath(target_path):
                    os.replace(downloaded_path, target_path)
                if not os.path.isfile(target_path):
                    raise RuntimeError(f"Downloaded model file is missing: {target_path}")
            except Exception as error:
                self._clear_download_temp(variant_deps_path)
                raise RuntimeError(f"Download {repo_file} failed: {error}") from error
            cache_dir = os.path.join(variant_deps_path, ".cache")
            if os.path.exists(cache_dir):
                shutil.rmtree(cache_dir, ignore_errors=True)
            variant_staging_dir = os.path.join(variant_deps_path, repo_variant_dir)
            if os.path.isdir(variant_staging_dir):
                shutil.rmtree(variant_staging_dir, ignore_errors=True)
            self.signals.progress.emit(f"下载完成: {repo_file}")

    def _init_model(self):
        model_dirs = missing_model_dirs(self.deps_path, self.variant, self.model_dirs)
        if model_dirs:
            self.signals.progress.emit("待下载模型目录: " + ", ".join(model_dirs))
            self._download_module(model_dirs)
        elif not self.model_files:
            self.signals.progress.emit("本地模型已就绪，跳过下载")
        if self.model_files:
            self._download_model_files()

    def _valid_model(self):
        if not self.model_dirs:
            raise Exception(f"{self.task_name} ({self.variant}) has no model dir configured.")
        missing = missing_model_dirs(self.deps_path, self.variant, self.model_dirs)
        if missing:
            raise Exception(f"{self.task_name} ({self.variant}) deps valid failed for {missing} not ready.")

    @log_exception(logger=logging.getLogger("UI"), reraise=True, log_args=True)
    def _step(self, task_step: str, msg: str):
        if self.cancelled:
            raise RuntimeError("初始化已被用户取消")
        self.signals.progress.emit(msg)
        if task_step == "init-model":
            try:
                self._init_model()
            except Exception:
                raise RuntimeError("初始化本地模型失败")
        elif task_step == "valid-model":
            try:
                self._valid_model()
            except Exception:
                raise RuntimeError("验证算法环境失败")
        else:
            raise Exception(f"不支持的任务流程 {task_step}")

    def run(self):
        try:
            old_deps_path = self._clear_sys_path()

            self._step(task_step="init-model", msg="正在初始化本地模型…")
            logger.info(f"Init local module {self.task_name} success.")

            self._step(task_step="valid-model", msg="正在验证算法环境…")
            logger.info(f"Vaild {self.task_name} module success.")

            # 删除旧路径下的环境依赖
            if old_deps_path and os.path.exists(old_deps_path):
                shutil.rmtree(old_deps_path)
                logger.info(f"Clear {old_deps_path} success.")

            self.signals.progress.emit("环境初始化成功")
            self.signals.finished.emit(True, "")

        except Exception as e:
            self.signals.finished.emit(False, str(e))

class ChevronButton(QWidget):
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(28, 28)
        self.setCursor(Qt.PointingHandCursor)
        self._rotated = False
        self._color = QColor("#9ca3af")
        self._hover = False

    def set_rotated(self, rotated: bool):
        self._rotated = rotated
        self.update()

    def enterEvent(self, event):
        self._hover = True
        self.update()

    def leaveEvent(self, event):
        self._hover = False
        self.update()

    def mousePressEvent(self, event):
        self.clicked.emit()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        color = QColor("#4b5563") if self._hover else QColor("#9ca3af")
        pen = QPen(color, 2.0)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)

        # Draw chevron path centered in widget
        cx, cy = self.width() / 2, self.height() / 2
        if self._rotated:
            # Up chevron: ∧
            p.drawLine(int(cx - 5), int(cy + 2), int(cx), int(cy - 3))
            p.drawLine(int(cx), int(cy - 3), int(cx + 5), int(cy + 2))
        else:
            # Down chevron: ∨
            p.drawLine(int(cx - 5), int(cy - 2), int(cx), int(cy + 3))
            p.drawLine(int(cx), int(cy + 3), int(cx + 5), int(cy - 2))
        p.end()


class StatusBadge(QWidget):
    def __init__(self, text: str, color: str, parent=None, name=""):
        super().__init__(parent)
        self.name = name

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.dot = QWidget()
        self.dot.setFixedSize(12, 12)
        self.dot.setStyleSheet(f"""
            background: {color};
            border-radius: 6px;
        """)

        self.label = QLabel(text)
        self.label.setStyleSheet("color: #374151; padding: 0; margin: 0;")
        setFont(self.label, 11)

        layout.addWidget(self.dot)
        layout.addWidget(self.label)

        self.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Minimum)

    def setLabel(self, text: str, color: str):
        self.label.setText(text)
        self.dot.setStyleSheet(f"""
            background: {color};
            border-radius: 6px;
        """)


class UpdateReminderBadge(QWidget):
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(self.tr("检测到可更新的模型或文件，点击查看"))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(5)

        self.dot = QWidget()
        self.dot.setFixedSize(8, 8)
        self.dot.setStyleSheet("background: #f97316; border-radius: 4px;")

        self.label = QLabel(self.tr("可更新"))
        self.label.setStyleSheet("color: #f97316; background: transparent; padding: 0; margin: 0;")
        setFont(self.label, 11, QFont.DemiBold)

        layout.addWidget(self.dot)
        layout.addWidget(self.label)

        self.setStyleSheet("""
            UpdateReminderBadge {
                background: #fff7ed;
                border: 1px solid #fdba74;
                border-radius: 10px;
            }
            UpdateReminderBadge:hover {
                background: #ffedd5;
                border: 1px solid #fb923c;
            }
        """)
        self.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Minimum)
        self.hide()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            # self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def set_available(self, available: bool):
        self.setVisible(bool(available))


class ModelVariantPanel(QWidget):
    variantChanged = Signal(str)
    updateRequested = Signal()
    modelDownloadRequested = Signal(str, str)
    modelStatusChanged = Signal(bool)

    def __init__(self, capability: dict, parent=None):
        super().__init__(parent)
        self.capability = capability
        self.config_key = capability["key"]
        self._expanded = False
        self._panel_height = 0
        self._media_checks: dict = {}
        self._model_checks: dict = {}
        self._model_rows: dict = {}
        self._media_model_widgets: dict = {}
        self._media_model_layouts: dict = {}
        self._media_model_columns: dict = {}
        self._syncing = True

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Collapsible panel content
        self.panel = QWidget()
        self.panel.setMaximumHeight(0)
        self.panel.setStyleSheet("background: #fcfcfc; border-top: 1px dashed #e5e5e5;")

        panel_layout = QVBoxLayout(self.panel)
        panel_layout.setContentsMargins(24, 12, 24, 16)
        panel_layout.setSpacing(12)

        # Row 1: hardware optimization segmented control
        hw_row = QHBoxLayout()
        hw_row.setSpacing(12)
        label = QLabel(self.tr("硬件优化:"))
        setFont(label, 13, QFont.DemiBold)
        label.setStyleSheet("color: #1a1a1a; border: none;")
        hw_row.addWidget(label)

        seg_container = QWidget()
        seg_container.setStyleSheet("background: #f0f0f0; border-radius: 8px; border: none;")
        seg_layout = QHBoxLayout(seg_container)
        seg_layout.setContentsMargins(3, 3, 3, 3)
        seg_layout.setSpacing(0)

        self.cpu_btn = QPushButton("CPU 优化")
        self.gpu_btn = QPushButton("GPU 加速")
        for btn in (self.cpu_btn, self.gpu_btn):
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            setFont(btn, 13, QFont.Medium)
        self.cpu_btn.setChecked(True)

        self._btn_group = QButtonGroup(self)
        self._btn_group.setExclusive(True)
        self._btn_group.addButton(self.cpu_btn, 0)
        self._btn_group.addButton(self.gpu_btn, 1)
        self._btn_group.idClicked.connect(self._on_segment_clicked)

        seg_layout.addWidget(self.cpu_btn)
        seg_layout.addWidget(self.gpu_btn)
        hw_row.addWidget(seg_container)
        mirror_label = QLabel(self.tr("国内加速:"))
        setFont(mirror_label, 13, QFont.DemiBold)
        mirror_label.setStyleSheet("color: #1a1a1a; border: none;")
        hw_row.addWidget(mirror_label)
        self.mirror_switch = ToggleSwitch()
        self.mirror_switch.setActive(self._load_mirror_preference())
        self.mirror_switch.toggled.connect(self._on_mirror_toggled)
        hw_row.addWidget(self.mirror_switch)
        mirror_tip = QLabel(self.tr("开启需关闭本地 VPN、关闭需打开本地 VPN"))
        mirror_tip.setStyleSheet("color: #9ca3af; border: none;")
        setFont(mirror_tip, 11)
        hw_row.addWidget(mirror_tip)
        hw_row.addStretch()
        panel_layout.addLayout(hw_row)

        # Media selection and responsive, individually downloadable model cards.
        media_layout = QVBoxLayout()
        media_layout.setSpacing(8)
        media_label = QLabel(self.tr("模型类型:"))
        setFont(media_label, 13, QFont.DemiBold)
        media_label.setStyleSheet("color: #1a1a1a; border: none;")
        media_layout.addWidget(media_label)
        saved_media = self._load_media_preference()
        saved_models = self._load_model_preference()
        for media_type in MEDIA_TYPES:
            model_definitions = self.capability.get("media", {}).get(media_type, {})
            has_available_models = any(model_dirs for model_dirs in model_definitions.values())
            media_container = QWidget(self.panel)
            media_container_layout = QVBoxLayout(media_container)
            media_container_layout.setContentsMargins(0, 0, 0, 0)
            media_container_layout.setSpacing(6)

            media_header = QHBoxLayout()
            media_header.setSpacing(8)
            check = CheckBox(self.tr(MEDIA_LABELS[media_type]))
            check.setCheckedColor(QColor(99, 102, 241), QColor(99, 102, 241))
            setFont(check, 13)
            check.setChecked(bool(saved_media.get(media_type, True)) and has_available_models)
            check.setToolTip(self.tr("选择后可展开该类型下的模型"))
            check.setEnabled(has_available_models)
            check.toggled.connect(lambda flag, m=media_type: self._on_media_toggled(m, flag))
            self._media_checks[media_type] = check
            media_header.addWidget(check)

            model_list = QWidget(media_container)
            model_list_layout = QGridLayout(model_list)
            model_list_layout.setContentsMargins(22, 0, 0, 0)
            model_list_layout.setHorizontalSpacing(10)
            model_list_layout.setVerticalSpacing(10)
            self._media_model_layouts[media_type] = model_list_layout
            self._model_checks[media_type] = {}
            self._model_rows[media_type] = {}
            for model_name, model_dirs in model_definitions.items():
                presentation = model_presentation(self.config_key, model_name)
                model_row = QFrame(model_list)
                model_row.setObjectName("modelOptionCard")
                is_selected = bool(model_dirs) and model_name in saved_models.get(media_type, list(model_definitions))
                model_row.setProperty("selected", is_selected)
                model_row.setStyleSheet("""
                    QFrame#modelOptionCard {
                        background: #ffffff;
                        border: 1px solid #e2e8f0;
                        border-radius: 12px;
                    }
                    QFrame#modelOptionCard:hover {
                        background: #f8fafc;
                        border-color: #cbd5e1;
                    }
                    QFrame#modelOptionCard[selected="true"] {
                        background: #f5f7ff;
                        border: 1px solid #a5b4fc;
                    }
                """)
                card_layout = QVBoxLayout(model_row)
                card_layout.setContentsMargins(12, 12, 12, 12)
                card_layout.setSpacing(10)

                heading_layout = QHBoxLayout()
                heading_layout.setSpacing(9)

                icon_label = QLabel(presentation.get("icon", "🧩"), model_row)
                icon_label.setFixedSize(36, 36)
                icon_label.setAlignment(Qt.AlignCenter)
                icon_label.setStyleSheet(f"background: {presentation.get('color', '#e5e7eb')}; border-radius: 10px; font-size: 18px;")
                heading_layout.addWidget(icon_label, 0, Qt.AlignTop)

                model_text = QVBoxLayout()
                model_text.setSpacing(3)
                title_label = QLabel(self.tr(presentation.get("title", model_name)), model_row)
                setFont(title_label, 13, QFont.DemiBold)
                title_label.setStyleSheet("color: #1f2937; background: transparent; border: none;")
                description_label = QLabel(self.tr(presentation.get("description", "")), model_row)
                description_label.setWordWrap(True)
                description_label.setStyleSheet("color: #6b7280; background: transparent; border: none;")
                setFont(description_label, 10)
                model_text.addWidget(title_label)
                model_text.addWidget(description_label)
                heading_layout.addLayout(model_text, 1)

                model_check = CheckBox()
                model_check.setStyleSheet(model_check.styleSheet() + "\nCheckBox { background: transparent; }")
                model_check.setCheckedColor(QColor(99, 102, 241), QColor(99, 102, 241))
                model_check.setChecked(is_selected)
                model_check.setEnabled(bool(model_dirs))
                model_check.setToolTip(self.tr("模型目录: ") + ("、".join(model_dirs) if model_dirs else self.tr("暂未配置")))
                model_check.toggled.connect(self._on_model_toggled)
                self._model_checks[media_type][model_name] = model_check
                heading_layout.addWidget(model_check, 0, Qt.AlignTop)
                card_layout.addLayout(heading_layout)

                footer_layout = QHBoxLayout()
                footer_layout.setSpacing(8)

                size_label = QLabel(estimate_size(model_dirs, self.get_variant()), model_row)
                size_label.setAlignment(Qt.AlignCenter)
                size_label.setMinimumWidth(78)
                size_label.setStyleSheet("color: #475569; background: #f1f5f9; border: none; border-radius: 7px; padding: 5px 8px;")
                setFont(size_label, 10, QFont.DemiBold)
                footer_layout.addWidget(size_label, 0, Qt.AlignVCenter)

                status_label = QLabel(model_row)
                status_label.setMinimumWidth(52)
                status_label.setAlignment(Qt.AlignCenter)
                status_label.setStyleSheet("border: none; color: #9ca3af; background: transparent;")
                footer_layout.addWidget(status_label, 0, Qt.AlignVCenter)
                footer_layout.addStretch(1)

                download_button = QPushButton(self.tr("下载"), model_row)
                download_button.setCursor(Qt.PointingHandCursor)
                download_button.setMinimumWidth(74)
                download_button.clicked.connect(lambda _=False, m=media_type, name=model_name: self.modelDownloadRequested.emit(m, name))
                download_button.setEnabled(bool(model_dirs))
                download_button.setStyleSheet(self._model_download_btn_style(enabled=bool(model_dirs)))
                footer_layout.addWidget(download_button)
                card_layout.addLayout(footer_layout)

                self._model_rows[media_type][model_name] = {
                    "card": model_row,
                    "check": model_check,
                    "dirs": list(model_dirs),
                    "size": size_label,
                    "status": status_label,
                    "download": download_button,
                }
            self._reflow_model_cards(media_type)

            model_list.setVisible(check.isChecked())
            self._media_model_widgets[media_type] = model_list
            media_container_layout.addLayout(media_header)
            media_container_layout.addWidget(model_list)
            media_layout.addWidget(media_container)
            check.toggled.connect(
                lambda flag, widget=model_list: self._on_media_list_visibility_changed(widget, flag)
            )
        panel_layout.addLayout(media_layout)

        # Row 4: model status, estimated size, update button
        info_row = QHBoxLayout()
        info_row.setSpacing(8)

        self.status_label = QLabel(self.tr("模型状态: ") + f"<b style='color:#e65100;'>{self.tr('未下载')}</b>")
        self.status_label.setStyleSheet("color: #666; border: none;")
        setFont(self.status_label, 13)
        info_row.addWidget(self.status_label)

        sep_label = QLabel("|")
        sep_label.setStyleSheet("color: #ccc; border: none;")
        info_row.addWidget(sep_label)

        self.size_label = QLabel(self.tr("预计大小: ") + "-- MB")
        self.size_label.setStyleSheet("color: #666; border: none;")
        setFont(self.size_label, 13)
        info_row.addWidget(self.size_label)
        info_row.addStretch()

        self.update_btn = QPushButton(self.tr("更新"))
        setFont(self.update_btn, 12, QFont.Bold)
        self.update_btn.setCursor(Qt.PointingHandCursor)
        self.update_btn.clicked.connect(self.updateRequested.emit)
        info_row.addWidget(self.update_btn)
        panel_layout.addLayout(info_row)

        self._update_segment_styles()

        main_layout.addWidget(self.panel)

        # Animation
        self._anim = QPropertyAnimation(self.panel, b"maximumHeight")
        self._anim.setDuration(200)
        self._anim.setEasingCurve(QEasingCurve.InOutCubic)

        self._load_preference()
        self._syncing = False
        self.refresh()

    def selected_media_types(self) -> list:
        return [m for m in MEDIA_TYPES if self._media_checks[m].isChecked()]

    def selected_model_names(self) -> dict:
        return {
            media_type: [
                model_name for model_name, check in checks.items()
                if check.isChecked() and check.isEnabled()
            ]
            for media_type, checks in self._model_checks.items()
        }

    def model_dirs(self) -> list:
        return capability_dirs(
            self.config_key,
            self.selected_media_types(),
            self.selected_model_names(),
        )

    def missing_dirs(self) -> list:
        return missing_model_dirs(cfg.get(cfg.localAIModelDeps), self.get_variant(), self.model_dirs())

    def refresh(self):
        self._check_model_status()
        self._update_size_label(self.get_variant())
        self._update_update_btn()
        self._refresh_model_rows()
        self.modelStatusChanged.emit(self.has_update())

    def _refresh_model_rows(self):
        deps_path = cfg.get(cfg.localAIModelDeps)
        variant = self.get_variant()
        for models in self._model_rows.values():
            for row in models.values():
                dirs = row["dirs"]
                missing = missing_model_dirs(deps_path, variant, dirs)
                missing_files = missing_model_files(deps_path, variant, dirs)
                row["size"].setText(estimate_size(dirs, variant))
                if not dirs:
                    status_text, status_color = self.tr("未配置"), "#9ca3af"
                elif missing and len(missing) < len(dirs):
                    status_text, status_color = self.tr("部分缺失"), "#d97706"
                elif missing:
                    status_text, status_color = self.tr("未下载"), "#9ca3af"
                elif missing_files:
                    status_text, status_color = self.tr("模型需更新"), "#d97706"
                else:
                    status_text, status_color = self.tr("已安装"), "#16a34a"
                row["status"].setText(status_text)
                row["status"].setStyleSheet(f"border: none; color: {status_color}; background: transparent;")
                button = row["download"]
                can_download = bool(dirs) and (bool(missing) or bool(missing_files))
                button.setEnabled(can_download)
                button.setText(self.tr("下载") if missing else self.tr("下载文件") if missing_files else self.tr("已安装"))
                button.setCursor(Qt.PointingHandCursor if can_download else Qt.ArrowCursor)
                button.setStyleSheet(self._model_download_btn_style(enabled=can_download))
                if missing_files:
                    button.setToolTip(self.tr("待下载模型文件: ") + "、".join(missing_files))
                else:
                    button.setToolTip("")

    def _on_media_list_visibility_changed(self, widget: QWidget, visible: bool):
        if self._syncing:
            return
        widget.setVisible(visible)
        self._sync_expanded_height()

    def _on_model_toggled(self):
        if self._syncing:
            return
        for models in self._model_rows.values():
            for row in models.values():
                card = row["card"]
                card.setProperty("selected", row["check"].isChecked())
                card.style().unpolish(card)
                card.style().polish(card)
        self._save_model_preference()
        self.refresh()
        self._sync_expanded_height()

    def _reflow_model_cards(self, media_type: str):
        layout = self._media_model_layouts.get(media_type)
        if layout is None:
            return
        columns = 4 if self.width() >= 1080 else 3 if self.width() >= 760 else 2
        if self._media_model_columns.get(media_type) == columns:
            return
        for models in self._model_rows[media_type].values():
            layout.removeWidget(models["card"])
        for column in range(4):
            layout.setColumnStretch(column, 1 if column < columns else 0)
        for index, row in enumerate(self._model_rows[media_type].values()):
            layout.addWidget(row["card"], index // columns, index % columns)
        self._media_model_columns[media_type] = columns

    def resizeEvent(self, event):
        super().resizeEvent(event)
        for media_type in self._media_model_layouts:
            self._reflow_model_cards(media_type)

    def showEvent(self, event):
        super().showEvent(event)
        for media_type in self._media_model_layouts:
            self._reflow_model_cards(media_type)

    def _sync_expanded_height(self):
        if self._expanded:
            self._panel_height = max(self.panel.sizeHint().height(), 180)
            self.panel.setMaximumHeight(self._panel_height)

    def has_update(self) -> bool:
        if bool(self.model_dirs()) and bool(self.missing_dirs()):
            return True
        return self.has_missing_required_model_files()

    def has_missing_required_model_files(self) -> bool:
        deps_path = cfg.get(cfg.localAIModelDeps)
        variant = self.get_variant()
        return any(
            missing_model_files(deps_path, variant, row["dirs"])
            for models in self._model_rows.values()
            for row in models.values()
        )

    def missing_required_files_for_model(self, media_type: str, model_name: str) -> list:
        row = self._model_rows.get(media_type, {}).get(model_name)
        if row is None:
            return []
        return missing_model_files(
            cfg.get(cfg.localAIModelDeps),
            self.get_variant(),
            row["dirs"],
        )

    def _check_model_status(self):
        dirs = self.model_dirs()
        if not dirs:
            self.status_label.setText(self.tr("模型状态: ") + f"<b style='color:#9ca3af;'>{self.tr('未配置')}</b>")
            return
        missing = self.missing_dirs()
        if not missing:
            self.status_label.setText(self.tr("模型状态: ") + f"<b style='color:#2da44e;'>{self.tr('已就绪')}</b>")
        elif len(missing) == len(dirs):
            self.status_label.setText(self.tr("模型状态: ") + f"<b style='color:#e65100;'>{self.tr('未下载')}</b>")
        else:
            ready = len(dirs) - len(missing)
            self.status_label.setText(
                self.tr("模型状态: ")
                + f"<b style='color:#e65100;'>{self.tr('部分缺失')} ({ready}/{len(dirs)})</b>"
            )

    def _update_size_label(self, variant: str):
        self.size_label.setText(self.tr("预计大小: ") + estimate_size(self.model_dirs(), variant))

    def _update_update_btn(self):
        missing = self.missing_dirs() if self.model_dirs() else []
        self.update_btn.setEnabled(bool(missing))
        if missing:
            self.update_btn.setToolTip(self.tr("待下载模型目录: ") + "、".join(missing))
            self.update_btn.setCursor(Qt.PointingHandCursor)
        else:
            self.update_btn.setToolTip(self.tr("模型目录已是最新，无需更新"))
            self.update_btn.setCursor(Qt.ArrowCursor)
        self.update_btn.setStyleSheet(self._update_btn_style(enabled=bool(missing)))

    @staticmethod
    def _update_btn_style(enabled: bool) -> str:
        if not enabled:
            return """
                QPushButton { padding: 6px 16px; background: #f3f4f6; color: #9ca3af;
                    border: none; border-radius: 8px; }
            """
        return """
            QPushButton { padding: 6px 16px; background: #4f46e5; color: white;
                border: none; border-radius: 8px; }
            QPushButton:hover { background: #4338ca; }
            QPushButton:pressed { background: #4338ca; padding: 7px 16px; margin-top: 1px; }
        """

    @staticmethod
    def _model_download_btn_style(enabled: bool) -> str:
        if not enabled:
            return """
                QPushButton {
                    padding: 6px 12px;
                    background: #f1f5f9;
                    color: #94a3b8;
                    border: none;
                    border-radius: 7px;
                }
            """
        return """
            QPushButton {
                padding: 6px 12px;
                background: #eef2ff;
                color: #4f46e5;
                border: 1px solid #e0e7ff;
                border-radius: 7px;
            }
            QPushButton:hover {
                background: #4f46e5;
                color: #ffffff;
                border-color: #4f46e5;
            }
            QPushButton:pressed {
                background: #4338ca;
                color: #ffffff;
            }
        """

    def _seg_active_style(self):
        return """
            QPushButton { background: #ffffff; color: #1a1a1a; border: none;
                border-radius: 6px; padding: 6px 16px; }
        """

    def _seg_inactive_style(self):
        return """
            QPushButton { background: transparent; color: #555; border: none;
                border-radius: 6px; padding: 6px 16px; }
            QPushButton:hover { background: #e8e8e8; }
        """

    def _update_segment_styles(self):
        self.cpu_btn.setStyleSheet(self._seg_active_style() if self.cpu_btn.isChecked() else self._seg_inactive_style())
        self.gpu_btn.setStyleSheet(self._seg_active_style() if self.gpu_btn.isChecked() else self._seg_inactive_style())

    def _on_segment_clicked(self, id):
        self._update_segment_styles()
        variant = "cpu" if id == 0 else "gpu"
        self._save_preference(variant)
        self.refresh()
        self.variantChanged.emit(variant)

    def get_variant(self) -> str:
        return "gpu" if self.gpu_btn.isChecked() else "cpu"

    def set_variant(self, variant: str, emit_change: bool = False):
        variant = "gpu" if variant == "gpu" else "cpu"
        if self.get_variant() == variant:
            self._update_segment_styles()
            self._update_size_label(variant)
            return
        self.gpu_btn.setChecked(variant == "gpu")
        self.cpu_btn.setChecked(variant == "cpu")
        self._update_segment_styles()
        self._save_preference(variant)
        self.refresh()
        if emit_change:
            self.variantChanged.emit(variant)

    def _load_preference(self):
        try:
            variant = cfg.get(cfg.additionalParams).get("ModelVariants", {}).get(self.config_key, None)
        except Exception:
            variant = None
        if variant is None:
            variant = "cpu" if cfg.get(cfg.accelBackend) == "cpu" else ("gpu" if detect_gpu_available() else "cpu")
            self._save_preference(variant)
        if variant == "gpu":
            self.gpu_btn.setChecked(True)
        else:
            self.cpu_btn.setChecked(True)
        self._update_segment_styles()
        self._update_size_label(variant)

    def _save_preference(self, variant: str):
        params = cfg.get(cfg.additionalParams)
        variants = params.get("ModelVariants", {})
        variants[self.config_key] = variant
        params["ModelVariants"] = variants
        cfg.additionalParams.value = params
        cfg.save_config()

    def _load_media_preference(self) -> dict:
        media = default_media_types()
        try:
            saved = cfg.get(cfg.additionalParams).get("ModelMediaTypes", {}).get(self.config_key, {})
        except Exception:
            saved = {}
        if isinstance(saved, dict):
            for media_type in MEDIA_TYPES:
                if media_type in saved:
                    media[media_type] = bool(saved[media_type])
        return media

    def _save_media_preference(self):
        params = cfg.get(cfg.additionalParams)
        media_types = params.get("ModelMediaTypes", {})
        media_types[self.config_key] = {m: self._media_checks[m].isChecked() for m in MEDIA_TYPES}
        params["ModelMediaTypes"] = media_types
        cfg.additionalParams.value = params
        cfg.save_config()

    def _load_model_preference(self) -> dict:
        defaults = {
            media_type: list(self.capability.get("media", {}).get(media_type, {}).keys())
            for media_type in MEDIA_TYPES
        }
        try:
            saved = cfg.get(cfg.additionalParams).get("ModelSelections", {}).get(self.config_key, {})
        except Exception:
            saved = {}
        if not isinstance(saved, dict):
            return defaults
        selections = {}
        for media_type in MEDIA_TYPES:
            selected = saved.get(media_type)
            if isinstance(selected, list):
                allowed = set(defaults[media_type])
                selections[media_type] = [name for name in selected if name in allowed]
            else:
                selections[media_type] = defaults[media_type]
        return selections

    def _save_model_preference(self):
        params = cfg.get(cfg.additionalParams)
        selections = params.get("ModelSelections", {})
        selections[self.config_key] = self.selected_model_names()
        params["ModelSelections"] = selections
        cfg.additionalParams.value = params
        cfg.save_config()

    def _on_media_toggled(self, media_type: str, flag: bool):
        if self._syncing:
            return
        self._save_media_preference()
        self.refresh()
        self._sync_expanded_height()

    def _load_mirror_preference(self) -> bool:
        try:
            return cfg.get(cfg.additionalParams).get("use_hf_mirror", True)
        except Exception:
            return False

    def _on_mirror_toggled(self, flag: bool):
        params = cfg.get(cfg.additionalParams)
        params["use_hf_mirror"] = flag
        cfg.additionalParams.value = params

    def use_mirror(self) -> bool:
        return self.mirror_switch.isActive()

    def toggle_expand(self):
        self._expanded = not self._expanded
        if self._expanded:
            self._panel_height = max(self.panel.sizeHint().height(), 180)
        self._anim.stop()
        self._anim.setStartValue(self.panel.maximumHeight())
        self._anim.setEndValue(self._panel_height if self._expanded else 0)
        self._anim.start()

    def is_expanded(self) -> bool:
        return self._expanded

    def check_model_status(self):
        self.refresh()


class InitProgressDialog(QDialog):
    def __init__(self, title="", variant: str = "cpu", parent=None, header_text=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(660)
        self.setWindowFlag(Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)

        self.bg_widget = QDialog()
        self.bg_widget.setStyleSheet("""
            QDialog {
                background-color: rgba(245, 246, 250, 0.95);
                border-radius: 14px;
            }
        """)
        bg_layout = QVBoxLayout(self.bg_widget)
        bg_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.addWidget(self.bg_widget)

        header_layout = QHBoxLayout()
        variant_label = "GPU 加速" if variant == "gpu" else "CPU 优化"
        title_label = QLabel(header_text or self.tr(f"🔧 正在初始化 {variant_label} 环境，请稍候…"))
        setFont(title_label, 14, QFont.Bold)
        title_label.setStyleSheet("color: #1f2937;")
        header_layout.addWidget(title_label)

        self.close_btn = CloseButton()
        self.close_btn.clicked.connect(self.close)
        header_layout.addWidget(self.close_btn)
        header_layout.setAlignment(self.close_btn, Qt.AlignRight)
        bg_layout.addLayout(header_layout)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setStyleSheet("""
            QProgressBar {
                height: 14px;
                border-radius: 7px;
                background: #e5e7eb;
            }
            QProgressBar::chunk {
                background-color: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #60a5fa, stop:1 #3b82f6
                );
                border-radius: 7px;
            }
        """)
        bg_layout.addWidget(self.progress)

        self.download_progress_label = QLabel("")
        setFont(self.download_progress_label, 11)
        self.download_progress_label.setStyleSheet("color: #4b5563;")
        bg_layout.addWidget(self.download_progress_label)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        setFont(self.log_box, 12)
        self.log_box.setStyleSheet("""
            QTextEdit {
                background: #fefefe;
                border: 1px solid #e5e7eb;
                border-radius: 10px;
                padding: 10px;
                color: #374151;
            }
        """)
        self.log_box.setMinimumHeight(180)
        bg_layout.addWidget(self.log_box)

    def append_log(self, text: str):
        self.log_box.append(text)
        self.log_box.verticalScrollBar().setValue(self.log_box.verticalScrollBar().maximum())

    def set_download_progress(self, model_dir: str, completed: int, total: int, unit: str):
        if total > 0 and unit == "B":
            total = round(total / 1024 / 1024, 1)
            completed = round(completed / 1024 / 1024, 1)
            self.progress.setRange(0, total)
            self.progress.setValue(completed)
            self.download_progress_label.setText(
                self.tr("{model_dir}：已下载 {completed}MB/{total}MB").format(
                    model_dir=model_dir,
                    completed=completed,
                    total=total,
                )
            )
        else:
            self.progress.setRange(0, 0)
            self.download_progress_label.setText(model_dir)

    def enableCloseBtn(self):
        self.close_btn.show()

    def disableCloseBtn(self):
        self.close_btn.hide()

class MultiConfigSoftwareCard(QFrame):
    def __init__(
        self,
        name: str,
        icon: dict,
        description: str,
        fields: list,
        parent=None,
        borderless=False,
        show_header=True,
    ):
        super().__init__(parent)
        self.setObjectName("softwareCard")
        self._name = name
        self._icon = icon
        self._description = description
        self._fields = fields
        self._borderless = borderless
        self._show_header = show_header
        self._widgets: dict = {}
        self._badges: dict = {}
        self._setup_ui()

    def get_widget(self, key: str):
        return self._widgets.get(key)

    def get_value(self, key: str):
        w = self._widgets.get(key)
        if w is None:
            return None
        if isinstance(w, QLineEdit):
            return w.text()
        return w.currentText()

    def get_badge(self, key: str):
        return self._badges.get(key)

    def set_badge(self, key: str, text: str, color: str):
        badge = self._badges.get(key)
        if badge:
            badge.setLabel(text=text, color=color)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        if self._show_header:
            layout.setContentsMargins(16, 16, 16, 16)
        else:
            layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        if self._show_header:
            icon_label = QLabel(self._icon["symbol"])
            icon_label.setFixedSize(40, 40)
            icon_label.setAlignment(Qt.AlignCenter)
            setFont(icon_label, 20)
            g0, g1 = self._icon["gradient"]
            icon_label.setStyleSheet(f"""
                QLabel {{
                    background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {g0}, stop:1 {g1});
                    border-radius: 10px;
                    color: white;
                }}
            """)
            name_info = QVBoxLayout()
            name_info.setSpacing(2)
            name_label = QLabel(self.tr(self._name))
            setFont(name_label, 16, QFont.Bold)
            name_label.setStyleSheet("color: #1f2937;")
            desc_label = QLabel(self.tr(self._description))
            setFont(desc_label, 12, QFont.Bold)
            desc_label.setStyleSheet("color: #6b7280;")
            name_info.addWidget(name_label)
            name_info.addWidget(desc_label)

            header_layout = QHBoxLayout()
            header_layout.setSpacing(10)
            header_layout.addWidget(icon_label)
            header_layout.addLayout(name_info)
            header_layout.addStretch()
            layout.addLayout(header_layout)

        for field in self._fields:
            row = self._build_field_row(field)
            layout.addLayout(row)

        border = "none" if self._borderless else "1px solid #e5e7eb"
        hover_border = "none" if self._borderless else "1px solid #4f46e5"
        background = "transparent" if self._borderless else "#fafafa"
        hover_background = "transparent" if self._borderless else "#f9fafb"
        self.setStyleSheet(f"""
            QFrame#softwareCard {{
                background: {background};
                border: {border};
                border-radius: 12px;
            }}
            QFrame#softwareCard:hover {{
                background: {hover_background};
                border: {hover_border};
            }}
        """)

    def _build_field_row(self, field: dict):
        if field.get("type", "path") == "combo":
            row = QHBoxLayout()
            row.setSpacing(8)
            label = QLabel(self.tr(field["label"]))
            setFont(label, 13, QFont.DemiBold)
            label.setStyleSheet("color: #374151;")
            row.addWidget(label)
            return self._build_combo_row(row, field)

        row = QVBoxLayout()
        row.setSpacing(6)
        header = QHBoxLayout()
        label = QLabel(self.tr(field["label"]))
        setFont(label, 12, QFont.Medium)
        label.setStyleSheet("color: #374151;")
        header.addWidget(label)
        header.addStretch(1)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self._build_path_row(controls, field)
        self._append_verify(header, controls, field)
        row.addLayout(header)
        row.addLayout(controls)
        return row

    def _build_path_row(self, row: QHBoxLayout, field: dict) -> QHBoxLayout:
        cfg_item = field["cfg_item"]
        edit = QLineEdit()
        if cfg.get(cfg_item) != cfg.softwareInvalidPath:
            edit.setText(cfg.get(cfg_item))
        else:
            if "placeholder" in field:
                edit.setPlaceholderText(self.tr(field["placeholder"]))
        edit.textChanged.connect(lambda val, item=cfg_item, field=field: self._update_global_config(item, val, field))
        setFont(edit, 12)
        edit.setFixedHeight(36)
        edit.setMinimumWidth(0)
        edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        edit.setStyleSheet(self._input_style())

        browse_btn = QPushButton()
        browse_btn.setIcon(FluentIcon.FOLDER.qicon())
        browse_btn.setFixedSize(36, 36)
        browse_btn.setStyleSheet(self._btn_style(bg="#f3f4f6", hover="#d1d5db"))
        browse_btn.clicked.connect(lambda _=False, e=edit: self._select_folder(e))

        row.addWidget(edit, 1)
        row.addWidget(browse_btn)
        self._widgets[field["key"]] = edit
        return row

    def _build_combo_row(self, row: QHBoxLayout, field: dict) -> QHBoxLayout:
        cfg_item = field["cfg_item"]
        value_map: dict = field.get("value_map", {})
        save_map: dict = field.get("save_map", {})
        combo = ComboBox()
        setFont(combo, 13)
        combo.setFixedHeight(36)
        combo.addItems(field.get("options", []))
        current_stored = str(cfg.get(cfg_item))
        display_text = value_map.get(current_stored, current_stored)
        current_index = combo.findText(display_text)
        if current_index < 0 and "default" in field:
            display_text = field["default"]
            current_index = combo.findText(display_text)
            if current_index >= 0:
                cfg.set(cfg_item, save_map.get(display_text, display_text))
        combo.setCurrentIndex(current_index)

        def _on_changed(text: str, item=cfg_item, smap=save_map):
            cfg.set(item, smap.get(text, text))

        combo.currentTextChanged.connect(_on_changed)
        row.addWidget(combo)
        if "hint" in field:
            hint = QLabel(self.tr(field["hint"]))
            setFont(hint, 11)
            hint.setStyleSheet("color: #9ca3af;")
            row.addWidget(hint)
        self._append_verify(row, row, field)
        row.addStretch()
        self._widgets[field["key"]] = combo
        return row

    def _append_verify(self, header: QHBoxLayout, controls: QHBoxLayout, field: dict):
        verify_cfg = field.get("verify")
        if not verify_cfg:
            return
        badge = StatusBadge(text=self.tr("未验证"), color="#eab308")
        self._badges[field["key"]] = badge
        badge_color = "#eab308"
        badge_text = "未验证"
        try:
            status_info = cfg.get(cfg.additionalParams)["SoftwareSettings"][f"{self._name}_{field['key']}_status_info"]
            badge_text = status_info["text"]
            badge_color = status_info["color"]
        except Exception:
            pass
        badge.setLabel(text=badge_text, color=badge_color)
        self._style_verification_badge(badge, badge_color)
        header.addWidget(badge, alignment=Qt.AlignVCenter)

        btn_label = self.tr(verify_cfg.get("label", "验证"))
        verify_btn = QPushButton(btn_label)
        setFont(verify_btn, 12, QFont.Bold)
        verify_btn.setFixedHeight(36)
        verify_btn.setStyleSheet(self._btn_style(bg="#4f46e5", hover="#4338ca", color="white"))
        on_verify = verify_cfg.get("on_verify")
        if callable(on_verify):
            verify_btn.clicked.connect(lambda _=False, fn=on_verify, b=badge, field=field: self._run_verify(fn, b, field))
        controls.addWidget(verify_btn)

    @staticmethod
    def _style_verification_badge(badge: StatusBadge, color: str):
        badge.dot.setFixedSize(6, 6)
        badge.dot.setStyleSheet(f"background: {color}; border-radius: 3px;")
        badge.label.setStyleSheet(f"color: {color}; padding: 0; margin: 0;")
        setFont(badge.label, 11, QFont.Medium)

    def _run_verify(self, on_verify, badge: StatusBadge, field: dict):
        try:
            result, err_msg = on_verify(self)
            if result:
                text = "OK"
                color = "#16a34a"
            else:
                text = "Failed"
                color = "#dc2626"
                TeachingTip.create(
                    target=badge,
                    icon=InfoBarIcon.ERROR,
                    title=self.tr("警告"),
                    content=self.tr(err_msg),
                    isClosable=True,
                    tailPosition=TeachingTipTailPosition.BOTTOM,
                    duration=3000,
                    parent=self
                )
        except Exception:
            text = "Failed"
            color = "#dc2626"
        finally:
            badge.setLabel(text=self.tr(text), color=color)
            self._style_verification_badge(badge, color)
            tmp = cfg.get(cfg.additionalParams).get("SoftwareSettings", {})
            tmp.update({f"{self._name}_{field["key"]}_status_info": {"text": text, "color": color}})
            cfg.additionalParams.value.update({"SoftwareSettings": tmp})

    @staticmethod
    def _input_style() -> str:
        return """
            QLineEdit {
                padding: 4px 10px;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                background: #f8fafc;
                color: #334155;
            }
            QLineEdit:focus { background: white; border: 1px solid #4f46e5; }
        """

    @staticmethod
    def _btn_style(bg: str, hover: str, color: str = "#374151") -> str:
        return f"""
            QPushButton {{
                padding: 6px 12px;
                background: {bg};
                color: {color};
                border: none;
                border-radius: 8px;
            }}
            QPushButton:hover {{ background: {hover}; }}
            QPushButton:pressed {{ background: {hover}; padding: 6px 12px; }}
        """

    def _select_folder(self, target: QLineEdit):
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择文件夹",
            "",
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontUseNativeDialog if sys.platform == "darwin" else QFileDialog.Option(0),
        )
        if directory:
            target.setText(directory)

    def _update_global_config(self, item, path: str, field: dict):
        cfg.set(item, path)
        # 状态提示信息恢复默认
        badge = self.get_badge(field["key"])
        text = "未验证"
        color = "#eab308"
        badge.setLabel(text=text, color=color)
        tmp = cfg.get(cfg.additionalParams).get("SoftwareSettings", {})
        tmp.update({f"{self._name}_{field["key"]}_status_info": {"text": text, "color": color}})
        cfg.additionalParams.value.update({"SoftwareSettings": tmp})

class SoftwareCard(QFrame):
    global_config_params_name_map = {}

    def __init__(self, name: str, icon: dict, description: str, status: str, parent=None):
        super().__init__(parent)
        self.setObjectName("softwareCard")
        self.name = name
        self.status = status
        self._register_cfg()
        self._setup_ui(icon, description)

    def _register_cfg(self):
        """注册和全局参数配置中心绑定关系.
        
        后续新增软件配置，这里需要适配
        """
        if self.name.lower() == "ffmpeg":
            self.global_config_params_name_map[self.name.lower()] = cfg.ffmpeg_path

    def _setup_ui(self, icon: dict, description: str):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        name_layout = QHBoxLayout()
        icon_label = QLabel(icon['symbol'])
        icon_label.setFixedSize(40, 40)
        icon_label.setAlignment(Qt.AlignCenter)
        setFont(icon_label, 20)
        icon_label.setStyleSheet(f"""
            QLabel {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {icon['gradient'][0]}, stop:1 {icon['gradient'][1]});
                border-radius: 10px;
                color: white;
            }}
        """)
        name_info = QVBoxLayout()
        name_info.setSpacing(2)
        name_label = QLabel(self.name)
        setFont(name_label, 16, QFont.Bold)
        name_label.setStyleSheet("color: #1f2937;")
        desc_label = QLabel(description)
        setFont(desc_label, 12, QFont.Bold)
        desc_label.setStyleSheet("color: #6b7280;")
        name_info.addWidget(name_label)
        name_info.addWidget(desc_label)
        name_layout.addWidget(icon_label)
        name_layout.addLayout(name_info)

        self.status_label = self._build_status_badge()

        header_layout = QHBoxLayout()
        header_layout.addLayout(name_layout)
        header_layout.addStretch()

        path_layout = QHBoxLayout()
        path_layout.setSpacing(8)
        self.path_input = QLineEdit()
        default_path = cfg.get(self.global_config_params_name_map[self.name.lower()])
        if default_path and default_path != cfg.softwareInvalidPath:
            self.path_input.setText(default_path)
            try:
                text = cfg.get(cfg.additionalParams)["SoftwareSettings"][f"{self.name}_status_info"]["text"]
                color = cfg.get(cfg.additionalParams)["SoftwareSettings"][f"{self.name}_status_info"]["color"]
                self.status_label.setLabel(text=text, color=color)
            except Exception:
                pass
        else:
            self.path_input.setPlaceholderText(self.tr(f"请配置 {self.name} 软件路径"))
        self.path_input.textChanged.connect(self._update_global_config)
        setFont(self.path_input, 14)
        self.path_input.setStyleSheet("""
            QLineEdit {
                padding: 8px 12px;
                border: 1px solid #d1d5db;
                border-radius: 8px;
                background: white;
                color: #333;
            }
            QLineEdit:focus { border: 1px solid #4f46e5; }
        """)

        browse_btn = QPushButton()
        browse_btn.setIcon(FluentIcon.FOLDER_ADD.qicon())
        browse_btn.setStyleSheet(self._btn_style(bg="#f3f4f6", hover="#d1d5db"))
        setFont(browse_btn, 12, QFont.Bold)
        browse_btn.clicked.connect(lambda: self._select_path(select_file=False))

        test_btn = QPushButton(self.tr("验证"))
        test_btn.setStyleSheet(self._btn_style(bg="#4f46e5", hover="#4338ca", color="white"))
        setFont(test_btn, 12, QFont.Bold)
        test_btn.clicked.connect(self._check_software)

        path_layout.addWidget(self.path_input)
        path_layout.addWidget(browse_btn)
        path_layout.addWidget(self.status_label)
        path_layout.addWidget(test_btn)

        layout.addLayout(header_layout)
        layout.addLayout(path_layout)

        self.setStyleSheet("""
            QFrame#softwareCard {
                background: #fafafa;
                border: 1px solid #e5e7eb;
                border-radius: 12px;
            }
            QFrame#softwareCard:hover {
                background: #f9fafb;
                border: 1px solid #4f46e5;
            }
        """)

    def _build_status_badge(self):
        if self.status == "ok":
            return StatusBadge("OK", self._get_status_badge_color())
        elif self.status == "failed":
            return StatusBadge("Failed", self._get_status_badge_color())
        else:
            return StatusBadge("未验证", self._get_status_badge_color())
        
    def _get_status_badge_color(self):
        if self.status == "ok":
            return "#16a34a"
        elif self.status == "failed":
            return "#dc2626"
        else:
            return "#eab308"

    def _btn_style(self, bg, hover, color="#374151"):
        return f"""
            QPushButton {{
                padding: 8px 16px;
                background: {bg};
                color: {color};
                border: none;
                border-radius: 8px;
            }}
            QPushButton:hover {{
                background: {hover};
            }}
            QPushButton:pressed {{
                background: {hover};
                padding: 9px 16px;
                margin-top: 1px;
            }}
        """

    def _check_software(self):
        error_msg = ""
        if self.name.lower() == "ffmpeg":
            ffmpeg_exe = os.path.join(self.path_input.text(), "ffmpeg" if platform.system().lower() != "windows" else "ffmpeg.exe")
            ffprobe_exe = os.path.join(self.path_input.text(), "ffprobe.exe" if platform.system().lower() == "windows" else "ffprobe")
            exe_list = [ffmpeg_exe, ffprobe_exe]
            files_missing_list = [p for p in [ffmpeg_exe, ffprobe_exe] if not os.path.exists(p)]
            if files_missing_list:
                self.status = "failed"
                text = "Failed"
                color = self._get_status_badge_color()
                error_msg = "\n".join(f"- 文件 {p} 不存在" for p in files_missing_list)
            else:
                for exe in exe_list:
                    if not os.access(exe, os.X_OK):
                        error_msg += f"- 无执行权限: {exe}\n"
                    try:
                        proc = subprocess.run(
                            [exe, "-version"],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            timeout=1,
                            creationflags=subprocess.CREATE_NO_WINDOW if platform.system().lower() == "windows" else 0
                        )
                        if proc.returncode != 0:
                            error_msg += f"- {os.path.basename(exe)} 执行失败，可能损坏: {exe}\n"
                    except subprocess.TimeoutExpired:
                        error_msg += f"- {os.path.basename(exe)} 执行超时，文件可能不是有效的可执行程序: {exe}\n"
                    except Exception as e:
                        error_msg += f"- {os.path.basename(exe)} 无法运行: {exe}\n  错误: {e}\n"
                if not error_msg:
                    self.status = "ok"
                    text = "OK"
                    color = self._get_status_badge_color()
                else:
                    self.status = "failed"
                    text = "Failed"
                    color = self._get_status_badge_color()
            self.status_label.setLabel(text=text, color=color)
            tmp = cfg.get(cfg.additionalParams).get("SoftwareSettings", {})
            tmp.update({f"{self.name}_status_info": {"text": text, "color": color}})
            cfg.additionalParams.value.update({"SoftwareSettings": tmp})
        if error_msg:
            TeachingTip.create(
                target=self.status_label,
                icon=InfoBarIcon.ERROR,
                title=self.tr("警告"),
                content=self.tr(error_msg),
                isClosable=True,
                tailPosition=TeachingTipTailPosition.BOTTOM,
                duration=3000,
                parent=self
            )

    def _select_path(self, select_file=True):
        if not select_file:
            directory = QFileDialog.getExistingDirectory(
                self,
                "选择文件夹",
                "",
                QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontUseNativeDialog if sys.platform == "darwin" else QFileDialog.Option(0)
            )
            if directory:
                self.path_input.setText(directory)
        else:
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "选择文件",
                "", 
                "所有文件 (*)",
                options=QFileDialog.Option.DontUseNativeDialog if sys.platform == "darwin" else QFileDialog.Option(0)
            )
            if file_path:
                self.path_input.setText(file_path)

    def _update_global_config(self, path: str):
        self.global_config_params_name_map[self.name.lower()].value = path
        # 状态提示信息恢复默认
        text = "未验证"
        self.status = ""
        color = self._get_status_badge_color()
        self.status_label.setLabel(text=text, color=color)
        tmp = cfg.get(cfg.additionalParams).get("SoftwareSettings", {})
        tmp.update({f"{self.name}_status_info": {"text": text, "color": color}})
        cfg.additionalParams.value.update({"SoftwareSettings": tmp})


class Settings(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("Settings")
        self._release_check_worker = None
        self._release_check_controls = None
        
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(12)
        
        self._setup_header(main_layout)
        
        self._setup_content(main_layout)
    
    def _setup_header(self, main_layout: QVBoxLayout):
        header = GradientHeader(parent=self)
        
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(30, 20, 30, 20)
        header_layout.setSpacing(10)
        
        title_label = QLabel(self.tr("⚙️ 常规设置"))
        setFont(title_label, fontSize=24, weight=QFont.Bold)
        title_label.setStyleSheet("""
            QLabel {
                color: white;
            }
        """)
        header_layout.addWidget(title_label)  
        header_layout.addStretch()
        
        main_layout.addWidget(header)
    
    def _setup_content(self, main_layout: QVBoxLayout):
        scroll = ScrollArea()
        
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(12)
        content_layout.setAlignment(Qt.AlignTop)

        general_settings = self._create_general_settings()
        content_layout.addWidget(general_settings)
        
        software_settings = self._create_software_settings()
        content_layout.addWidget(software_settings)

        self.accel_settings = AccelSettingsGroup(parent=self, local_runtime_settings=self.gpu_env_card)
        self.accel_settings.activeVariantChanged.connect(self._on_hardware_variant_changed)
        content_layout.addWidget(self.accel_settings)

        local_ai_settings = self._create_local_ai_settings()
        content_layout.addWidget(local_ai_settings)

        performance_settings = self._create_performance_settings()
        content_layout.addWidget(performance_settings)
        
        scroll.setWidget(content)

        scroll.setWidgetResizable(True)
        scroll.enableTransparentBackground()
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        main_layout.addWidget(scroll)

    def _create_software_settings(self):
        group = CustomGroupBox(title=self.tr("🔌 软件配置"))

        ffmpeg_card = SoftwareCard(
            name="FFmpeg", 
            icon={"gradient": ["#667eea","#764ba2"], "symbol":"🎬"}, 
            description=self.tr("视频处理引擎"), 
            status=""
        )

        def _cuda_dll_paths(cuda_major_version: str, is_windows: bool) -> list[str]:
            cufft_version = "12" if int(cuda_major_version) >= 13 else "11"
            if is_windows:
                return [
                    f"cublasLt64_{cuda_major_version}.dll",
                    f"cublas64_{cuda_major_version}.dll",
                    f"cufft64_{cufft_version}.dll",
                    f"cudart64_{cuda_major_version}.dll",
                ]
            return [
                f"libcublasLt.so.{cuda_major_version}",
                f"libcublas.so.{cuda_major_version}",
                f"libnvrtc.so.{cuda_major_version}",
                "libcurand.so.10",
                f"libcufft.so.{cufft_version}",
                f"libcudart.so.{cuda_major_version}",
            ]

        def _check_cuda_env(card: MultiConfigSoftwareCard):
            cuda_path = card.get_value("cuda")
            is_windows = platform.system().lower() == "windows"
            if not os.path.isdir(cuda_path):
                return False, f"{cuda_path} 不是有效目录"
            try:
                filenames = set(os.listdir(cuda_path))
            except OSError as exc:
                return False, f"无法读取目录 {cuda_path}: {exc}"
            version_prefix = "cublasLt64_" if is_windows else "libcublasLt.so."
            version_suffix = ".dll" if is_windows else ""
            cuda_versions = set()
            for filename in filenames:
                if not filename.startswith(version_prefix) or not filename.endswith(version_suffix):
                    continue
                version = filename[len(version_prefix):]
                if version_suffix:
                    version = version[:-len(version_suffix)]
                if version.isdigit() and int(version) >= 12:
                    cuda_versions.add(version)

            if not cuda_versions:
                return False, f"{cuda_path} 中未找到 CUDA 12 或更高版本的 cuBLAS Lt 库"

            missing_by_version = []
            for cuda_major_version in sorted(cuda_versions, key=int, reverse=True):
                cuda_dll_paths = _cuda_dll_paths(cuda_major_version, is_windows)
                missing = [item for item in cuda_dll_paths if not os.path.isfile(os.path.join(cuda_path, item))]
                if not missing:
                    break
                missing_by_version.append((cuda_major_version, missing))
            else:
                version, missing = missing_by_version[0]
                return False, (f"未找到完整的 CUDA {version} 运行库，缺少：" + "、".join(missing))

            os.makedirs(cfg.softwareInvalidPath, exist_ok=True)
            gpu_config_path = os.path.join(cfg.softwareInvalidPath, "gpu_env_config.json")
            data = {}
            if os.path.exists(gpu_config_path):
                with open(gpu_config_path, "r") as fp:
                    data = json.loads(fp.read())
            data["cuda_path"] = cuda_path
            with open(gpu_config_path, "w") as fp:
                fp.write(json.dumps(data))
            cfg.update_gpu_env()
            return True, ""

        def _check_cudnn_env(card: MultiConfigSoftwareCard):
            cudnn_path = card.get_value("cudnn")
            if platform.system().lower() == "windows":
                cudnn_dll_paths = [
                    "cudnn_engines_runtime_compiled64_9.dll",
                    "cudnn_engines_precompiled64_9.dll",
                    "cudnn_heuristic64_9.dll",
                    "cudnn_ops64_9.dll",
                    "cudnn_adv64_9.dll",
                    "cudnn_graph64_9.dll",
                    "cudnn64_9.dll",
                ]
            else:
                cudnn_dll_paths = ["libcudnn.so.9"]
            for item in cudnn_dll_paths:
                item_path = os.path.join(cudnn_path, item)
                if not os.path.exists(item_path):
                    return False, f"{item_path} 不存在"
            os.makedirs(cfg.softwareInvalidPath, exist_ok=True)
            gpu_config_path = os.path.join(cfg.softwareInvalidPath, "gpu_env_config.json")
            data = {}
            if os.path.exists(gpu_config_path):
                with open(gpu_config_path, "r") as fp:
                    data = json.loads(fp.read())
            data["cudnn_path"] = cudnn_path
            with open(gpu_config_path, "w") as fp:
                fp.write(json.dumps(data))
            cfg.update_gpu_env()
            return True, ""

        gpu_memory_card = MultiConfigSoftwareCard(
            name="GPU",
            icon={"symbol": "🎮", "gradient": ["#06b6d4", "#0284c7"]},
            description="显存预算设置",
            fields=[
                {
                    "key":       "vram",
                    "label":     "显存预算",
                    "type":      "combo",
                    "cfg_item":  cfg.gpuMemoryLimit,
                    "default":   "自动",
                    "options":   ["自动", "8 GB", "12 GB", "16 GB", "24 GB"],
                    "value_map": {"Auto": "自动", "8": "8 GB", "12": "12 GB", "16": "16 GB", "24": "24 GB"},
                    "save_map": {"自动": "Auto", "8 GB": "8", "12 GB": "12", "16 GB": "16", "24 GB": "24"},
                    "hint": "最大显存用于指导算法成功运行，“自动”按检测到的显存设置"
                },
            ],
            parent=self,
        )
        gpu_env_card = MultiConfigSoftwareCard(
            name="GPU",
            icon={"symbol": "🎮", "gradient": ["#06b6d4", "#0284c7"]},
            description="CUDA / cuDNN 路径设置",
            fields=[
                {
                    "key":         "cuda",
                    "label":       "CUDA",
                    "type":        "path",
                    "cfg_item":    cfg.cudaPath,
                    "placeholder": "设置 cuda 安装路径，指定到驱动文件一级目录",
                    "verify": {
                        "label":     "验证",
                        "on_verify": _check_cuda_env,
                    },
                },
                {
                    "key":         "cudnn",
                    "label":       "cuDNN",
                    "type":        "path",
                    "cfg_item":    cfg.cudnnPath,
                    "placeholder": "设置 cudnn 安装路径，指定到驱动文件一级目录",
                    "verify": {
                        "label":     "验证",
                        "on_verify": _check_cudnn_env,
                    },
                },
            ],
            parent=self,
            borderless=True,
            show_header=False,
        )
        self.gpu_env_card = gpu_env_card
        self.software_cards = [ffmpeg_card, gpu_memory_card]
        group.addCard(card=ffmpeg_card)
        group.addCard(card=gpu_memory_card)

        return group
    
    def _create_general_settings(self):
        settings_cards = []
        settings = CustomGroupBox(title=self.tr("⚙️ 通用设置"))
        version_card = CustomCardGroupWidget(title=self.tr("当前版本"), content=self.tr("版本 v{0}").format(VERSION), parent=self)
        update_status_label = QLabel(version_card)
        update_status_label.setStyleSheet("color: #606060;")
        update_status_label.hide()
        version_card.textLayout.addWidget(update_status_label)

        check_update_btn = QPushButton(self.tr("检查更新"))
        check_update_btn.setStyleSheet(self._btn_style(bg="#4f46e5", hover="#4338ca", color="white"))
        setFont(check_update_btn, 12, QFont.Bold)

        github_download_btn = QPushButton(self.tr("GitHub 下载"))
        github_download_btn.setStyleSheet(self._btn_style(bg="#f3f4f6", hover="#d1d5db"))
        setFont(github_download_btn, 12, QFont.Bold)
        github_download_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(GITHUB_RELEASES_URL)))
        github_download_btn.hide()

        quark_download_btn = QPushButton(self.tr("夸克网盘"))
        quark_download_btn.setStyleSheet(self._btn_style(bg="#f3f4f6", hover="#d1d5db"))
        setFont(quark_download_btn, 12, QFont.Bold)
        quark_download_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(QUARK_RELEASES_URL)))
        quark_download_btn.hide()

        check_update_btn.clicked.connect(lambda: self._check_for_updates(update_status_label, check_update_btn, github_download_btn, quark_download_btn))
        version_card.addWidget(check_update_btn)
        version_card.addWidget(github_download_btn)
        version_card.addWidget(quark_download_btn)
        version_card.setSeparatorVisible(True)
        settings_cards.append(version_card)

        self.cache_line_edit = QLineEdit()
        self.cache_line_edit.setText(cfg.get(cfg.cachePath))
        self.cache_line_edit.textChanged.connect(lambda path: cfg.set(cfg.cachePath, path))
        self.cache_line_edit.textChanged.connect(lambda path: get_log_manager().update_log_dir(os.path.join(path, "logs")))
        setFont(self.cache_line_edit, 14)
        self.cache_line_edit.setStyleSheet("""
            QLineEdit {
                padding: 8px 12px;
                border: 1px solid #d1d5db;
                border-radius: 8px;
                background: white;
                color: #333;
            }
            QLineEdit:focus { border: 1px solid #4f46e5; }
        """)
        browse_btn = QPushButton()
        browse_btn.setIcon(FluentIcon.FOLDER_ADD.qicon())
        browse_btn.setStyleSheet(self._btn_style(bg="#f3f4f6", hover="#d1d5db"))
        setFont(browse_btn, 12, QFont.Bold)
        browse_btn.clicked.connect(lambda: self._select_path(self.cache_line_edit))
        cache_location_card = CustomCardGroupWidget(title=self.tr("缓存保存路径"), content=self.tr("设置缓存文件保存位置"), parent=self)
        cache_location_card.addWidget(self.cache_line_edit, stretch=1)
        cache_location_card.addWidget(browse_btn, stretch=0)
        cache_location_card.setSeparatorVisible(True)
        settings_cards.append(cache_location_card)

        theme_combox = ComboBox()
        theme_combox.setText(theme_map[cfg.get(cfg.uiTheme)])
        theme_combox.currentTextChanged.connect(lambda text: cfg.set(cfg.uiTheme, theme_map[text]))
        setFont(theme_combox, 14)
        theme_combox.addItems(["浅色"])
        theme_card = CustomCardGroupWidget(title=self.tr("界面主题"), content=self.tr("选择您喜欢的界面风格"), parent=self)
        theme_card.addWidget(theme_combox, stretch=0)
        theme_card.setSeparatorVisible(True)
        settings_cards.append(theme_card)

        language_combox = ComboBox()
        language_combox.setText(language_map[cfg.language.serialize()])
        language_combox.currentTextChanged.connect(lambda text: cfg.set(cfg.language, language_map[text]))
        setFont(language_combox, 14)
        language_combox.addItems(["简体中文"])
        language_card = CustomCardGroupWidget(title=self.tr("语言设置"), content=self.tr("选择界面显示语言"), parent=self)
        language_card.addWidget(language_combox, stretch=0)
        language_card.setSeparatorVisible(True)
        settings_cards.append(language_card)

        for card in settings_cards:
            settings.addCard(card=card)

        return settings

    def _check_for_updates(
        self,
        status_label: QLabel,
        check_button: QPushButton,
        github_button: QPushButton,
        quark_button: QPushButton,
    ):
        status_label.setText(self.tr("正在检查更新…"))
        status_label.show()
        check_button.setEnabled(False)
        github_button.hide()
        quark_button.hide()

        worker = ReleaseCheckWorker(VERSION)
        self._release_check_controls = (status_label, check_button, github_button, quark_button)
        worker.signals.finished.connect(self._on_release_check_finished)
        self._release_check_worker = worker
        QThreadPool.globalInstance().start(worker)

    @Slot(bool, str, str)
    def _on_release_check_finished(self, has_update: bool, latest_version: str, error: str):
        self._release_check_worker = None
        status_label, check_button, github_button, quark_button = self._release_check_controls
        self._release_check_controls = None
        check_button.setEnabled(True)
        if error:
            logger.error("Failed to check for PowerTools updates: %s", error)
            status_label.setText(self.tr("检查更新失败：{0}").format(error))
            return
        if has_update:
            status_label.setText(self.tr("发现新版本 v{0}，可以下载").format(latest_version))
            github_button.show()
            quark_button.show()
            return
        status_label.setText(self.tr("已经是最新版本"))
    
    def _create_chevron_btn(self, panel: ModelVariantPanel):
        btn = ChevronButton()
        btn.clicked.connect(lambda: self._toggle_chevron(btn, panel))
        return btn

    def _toggle_chevron(self, btn: ChevronButton, panel: ModelVariantPanel):
        panel.toggle_expand()
        btn.set_rotated(panel.is_expanded())

    def _create_local_ai_settings(self):
        self.ai_toggle_switchs: list[ToggleSwitch] = []
        self.ai_capability_panels: dict = {}
        self.ai_update_reminders: dict = {}
        ai_settings_cards = []
        ai_settings = CustomGroupBox(title=self.tr("🤖 本地AI设置"))

        localAIModelDeps_line_edit = QLineEdit()
        localAIModelDeps_line_edit.setText(cfg.get(cfg.localAIModelDeps))
        localAIModelDeps_line_edit.textChanged.connect(lambda path: cfg.set(cfg.localAIModelDeps, path))
        localAIModelDeps_line_edit.textChanged.connect(self._update_toggle_switch_off)
        setFont(localAIModelDeps_line_edit, 14)
        localAIModelDeps_line_edit.setStyleSheet("""
            QLineEdit {
                padding: 8px 12px;
                border: 1px solid #d1d5db;
                border-radius: 8px;
                background: white;
                color: #333;
            }
            QLineEdit:focus { border: 1px solid #4f46e5; }
        """)
        browse_btn = QPushButton()
        browse_btn.setIcon(FluentIcon.FOLDER_ADD.qicon())
        browse_btn.setStyleSheet(self._btn_style(bg="#f3f4f6", hover="#d1d5db"))
        setFont(browse_btn, 12, QFont.Bold)
        browse_btn.clicked.connect(lambda: self._select_path(localAIModelDeps_line_edit))
        model_deps_location_card = CustomCardGroupWidget(title=self.tr("AI模型路径"), content=self.tr("设置本地AI模型保存位置"), parent=self)
        model_deps_location_card.addWidget(localAIModelDeps_line_edit, stretch=1)
        model_deps_location_card.addWidget(browse_btn, stretch=0)
        model_deps_location_card.setSeparatorVisible(True)
        ai_settings_cards.append(model_deps_location_card)

        for capability in AI_CAPABILITIES:
            ai_settings_cards.append(self._create_ai_capability_card(capability))

        for card in ai_settings_cards:
            ai_settings.addCard(card=card)

        return ai_settings

    def _create_ai_capability_card(self, capability: dict) -> CustomCardGroupWidget:
        key = capability["key"]
        cfg_item = getattr(cfg, capability["cfg_attr"])

        switch = ToggleSwitch()
        self.ai_toggle_switchs.append(switch)
        switch.setActive(cfg.get(cfg_item))
        switch.toggled.connect(lambda flag, item=cfg_item: cfg.set(item, flag))
        badge = StatusBadge(text=self.tr("未启用"), color="#eab308", name=key)
        try:
            status_info = cfg.get(cfg.additionalParams)["LocalAISettings"][f"{key}_status_info"]
            badge.setLabel(text=status_info["text"], color=status_info["color"])
        except Exception:
            pass
        panel = ModelVariantPanel(capability=capability, parent=self)
        self.ai_capability_panels[key] = panel

        update_reminder = UpdateReminderBadge(parent=self)
        self.ai_update_reminders[key] = update_reminder

        self._bind_ai_toggle(switch=switch, badge=badge, capability=capability, panel=panel)
        panel.updateRequested.connect(
            lambda switch=switch, badge=badge, capability=capability, panel=panel:
            self._on_update_requested(switch=switch, badge=badge, capability=capability, panel=panel)
        )
        panel.modelDownloadRequested.connect(
            lambda media_type, model_name, switch=switch, badge=badge, capability=capability, panel=panel:
            self._on_model_download_requested(
                switch=switch,
                badge=badge,
                capability=capability,
                panel=panel,
                media_type=media_type,
                model_name=model_name,
            )
        )
        panel.modelStatusChanged.connect(
            lambda available, switch=switch, reminder=update_reminder, panel=panel:
            reminder.set_available((available and switch.isActive()) or panel.has_missing_required_model_files())
        )
        switch.toggled.connect(
            lambda flag, reminder=update_reminder, panel=panel:
            reminder.set_available((flag and panel.has_update()) or panel.has_missing_required_model_files())
        )
        chevron = self._create_chevron_btn(panel)
        update_reminder.clicked.connect(
            lambda btn=chevron, panel=panel: self._toggle_chevron(btn, panel)
        )
        card = CustomCardGroupWidget(
            title=f"{self.tr(capability['title'])}",
            content=self.tr(capability["description"]),
            parent=self
        )
        card.addWidget(update_reminder, stretch=0)
        card.addWidget(badge, stretch=0)
        card.addWidget(switch, stretch=0)
        card.addWidget(chevron, stretch=0)
        card.vBoxLayout.addWidget(panel)
        card.setSeparatorVisible(True)
        # 初始化可更新提醒的可见性
        update_reminder.set_available((switch.isActive() and panel.has_update()) or panel.has_missing_required_model_files())
        return card
    
    def _create_performance_settings(self):
        performance_settings_cards = []
        performance_settings = CustomGroupBox(title=self.tr("🌟 高级设置"))

        log_level_combox = ComboBox()
        current_level = cfg.get(cfg.logLevel)
        setFont(log_level_combox, 14)
        log_level_combox.addItems(["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
        log_level_combox.currentTextChanged.connect(lambda text: cfg.set(cfg.logLevel, text.upper()))
        index = log_level_combox.findText(current_level.upper() if isinstance(current_level, str) else current_level)
        if index >= 0:
            log_level_combox.setCurrentIndex(index)
        log_level_card = CustomCardGroupWidget(title=self.tr("日志级别"), content=self.tr("设置日志记录详细程度"), parent=self)
        log_level_card.addWidget(log_level_combox, stretch=0)
        log_level_card.setSeparatorVisible(True)
        performance_settings_cards.append(log_level_card)

        task_parallel_number_combox = ComboBox()
        current_number = int(cfg.get(cfg.taskParallelNumber))
        setFont(task_parallel_number_combox, 14)
        task_parallel_number_combox.addItems([str(n) for n in [1, 2, 4, 8, 16]])
        task_parallel_number_combox.currentTextChanged.connect(lambda number: cfg.set(cfg.taskParallelNumber, int(number)))
        index = task_parallel_number_combox.findText(str(current_number))
        if index >= 0:
            task_parallel_number_combox.setCurrentIndex(index)
        task_parallel_number_card = CustomCardGroupWidget(title=self.tr("任务并行数"), content=self.tr("设置任务并行执行数量（重启软件生效）"), parent=self)
        task_parallel_number_card.addWidget(task_parallel_number_combox, stretch=0)
        task_parallel_number_card.setSeparatorVisible(True)
        performance_settings_cards.append(task_parallel_number_card)

        cpu_compatibility_combox = ComboBox()
        current_cpu_compatibility = cfg.get(cfg.cpuCompatibilityMode)
        setFont(cpu_compatibility_combox, 14)
        cpu_compatibility_combox.addItems(["Auto", "Enable", "Disable"])
        index = cpu_compatibility_combox.findText(current_cpu_compatibility)
        if index >= 0:
            cpu_compatibility_combox.setCurrentIndex(index)
        cpu_compatibility_combox.currentTextChanged.connect(
            lambda text: cfg.set(cfg.cpuCompatibilityMode, text)
        )
        cpu_compatibility_card = CustomCardGroupWidget(
            title=self.tr("CPU 兼容模式运行"),
            content=self.tr("自动模式将根据处理器支持情况决定是否启用兼容设置"),
            parent=self
        )
        cpu_compatibility_card.addWidget(cpu_compatibility_combox, stretch=0)
        cpu_compatibility_card.setSeparatorVisible(True)
        performance_settings_cards.append(cpu_compatibility_card)

        for card in performance_settings_cards:
            performance_settings.addCard(card=card)

        return performance_settings
    
    def _select_path(self, widget):
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择文件夹",
            "",
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontUseNativeDialog if sys.platform == "darwin" else QFileDialog.Option(0)
        )
        if directory:
            widget.setText(directory)

    def _btn_style(self, bg, hover, color="#374151"):
        return f"""
            QPushButton {{
                padding: 8px 16px;
                background: {bg};
                color: {color};
                border: none;
                border-radius: 8px;
            }}
            QPushButton:hover {{
                background: {hover};
            }}
            QPushButton:pressed {{
                background: {hover};
                padding: 9px 16px;
                margin-top: 1px;
            }}
        """
    
    def _update_toggle_switch_off(self, value):
        for switch in self.ai_toggle_switchs:
            old_active = switch.isActive()
            switch.setActive(False)
            if old_active is False:
                switch.toggled.emit(False)
        for panel in self.ai_capability_panels.values():
            panel.refresh()

    def _bind_ai_toggle(self, switch: ToggleSwitch, badge: StatusBadge, capability: dict, panel: ModelVariantPanel):
        switch.toggled.connect(
            lambda flag, switch=switch, badge=badge, capability=capability, panel=panel:
            self._ai_switch_on_toggle(flag=flag, switch=switch, badge=badge, capability=capability, panel=panel)
        )

    def _ai_switch_on_toggle(self, flag: bool, switch: ToggleSwitch, badge: StatusBadge, capability: dict, panel: ModelVariantPanel):
        if flag:
            self._start_model_init(
                switch=switch,
                badge=badge,
                capability=capability,
                panel=panel,
                busy_text=self.tr("环境初始化中…"),
                dialog_title=self.tr("正在初始化环境..."),
                disable_on_failure=True
            )
        else:
            self._save_badge_status(badge=badge, text=self.tr("未启用"), color="#eab308")
            panel.refresh()

    def _on_update_requested(self, switch: ToggleSwitch, badge: StatusBadge, capability: dict, panel: ModelVariantPanel):
        if not panel.missing_dirs():
            panel.refresh()
            return
        self._start_model_init(
            switch=switch,
            badge=badge,
            capability=capability,
            panel=panel,
            busy_text=self.tr("模型更新中…"),
            dialog_title=self.tr("正在更新模型..."),
            disable_on_failure=False
        )

    def _on_model_download_requested(
        self,
        switch: ToggleSwitch,
        badge: StatusBadge,
        capability: dict,
        panel: ModelVariantPanel,
        media_type: str,
        model_name: str,
    ):
        model_dirs = capability.get("media", {}).get(media_type, {}).get(model_name, [])
        if not model_dirs:
            panel.refresh()
            return
        title = model_presentation(capability["key"], model_name).get("title", model_name)
        missing_files = panel.missing_required_files_for_model(media_type, model_name)
        missing_dirs = missing_model_dirs(cfg.get(cfg.localAIModelDeps), panel.get_variant(), model_dirs)
        model_files = missing_files
        is_single_file_download = bool(model_files) and not missing_dirs
        self._start_model_init(
            switch=switch,
            badge=badge,
            capability=capability,
            panel=panel,
            busy_text=self.tr("模型文件下载中…") if is_single_file_download else self.tr("模型下载中…"),
            dialog_title=self.tr("正在下载模型文件...") if is_single_file_download else self.tr("正在下载模型..."),
            disable_on_failure=False,
            model_dirs=model_dirs,
            model_title=title,
            model_files=model_files,
        )

    def _start_model_init(
            self,
            switch: ToggleSwitch,
            badge: StatusBadge,
            capability: dict,
            panel: ModelVariantPanel,
            busy_text: str,
            dialog_title: str,
            disable_on_failure: bool,
            model_dirs: Optional[list[str]] = None,
            model_title: str = "",
            model_files: Optional[list[str]] = None,
        ):
        model_dirs = list(panel.model_dirs() if model_dirs is None else model_dirs)
        if not model_dirs:
            switch.setActive(False)
            self._save_badge_status(badge=badge, text=self.tr("未选择模型"), color="#ef4444")
            MessageBox(
                title=self.tr("提醒"),
                content=self.tr("请至少勾选一个包含模型目录的模型"),
                parent=self.window()
            ).exec()
            return
        variant = panel.get_variant()
        if model_files is None:
            model_files = missing_model_files(cfg.get(cfg.localAIModelDeps), variant, model_dirs)
        self._save_badge_status(badge=badge, text=busy_text, color="#60a5fa")

        progress_dialog = InitProgressDialog(title=dialog_title, variant=variant, parent=self)
        progress_dialog.disableCloseBtn()
        progress_dialog.show()

        worker = InitWorker(
            task_name=capability["key"],
            variant=variant,
            use_mirror=panel.use_mirror(),
            model_dirs=model_dirs,
            model_files=model_files,
            title=model_title or capability["title"],
            parent=progress_dialog
        )
        worker.signals.progress.connect(progress_dialog.append_log)
        worker.signals.download_progress.connect(progress_dialog.set_download_progress)
        worker.signals.finished.connect(
            lambda ok, msg, switch=switch, badge=badge, progress_dialog=progress_dialog, panel=panel:
            self._on_init_finished(
                ok,
                msg,
                switch,
                badge,
                progress_dialog,
                panel,
                disable_on_failure,
            )
        )
        InternalTaskManager.get_pool().start(worker)

    def _save_badge_status(self, badge: StatusBadge, text: str, color: str):
        badge.setLabel(text=text, color=color)
        tmp = cfg.get(cfg.additionalParams).get("LocalAISettings", {})
        tmp.update({f"{badge.name}_status_info": {"text": text, "color": color}})
        cfg.additionalParams.value.update({"LocalAISettings": tmp})
        cfg.save_config()

    def _on_init_finished(
            self, ok: bool,
            error: str,
            switch: ToggleSwitch, 
            badge: StatusBadge, 
            progress_dialog: InitProgressDialog,
            panel: ModelVariantPanel,
            disable_on_failure: bool = True,
        ):
        if ok:
            for model_panel in self.ai_capability_panels.values():
                model_panel.refresh()
            if switch.isActive():
                self._save_badge_status(badge=badge, text=self.tr("已启用"), color="#22c55e")
            else:
                self._save_badge_status(badge=badge, text=self.tr("未启用"), color="#eab308")
            progress_dialog.accept()
        else:
            if disable_on_failure:
                switch.setActive(False)
                self._save_badge_status(badge=badge, text=self.tr("启用失败"), color="#ef4444")
            else:
                self._save_badge_status(badge=badge, text=self.tr("更新失败"), color="#ef4444")
            panel.refresh()
            progress_dialog.enableCloseBtn()
            progress_dialog.append_log(f"\n❌ 错误信息：{error}")
            progress_dialog.progress.setRange(0, 1)

    def _on_hardware_variant_changed(self, variant: str):
        deps_path = cfg.get(cfg.localAIModelDeps)
        missing = []
        for capability in AI_CAPABILITIES:
            panel = self.ai_capability_panels.get(capability["key"])
            if panel:
                panel.set_variant(variant)
            if not cfg.get(getattr(cfg, capability["cfg_attr"])):
                continue
            lost = missing_model_dirs(
                deps_path,
                variant,
                panel.model_dirs() if panel else capability_dirs(capability["key"]),
            )
            if lost:
                missing.append(f"{capability['title']} ({'、'.join(lost)})")
        if missing:
            content = self.tr("以下已激活的AI能力尚未下载对应的 {variant} 模型：\n\n").format(variant=variant.upper())
            content += "\n".join(f"  • {name}" for name in missing)
            content += self.tr("\n\n请在各能力的模型设置中下载对应硬件版本的模型、否则相关功能将无法正常使用。")
            MessageBox(title=self.tr("模型缺失提醒"), content=content, parent=self.window()).exec()
