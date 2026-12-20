import logging
import os
import shutil
import sys
from PySide6.QtCore import QObject, QProcess, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget,
)
from app.hal import bootstrap as hal_bootstrap
from app.hal.paths import accel_root
from app.hal.service import AccelService
from app.ui.common.config import cfg
from app.ui.library.qfluentwidgets import ComboBox, FluentIcon, InfoBar, InfoBarPosition, MessageBox, setFont
from app.ui.widgets.custom_card_group_widget import CustomCardGroupWidget, CustomGroupBox
from app.ui.widgets.toggle_switch_widget import ToggleSwitch


logger = logging.getLogger("UI.accel")

LOCAL_RUNTIME_PARAM = "accel_local_runtime"


def format_size(size):
    if not size:
        return "大小未知"
    if size >= 1024 ** 3:
        return f"{size / 1024 ** 3:.2f} GB"
    return f"{size / 1024 ** 2:.0f} MB"


def _is_frozen():
    name = os.path.splitext(os.path.basename(sys.executable))[0].lower()
    return getattr(sys, "frozen", False) or not name.startswith("python")


def restart_application(window=None):
    cfg.save_config()
    os.environ.pop(hal_bootstrap.ENV_BACKEND, None)
    os.environ.pop(hal_bootstrap.ENV_PROBE, None)
    program = sys.executable
    args = sys.argv[1:] if _is_frozen() else [os.path.abspath(sys.argv[0])] + sys.argv[1:]
    if not QProcess.startDetached(program, args, os.getcwd()):
        logger.error("Restart failed: could not start a new process")
        return False
    if window is not None:
        window.close()
    QApplication.quit()
    return True


def ask_restart(parent, text):
    box = MessageBox(title="需要重启", content=text + "\n\n是否立即重启软件？", parent=parent)
    box.yesButton.setText("立即重启")
    box.cancelButton.setText("稍后")
    if box.exec():
        restart_application(parent.window() if parent else None)


class _Signals(QObject):
    status = Signal(object)                # dict(hw, catalog, cards, error)
    progress = Signal(str, str, int, int)  # stage, label, done, total
    finished = Signal(bool, str, object)   # ok, message, result


class StatusTask(QRunnable):
    def __init__(self, service, refresh_catalog=False, refresh_hardware=False, gc=False):
        super().__init__()
        self.service = service
        self.refresh_catalog = refresh_catalog
        self.refresh_hardware = refresh_hardware
        self.gc = gc
        self.signals = _Signals()

    def run(self):
        result = {"hw": None, "catalog": None, "cards": [], "error": None, "reprobe": None}
        try:
            if self.gc:
                from app.hal import packages
                packages.gc_components(self.service.layout)
            hw, catalog, cards = self.service.cards(self.refresh_catalog, self.refresh_hardware)
            result.update(hw=hw, catalog=catalog, cards=cards)
            result["reprobe"] = self.service.active_needs_reprobe()
        except Exception as exc:
            logger.exception("Acceleration status refresh failed")
            result["error"] = str(exc)
        self.signals.status.emit(result)


class ActionTask(QRunnable):
    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs
        self.cancelled = False
        self.signals = _Signals()

    def cancel(self):
        self.cancelled = True

    def run(self):
        try:
            result = self.func(*self.args, progress=self._progress, cancel=lambda: self.cancelled, **self.kwargs)
            self.signals.finished.emit(True, "", result)
        except Exception as exc:
            logger.exception("Acceleration action failed")
            self.signals.finished.emit(False, str(exc), None)

    def _progress(self, stage, label, done, total):
        self.signals.progress.emit(stage, label, int(done or 0), int(total or 0))


class _PlainTask(QRunnable):
    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func, self.args, self.kwargs = func, args, kwargs
        self.signals = _Signals()

    def run(self):
        try:
            self.signals.finished.emit(True, "", self.func(*self.args, **self.kwargs))
        except Exception as exc:
            logger.exception("Acceleration action failed")
            self.signals.finished.emit(False, str(exc), None)


class AccelCard(QFrame):
    actionRequested = Signal(str, str)   # card id, action

    def __init__(self, status, current_card, parent=None):
        super().__init__(parent)
        self.status = status
        self.setObjectName("accelCard")
        self.setMinimumWidth(250)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        is_current = status.id == current_card
        border = "#c7d2fe" if is_current else ("#ddd6fe" if status.recommended else "#e5e7eb")
        background = "#fafaff" if is_current else "white"
        self.setStyleSheet(f"""
            QFrame#accelCard {{ background: {background}; border: 1px solid {border}; border-radius: 12px; }}
            QLabel {{ border: none; background: transparent; }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)

        head = QHBoxLayout()
        icon = FluentIcon.DEVELOPER_TOOLS if status.id == "cpu" else FluentIcon.SPEED_HIGH
        icon_label = QLabel()
        icon_label.setObjectName("accelCardIcon")
        icon_label.setFixedSize(36, 36)
        icon_label.setAlignment(Qt.AlignCenter)
        icon_label.setPixmap(icon.qicon().pixmap(20, 20))
        icon_label.setStyleSheet("""
            QLabel#accelCardIcon {
                background: white;
                border: 1px solid #e0e7ff;
                border-radius: 9px;
            }
        """)
        head.addWidget(icon_label)
        title = QLabel(status.name)
        setFont(title, 14, QFont.Bold)
        title.setStyleSheet("color: #111827;")
        head.addWidget(title, 1)
        for text, background, foreground in self._badges(status, is_current):
            badge = QLabel(text)
            setFont(badge, 10, QFont.DemiBold)
            badge.setStyleSheet(
                f"color: {foreground}; background: {background}; "
                "border-radius: 10px; padding: 4px 8px;"
            )
            head.addWidget(badge, 0, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(head)

        desc = QLabel(status.description)
        desc.setWordWrap(True)
        setFont(desc, 12)
        desc.setStyleSheet("color: #6b7280;")
        layout.addWidget(desc)

        meta = []
        if not status.builtin:
            meta.append(format_size(status.size))
            meta.append(f"v{status.installed_version or status.version}")
        if status.channel != "stable":
            meta.append(self.tr("实验"))
        if meta:
            meta_label = QLabel(" · ".join(meta))
            meta_label.setWordWrap(True)
            setFont(meta_label, 11)
            meta_label.setStyleSheet("color: #4b5563;")
            layout.addWidget(meta_label)
        if status.compatible and status.device_name:
            device_label = QLabel(status.device_name)
            setFont(device_label, 10)
            device_label.setStyleSheet("""
                QLabel {
                    color: #475569;
                    background: white;
                    border: 1px solid #e2e8f0;
                    border-radius: 6px;
                    padding: 2px 7px;
                }
            """)
            layout.addWidget(device_label, alignment=Qt.AlignLeft)

        notes = list(status.reasons)
        if status.probe and not status.probe.get("ok"):
            notes.append(f"自检失败：{status.probe.get('error', '未知错误')}")
        elif status.probe and status.probe.get("ok") and status.probe.get("ms"):
            notes.append(f"自检通过（{status.probe['ms']:.0f} ms）")
        if status.update_available:
            notes.append(f"可更新到 v{status.version}")
        if status.local_runtime:
            notes.append("使用本机 CUDA/cuDNN")
        if notes:
            note = QLabel("\n".join(notes))
            note.setWordWrap(True)
            setFont(note, 11)
            failed = (not status.compatible) or (status.probe and not status.probe.get("ok"))
            note.setStyleSheet(f"color: {'#dc2626' if failed else '#059669'};")
            layout.addWidget(note)

        layout.addStretch(1)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        for text, action, primary in self._actions(status, is_current):
            btn = QPushButton(text)
            setFont(btn, 12, QFont.DemiBold)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(_button_style(primary))
            btn.clicked.connect(lambda _=False, a=action: self.actionRequested.emit(status.id, a))
            buttons.addWidget(btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)

    @staticmethod
    def _badges(status, is_current):
        badges = []
        if is_current:
            badges.append(("当前", "#eef2ff", "#4f46e5"))
        if status.recommended:
            badges.append(("推荐", "#f3f0ff", "#7c3aed"))
        if status.builtin:
            badges.append(("内置", "#ecfdf5", "#15803d"))
        elif status.installed:
            if status.probe_ok:
                badges.append(("已安装", "#ecfdf5", "#15803d"))
            else:
                badges.append(("自检失败", "#fef2f2", "#b91c1c"))
        elif not status.compatible:
            badges.append(("不兼容", "#f3f4f6", "#6b7280"))
        elif not status.downloadable:
            badges.append(("未发布", "#fff7ed", "#c2410c"))
        return badges

    @staticmethod
    def _actions(status, is_current):
        actions = []
        if status.builtin:
            if not is_current:
                actions.append(("设为当前", "activate", True))
            return actions
        if not status.installed:
            if status.compatible and status.downloadable:
                actions.append(("下载", "install", True))
            return actions
        if status.update_available and status.compatible and status.downloadable:
            actions.append(("更新", "install", True))
        if status.probe_ok and not is_current and status.compatible:
            actions.append(("设为当前", "activate", not actions))
        actions.append(("重新自检", "reprobe", False))
        actions.append(("卸载", "uninstall", False))
        return actions


def _button_style(primary):
    if primary:
        return """
            QPushButton { padding: 6px 14px; background: #4f46e5; color: white; border: none; border-radius: 8px; }
            QPushButton:hover { background: #4338ca; }
        """
    return """
        QPushButton { padding: 6px 14px; background: #f3f4f6; color: #374151; border: none; border-radius: 8px; }
        QPushButton:hover { background: #e5e7eb; }
    """


class AccelSettingsGroup(CustomGroupBox):
    activeVariantChanged = Signal(str)
    COLUMNS = 3

    def __init__(self, parent=None, local_runtime_settings=None):
        super().__init__(title=self.tr("⚡ 硬件加速"), parent=parent)
        self.service = AccelService()
        self._cards = []
        self._tasks = set()
        self._busy = False
        self._progress_dialog = None
        self._last_active_variant = None
        self.local_runtime_settings = local_runtime_settings
        self.local_runtime_settings_panel = None

        self.hardware_card = CustomCardGroupWidget(title=self.tr("检测到的硬件"), content=self.tr("正在检测…"), parent=self)
        self.hardware_badge = self._add_title_badge(
            self.hardware_card,
            self.tr("● 检测中"),
            background="#f1f5f9",
            foreground="#64748b",
            border="#e2e8f0",
        )
        self.backend_combo = ComboBox()
        setFont(self.backend_combo, 13)
        self.backend_combo.setMinimumWidth(220)
        self.backend_combo.setFixedHeight(36)
        self.backend_combo.currentIndexChanged.connect(self._on_choice_changed)
        refresh_btn = QPushButton()
        refresh_btn.setIcon(FluentIcon.SYNC.qicon())
        refresh_btn.setFixedSize(36, 36)
        refresh_btn.setToolTip(self.tr("刷新硬件与组件目录"))
        refresh_btn.setStyleSheet(_button_style(False))
        refresh_btn.clicked.connect(lambda: self.refresh(refresh_catalog=True, refresh_hardware=True))
        self.hardware_card.addWidget(self.backend_combo, 0)
        self.hardware_card.addWidget(refresh_btn, 0)
        self.hardware_card.setSeparatorVisible(True)
        self.addCard(self.hardware_card)

        self.cards_container = QWidget(self)
        self.cards_layout = QGridLayout(self.cards_container)
        self.cards_layout.setContentsMargins(0, 8, 24, 8)
        self.cards_layout.setHorizontalSpacing(12)
        self.cards_layout.setVerticalSpacing(12)
        self.addCard(self.cards_container)

        local_runtime_card = self._create_local_runtime_card()
        self.addCard(local_runtime_card)
        self._create_local_runtime_settings_panel(local_runtime_card)
        self.addCard(self._create_compile_cache_card())
        self.addCard(self._create_components_dir_card())

        self.refresh(refresh_catalog=True)

    def _add_title_badge(
        self,
        card,
        text,
        background="#f1f5f9",
        foreground="#64748b",
        border="#e2e8f0",
    ):
        card.textLayout.removeWidget(card.titleLabel)
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)
        title_row.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        title_row.addWidget(card.titleLabel)

        badge = QLabel(text)
        setFont(badge, 10, QFont.Medium)
        badge.setStyleSheet(
            f"color: {foreground}; background: {background}; border: 1px solid {border}; "
            "border-radius: 6px; padding: 2px 6px;"
        )
        title_row.addWidget(badge, alignment=Qt.AlignVCenter)
        title_row.addStretch(1)
        card.textLayout.insertLayout(0, title_row)
        card.textLayout.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        return badge

    def _set_hardware_badge(self, text, detected=True):
        if detected:
            foreground, background, border = "#047857", "#ecfdf5", "#a7f3d0"
        else:
            foreground, background, border = "#64748b", "#f1f5f9", "#e2e8f0"
        self.hardware_badge.setText(f"● {text}")
        self.hardware_badge.setStyleSheet(
            f"color: {foreground}; background: {background}; border: 1px solid {border}; "
            "border-radius: 10px; padding: 2px 4px;"
        )

    def _create_local_runtime_card(self):
        card = CustomCardGroupWidget(
            title=self.tr("使用本机 CUDA/cuDNN"),
            content=self.tr("下载加速组件时，跳过 CUDA/cuDNN 运行库"),
            parent=self,
        )
        self._add_title_badge(card, self.tr("仅 NVIDIA 显卡"))
        switch = ToggleSwitch()
        switch.setActive(bool(cfg.get(cfg.additionalParams).get(LOCAL_RUNTIME_PARAM, False)))
        self.local_runtime_switch = switch
        switch.toggled.connect(self._on_local_runtime_toggled)
        card.addWidget(switch, 0)
        card.setSeparatorVisible(True)
        return card

    def _create_local_runtime_settings_panel(self, card):
        if self.local_runtime_settings is None:
            return

        self.local_runtime_settings_panel = QWidget(card)
        self.local_runtime_settings_panel.setObjectName("localRuntimeSettingsPanel")
        self.local_runtime_settings_panel.setStyleSheet(
            "QWidget#localRuntimeSettingsPanel { "
            "background: transparent; border: none; border-left: 2px solid #e2e8f0; }"
        )
        layout = QVBoxLayout(self.local_runtime_settings_panel)
        layout.setContentsMargins(16, 12, 24, 16)
        layout.setSpacing(12)
        layout.addWidget(self.local_runtime_settings)
        self.local_runtime_settings_panel.setVisible(self.local_runtime_switch.isActive())
        card.vBoxLayout.addWidget(self.local_runtime_settings_panel)
        card.setSeparatorVisible(False)

    def _create_compile_cache_card(self):
        card = CustomCardGroupWidget(
            title=self.tr("编译缓存"),
            content=self.tr("条件满足时，使用磁盘缓存临时数据以加快模型加载；打开请预留足够的磁盘空间。"),
            parent=self,
        )
        self._add_title_badge(card, self.tr("重启生效"))
        switch = ToggleSwitch()
        switch.setActive(bool(cfg.get(cfg.accelCompileCache)))
        switch.toggled.connect(self._on_compile_cache_toggled)
        card.addWidget(switch, 0)
        clear_cache_btn = QPushButton(self.tr("清除缓存"))
        setFont(clear_cache_btn, 11, QFont.DemiBold)
        clear_cache_btn.setCursor(Qt.PointingHandCursor)
        clear_cache_btn.setStyleSheet("""
            QPushButton {
                padding: 0 8px;
                background: #eef2ff;
                color: #4f46e5;
                border: 1px solid #c7d2fe;
                border-radius: 8px;
            }
            QPushButton:hover {
                background: #e0e7ff;
                border-color: #a5b4fc;
            }
            QPushButton:pressed {
                background: #c7d2fe;
            }
        """)
        clear_cache_btn.setToolTip(self.tr("删除模型编译缓存"))
        clear_cache_btn.clicked.connect(self._clear_compile_cache)
        card.textLayout.removeWidget(card.contentLabel)
        content_layout = QHBoxLayout()
        content_layout.setSpacing(12)
        content_layout.addWidget(card.contentLabel, 1)
        content_layout.addWidget(clear_cache_btn, 0, Qt.AlignVCenter)
        card.textLayout.addLayout(content_layout)
        card.setSeparatorVisible(True)
        return card

    def _create_components_dir_card(self):
        card = CustomCardGroupWidget(title=self.tr("加速组件目录"), content=self.tr("默认位于 AI 模型路径下的 accel 目录"), parent=self)
        self._add_title_badge(card, self.tr("重启生效"))
        self.dir_edit = QLineEdit()
        self.dir_edit.setText(cfg.get(cfg.accelComponentsPath))
        self.dir_edit.setCursorPosition(0)
        self.dir_edit.textChanged.connect(self.dir_edit.setToolTip)
        self.dir_edit.setToolTip(self.dir_edit.text())
        self.dir_edit.setPlaceholderText(os.path.join(cfg.get(cfg.localAIModelDeps), "accel"))
        setFont(self.dir_edit, 12)
        self.dir_edit.setFixedHeight(36)
        self.dir_edit.setMinimumWidth(0)
        self.dir_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.dir_edit.setStyleSheet("""
            QLineEdit { padding: 4px 10px; border: 1px solid #e2e8f0; border-radius: 8px; background: #f8fafc; color: #475569; }
            QLineEdit:focus { background: white; border: 1px solid #4f46e5; }
        """)
        self.dir_edit.editingFinished.connect(self._on_dir_changed)
        browse = QPushButton()
        browse.setIcon(FluentIcon.FOLDER.qicon())
        browse.setFixedSize(36, 36)
        browse.setStyleSheet("""
            QPushButton { background: #f1f5f9; color: #64748b; border: 1px solid #e2e8f0; border-radius: 8px; padding: 4px; }
            QPushButton:hover { background: #e2e8f0; color: #334155; }
            QPushButton:pressed { background: #cbd5e1; border-color: #cbd5e1; }
        """)
        browse.clicked.connect(self._browse_dir)
        import_btn = QPushButton(self.tr("导入离线包"))
        import_btn.setIcon(FluentIcon.ZIP_FOLDER.qicon())
        setFont(import_btn, 12)
        import_btn.setFixedHeight(36)
        import_btn.setStyleSheet("""
            QPushButton { padding: 6px 12px; background: #f1f5f9; color: #334155; border: 1px solid #e2e8f0; border-radius: 8px; }
            QPushButton:hover { background: #e2e8f0; }
            QPushButton:pressed { background: #cbd5e1; border-color: #cbd5e1; }
        """)
        import_btn.clicked.connect(self._import_bundle)
        card.addWidget(self.dir_edit, 1)
        card.addWidget(browse, 0)
        card.addWidget(import_btn, 0)
        return card

    def _start(self, task):
        self._tasks.add(task)
        QThreadPool.globalInstance().start(task)

    def refresh(self, refresh_catalog=False, refresh_hardware=False):
        task = StatusTask(self.service, refresh_catalog, refresh_hardware)
        task.signals.status.connect(lambda result, t=task: self._on_status(result, t))
        self._start(task)

    def _current_card(self):
        info = hal_bootstrap.bootstrap_info()
        return info.card if info.get("record") else "cpu"

    def active_variant(self):
        return "cpu" if self._current_card() == "cpu" else "gpu"

    def _on_status(self, result, task):
        self._tasks.discard(task)
        if result.get("error"):
            self._set_hardware_badge(self.tr("状态未知"), detected=False)
            self.hardware_card.setContent(self.tr(f"读取硬件加速信息失败：{result['error']}"))
            return
        hw = result["hw"]
        gpu = hw.primary_gpu()
        if gpu:
            label = "Apple GPU" if "Apple" in gpu.name else "GPU"
        else:
            label = "CPU"
        self._set_hardware_badge(self.tr(label))
        self.hardware_card.setContent(self.tr("选择用于模型推理的首选计算后端"))
        self._cards = result["cards"]
        self._render_cards()
        self._render_choices()
        variant = self.active_variant()
        if variant != self._last_active_variant:
            self._last_active_variant = variant
            self.activeVariantChanged.emit(variant)

    def _render_cards(self):
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        current = self._current_card()
        ordered = sorted(self._cards, key=lambda c: (not c.compatible, not c.recommended, c.builtin, -c.score))
        for i, status in enumerate(ordered):
            card = AccelCard(status, current, self.cards_container)
            card.actionRequested.connect(self._on_action)
            self.cards_layout.addWidget(card, i // self.COLUMNS, i % self.COLUMNS)
        self.cards_container.adjustSize()

    def _render_choices(self):
        self.backend_combo.blockSignals(True)
        self.backend_combo.clear()
        choices = [("auto", "自动（推荐）"), ("cpu", "CPU")]
        for status in self._cards:
            if not status.builtin and status.installed and status.probe_ok:
                choices.append((status.id, status.name))
        for value, text in choices:
            self.backend_combo.addItem(text, userData=value)
        current = cfg.get(cfg.accelBackend) or "auto"
        index = next((i for i, (v, _t) in enumerate(choices) if v == current), 0)
        self.backend_combo.setCurrentIndex(index)
        self.backend_combo.blockSignals(False)

    def _status(self, card_id):
        return next((c for c in self._cards if c.id == card_id), None)

    def _on_action(self, card_id, action):
        if self._busy:
            return
        status = self._status(card_id)
        if status is None:
            return
        if action == "install":
            self._install(status)
        elif action == "activate":
            self._activate(status)
        elif action == "uninstall":
            self._uninstall(status)
        elif action == "reprobe":
            self._reprobe(status)

    def _install(self, status):
        local_runtime = bool(cfg.get(cfg.additionalParams).get(LOCAL_RUNTIME_PARAM, False)) and status.supports_local_runtime
        text = self.tr(f"将下载 {status.name}（约 {format_size(status.size)}）并在完成后自检。")
        if local_runtime:
            text += self.tr("\n已开启“使用本机 CUDA/cuDNN”，不会下载 CUDA/cuDNN 运行库。")
        if not MessageBox(title=self.tr("下载加速组件"), content=text, parent=self.window()).exec():
            return
        self._run_with_progress(self.tr(f"正在安装 {status.name}"), self.service.install, status.id, local_runtime=local_runtime)

    def _import_bundle(self):
        path, _ = QFileDialog.getOpenFileName(self, self.tr("选择离线加速组件包"), "", self.tr("Zip (*.zip)"))
        if path:
            self._run_with_progress(self.tr("正在导入离线包"), self.service.import_bundle, path)

    def _run_with_progress(self, title, func, *args, **kwargs):
        from app.ui.view.settings import InitProgressDialog

        self._busy = True
        dialog = InitProgressDialog(title=title, variant="gpu", parent=self.window())
        dialog.disableCloseBtn()
        dialog.append_log(title + "…")
        dialog.show()
        self._progress_dialog = dialog
        task = ActionTask(func, *args, **kwargs)
        task.signals.progress.connect(self._on_progress)
        task.signals.finished.connect(lambda ok, msg, result, t=task: self._on_install_finished(ok, msg, result, t))
        self._start(task)

    def _on_progress(self, stage, label, done, total):
        dialog = self._progress_dialog
        if dialog is None:
            return
        if stage == "download":
            dialog.set_download_progress(label, done, total, "B")
        elif stage == "component":
            dialog.append_log(f"📦 {label}")
        elif stage == "verify":
            dialog.append_log(f"🔍 校验 {label}")
        elif stage == "extract":
            dialog.append_log(f"🗂️ 解压 {label}")
        elif stage == "probe":
            dialog.set_download_progress(label, 0, 0, "")
            dialog.append_log("🧪 正在自检（建立推理会话并与 CPU 结果比对）…")

    def _on_install_finished(self, ok, message, result, task):
        self._tasks.discard(task)
        self._busy = False
        dialog = self._progress_dialog
        self._progress_dialog = None
        if dialog is not None:
            dialog.enableCloseBtn()
            dialog.progress.setRange(0, 1)
            dialog.progress.setValue(1)
        if not ok:
            if dialog is not None:
                dialog.append_log(f"\n❌ 安装失败：{message}")
            self.refresh()
            return
        record, probe = result
        if probe.get("ok"):
            if dialog is not None:
                dialog.append_log(f"\n✅ 自检通过：{probe.get('device', '')}，{probe.get('ms', 0):.0f} ms")
                dialog.close()
            self.refresh()
            state = self.service.state()
            if (state.get("active") or {}).get("card") == record["card"] and self._current_card() != record["card"]:
                ask_restart(self, f"{record['card']} 已安装并通过自检，重启后生效。")
        else:
            if dialog is not None:
                dialog.append_log(f"\n❌ 自检失败：{probe.get('error')}\n组件已安装但不会启用，可稍后重新自检或卸载。")
            self.refresh()

    def _activate(self, status):
        def done(ok, message, _result):
            if not ok:
                MessageBox(title="无法启用", content=message, parent=self.window()).exec()
                return
            cfg.set(cfg.accelBackend, "auto")
            cfg.save_config()
            self.refresh()
            self.activeVariantChanged.emit("cpu" if status.builtin else "gpu")
            if self._current_card() != status.id:
                ask_restart(self, f"已切换为 {status.name}，重启后生效。")

        task = _PlainTask(self.service.set_active, status.id)
        task.signals.finished.connect(lambda ok, msg, res, t=task: (self._tasks.discard(t), done(ok, msg, res)))
        self._start(task)

    def _uninstall(self, status):
        text = self.tr(f"确定卸载 {status.name}？")
        if status.id == self._current_card():
            text += "\n该组件正在使用中，卸载后重启将改用 CPU，部分文件会在重启后清理。"
        if not MessageBox(title="卸载加速组件", content=text, parent=self.window()).exec():
            return
        task = _PlainTask(self.service.uninstall, status.id)
        task.signals.finished.connect(lambda ok, msg, res, t=task: (self._tasks.discard(t), self.refresh()))
        self._start(task)

    def _reprobe(self, status):
        self._busy = True
        from app.ui.view.settings import InitProgressDialog

        dialog = InitProgressDialog(
            title=self.tr("硬件加速自检"),
            variant="gpu",
            parent=self.window(),
            header_text=self.tr(f"正在自检 {status.name}，请稍候…"),
        )
        dialog.disableCloseBtn()
        dialog.append_log(self.tr("正在建立推理会话并与 CPU 结果比对…"))
        dialog.show()
        self._progress_dialog = dialog
        task = _PlainTask(self.service.reprobe, status.id)

        def done(ok, message, result):
            self._tasks.discard(task)
            self._busy = False
            progress_dialog = self._progress_dialog
            self._progress_dialog = None
            if progress_dialog is not None:
                progress_dialog.enableCloseBtn()
                progress_dialog.close()
            if not ok:
                MessageBox(title="自检失败", content=message, parent=self.window()).exec()
            elif not result.get("ok"):
                MessageBox(title="自检失败", content=str(result.get("error")), parent=self.window()).exec()
            else:
                InfoBar.success("自检通过", f"{result.get('device', '')} · {result.get('ms', 0):.0f} ms",
                                duration=3000, position=InfoBarPosition.TOP, parent=self.window())
            self.refresh()

        task.signals.finished.connect(done)
        self._start(task)

    def _on_choice_changed(self, index):
        value = self.backend_combo.itemData(index) or "auto"
        if value == (cfg.get(cfg.accelBackend) or "auto"):
            return
        cfg.set(cfg.accelBackend, value)
        cfg.save_config()
        if value != "auto":
            self.activeVariantChanged.emit("cpu" if value == "cpu" else "gpu")
        ask_restart(self, self.tr("硬件加速方式已修改，重启后生效。"))

    def _on_local_runtime_toggled(self, flag):
        if self.local_runtime_settings_panel is not None:
            self.local_runtime_settings_panel.setVisible(bool(flag))
        params = cfg.get(cfg.additionalParams)
        params[LOCAL_RUNTIME_PARAM] = bool(flag)
        cfg.additionalParams.value = params
        cfg.save_config()

    def _on_compile_cache_toggled(self, flag):
        cfg.set(cfg.accelCompileCache, bool(flag))
        cfg.save_config()
        if flag:
            InfoBar.warning(
                self.tr("已开启编译缓存"), 
                self.tr("编译结果会写入加速组件目录，重启后生效"), 
                duration=4000, 
                position=InfoBarPosition.TOP, 
                parent=self.window()
            )

    def _clear_compile_cache(self):
        cache_path = os.path.join(self.service.layout.cache_dir, "openvino")
        if not os.path.lexists(cache_path):
            InfoBar.success(
                self.tr("编译缓存"),
                self.tr("当前没有可清除的缓存"),
                duration=3000,
                position=InfoBarPosition.TOP,
                parent=self.window(),
            )
            return
        box = MessageBox(
            title=self.tr("清除编译缓存"),
            content=self.tr("确定清除模型编译缓存吗？下次启动时需要重新编译模型。"),
            parent=self.window(),
        )
        if not box.exec():
            return
        from app.ui.view.settings import InitProgressDialog
        dialog = InitProgressDialog(
            title=self.tr("清除编译缓存"),
            variant="gpu",
            parent=self.window(),
            header_text=self.tr("清除编译缓存"),
        )
        dialog.disableCloseBtn()
        dialog.append_log(self.tr("正在删除模型编译缓存…"))
        dialog.show()
        self._progress_dialog = dialog
        task = _PlainTask(self._remove_compile_cache, cache_path)
        task.signals.finished.connect(lambda ok, message, _result, t=task: self._on_compile_cache_cleared(ok, message, t))
        self._start(task)

    @staticmethod
    def _remove_compile_cache(cache_path):
        if not os.path.lexists(cache_path):
            return
        try:
            shutil.rmtree(cache_path)
        except PermissionError as exc:
            raise PermissionError(f"缓存路径: {cache_path}\n权限不足，无法删除编译缓存目录。请增加缓存目录的写权限或手动删除编译缓存目录。") from exc

    def _on_compile_cache_cleared(self, ok, message, task):
        self._tasks.discard(task)
        dialog = self._progress_dialog
        self._progress_dialog = None
        if dialog is None:
            return

        dialog.progress.setRange(0, 1)
        dialog.progress.setValue(1)
        dialog.enableCloseBtn()
        if ok:
            dialog.append_log(self.tr("✅ 编译缓存已清除"))
            dialog.append_log(self.tr("下次启动时将重新编译模型"))
        else:
            logger.error("Failed to clear model compile cache: %s", message)
            error_message = str(message)
            if "权限不足，无法删除编译缓存目录。" in error_message:
                dialog.append_log(self.tr("❌ 清除编译缓存失败"))
                dialog.append_log(error_message)
            else:
                dialog.append_log(self.tr("❌ 清除编译缓存失败"))
                dialog.append_log(error_message)

    def _browse_dir(self):
        directory = QFileDialog.getExistingDirectory(self, self.tr("选择加速组件目录"), self.dir_edit.text() or accel_root())
        if directory:
            self.dir_edit.setText(directory)
            self.dir_edit.setCursorPosition(0)
            self._on_dir_changed()

    def _on_dir_changed(self):
        path = self.dir_edit.text().strip()
        if path == (cfg.get(cfg.accelComponentsPath) or ""):
            return
        cfg.set(cfg.accelComponentsPath, path)
        cfg.save_config()
        ask_restart(self, self.tr("加速组件目录已修改，已安装的组件需要在新目录中重新下载或导入。"))


class AccelStartupChecker(QObject):
    openSettingsRequested = Signal()

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.service = AccelService()
        self._task = None

    def start(self, delay_ms=4000):
        QTimer.singleShot(delay_ms, self._run)

    def _run(self):
        self._task = StatusTask(self.service, refresh_catalog=True, gc=True)
        self._task.signals.status.connect(self._on_status)
        QThreadPool.globalInstance().start(self._task)

    def _on_status(self, result):
        if result.get("error"):
            return
        info = hal_bootstrap.bootstrap_info()
        reason = str(info.get("reason", ""))
        if result.get("reprobe"):
            record = result["reprobe"]
            self._reprobe(record)
            return
        if not info.get("record") and ":" in reason and "self-test" in reason:
            InfoBar.warning(self.tr("硬件加速未启用"), reason, duration=6000, position=InfoBarPosition.TOP, parent=self.window)
        self._suggest(result["cards"])

    def _reprobe(self, record):
        task = _PlainTask(self.service.reprobe, record["card"], record["version"])

        def done(ok, _msg, probe):
            if ok and probe and probe.get("ok"):
                ask_restart(self.window, self.tr("检测到显卡或驱动有变化，加速组件已重新通过自检，重启后启用 GPU 加速。"))
            else:
                error = (probe or {}).get("error", _msg)
                InfoBar.warning(self.tr("加速组件自检失败"), f"已改用 CPU：{error}", duration=8000, position=InfoBarPosition.TOP, parent=self.window)

        task.signals.finished.connect(done)
        self._reprobe_task = task
        QThreadPool.globalInstance().start(task)

    def _suggest(self, cards):
        if (cfg.get(cfg.accelBackend) or "auto") == "cpu":
            return
        state = self.service.state()
        best = next((c for c in cards if c.recommended), None)
        if best is None or best.builtin or best.installed or not best.downloadable:
            return
        if best.id in state.get("dismissed", []):
            return
        box = MessageBox(
            title=self.tr("可用的硬件加速"),
            content=self.tr(f"检测到 {best.device_name}，可下载“{best.name}”加速组件（约 {format_size(best.size)}），处理速度通常可提升数倍。\n\n是否前往设置页面下载？"),
            parent=self.window,
        )
        box.yesButton.setText(self.tr("前往设置"))
        box.cancelButton.setText(self.tr("不再提示"))
        if box.exec():
            self.openSettingsRequested.emit()
        else:
            self.service.dismiss(best.id)
