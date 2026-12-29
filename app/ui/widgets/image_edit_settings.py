import os
import sys
from PySide6.QtCore import QRegularExpression, QSize, Qt, Signal, QTimer, QPropertyAnimation, QEasingCurve, QPoint, QEvent
from PySide6.QtGui import QColor, QCursor, QFont, QPixmap, QRegularExpressionValidator, QPainter
from PySide6.QtWidgets import (
    QAbstractScrollArea, QFileDialog, QButtonGroup, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, 
    QPushButton, QStackedWidget, QTextEdit, QVBoxLayout, QWidget, QGraphicsDropShadowEffect
)
from app.ui.common.event_bus import global_event_bus
from app.ui.common.task_params import LayeredTaskParams
from app.ui.library.qfluentwidgets import FluentIcon, setFont
from app.ui.widgets.reference_image_editor import ReferenceImageEditorDialog
from app.ui.widgets.image_preview_widget import ScrollBar
from app.ui.widgets.toggle_switch_widget import ToggleSwitch
from app.ui.widgets.outpaint_settings import OutpaintSettingsPanel


def _card_colors():
    return {
        "card": "#f8f9fa",
        "sub": "#f8f9fa",
        "elevated": "#f8f9fa",
        "border": "rgba(15, 23, 42, 0.08)",
        "strong_border": "rgba(15, 23, 42, 0.13)",
        "primary": "#0f172a",
        "secondary": "#475569",
        "muted": "#94a3b8",
        "accent": "#0067c0",
        "accent_hover": "#005a9e",
        "tint": "#eff6ff",
        "drop": "#f8f9fa",
    }


class SettingsSection(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.content_layout = QVBoxLayout(self)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(8)


class SectionHeading(QWidget):
    def __init__(self, icon: str, title: str, description: str = "", parent=None):
        super().__init__(parent)
        colors = _card_colors()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)

        icon_label = QLabel(icon, self)
        icon_label.setFixedSize(28, 28)
        icon_label.setAlignment(Qt.AlignCenter)
        icon_label.setStyleSheet("background: %(tint)s; color: %(accent)s; border-radius: 9px; font-size: 15px;" % colors)
        layout.addWidget(icon_label, 0, Qt.AlignTop)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)
        title_label = QLabel(title, self)
        setFont(title_label, 13, QFont.DemiBold)
        title_label.setStyleSheet("color: %s; background: transparent;" % colors["primary"])
        text_layout.addWidget(title_label)
        if description:
            description_label = QLabel(description, self)
            description_label.setWordWrap(True)
            setFont(description_label, 10)
            description_label.setStyleSheet("color: %s; background: transparent;" % colors["muted"])
            text_layout.addWidget(description_label)
        layout.addLayout(text_layout, 1)


class _ElidedTextLabel(QLabel):
    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self._full_text = text
        self.setWordWrap(False)
        self.setMinimumWidth(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self.fontMetrics().elidedText(self._full_text, Qt.ElideRight, self.contentsRect().width()))


class _CheckerIcon(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(12, 12)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor("#93c5fd"))
        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setBrush(QColor("#93c5fd"))
        painter.setPen(Qt.NoPen)
        for row in range(2):
            for col in range(2):
                x = col * 6
                y = row * 6
                painter.fillRect(x, y, 3, 3, QColor("#93c5fd"))
                painter.fillRect(x + 3, y + 3, 3, 3, QColor("#93c5fd"))
        painter.setPen(QColor("#93c5fd"))
        painter.drawRect(0, 0, 11, 11)
        painter.end()


class _AlphaTemplatePopover(QWidget):
    def __init__(self, insert_callback, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(336, 268)
        self.insert_callback = insert_callback

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(25)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(15, 23, 42, 38))

        panel = QFrame(self)
        panel.setGeometry(0, 0, 336, 268)
        panel.setStyleSheet("""
            QFrame {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
            }
            QLabel { border: none; background: transparent; }
        """)
        panel.setGraphicsEffect(shadow)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(6)
        title = QLabel(self.tr("透明背景 / Alpha通道提示词规范"), panel)
        setFont(title, 13, QFont.DemiBold)
        title.setStyleSheet("color: #0f172a; background: transparent;")
        title_row.addWidget(title)
        tag = QLabel("RGBA", panel)
        tag.setFixedHeight(17)
        setFont(tag, 10, QFont.DemiBold)
        tag.setStyleSheet("color: #2563eb; background: #eff6ff; border-radius: 4px; padding: 0px 5px;")
        title_row.addWidget(tag)
        title_row.addStretch(1)
        layout.addLayout(title_row)

        desc = QLabel(self.tr("生成带透明通道（免抠图）图像时，需使用以下固定首尾句式包裹主体描述，点击右侧按钮可直接填入并替换占位符："), panel)
        desc.setWordWrap(True)
        setFont(desc, 12)
        desc.setStyleSheet("color: #64748b; background: transparent; line-height: 1.5;")
        layout.addWidget(desc)

        layout.addWidget(self._template_card(panel, "🇨🇳 中文模版",
            "这是一张带有透明度的RGBA格式图像，",
            "<图片描述>",
            "。该图像具有alpha通道，背景是透明的。",
            "zh"))
        layout.addWidget(self._template_card(panel, "🇺🇸 英文模版 (推荐)",
            "This is an RGBA image with transparency. ",
            "<your description>",
            ". The image has alpha channel and the background is transparent.",
            "en"))

        self._opacity_animation = QPropertyAnimation(self, b"windowOpacity", self)
        self._opacity_animation.setDuration(200)
        self._opacity_animation.setEasingCurve(QEasingCurve.OutCubic)

    def enterEvent(self, event):
        super().enterEvent(event)
        callback = getattr(self, "enter_callback", None)
        if callback:
            callback()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        callback = getattr(self, "leave_callback", None)
        if callback:
            callback()

    def _template_card(self, parent, lang, prefix, placeholder, suffix, lang_code):
        card = QFrame(parent)
        card.setFixedHeight(82)
        card.setStyleSheet("""
            QFrame { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; }
            QFrame:hover { border-color: #93c5fd; }
            QLabel { border: none; background: transparent; }
        """)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(10, 8, 10, 8)
        card_layout.setSpacing(6)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        lang_label = QLabel(lang, card)
        setFont(lang_label, 11, QFont.DemiBold)
        lang_label.setStyleSheet("color: #475569;")
        top.addWidget(lang_label)
        top.addStretch(1)
        use_button = QPushButton(self.tr("一键填入"), card)
        use_button.setCursor(Qt.PointingHandCursor)
        use_button.setFixedHeight(21)
        setFont(use_button, 11, QFont.Medium)
        use_button.setStyleSheet("""
            QPushButton { color: #3b82f6; background: #ffffff; border: 1px solid #bfdbfe; border-radius: 4px; padding: 2px 8px; }
            QPushButton:hover { background: #3b82f6; color: #ffffff; border-color: #3b82f6; }
        """)
        use_button.clicked.connect(lambda checked=False, code=lang_code: self.insert_callback(code))
        top.addWidget(use_button)
        card_layout.addLayout(top)

        text = QLabel(card)
        text.setTextFormat(Qt.RichText)
        text.setWordWrap(True)
        setFont(text, 11)
        text.setStyleSheet("color: #334155; background: transparent;")
        text.setText(
            prefix 
            + '<span style="color:#2563eb;background:#dbeafe;padding:0 3px;border-radius:3px;font-weight:500">' 
            + placeholder + '</span>' + suffix
        )
        card_layout.addWidget(text)
        return card


class PromptEditorCard(SettingsSection):
    demo_toggled = Signal(bool)

    def __init__(
        self,
        params: LayeredTaskParams,
        parent=None,
        prompt_path: str = "task.prompt",
        max_characters: int = 3000,
        placeholder: str = "描述你希望如何编辑图片，可使用自然语言说明主体、风格与细节。",
    ):
        super().__init__(parent)
        self.params = params
        self.prompt_path = prompt_path
        self.max_characters = max_characters

        heading_row = QHBoxLayout()
        heading_row.setContentsMargins(0, 0, 0, 0)
        heading_row.setSpacing(4)
        heading_row.addWidget(SectionHeading("✎", "编辑提示词", parent=self), 1)

        self._alpha_wrapper = QWidget(self)
        self._alpha_wrapper.setFixedSize(80, 26)
        self._alpha_wrapper.setMouseTracking(True)
        self.alpha_button = QPushButton(self._alpha_wrapper)
        self.alpha_button.setText(self.tr("透明模板"))
        self.alpha_button.setToolTip(self.tr("查看透明通道提示词规范"))
        self.alpha_button.setCursor(Qt.PointingHandCursor)
        self.alpha_button.setFixedSize(80, 26)
        self.alpha_button.setStyleSheet("""
            QPushButton {
                color: #2563eb;
                background: #eff6ff;
                border: 1px solid #bfdbfe;
                border-radius: 6px;
                text-align: left;
                padding-left: 20px;
            }
            QPushButton:hover {
                background: #dbeafe;
                border-color: #bfdbfe;
            }
        """)
        self.alpha_checker = _CheckerIcon(self.alpha_button)
        self.alpha_checker.move(7, 7)
        self.alpha_checker.setAttribute(Qt.WA_TransparentForMouseEvents)

        self.alpha_button.clicked.connect(self._toggle_alpha_template)
        self._alpha_wrapper.installEventFilter(self)
        self._alpha_wrapper.hide()

        self._alpha_popover = _AlphaTemplatePopover(self._apply_alpha_template, self)
        self._alpha_popover_enter_timer = QTimer(self)
        self._alpha_popover_enter_timer.setSingleShot(True)
        self._alpha_popover_enter_timer.timeout.connect(self._hide_alpha_popover_if_mouse_outside)
        self._alpha_popover.enter_callback = self._alpha_popover_enter_timer.stop
        self._alpha_popover.leave_callback = self._alpha_popover_leave

        heading_row.addWidget(self._alpha_wrapper, 0, Qt.AlignTop)

        self._template_toast = QLabel(self.tr("已填入透明通道模板，请直接输入主体描述"), self)
        self._template_toast.setFixedHeight(30)
        setFont(self._template_toast, 12)
        self._template_toast.setAlignment(Qt.AlignCenter)
        self._template_toast.setStyleSheet("color: #ffffff; background: #1e293b; border-radius: 6px; padding: 7px 14px;")
        self._template_toast.adjustSize()
        self._template_toast.hide()
        self._template_toast.raise_()
        self._template_toast_timer = QTimer(self)
        self._template_toast_timer.setSingleShot(True)
        self._template_toast_timer.timeout.connect(self._template_toast.hide)

        self._demo_visible = False
        self.demo_button = QPushButton("✨ 试试示例", self)
        self.demo_button.setFixedHeight(26)
        self.demo_button.setCursor(Qt.PointingHandCursor)
        self.demo_button.setProperty("demoActive", False)
        self.demo_button.setStyleSheet(self._demo_button_style())
        self.demo_button.clicked.connect(self._toggle_demo)
        heading_row.addWidget(self.demo_button, 0, Qt.AlignTop)

        colors = _card_colors()
        self.prompt_edit = QTextEdit(self)
        self.prompt_edit.setPlaceholderText(placeholder)
        self.prompt_edit.setPlainText(params.get_param(prompt_path))
        self.prompt_edit.setMinimumHeight(98)
        self.prompt_edit.setMaximumHeight(132)
        _v_scroll = ScrollBar(Qt.Vertical, self)
        _h_scroll = ScrollBar(Qt.Horizontal, self)
        self.prompt_edit.setVerticalScrollBar(_v_scroll)
        self.prompt_edit.setHorizontalScrollBar(_h_scroll)
        setFont(self.prompt_edit, 12)
        self.prompt_edit.setStyleSheet("""
            QTextEdit {
                color: %(primary)s;
                background: %(elevated)s;
                border: 1px solid %(strong_border)s;
                border-radius: 11px;
                padding: 10px;
                selection-background-color: %(accent)s;
            }
            QTextEdit:focus {
                border: 1px solid %(accent)s;
            }
        """ % colors)
        self.prompt_edit.textChanged.connect(self._on_prompt_changed)

        self.clear_button = QPushButton("清空", self)
        self.clear_button.setFixedHeight(26)
        self.clear_button.setCursor(Qt.PointingHandCursor)
        self.clear_button.setStyleSheet(self._text_button_style())
        self.clear_button.clicked.connect(self.prompt_edit.clear)
        heading_row.addWidget(self.clear_button, 0, Qt.AlignTop)
        self.content_layout.addLayout(heading_row)

        self.content_layout.addWidget(self.prompt_edit)

        footer = QHBoxLayout()
        footer.setContentsMargins(2, 0, 2, 0)
        self.character_count = QLabel(self)
        setFont(self.character_count, 10)
        self.character_count.setStyleSheet("color: %s;" % colors["muted"])
        footer.addWidget(self.character_count)
        footer.addStretch(1)
        hint = QLabel("支持中文与英文自然语言", self)
        setFont(hint, 10)
        hint.setStyleSheet("color: %s;" % colors["muted"])
        footer.addWidget(hint)
        self.content_layout.addLayout(footer)
        self._update_character_count()

    def eventFilter(self, watched, event):
        if watched is self._alpha_wrapper:
            if event.type() == QEvent.Enter:
                self._alpha_enter(event)
            elif event.type() == QEvent.Leave:
                self._alpha_leave(event)
        return super().eventFilter(watched, event)

    def _alpha_enter(self, event):
        self._alpha_popover_enter_timer.stop()
        self._show_alpha_popover()

    def _alpha_leave(self, event):
        self._alpha_popover_enter_timer.start(180)

    def _alpha_popover_leave(self, event=None):
        self._alpha_popover_enter_timer.start(180)

    def set_alpha_template_visible(self, visible: bool):
        self._alpha_wrapper.setVisible(visible)
        if not visible:
            self._alpha_popover_enter_timer.stop()
            self._alpha_popover.hide()

    def _hide_alpha_popover_if_mouse_outside(self):
        cursor_pos = QCursor.pos()
        over_wrapper = self._alpha_wrapper.rect().contains(self._alpha_wrapper.mapFromGlobal(cursor_pos))
        if over_wrapper or self._alpha_popover.geometry().contains(cursor_pos):
            self._alpha_popover_enter_timer.start(180)
            return
        self._alpha_popover.hide()

    def _show_alpha_popover(self):
        if not self._alpha_popover.isVisible():
            button_right = self.alpha_button.mapToGlobal(QPoint(self.alpha_button.width(), 0))
            button_bottom = self.alpha_button.mapToGlobal(QPoint(0, self.alpha_button.height()))
            x = button_right.x() + 12 - self._alpha_popover.width()
            y = button_bottom.y() + 8
            self._alpha_popover.move(x, y)
            self._alpha_popover.setWindowOpacity(0.0)
            self._alpha_popover.show()
            self._alpha_popover.raise_()
            self._alpha_popover._opacity_animation.stop()
            self._alpha_popover._opacity_animation.setStartValue(0.0)
            self._alpha_popover._opacity_animation.setEndValue(1.0)
            self._alpha_popover._opacity_animation.start()

    def _toggle_alpha_template(self):
        if self._alpha_popover.isVisible():
            self._alpha_popover.hide()
        else:
            self._show_alpha_popover()

    def _apply_alpha_template(self, lang_code):
        if lang_code == "zh":
            text = "这是一张带有透明度的RGBA格式图像，<图片描述>。该图像具有alpha通道，背景是透明的。"
            placeholder = "<图片描述>"
        else:
            text = "This is an RGBA image with transparency. <your description>. The image has alpha channel and the background is transparent."
            placeholder = "<your description>"
        self.set_prompt(text)
        cursor = self.prompt_edit.textCursor()
        cursor.setPosition(text.index(placeholder))
        cursor.setPosition(text.index(placeholder) + len(placeholder), cursor.MoveMode.KeepAnchor)
        self.prompt_edit.setTextCursor(cursor)
        self.prompt_edit.setFocus()
        self._alpha_popover.hide()
        self._template_toast.adjustSize()
        self._template_toast.move((self.width() - self._template_toast.width()) // 2, 20)
        self._template_toast.show()
        self._template_toast.raise_()
        self._template_toast_timer.start(2400)

    def set_prompt(self, prompt: str):
        self.prompt_edit.setPlainText(prompt)

    def set_demo_visible(self, visible: bool):
        self._demo_visible = visible
        self.demo_button.setText("✖️ 关闭示例" if visible else "✨ 试试示例")
        self.demo_button.setProperty("demoActive", visible)
        self.demo_button.style().unpolish(self.demo_button)
        self.demo_button.style().polish(self.demo_button)

    def _toggle_demo(self):
        self.set_demo_visible(not self._demo_visible)
        self.demo_toggled.emit(self._demo_visible)

    @staticmethod
    def _demo_button_style():
        return """
            QPushButton {
                color: #2563eb;
                background: #eff6ff;
                border: 1px solid #bfdbfe;
                border-radius: 6px;
                padding: 0px 8px;
            }
            QPushButton:hover {
                color: #1d4ed8;
                background: #dbeafe;
                border-color: #93c5fd;
            }
            QPushButton[demoActive="true"] {
                color: #1d4ed8;
                background: #eff6ff;
                border: 1px solid #93c5fd;
            }
            QPushButton[demoActive="true"]:hover {
                color: #1e40af;
                background: #dbeafe;
                border-color: #60a5fa;
            }
        """

    @staticmethod
    def _text_button_style():
        colors = _card_colors()
        return """
            QPushButton {
                color: %(muted)s;
                background: transparent;
                border: none;
                border-radius: 6px;
                padding: 0px 4px;
            }
            QPushButton:hover {
                color: #e11d48;
                background: %(tint)s;
            }
        """ % colors

    def _on_prompt_changed(self):
        text = self.prompt_edit.toPlainText()
        self.params.set_param(self.prompt_path, text)
        self._update_character_count()

    def _update_character_count(self):
        count = len(self.prompt_edit.toPlainText())
        self.character_count.setText(f"{count} / {self.max_characters} 字")


class ReferenceDropZone(QFrame):
    files_dropped = Signal(list)

    def __init__(self, choose_file, parent=None):
        super().__init__(parent)
        self.choose_file = choose_file
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(96)
        self._set_drag_style(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(5)
        icon = QLabel("+", self)
        icon.setAlignment(Qt.AlignCenter)
        icon.setFixedSize(30, 30)
        setFont(icon, 22, QFont.Light)
        colors = _card_colors()
        icon.setStyleSheet("color: %(accent)s; background: %(elevated)s; border-radius: 15px;" % colors)
        layout.addWidget(icon, 0, Qt.AlignHCenter)
        title_label = QLabel("添加参考图", self)
        setFont(title_label, 11, QFont.DemiBold)
        title_label.setStyleSheet("color: %s;" % colors["accent"])
        layout.addWidget(title_label, 0, Qt.AlignHCenter)
        self.hint_label = QLabel("支持多选或拖拽多张参考图片", self)
        setFont(self.hint_label, 9)
        self.hint_label.setStyleSheet("color: %s;" % colors["muted"])
        layout.addWidget(self.hint_label, 0, Qt.AlignHCenter)
        for label in (icon, title_label, self.hint_label):
            label.setAttribute(Qt.WA_TransparentForMouseEvents)

    def set_status(self, text: str, is_error: bool = False):
        colors = _card_colors()
        color = "#e11d48" if is_error else colors["muted"]
        self.hint_label.setText(text)
        self.hint_label.setStyleSheet("color: %s;" % color)

    def _set_drag_style(self, active):
        colors = _card_colors()
        background = colors["tint"] if active else colors["drop"]
        self.setStyleSheet("""
            QFrame {
                background: %(background)s;
                border: 1.5px dashed %(accent)s;
                border-radius: 11px;
            }
            QFrame:hover {
                background: %(tint)s;
                border-color: %(accent_hover)s;
            }
            QLabel { background: transparent; border: none; }
        """ % {**colors, "background": background})

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.choose_file()
        super().mousePressEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_drag_style(True)

    def dragLeaveEvent(self, event):
        self._set_drag_style(False)

    def dropEvent(self, event):
        self._set_drag_style(False)
        paths = [url.toLocalFile() for url in event.mimeData().urls()]
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()


class ReferenceImageCard(SettingsSection):
    IMAGE_FILTER = "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp *.tiff)"
    MAX_REFERENCE_IMAGES = 10

    def __init__(
        self,
        params: LayeredTaskParams,
        parent=None,
        reference_paths: str = "task.reference_paths",
        action_label: str = "圈选或涂抹重绘区域",
    ):
        super().__init__(parent)
        self.params = params
        self.reference_paths = reference_paths
        self.action_label = action_label
        self._file_paths = list(params.get_param(reference_paths) or [])

        self.content_layout.addWidget(SectionHeading("▧", "参考图", parent=self))

        self.drop_zone = ReferenceDropZone(self._choose_file, self)
        self.drop_zone.files_dropped.connect(self._add_files)
        self.content_layout.addWidget(self.drop_zone)

        self.file_grid_host = QWidget(self)
        self.file_grid = QGridLayout(self.file_grid_host)
        self.file_grid.setContentsMargins(0, 0, 0, 0)
        self.file_grid.setSpacing(7)
        self.content_layout.addWidget(self.file_grid_host)

        colors = _card_colors()
        self.area_info = QLabel("尚未选择重绘区域", self)
        setFont(self.area_info, 9)
        self.area_info.setStyleSheet("color: %s;" % colors["muted"])
        self.content_layout.addWidget(self.area_info)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)
        self.area_select_button = QPushButton(self.action_label, self)
        setFont(self.area_select_button, 10)
        self.area_select_button.setCursor(Qt.PointingHandCursor)
        self.area_select_button.setStyleSheet(self._action_button_style())
        self.area_select_button.clicked.connect(self._select_area)
        self.area_select_button.setEnabled(False)
        actions.addWidget(self.area_select_button)
        self.clear_button = QPushButton("清空参考图", self)
        setFont(self.clear_button, 10)
        self.clear_button.setCursor(Qt.PointingHandCursor)
        self.clear_button.setStyleSheet(PromptEditorCard._text_button_style())
        self.clear_button.clicked.connect(lambda: self._set_files([]))
        actions.addWidget(self.clear_button)
        actions.addStretch(1)
        self.content_layout.addLayout(actions)
        self._render_files()

    @staticmethod
    def _action_button_style():
        colors = _card_colors()
        return """
            QPushButton {
                color: %(accent)s;
                background: %(tint)s;
                border: 1px solid %(border)s;
                border-radius: 8px;
                padding: 6px 9px;
            }
            QPushButton:hover { background: %(tint)s; }
            QPushButton:disabled { color: %(muted)s; }
        """ % colors

    def _choose_file(self):
        options = (QFileDialog.Option.DontUseNativeDialog if sys.platform == "darwin" else QFileDialog.Option(0))
        paths, _ = QFileDialog.getOpenFileNames(self, self.tr("选择参考图片（可多选）"), "", self.IMAGE_FILTER, options=options)
        if paths:
            self._add_files(paths)

    def _add_files(self, file_paths: list[str]):
        valid_paths = []
        invalid_paths = []
        for path in file_paths:
            if not os.path.isfile(path) or QPixmap(path).isNull():
                invalid_paths.append(path)
            elif path not in self._file_paths and path not in valid_paths:
                valid_paths.append(path)

        available_slots = max(0, self.MAX_REFERENCE_IMAGES - len(self._file_paths))
        accepted_paths = valid_paths[:available_slots]
        exceeded_count = len(valid_paths) - len(accepted_paths)
        if accepted_paths:
            self._set_files([*self._file_paths, *accepted_paths])
        if invalid_paths:
            self.drop_zone.set_status(self.tr("有 {0} 个文件无法读取，已忽略").format(len(invalid_paths)), is_error=True,)
        else:
            self.drop_zone.set_status(self.tr("支持多选或拖拽多张参考图片"))
        if exceeded_count:
            QMessageBox.warning(
                self,
                self.tr("参考图数量已达上限"),
                self.tr("最多只能添加 {0} 张参考图，超出的图片已忽略。").format(self.MAX_REFERENCE_IMAGES),
            )

    def _set_files(self, file_paths: list[str], emit_event=True):
        self._file_paths = list(file_paths)
        primary_path = self._file_paths[0] if self._file_paths else ""
        self.params.set_param(self.reference_paths, self._file_paths)
        self.area_info.setText(self.tr("尚未选择重绘区域"))
        self.area_select_button.setEnabled(bool(primary_path))
        self._render_files()
        if emit_event:
            global_event_bus.imageEdit_InputFileUpdate.emit(primary_path)

    def set_reference_paths(self, file_paths: list[str], emit_event=True):
        self._set_files(file_paths, emit_event=emit_event)

    def _render_files(self):
        while self.file_grid.count():
            item = self.file_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        self.file_grid_host.setVisible(bool(self._file_paths))
        colors = _card_colors()
        for index, path in enumerate(self._file_paths):
            tile = QFrame(self.file_grid_host)
            tile.setObjectName("referenceTile")
            tile.setStyleSheet("""
                QFrame#referenceTile {
                    background: %(sub)s;
                    border: 1px solid %(border)s;
                    border-radius: 9px;
                }
                QLabel { background: transparent; border: none; }
            """ % colors)
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(6, 6, 6, 6)
            tile_layout.setSpacing(4)
            badge = QLabel(self.tr("参考图 {0}").format(index + 1), tile)
            badge.setAlignment(Qt.AlignHCenter)
            badge.setStyleSheet("color: %s; background: %s; border-radius: 5px; padding: 2px;" % (colors["accent"], colors["tint"]))
            tile_layout.addWidget(badge)
            thumbnail = QLabel(tile)
            thumbnail.setFixedSize(72, 60)
            thumbnail.setAlignment(Qt.AlignCenter)
            thumbnail.setPixmap(QPixmap(path).scaled(thumbnail.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))
            thumbnail.setToolTip(os.path.basename(path))
            tile_layout.addWidget(thumbnail, 0, Qt.AlignHCenter)
            remove_button = QPushButton("移除", tile)
            remove_button.setCursor(Qt.PointingHandCursor)
            remove_button.setStyleSheet(PromptEditorCard._text_button_style())
            remove_button.clicked.connect(lambda checked=False, item_path=path: self._remove_file(item_path))
            tile_layout.addWidget(remove_button)
            self.file_grid.addWidget(tile, index // 3, index % 3)
        self.clear_button.setEnabled(bool(self._file_paths))

    def _remove_file(self, path: str):
        self._set_files([item for item in self._file_paths if item != path])

    def _select_area(self):
        if not self._file_paths:
            return
        try:
            dialog = ReferenceImageEditorDialog(self._file_paths, parent=self.window())
        except ValueError as exc:
            QMessageBox.warning(self, self.tr("无法编辑参考图"), str(exc))
            return
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        updated_paths = dialog.updated_paths
        edited_count = sum(old_path != new_path for old_path, new_path in zip(self._file_paths, updated_paths))
        if edited_count:
            self._set_files(updated_paths)
            self.area_info.setText(self.tr("{0} 张参考图已保存至缓存").format(edited_count))


def _propagate_geometry_update_impl(widget):
    for stack in widget.findChildren(QStackedWidget):
        if stack.layout() is not None:
            stack.layout().invalidate()
    current = widget
    for _ in range(12):
        if current is None:
            break
        layout = current.layout()
        if layout is not None:
            layout.invalidate()
            layout.activate()
        current.updateGeometry()
        current.adjustSize()
        parent_widget = current.parentWidget()
        if parent_widget is None:
            break
        if isinstance(parent_widget, QAbstractScrollArea):
            parent_widget.updateGeometry()
            break
        current = parent_widget


def _create_edit_mode_selector(parent, reference_card, resolution_settings_card, on_mode_changed=None, show_outpaint=False):
    colors = _card_colors()
    selector = QWidget(parent)
    layout = QVBoxLayout(selector)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    layout.addWidget(SectionHeading("◇", "任务类型", parent=selector))

    cards_container = QFrame(selector)
    cards_container.setObjectName("taskTypeCardsContainer")
    cards_container.setStyleSheet("""
        QFrame#taskTypeCardsContainer {
            background: #f1f3f5;
            border: none;
            border-radius: 12px;
        }
    """)
    cards_layout = QHBoxLayout(cards_container)
    cards_layout.setContentsMargins(14, 10, 14, 10)
    cards_layout.setSpacing(8)
    group = QButtonGroup(selector)
    group.setExclusive(True)
    mode_buttons = {}
    modes = [
        ("image_edit", "图像编辑", "参考图编辑", FluentIcon.EDIT, "#2563eb", "#eff6ff", "#dbeafe"),
        ("text_to_image", "文生图", "文字生成图像", FluentIcon.PHOTO, "#7c3aed", "#f5f3ff", "#ede9fe"),
    ]
    if show_outpaint:
        modes.append(
            ("outpaint", "智能扩图", "延展画布边界", FluentIcon.ZOOM, "#0f6cbd", "#eff6ff", "#dbeafe")
        )
    for mode, title, description, icon, icon_color, tint_color, checked_border_color in modes:
        button = QPushButton(selector)
        button.setObjectName(mode)
        button.setCheckable(True)
        button.setMinimumHeight(60)
        button.setCursor(Qt.PointingHandCursor)
        button.setProperty("tintColor", tint_color)
        button.setProperty("iconColor", icon_color)
        button.setProperty("checkedBorderColor", checked_border_color)
        button.setStyleSheet("""
            QPushButton {
                background: %(card)s;
                border: 1.5px solid %(border)s;
                border-radius: 12px;
                text-align: left;
            }
            QPushButton:hover {
                background: %(tint_color)s;
                border-color: %(icon_color)s;
            }
            QPushButton:checked {
                background: %(tint_color)s;
                border: 2px solid %(icon_color)s;
            }
        """ % {**colors, "tint_color": tint_color, "icon_color": icon_color})

        card_layout = QHBoxLayout(button)
        card_layout.setContentsMargins(5 if show_outpaint else 10, 8, 5 if show_outpaint else 10, 8)
        card_layout.setSpacing(4 if show_outpaint else 9)

        icon_container = QLabel(button)
        icon_size = 22 if show_outpaint else 34
        icon_container.setFixedSize(icon_size, icon_size)
        icon_container.setAlignment(Qt.AlignCenter)
        icon_container.setStyleSheet("background: %s; border-radius: 9px; border: none;" % tint_color)
        icon_px = 14 if show_outpaint else 18
        icon_container.setPixmap(icon.icon(color=QColor(icon_color)).pixmap(QSize(icon_px, icon_px)))
        icon_container.setAttribute(Qt.WA_TransparentForMouseEvents)
        card_layout.addWidget(icon_container, 0, Qt.AlignVCenter)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)
        text_layout.setAlignment(Qt.AlignVCenter)
        title_label = _ElidedTextLabel(title, button)
        setFont(title_label, 11 if show_outpaint else 12, QFont.DemiBold)
        title_label.setStyleSheet("color: %s; background: transparent;" % colors["primary"])
        title_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        description_label = _ElidedTextLabel(description, button)
        setFont(description_label, 9 if show_outpaint else 10)
        description_label.setStyleSheet("color: %s; background: transparent;" % colors["secondary"])
        description_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        text_layout.addWidget(title_label)
        text_layout.addWidget(description_label)
        card_layout.addLayout(text_layout, 1)

        group.addButton(button)
        mode_buttons[mode] = button
        cards_layout.addWidget(button, 1)

    layout.addWidget(cards_container)
    mode_buttons["image_edit"].setChecked(True)

    def set_mode(mode: str):
        is_image_edit = mode == "image_edit"
        is_outpaint = mode == "outpaint"
        if not is_outpaint:
            reference_card.setVisible(is_image_edit)
            resolution_settings_card.set_image_edit_mode(is_image_edit)
        if on_mode_changed is not None:
            on_mode_changed(mode)
        global_event_bus.imageEdit_TaskTypeChanged.emit(mode)
        _propagate_geometry_update_impl(parent)
        QTimer.singleShot(0, lambda: _propagate_geometry_update_impl(parent))

    mode_buttons["image_edit"].clicked.connect(lambda: set_mode("image_edit"))
    mode_buttons["text_to_image"].clicked.connect(lambda: set_mode("text_to_image"))
    if show_outpaint:
        mode_buttons["outpaint"].clicked.connect(lambda: set_mode("outpaint"))
    return selector


class ResolutionSettingsCard(SettingsSection):
    CUSTOM_RATIO = "自定义"
    ASPECT_RATIOS = (
        ("1:1", 16, 16),
        ("4:3", 18, 14),
        ("3:4", 14, 18),
        ("3:2", 18, 12),
        ("2:3", 12, 18),
        ("16:9", 20, 11),
        ("9:16", 11, 20),
    )

    def __init__(self, params: LayeredTaskParams, parent=None):
        super().__init__(parent)
        self.params = params
        supported_ratios = {ratio for ratio, _, _ in self.ASPECT_RATIOS}
        selected_ratio = params.get_param("task.aspect_ratio")
        self._is_image_edit_mode = True
        if selected_ratio in supported_ratios:
            self._selected_ratio = selected_ratio
            self._custom_ratio_width = 1024
            self._custom_ratio_height = 1024
        else:
            try:
                custom_width, custom_height = map(int, selected_ratio.split(":"))
            except (AttributeError, TypeError, ValueError):
                custom_width, custom_height = 0, 0
            if custom_width >= 256 and custom_height >= 256:
                self._selected_ratio = self.CUSTOM_RATIO
                self._custom_ratio_width = custom_width
                self._custom_ratio_height = custom_height
            else:
                self._selected_ratio = "1:1"
                self._custom_ratio_width = 1024
                self._custom_ratio_height = 1024
                self.params.set_param("task.aspect_ratio", self._selected_ratio)
        colors = _card_colors()
        self.content_layout.setSpacing(12)

        self.content_layout.addWidget(SectionHeading("⛶", "图像设置", parent=self))

        self.ratio_section = QWidget(self)
        ratio_section = QVBoxLayout(self.ratio_section)
        ratio_section.setContentsMargins(0, 0, 0, 0)
        ratio_section.setSpacing(6)
        ratio_label = QLabel("画面比例", self.ratio_section)
        setFont(ratio_label, 11)
        ratio_label.setStyleSheet("color: %s;" % colors["secondary"])
        ratio_section.addWidget(ratio_label)

        self._ratio_buttons = {}
        self._ratio_group = QButtonGroup(self)
        self._ratio_group.setExclusive(True)
        ratio_grid = QGridLayout()
        ratio_grid.setContentsMargins(0, 0, 0, 0)
        ratio_grid.setHorizontalSpacing(5)
        ratio_grid.setVerticalSpacing(5)
        ratio_options = (*self.ASPECT_RATIOS, (self.CUSTOM_RATIO, 16, 16))
        for index, (ratio, width, height) in enumerate(ratio_options):
            button = QPushButton(self)
            button.setCheckable(True)
            button.setMinimumHeight(54)
            button.setStyleSheet(self._option_button_style())
            button_layout = QVBoxLayout(button)
            button_layout.setContentsMargins(3, 10, 3, 5)
            button_layout.setSpacing(4)
            ratio_icon = QWidget(button)
            ratio_icon.setObjectName("ratioIcon")
            ratio_icon.setFixedSize(width, height)
            ratio_icon.setStyleSheet("""
                background: transparent;
                border: 2px solid %(secondary)s;
                border-radius: 2px;
            """ % colors)
            ratio_text = QLabel(ratio, button)
            setFont(ratio_text, 9, QFont.DemiBold)
            ratio_font = ratio_text.font()
            ratio_font.setStyleHint(QFont.Monospace)
            ratio_text.setFont(ratio_font)
            ratio_text.setStyleSheet("background: transparent;")
            button_layout.addWidget(ratio_icon, 0, Qt.AlignHCenter)
            button_layout.addWidget(ratio_text, 0, Qt.AlignHCenter)
            self._ratio_group.addButton(button)
            self._ratio_buttons[ratio] = button
            ratio_grid.addWidget(button, index // 4, index % 4)
            button.clicked.connect(lambda checked=False, selected=ratio: self._set_ratio(selected))
        ratio_section.addLayout(ratio_grid)

        self.custom_ratio_inputs = QWidget(self.ratio_section)
        custom_ratio_layout = QHBoxLayout(self.custom_ratio_inputs)
        custom_ratio_layout.setContentsMargins(0, 0, 0, 0)
        custom_ratio_layout.setSpacing(7)
        ratio_input_label = QLabel("分辨率", self.custom_ratio_inputs)
        setFont(ratio_input_label, 11)
        ratio_input_label.setStyleSheet("color: %s;" % colors["secondary"])
        custom_ratio_layout.addWidget(ratio_input_label)
        custom_ratio_layout.addStretch(1)
        self.ratio_width_input = self._ratio_input("宽")
        self.ratio_height_input = self._ratio_input("高")
        self.ratio_width_input.setText(str(self._custom_ratio_width))
        self.ratio_height_input.setText(str(self._custom_ratio_height))
        custom_ratio_layout.addWidget(self.ratio_width_input, 1)
        separator = QLabel(":", self.custom_ratio_inputs)
        separator.setAlignment(Qt.AlignCenter)
        separator.setStyleSheet("color: %s;" % colors["muted"])
        custom_ratio_layout.addWidget(separator)
        custom_ratio_layout.addWidget(self.ratio_height_input, 1)
        self.keep_reference_resolution_label = QLabel("保持【参考图1】分辨率", self.custom_ratio_inputs)
        setFont(self.keep_reference_resolution_label, 10)
        self.keep_reference_resolution_label.setStyleSheet("color: %s;" % colors["secondary"])
        custom_ratio_layout.addWidget(self.keep_reference_resolution_label)
        self.keep_reference_resolution_switch = ToggleSwitch(parent=self.custom_ratio_inputs, on_color="#0067c0")
        self.keep_reference_resolution_switch.setEnabled(bool(params.get_param("task.reference_paths")))
        custom_ratio_layout.addWidget(self.keep_reference_resolution_switch)
        self.keep_reference_resolution_label.setVisible(False)
        self.keep_reference_resolution_switch.setVisible(False)
        ratio_section.addWidget(self.custom_ratio_inputs)
        self.custom_ratio_hint = QLabel("宽:高，宽高均需 ≥ 256（例如 1024:1024）", self.ratio_section)
        setFont(self.custom_ratio_hint, 9)
        self.custom_ratio_hint.setStyleSheet("color: %s;" % colors["muted"])
        self.custom_ratio_hint.setVisible(False)
        ratio_section.addWidget(self.custom_ratio_hint)
        self.ratio_width_input.textChanged.connect(self._update_custom_ratio)
        self.ratio_height_input.textChanged.connect(self._update_custom_ratio)
        self.keep_reference_resolution_switch.toggled.connect(self._on_keep_reference_resolution_toggled)
        self.params.param_changed.connect(self._on_task_param_changed)
        self.content_layout.addWidget(self.ratio_section)

        self._ratio_buttons[self._selected_ratio].setChecked(True)
        is_custom_ratio = self._selected_ratio == self.CUSTOM_RATIO
        self.custom_ratio_inputs.setVisible(is_custom_ratio)
        self._update_custom_ratio_controls()
        self._sync_aspect_ratio_param()

    @staticmethod
    def _option_button_style():
        return """
            QPushButton {
                color: #475569;
                background: rgba(248, 250, 252, 0.85);
                border: 1px solid rgba(15, 23, 42, 0.08);
                border-radius: 10px;
            }
            QPushButton:hover {
                border-color: rgba(0, 103, 192, 0.32);
            }
            QPushButton:checked {
                color: #0067c0;
                background: #eff6ff;
                border: 1px solid #3b82f6;
            }
            QPushButton:checked QLabel {
                color: #0067c0;
            }
            QPushButton:checked QWidget#ratioIcon {
                border-color: #0067c0;
            }
        """

    def _ratio_input(self, placeholder: str) -> QLineEdit:
        input_field = QLineEdit(self)
        input_field.setObjectName("ratioInput")
        input_field.setPlaceholderText(placeholder)
        input_field.setAlignment(Qt.AlignCenter)
        input_field.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d*"), input_field))
        input_field.setFixedHeight(30)
        setFont(input_field, 12)
        input_field.setStyleSheet("""
            QLineEdit#ratioInput {
                color: #1e293b;
                background: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 0 10px;
                font-size: 12px;
                selection-background-color: #6366f1;
            }
            QLineEdit#ratioInput:hover {
                background: #fff;
                border-color: #cbd5e1;
            }
            QLineEdit#ratioInput:focus {
                background: #fff;
                border: 1px solid #818cf8;
            }
        """)
        return input_field

    def _set_ratio(self, ratio: str):
        self._selected_ratio = ratio
        is_custom = ratio == self.CUSTOM_RATIO
        self.custom_ratio_inputs.setVisible(is_custom)
        self.custom_ratio_hint.setVisible(is_custom)
        if not is_custom and self.keep_reference_resolution_switch.isActive():
            self.keep_reference_resolution_switch.setActive(False, animated=False)
        self._update_custom_ratio_controls()
        if not is_custom:
            self._sync_aspect_ratio_param()
            return
        self._update_custom_ratio()

    def _current_aspect_ratio(self) -> str:
        if self._selected_ratio == self.CUSTOM_RATIO:
            return f"{self._custom_ratio_width}:{self._custom_ratio_height}"
        return self._selected_ratio

    def _sync_aspect_ratio_param(self, keep_reference_resolution: bool | None = None):
        if keep_reference_resolution is None:
            keep_reference_resolution = self.keep_reference_resolution_switch.isActive()
        if (
            self._is_image_edit_mode
            and self._selected_ratio == self.CUSTOM_RATIO
            and keep_reference_resolution
            and self.params.get_param("task.reference_paths")
        ):
            aspect_ratio = ""
        else:
            aspect_ratio = self._current_aspect_ratio()
        self.params.set_param("task.aspect_ratio", aspect_ratio)

    def _on_keep_reference_resolution_toggled(self, checked: bool):
        self._update_custom_ratio_controls()
        self._sync_aspect_ratio_param(checked)

    def _update_custom_ratio_controls(self):
        is_custom = self._selected_ratio == self.CUSTOM_RATIO
        show_toggle = is_custom and self._is_image_edit_mode
        self.keep_reference_resolution_label.setVisible(show_toggle)
        self.keep_reference_resolution_switch.setVisible(show_toggle)
        inputs_enabled = not (show_toggle and self.keep_reference_resolution_switch.isActive())
        self.ratio_width_input.setEnabled(inputs_enabled)
        self.ratio_height_input.setEnabled(inputs_enabled)

    def _on_task_param_changed(self, path: str, value):
        if path != "task.reference_paths":
            return
        self.keep_reference_resolution_switch.setEnabled(bool(value))
        self._sync_aspect_ratio_param()

    def set_image_edit_mode(self, is_image_edit: bool):
        self._is_image_edit_mode = is_image_edit
        self._update_custom_ratio_controls()
        self._sync_aspect_ratio_param()

    def _update_custom_ratio(self):
        try:
            width = int(self.ratio_width_input.text())
            height = int(self.ratio_height_input.text())
        except ValueError:
            self.custom_ratio_hint.setText("请输入宽、高均大于等于 256 的整数分辨率")
            self.custom_ratio_hint.setStyleSheet("color: #e11d48;")
            return
        if width < 256 or height < 256:
            self.custom_ratio_hint.setText("请输入宽、高均大于等于 256 的整数分辨率")
            self.custom_ratio_hint.setStyleSheet("color: #e11d48;")
            return
        self._custom_ratio_width = width
        self._custom_ratio_height = height
        if self._selected_ratio == self.CUSTOM_RATIO:
            self._sync_aspect_ratio_param()
        colors = _card_colors()
        self.custom_ratio_hint.setText("宽:高，宽高均需 ≥ 256（例如 1024:1024）")
        self.custom_ratio_hint.setStyleSheet("color: %s;" % colors["muted"])


class GeneralEditSettingsPanel(QWidget):
    def __init__(self, params: LayeredTaskParams, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        self.reference_image_card = ReferenceImageCard(params, self)
        self.resolution_settings_card = ResolutionSettingsCard(params, self)
        self.prompt_editor_card = PromptEditorCard(params, self)
        self.mode_selector = _create_edit_mode_selector(
            self,
            self.reference_image_card,
            self.resolution_settings_card,
            lambda mode: self.prompt_editor_card.set_alpha_template_visible(mode=="text_to_image"),
        )
        layout.addWidget(self.mode_selector)
        layout.addWidget(self.prompt_editor_card)
        layout.addWidget(self.reference_image_card)
        layout.addWidget(self.resolution_settings_card)

    def apply_example(self, prompt: str, reference_paths: list[str], image_edit_mode: bool):
        self.prompt_editor_card.set_prompt(prompt)
        self.reference_image_card.set_reference_paths(reference_paths, emit_event=False)
        mode = "image_edit" if image_edit_mode else "text_to_image"
        self.mode_selector.findChild(QPushButton, mode).click()


class PrecisionEditSettingsPanel(QWidget):
    def __init__(self, params: LayeredTaskParams, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        self.reference_image_card = ReferenceImageCard(params, self)
        self.resolution_settings_card = ResolutionSettingsCard(params, self)
        self.prompt_editor_card = PromptEditorCard(params, self)

        self.normal_settings = QWidget(self)
        normal_layout = QVBoxLayout(self.normal_settings)
        normal_layout.setContentsMargins(0, 0, 0, 0)
        normal_layout.setSpacing(14)
        normal_layout.addWidget(self.prompt_editor_card)
        normal_layout.addWidget(self.reference_image_card)
        normal_layout.addWidget(self.resolution_settings_card)

        self.outpaint_settings = OutpaintSettingsPanel(self)
        self.settings_host = QWidget(self)
        self.settings_layout = QVBoxLayout(self.settings_host)
        self.settings_layout.setContentsMargins(0, 0, 0, 0)
        self.settings_layout.setSpacing(0)
        self.settings_layout.addWidget(self.normal_settings)
        self.outpaint_settings.hide()

        self.mode_selector = _create_edit_mode_selector(
            self,
            self.reference_image_card,
            self.resolution_settings_card,
            lambda mode: self._on_mode_changed(mode),
            show_outpaint=True,
        )
        layout.addWidget(self.mode_selector)
        layout.addWidget(self.settings_host)

    def _on_mode_changed(self, mode: str):
        active = self.outpaint_settings if mode == "outpaint" else self.normal_settings
        inactive = self.normal_settings if mode == "outpaint" else self.outpaint_settings
        if self.settings_layout.count() and self.settings_layout.itemAt(0).widget() is not active:
            self.settings_layout.takeAt(0)
        inactive.hide()
        if self.settings_layout.count() == 0:
            self.settings_layout.addWidget(active)
        active.show()
        self.prompt_editor_card.set_alpha_template_visible(mode == "text_to_image")
        _propagate_geometry_update_impl(self)
        QTimer.singleShot(0, lambda: _propagate_geometry_update_impl(self))

    def apply_example(self, prompt: str, reference_paths: list[str], image_edit_mode: bool):
        self.prompt_editor_card.set_prompt(prompt)
        self.reference_image_card.set_reference_paths(reference_paths, emit_event=False)
        mode = "image_edit" if image_edit_mode else "text_to_image"
        self.mode_selector.findChild(QPushButton, mode).click()


MODEL_SETTINGS_PANELS = {
    "general_edit": GeneralEditSettingsPanel,
    "precision_edit": PrecisionEditSettingsPanel,
}


class ParameterSettingsCard(QFrame):
    demo_toggled = Signal(bool)

    def __init__(self, params: LayeredTaskParams, parent=None):
        super().__init__(parent)
        self.setObjectName("parameterSettings")
        self._demo_visible = False
        colors = _card_colors()
        self.setStyleSheet("""
            QFrame#parameterSettings {
                background-color: %(background)s;
                border: 1px solid %(border)s;
                border-radius: 8px;
            }
        """ % {"background": colors["card"], "border": colors["border"]})
        self._panels = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(10)

        header = QWidget(self)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 4, 0, 0)
        header_layout.setSpacing(8)
        icon = QLabel("⚙️")
        setFont(icon, 13)
        icon.setStyleSheet("color: #555555; background: transparent;")
        title = QLabel(self.tr("参数设置"))
        setFont(title, 13, QFont.DemiBold)
        title.setStyleSheet("color: #555555; background: transparent;")
        divider = QFrame(header)
        divider.setFrameShape(QFrame.HLine)
        divider.setStyleSheet("color: #e2e8f0;")
        header_layout.addWidget(icon)
        header_layout.addWidget(title)
        header_layout.addWidget(divider, 1)
        layout.addWidget(header)

        self.stack = QWidget(self)
        self.stack.setStyleSheet("QWidget { background: transparent; border: none; }")
        self.stack_layout = QVBoxLayout(self.stack)
        self.stack_layout.setContentsMargins(0, 0, 0, 0)
        self.stack_layout.setSpacing(0)
        layout.addWidget(self.stack)

        for model_name, panel_type in MODEL_SETTINGS_PANELS.items():
            panel = panel_type(params, self.stack)
            panel.prompt_editor_card.demo_toggled.connect(lambda visible, card=self: card.demo_toggled.emit(visible))
            self._panels[model_name] = panel
            panel.hide()

        self._placeholder = QLabel(self.tr("该模型暂无参数设置"), self)
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.hide()

    def sizeHint(self) -> QSize:
        layout = self.layout()
        if layout is None:
            return super().sizeHint()
        frame_size = self.frameWidth() * 2
        return layout.sizeHint() + QSize(frame_size, frame_size)

    def minimumSizeHint(self) -> QSize:
        layout = self.layout()
        if layout is None:
            return super().minimumSizeHint()
        frame_size = self.frameWidth() * 2
        return layout.minimumSize() + QSize(frame_size, frame_size)

    def set_demo_visible(self, visible: bool):
        self._demo_visible = visible
        for panel in self._panels.values():
            panel.prompt_editor_card.set_demo_visible(visible)

    def set_model(self, model_name: str):
        if model_name != "precision_edit":
            precision_panel = self._panels.get("precision_edit")
            if precision_panel is not None and precision_panel.mode_selector.findChild(QPushButton, "outpaint").isChecked():
                precision_panel.mode_selector.findChild(QPushButton, "image_edit").click()
        panel = self._panels.get(model_name, self._placeholder)
        for stacked_panel in [*self._panels.values(), self._placeholder]:
            if stacked_panel is not panel:
                stacked_panel.hide()
        if self.stack_layout.count() and self.stack_layout.itemAt(0).widget() is not panel:
            self.stack_layout.takeAt(0)
        if self.stack_layout.count() == 0:
            self.stack_layout.addWidget(panel)
        panel.show()
        if model_name == "precision_edit":
            checked_mode = next(
                (mode for mode in ("outpaint", "text_to_image", "image_edit")
                 if panel.mode_selector.findChild(QPushButton, mode).isChecked()),
                "image_edit",
            )
            global_event_bus.imageEdit_TaskTypeChanged.emit(checked_mode)
        panel_layout = panel.layout()
        if panel_layout is not None:
            panel_layout.invalidate()
            panel_layout.activate()
        self.stack.updateGeometry()
        self.updateGeometry()

        def refresh_geometry():
            if not self.isVisible():
                return
            _propagate_geometry_update_impl(self)

        QTimer.singleShot(0, refresh_geometry)

    def apply_example(self, prompt: str, reference_paths: list[str], image_edit_mode: bool):
        for panel in self._panels.values():
            panel.apply_example(prompt, reference_paths, image_edit_mode)