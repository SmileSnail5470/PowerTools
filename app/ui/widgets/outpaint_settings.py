from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QButtonGroup, QColorDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, 
    QSlider, QTextEdit, QVBoxLayout, QWidget
)
from app.ui.library.qfluentwidgets import FlowLayout, setFont
from app.ui.widgets.outpaint_state import DIR_LABEL, DIRS, PRESETS, clamp, outpaint_state
from app.ui.widgets.toggle_switch_widget import ToggleSwitch


_ACCENT = "#0f6cbd"
_TEXT = "#1a1a1f"
_TEXT_2 = "#5d5d68"
_TEXT_3 = "#8f8f99"
_SURFACE_3 = "#f2f2f6"


class _Segmented(QWidget):
    selected = Signal(str)

    def __init__(self, options, active_value, parent=None, accent=False):
        super().__init__(parent)
        self._buttons = {}
        self._accent = accent
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        self.setObjectName("outpaintNavSegmented")
        self.setFixedHeight(34)
        self.setStyleSheet("""
            QWidget#outpaintNavSegmented {
                background: #e5e9f0;
                border: 1px solid rgba(15,23,42,.06);
                border-radius: 9px;
            }
        """)
        group = QButtonGroup(self)
        group.setExclusive(True)
        for value, label in options:
            button = QPushButton(label, self)
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setFixedHeight(28)
            button.setStyleSheet(self._button_style())
            group.addButton(button)
            layout.addWidget(button, 1)
            self._buttons[value] = button
            button.clicked.connect(lambda checked=False, v=value: self._on_clicked(v))
        self.set_active(active_value)

    @staticmethod
    def _button_style():
        return """
            QPushButton {
                color: #1a1a1f;
                background: #eceff4;
                border: 1px solid transparent;
                border-radius: 7px;
                font-size: 11.5px;
                font-weight: 500;
            }
            QPushButton:hover { background: #e2e7ef; }
            QPushButton:checked {
                color: #0f6cbd;
                background: #ffffff;
                border: 1px solid rgba(15,23,42,.08);
                font-weight: 600;
            }
        """

    def _on_clicked(self, value):
        self.set_active(value)
        self.selected.emit(value)

    def set_active(self, value):
        for key, button in self._buttons.items():
            checked = key == value
            button.setChecked(checked)
            if self._accent and checked:
                button.setStyleSheet(
                    "QPushButton { color: #ffffff; background: %s; border: none; "
                    "border-radius: 5px; font-size: 12px; font-weight: 500; }" % _ACCENT
                )
            else:
                button.setStyleSheet(self._button_style())


class _Chip(QPushButton):
    def __init__(self, text, parent=None, checkable=False):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)
        self.setCheckable(checkable)
        self.setFixedHeight(24)
        self.setStyleSheet("""
            QPushButton {
                color: #5d5d68;
                background: #f2f2f6;
                border: 1px solid transparent;
                border-radius: 12px;
                padding: 0 10px;
                font-size: 10.5px;
            }
            QPushButton:hover { background: rgba(0,0,0,.07); color: #1a1a1f; }
            QPushButton:checked {
                color: #0f6cbd;
                background: rgba(15,108,189,.15);
                border: 1px solid rgba(15,108,189,.28);
                font-weight: 600;
            }
        """)


class _SectionTitle(QWidget):
    def __init__(self, icon: str, title: str, description: str = "", parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)

        icon_label = QLabel(icon, self)
        icon_label.setFixedSize(28, 28)
        icon_label.setAlignment(Qt.AlignCenter)
        icon_label.setStyleSheet("background: #eff6ff; color: #0067c0; border-radius: 9px; font-size: 15px;")
        layout.addWidget(icon_label, 0, Qt.AlignTop)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)
        title_label = QLabel(title, self)
        setFont(title_label, 13, QFont.DemiBold)
        title_label.setStyleSheet("color: #0f172a; background: transparent;")
        text_layout.addWidget(title_label)
        if description:
            description_label = QLabel(description, self)
            description_label.setWordWrap(True)
            setFont(description_label, 10)
            description_label.setStyleSheet("color: #94a3b8; background: transparent;")
            text_layout.addWidget(description_label)
        layout.addLayout(text_layout, 1)


class OutpaintSettingsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._syncing = False
        self._ratio_chips = {}
        self._ratio_chip_group = QButtonGroup(self)
        self._ratio_chip_group.setExclusive(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        layout.setAlignment(Qt.AlignTop)

        # 提示词
        prompt_section = QVBoxLayout()
        prompt_section.setSpacing(8)
        prompt_section.addWidget(_SectionTitle("✎", "附加提示词", "描述希望补全的内容", self))
        self.prompt_edit = QTextEdit(self)
        self.prompt_edit.setPlaceholderText("例如：延展黄昏时分的海岸线，云层自然过渡，保持光照一致")
        self.prompt_edit.setFixedHeight(86)
        self.prompt_edit.setStyleSheet("""
            QTextEdit {
                color: #1a1a1f;
                background: #ffffff;
                border: 1px solid rgba(0,0,0,.14);
                border-radius: 6px;
                padding: 7px 9px;
                font-size: 12px;
            }
            QTextEdit:focus { border: 1px solid #0f6cbd; }
        """)
        self.prompt_edit.textChanged.connect(self._on_prompt_changed)
        prompt_section.addWidget(self.prompt_edit)
        layout.addLayout(prompt_section)

        # 画布扩展
        canvas_section = QVBoxLayout()
        canvas_section.setSpacing(9)
        canvas_section.addWidget(_SectionTitle("⛶", "画布扩展", "", self))
        self.ratio_mode_seg = _Segmented(
            [("auto", "按方向比例"), ("custom", "自定义宽高比")],
            outpaint_state.ratio_mode, 
            self,
        )
        canvas_section.addWidget(self.ratio_mode_seg)

        self.auto_controls = QWidget(self)
        auto_layout = QVBoxLayout(self.auto_controls)
        auto_layout.setContentsMargins(0, 10, 0, 0)
        auto_layout.setSpacing(6)

        quick_layout = QGridLayout()
        quick_layout.setContentsMargins(0, 0, 0, 8)
        quick_layout.setHorizontalSpacing(6)
        quick_layout.setVerticalSpacing(6)
        for index, (label, value) in enumerate((("不扩展", 0.0), ("1.25×", 0.25), ("1.5×", 0.5), ("2×", 1.0))):
            button = QPushButton(label, self.auto_controls)
            button.setCursor(Qt.PointingHandCursor)
            button.setFixedHeight(28)
            button.setStyleSheet("""
                QPushButton {
                    color: #5d5d68;
                    background: #f2f2f6;
                    border: none;
                    border-radius: 6px;
                    font-size: 11px;
                }
                QPushButton:hover { background: rgba(0,0,0,.07); color: #1a1a1f; }
            """)
            button.clicked.connect(lambda checked=False, factor=value: self._on_quick(factor))
            quick_layout.addWidget(button, 0, index)
        auto_layout.addLayout(quick_layout)

        self.sliders = {}
        self.slider_values = {}
        arrow_map = {"t": "↑", "b": "↓", "l": "←", "r": "→"}
        for direction in DIRS:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(10)
            label = QLabel("%s %s" % (arrow_map[direction], DIR_LABEL[direction]), self.auto_controls)
            label.setFixedWidth(46)
            setFont(label, 11)
            label.setStyleSheet("color: %s; background: transparent;" % _TEXT_2)
            row.addWidget(label)

            slider = QSlider(Qt.Horizontal, self.auto_controls)
            slider.setRange(0, 200)
            slider.setFixedHeight(20)
            slider.setStyleSheet("""
                QSlider::groove:horizontal {
                    height: 4px;
                    background: rgba(0,0,0,.09);
                    border-radius: 2px;
                }
                QSlider::sub-page:horizontal {
                    background: #0f6cbd;
                    border-radius: 2px;
                }
                QSlider::add-page:horizontal {
                    background: rgba(0,0,0,.09);
                    border-radius: 2px;
                }
                QSlider::handle:horizontal {
                    width: 15px;
                    height: 15px;
                    margin: -6px 0;
                    background: #ffffff;
                    border: 1px solid rgba(0,0,0,.15);
                    border-radius: 8px;
                }
                QSlider::handle:horizontal:hover {
                    background: #eff6ff;
                    border-color: #0f6cbd;
                }
            """)
            slider.valueChanged.connect(lambda value, d=direction: self._on_slider(d, value))
            row.addWidget(slider, 1)
            self.sliders[direction] = slider

            value_label = QLabel("0%", self.auto_controls)
            value_label.setFixedWidth(44)
            value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            setFont(value_label, 11)
            value_label.setStyleSheet("color: %s; background: transparent;" % _TEXT_2)
            row.addWidget(value_label)
            self.slider_values[direction] = value_label
            auto_layout.addLayout(row)

        self.link_switch = ToggleSwitch(parent=self.auto_controls, width=40, height=20, on_color=_ACCENT)
        self.link_switch.setActive(outpaint_state.link_dirs, animated=False)
        self.link_switch.toggled.connect(self._on_link_toggled)
        auto_layout.addWidget(self._wrap_switch_row("同步四边", self.link_switch, self.auto_controls))

        self.outpaint_switch = ToggleSwitch(parent=self.auto_controls, width=40, height=20, on_color=_ACCENT)
        self.outpaint_switch.setActive(outpaint_state.show_outpaint, animated=False)
        self.outpaint_switch.toggled.connect(self._on_show_outpaint_toggled)
        self.color_button = QPushButton(self.auto_controls)
        self.color_button.setFixedSize(18, 18)
        self.color_button.setCursor(Qt.PointingHandCursor)
        self.color_button.clicked.connect(self._choose_outpaint_color)
        right_widget = QWidget(self.auto_controls)
        right_layout = QHBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)
        right_layout.addWidget(self.color_button)
        right_layout.addWidget(self.outpaint_switch)
        auto_layout.addWidget(self._wrap_switch_row("显示扩图区域", right_widget, self.auto_controls))
        canvas_section.addWidget(self.auto_controls)

        self.custom_controls = QWidget(self)
        custom_layout = QVBoxLayout(self.custom_controls)
        custom_layout.setContentsMargins(0, 10, 0, 0)
        custom_layout.setSpacing(10)
        ratio_chips = FlowLayout()
        ratio_chips.setContentsMargins(0, 0, 0, 0)
        ratio_chips.setHorizontalSpacing(6)
        ratio_chips.setVerticalSpacing(6)
        for preset in PRESETS:
            chip = _Chip(preset["label"], self.custom_controls, checkable=True)
            self._ratio_chip_group.addButton(chip)
            self._ratio_chips[preset["value"]] = chip
            chip.clicked.connect(lambda checked=False, p=preset["value"]: self._on_ratio_preset(p))
            ratio_chips.addWidget(chip)
        custom_layout.addLayout(ratio_chips)

        hint_row = QHBoxLayout()
        hint_row.setContentsMargins(0, 0, 0, 0)
        hint_row.setSpacing(6)
        self.custom_hint = QLabel(self.custom_controls)
        self.custom_hint.setWordWrap(True)
        setFont(self.custom_hint, 10.5)
        self.custom_hint.setStyleSheet("color: %s; background: #f2f2f6; border-radius: 6px; padding: 8px 10px;" % _TEXT_3)
        hint_row.addWidget(self.custom_hint, 1)
        self.lock_button = QPushButton("🔒", self.custom_controls)
        self.lock_button.setCursor(Qt.PointingHandCursor)
        self.lock_button.setFixedSize(30, 30)
        self.lock_button.setToolTip("锁定比例")
        self.lock_button.clicked.connect(self._on_lock_toggled)
        hint_row.addWidget(self.lock_button)
        custom_layout.addLayout(hint_row)
        canvas_section.addWidget(self.custom_controls)
        layout.addLayout(canvas_section)

        self.ratio_mode_seg.selected.connect(outpaint_state.set_ratio_mode)
        self._sync_all()
        outpaint_state.changed.connect(self._on_state_changed)
        outpaint_state.image_changed.connect(self._sync_ratio_chips)

    @staticmethod
    def _wrap_switch_row(title, control, parent):
        row = QWidget(parent)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 6, 0, 2)
        layout.setSpacing(8)
        label = QLabel(title, row)
        setFont(label, 11.5)
        label.setStyleSheet("color: %s; background: transparent;" % _TEXT_2)
        layout.addWidget(label)
        layout.addStretch(1)
        layout.addWidget(control)
        return row

    def _on_state_changed(self, key: str):
        if key in ("ext", "ratio", "ratio_mode", "rebuild", "image", "state"):
            self._sync_all()

    def _sync_all(self):
        self._syncing = True
        try:
            self.ratio_mode_seg.set_active(outpaint_state.ratio_mode)
            is_auto = outpaint_state.ratio_mode == "auto"
            self.auto_controls.setVisible(is_auto)
            self.custom_controls.setVisible(not is_auto)
            self._sync_sliders()
            self._sync_ratio_chips()
            self._sync_custom_controls()
            color = QColor(outpaint_state.outpaint_color)
            self.color_button.setStyleSheet(
                "QPushButton { background: %s; border: 1px solid rgba(0,0,0,.18); border-radius: 4px; }"
                % color.name()
            )
        finally:
            self._syncing = False

    def _sync_sliders(self):
        for direction in DIRS:
            base = outpaint_state.img_w if direction in ("l", "r") else outpaint_state.img_h
            pct = (outpaint_state.ext[direction] / base * 100) if base else 0.0
            pct = clamp(pct, 0.0, 200.0)
            self.sliders[direction].blockSignals(True)
            self.sliders[direction].setValue(round(pct))
            self.sliders[direction].blockSignals(False)
            self.slider_values[direction].setText("%d%%" % round(pct))
        self.link_switch.setActive(outpaint_state.link_dirs, animated=False)
        self.outpaint_switch.setActive(outpaint_state.show_outpaint, animated=False)

    def _sync_ratio_chips(self):
        current = outpaint_state.custom_ratio
        for value, chip in self._ratio_chips.items():
            if value == "free":
                active = current is None
            elif value == "orig":
                active = current is not None and outpaint_state.has_image and abs(current - outpaint_state.img_w / outpaint_state.img_h) < 1e-4
            else:
                active = current is not None and abs(current - float(value)) < 1e-4
            chip.setChecked(active)

    def _sync_custom_controls(self):
        self.lock_button.setText("🔒" if outpaint_state.ratio_locked else "🔓")
        self.lock_button.setStyleSheet(
            "QPushButton { background: %s; border: 1px solid %s; border-radius: 6px; font-size: 14px; }"
            % (("rgba(15,108,189,.08)" if outpaint_state.ratio_locked else "#ffffff"),
               ("rgba(15,108,189,.3)" if outpaint_state.ratio_locked else "rgba(0,0,0,.14)"))
        )
        free = outpaint_state.custom_ratio is None
        self.custom_hint.setText(
            "拖动画布<b>四边细线</b>调整尺寸，其它边保持不变。图片可在画布内<b>自由拖动</b>。"
            if free else
            "拖动画布<b>四边细线</b>调整尺寸；锁定比例时其它边自动补齐。图片可在画布内<b>自由拖动</b>。"
        )
        # Ratio inputs are intentionally omitted; ratio presets and edge dragging drive the canvas.

    def _on_prompt_changed(self):
        text = self.prompt_edit.toPlainText()
        if not self._syncing:
            outpaint_state.set_prompt(text)

    def _on_quick(self, factor):
        outpaint_state.apply_quick(factor)

    def _on_slider(self, direction, value):
        if self._syncing:
            return
        outpaint_state.set_ext_pct(direction, value)

    def _on_link_toggled(self, checked):
        if not self._syncing:
            outpaint_state.link_dirs = checked
            outpaint_state.notify("ext")

    def _on_show_outpaint_toggled(self, checked):
        if not self._syncing:
            outpaint_state.show_outpaint = checked
            outpaint_state.notify("show_outpaint")

    def _choose_outpaint_color(self):
        initial = QColor(outpaint_state.outpaint_color)
        color = QColorDialog.getColor(initial, self, "选择扩图区域颜色")
        if color.isValid():
            outpaint_state.outpaint_color = color.name()
            outpaint_state.notify("outpaint_color")

    def _on_ratio_preset(self, value):
        if value == "free":
            outpaint_state.apply_ratio(None)
        elif value == "orig":
            outpaint_state.apply_ratio(
                outpaint_state.img_w / outpaint_state.img_h if outpaint_state.has_image else 1.0
            )
        else:
            outpaint_state.apply_ratio(float(value))

    def _on_lock_toggled(self):
        outpaint_state.ratio_locked = not outpaint_state.ratio_locked
        outpaint_state.notify("ratio_lock")
        outpaint_state.status_message.emit(
            "已锁定宽高比，拖一边其它边自动补齐"
            if outpaint_state.ratio_locked else "已解锁，可自由拖动每一边"
        )
