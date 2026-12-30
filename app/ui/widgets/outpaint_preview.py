import os
from PySide6.QtCore import QByteArray, QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QFrame, QGraphicsBlurEffect,
    QGraphicsDropShadowEffect, QGraphicsPixmapItem, QGraphicsScene,
    QHBoxLayout, QLabel, QLayout, QLineEdit, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)
from app.ui.library.qfluentwidgets import setFont
from app.ui.widgets.outpaint_state import GENERATE_STEPS, PAD, clamp, outpaint_state


_ACCENT = "#0f6cbd"
_TEXT = "#1a1a1f"
_TEXT_2 = "#5d5d68"
_TEXT_3 = "#8f8f99"
_STROKE = "rgba(0,0,0,.07)"
_TOP_BAR_HEIGHT = 48


def _icon_button(text: str, tooltip: str, parent=None, width: int = 30, height: int = 30) -> QPushButton:
    button = QPushButton(text, parent)
    button.setToolTip(tooltip)
    button.setFixedSize(width, height)
    button.setCursor(Qt.PointingHandCursor)
    button.setStyleSheet("""
        QPushButton {
            color: #5d5d68;
            background: transparent;
            border: none;
            border-radius: 6px;
            font-size: 14px;
        }
        QPushButton:hover { background: rgba(0,0,0,.055); color: #1a1a1f; }
        QPushButton:disabled { opacity: 0.35; }
    """)
    return button


# 纯矢量图标
_NAV_ICON_PATHS = {
    "undo": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    "download": '<path d="M12 3v12m0 0-4-4m4 4 4-4"/><path d="M5 19h14"/>',
}


def _nav_svg_renderer(icon_key: str, color: str) -> QSvgRenderer:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="%s" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">%s</svg>'
        % (color, _NAV_ICON_PATHS[icon_key])
    )
    return QSvgRenderer(QByteArray(svg.encode("utf-8")))


class _VectorIconButton(QPushButton):
    def __init__(self, icon_key: str, tooltip: str, parent=None, width=26, height=26, icon_size=15):
        super().__init__(parent)
        self.setToolTip(tooltip)
        self.setFixedSize(width, height)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover, True)
        self._icon_size = icon_size
        self._renderers = {
            "normal": _nav_svg_renderer(icon_key, "#5d5d68"),
            "hover": _nav_svg_renderer(icon_key, "#1a1a1f"),
            "disabled": _nav_svg_renderer(icon_key, "#cbd5e1"),
        }

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        enabled = self.isEnabled()
        hovered = enabled and self.underMouse()
        if hovered:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 0, 0, 14))
            painter.drawRoundedRect(QRectF(self.rect()), 6, 6)
        state = "disabled" if not enabled else ("hover" if hovered else "normal")
        size = self._icon_size
        target = QRectF((self.width() - size) / 2, (self.height() - size) / 2, size, size)
        self._renderers[state].render(painter, target)
        painter.end()


def _segmented(options, parent=None, small=True, embedded=False):
    container = QWidget(parent)
    container.setStyleSheet(
        "QWidget { background: transparent; }"
        if embedded else "QWidget { background: #f1f3f6; border-radius: 8px; }"
    )
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(2)
    buttons = {}
    group = QButtonGroup(container)
    group.setExclusive(True)
    for value, label in options:
        button = QPushButton(label, container)
        button.setCheckable(True)
        button.setCursor(Qt.PointingHandCursor)
        button.setFixedHeight(25 if small else 26)
        button.setStyleSheet("""
            QPushButton {
                color: #475569;
                background: transparent;
                border: none;
                border-radius: %s;
                font-size: %s;
                font-weight: 500;
                padding: 0 %s;
            }
            QPushButton:hover { color: #1a1a1f; border-radius: %s; }
            QPushButton:checked {
                color: #0f6cbd;
                background: %s;
                border: none;
                border-radius: %s;
            }
            QPushButton:disabled { color: #94a3b8; }
        """ % (
            "13px" if embedded else "6px",
            "11px" if small else "12px",
            "9px" if small else "12px",
            "13px" if embedded else "6px",
            "#e8f1fc" if embedded else "#ffffff",
            "13px" if embedded else "6px",
        ))
        group.addButton(button)
        layout.addWidget(button)
        buttons[value] = button
    return container, buttons


def _cached_shadow(width: int, height: int) -> QPixmap:
    margin = 22
    w, h = max(1, round(width)) + margin * 2, max(1, round(height)) + margin * 2
    source = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    source.fill(Qt.transparent)
    painter = QPainter(source)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(0, 0, 0, 75))
    painter.drawRoundedRect(QRectF(margin, margin + 6, max(1, round(width)), max(1, round(height))), 3, 3)
    painter.end()
    scene = QGraphicsScene()
    item = QGraphicsPixmapItem(QPixmap.fromImage(source))
    blur = QGraphicsBlurEffect()
    blur.setBlurRadius(12)
    item.setGraphicsEffect(blur)
    scene.addItem(item)
    scene.setSceneRect(0, 0, w, h)
    shadow = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    shadow.fill(Qt.transparent)
    painter = QPainter(shadow)
    scene.render(painter)
    painter.end()
    return QPixmap.fromImage(shadow)


def _style_capsule(widget: QWidget, object_name: str):
    widget.setObjectName(object_name)
    widget.setFixedHeight(36)
    widget.setAttribute(Qt.WA_StyledBackground, True)
    widget.setStyleSheet("""
        QWidget#%s {
            background: rgba(255,255,255,.94);
            border: 1px solid rgba(15,23,42,.10);
            border-radius: 17px;
        }
        QPushButton, QLineEdit, QLabel { color: #1a1a1f; }
    """ % object_name)
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(14)
    shadow.setOffset(0, 2)
    shadow.setColor(QColor(0, 0, 0, 38))
    widget.setGraphicsEffect(shadow)


def _finish_capsule(layout, widget):
    layout.setSizeConstraint(QLayout.SizeConstraint.SetDefaultConstraint)
    widget.adjustSize()
    widget.setFixedHeight(36)
    widget.setToolTip("")
    for child in widget.findChildren(QWidget):
        if not isinstance(child, _VectorIconButton):
            child.setToolTip("")


class OutpaintNavCapsule(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        _style_capsule(self, "outpaintNavCapsule")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 2, 5, 2)
        layout.setSpacing(4)

        self.view_seg, self.view_buttons = _segmented([("edit", "▤ 编辑"), ("compare", "⇄ 对比")], self, small=False, embedded=True)
        layout.addWidget(self.view_seg)
        self.dir_seg, self.dir_buttons = _segmented([("vertical", "左右"), ("horizontal", "上下")], self, small=False, embedded=True)
        self.dir_seg.hide()
        layout.addWidget(self.dir_seg)

        divider = QFrame(self)
        divider.setFrameShape(QFrame.VLine)
        divider.setStyleSheet("color: rgba(15,23,42,.12);")
        layout.addWidget(divider)
        self.reset_btn = _VectorIconButton("undo", "重置布局", self, 26, 26)
        self.download_btn = _VectorIconButton("download", "下载结果", self, 26, 26)
        layout.addWidget(self.reset_btn)
        layout.addWidget(self.download_btn)

        self.reset_btn.clicked.connect(outpaint_state.reset_layout)
        self.download_btn.clicked.connect(
            lambda: self.parentWidget().parentWidget().download_result()
            if hasattr(self.parentWidget().parentWidget(), "download_result") else None
        )
        _finish_capsule(layout, self)

    def sync(self):
        is_compare = outpaint_state.view == "compare"
        self.view_buttons["edit"].setChecked(not is_compare)
        self.view_buttons["compare"].setChecked(is_compare)
        self.view_buttons["compare"].setEnabled(outpaint_state.has_result)
        self.view_buttons["edit"].setEnabled(outpaint_state.has_image)
        self.dir_seg.setVisible(is_compare)
        if is_compare:
            self.dir_buttons[outpaint_state.compare["dir"]].setChecked(True)
        self.reset_btn.setEnabled(outpaint_state.has_image)
        self.download_btn.setEnabled(outpaint_state.has_result)
        _finish_capsule(self.layout(), self)
        if self.parentWidget() is not None and hasattr(self.parentWidget(), "resize_overlay"):
            self.parentWidget().resize_overlay()


class OutpaintResolutionCapsule(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        _style_capsule(self, "outpaintResolutionCapsule")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 2, 14, 2)
        self.label = QLabel("分辨率: - x -", self)
        self.label.setAlignment(Qt.AlignCenter)
        setFont(self.label, 12, QFont.Medium)
        self.label.setStyleSheet("color: #1a1a1f; background: transparent;")
        layout.addWidget(self.label)
        _finish_capsule(layout, self)

    def sync(self):
        if not outpaint_state.has_image:
            self.label.setText("分辨率: - x -")
        else:
            width, height = outpaint_state.compute_size()
            self.label.setText("分辨率: %d x %d" % (round(width), round(height)))
        _finish_capsule(self.layout(), self)
        if self.parentWidget() is not None and hasattr(self.parentWidget(), "resize_overlay"):
            self.parentWidget().resize_overlay()


class OutpaintZoomCapsule(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        _style_capsule(self, "outpaintZoomCapsule")
        self.setStyleSheet(self.styleSheet() + "\nQLineEdit { border: none; background: transparent; font-size: 11.5px; }")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 2, 5, 2)
        layout.setSpacing(1)
        self.zoom_out = _icon_button("−", "缩小", self, 24, 24)
        self.zoom_input = QLineEdit("100", self)
        self.zoom_input.setFixedSize(40, 24)
        self.zoom_input.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.zoom_unit = QLabel("%", self)
        setFont(self.zoom_unit, 10.5)
        self.zoom_unit.setStyleSheet("color: %s; background: transparent;" % _TEXT_2)
        self.zoom_in = _icon_button("+", "放大", self, 24, 24)
        self.fit_btn = QPushButton("适应", self)
        self.fit_btn.setCursor(Qt.PointingHandCursor)
        self.fit_btn.setFixedHeight(24)
        self.fit_btn.setMinimumWidth(36)
        self.fit_btn.setStyleSheet(
            "QPushButton { border: none; background: transparent; color: #1a1a1f; "
            "font-size: 11.5px; padding: 0 7px; }"
            "QPushButton:hover { color: #0f6cbd; }"
        )
        layout.addWidget(self.zoom_out)
        layout.addWidget(self.zoom_input)
        layout.addWidget(self.zoom_unit)
        layout.addWidget(self.zoom_in)
        layout.addWidget(self.fit_btn)
        _finish_capsule(layout, self)

        self.zoom_out.clicked.connect(lambda: outpaint_state.set_zoom(outpaint_state.zoom / 1.25))
        self.zoom_in.clicked.connect(lambda: outpaint_state.set_zoom(outpaint_state.zoom * 1.25))
        self.fit_btn.clicked.connect(lambda: outpaint_state.set_zoom(outpaint_state.fit_zoom()))
        self.zoom_input.editingFinished.connect(self._on_zoom_edited)

    def _on_zoom_edited(self):
        try:
            value = float(self.zoom_input.text()) or 100.0
        except ValueError:
            value = 100.0
        outpaint_state.set_zoom(value / 100.0)

    def sync(self):
        if not self.zoom_input.hasFocus():
            self.zoom_input.setText(str(round(outpaint_state.zoom * 100)))


class OutpaintCanvasWidget(QWidget):
    def __init__(self, stage, parent=None):
        super().__init__(parent)
        self.stage = stage
        self.setMouseTracking(True)
        self.setCursor(Qt.ArrowCursor)
        self._shadow_cache = {}
        self._drag = None

    def _paint_dot_background(self, painter):
        pass

    def _image_rect(self):
        state = outpaint_state
        width, height = state.compute_size()
        z = state.zoom
        ix = (width - state.img_w) / 2 * z + state.offset["x"] * z
        iy = (height - state.img_h) / 2 * z + state.offset["y"] * z
        return QRectF(ix, iy, state.img_w * z, state.img_h * z)

    def paintEvent(self, event):
        state = outpaint_state
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        rect = self.rect()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(rect), 5, 5)
        painter.setClipPath(clip)

        rgb = QColor(state.outpaint_color)
        if not rgb.isValid():
            rgb = QColor("#0f6cbd")
        if state.show_outpaint:
            painter.fillRect(rect, QColor(rgb.red(), rgb.green(), rgb.blue(), 43))
            painter.setPen(QPen(QColor(255, 255, 255, 56), 2))
            for i in range(-self.height(), self.width() + 1, 16):
                painter.drawLine(i, 0, i + self.height(), self.height())
        else:
            painter.fillRect(rect, QColor(0, 0, 0, 6))

        image_rect = self._image_rect()
        key = (round(image_rect.width()), round(image_rect.height()))
        shadow = self._shadow_cache.get(key)
        if shadow is None:
            shadow = _cached_shadow(key[0], key[1])
            self._shadow_cache[key] = shadow
        painter.drawPixmap(QPointF(image_rect.left() - 22, image_rect.top() - 22), shadow)
        painter.drawPixmap(image_rect, state.pixmap, QRectF(state.pixmap.rect()))

        if state.ratio_mode == "custom":
            self._draw_edges(painter, rect)
        painter.end()

    @staticmethod
    def _draw_edges(painter, rect):
        w, h = rect.width(), rect.height()
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#8be9a8"), 1.5, Qt.DashLine))
        painter.drawLine(QPointF(0.75, 0.75), QPointF(w - 0.75, 0.75))
        painter.drawLine(QPointF(0.75, h - 0.75), QPointF(w - 0.75, h - 0.75))
        painter.drawLine(QPointF(0.75, 0.75), QPointF(0.75, h - 0.75))
        painter.drawLine(QPointF(w - 0.75, 0.75), QPointF(w - 0.75, h - 0.75))

    def _hit_edge(self, pos: QPointF):
        if outpaint_state.ratio_mode != "custom":
            return None
        w, h = self.width(), self.height()
        x, y = pos.x(), pos.y()
        if abs(y) <= 12 and 0 <= x <= w:
            return "t"
        if abs(y - h) <= 12 and 0 <= x <= w:
            return "b"
        if abs(x) <= 12 and 0 <= y <= h:
            return "l"
        if abs(x - w) <= 12 and 0 <= y <= h:
            return "r"
        return None

    def mousePressEvent(self, event):
        state = outpaint_state
        if state.generating or not state.has_image or event.button() != Qt.LeftButton:
            return
        edge = self._hit_edge(event.position())
        width, height = state.compute_size()
        z = state.zoom
        pos = state.canvas_pos or QPoint(0, 0)
        if edge:
            self._drag = {
                "kind": "edge",
                "edge": edge,
                "sx": event.globalPosition().x(),
                "sy": event.globalPosition().y(),
                "start": dict(state.ext),
                "canvas_pos": QPoint(pos),
                "bottom": pos.y() + height * z,
                "right": pos.x() + width * z,
                "img_screen": QPointF(
                    pos.x() + (width - state.img_w) / 2 * z + state.offset["x"] * z,
                    pos.y() + (height - state.img_h) / 2 * z + state.offset["y"] * z,
                ),
            }
        else:
            image_rect = self._image_rect()
            if not image_rect.contains(event.position()):
                return
            self._drag = {
                "kind": "img",
                "sx": event.globalPosition().x(),
                "sy": event.globalPosition().y(),
                "start_offset": dict(state.offset),
            }
        self.grabMouse()
        self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event):
        state = outpaint_state
        if self._drag is not None:
            dx = event.globalPosition().x() - self._drag["sx"]
            dy = event.globalPosition().y() - self._drag["sy"]
            if self._drag["kind"] == "edge":
                self._drag_edge(self._drag["edge"], dx, dy)
            else:
                self._drag_image(dx, dy)
            return
        edge = self._hit_edge(event.position())
        if edge in ("t", "b"):
            self.setCursor(Qt.SizeVerCursor)
        elif edge in ("l", "r"):
            self.setCursor(Qt.SizeHorCursor)
        elif self._image_rect().contains(event.position()):
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if self._drag is None:
            return
        was_edge = self._drag["kind"] == "edge"
        self._drag = None
        self.releaseMouse()
        self.setCursor(Qt.ArrowCursor)
        if was_edge:
            self.stage.settle_canvas()
        else:
            self.stage.parentWidget().layout_canvas()
        outpaint_state.invalidate_result()
        outpaint_state.notify("view")

    def _drag_edge(self, edge, dx, dy):
        state = outpaint_state
        drag = self._drag
        se = drag["start"]
        z = state.zoom
        e = dict(se)
        locked = state.custom_ratio is not None and state.ratio_locked and state.custom_ratio

        if not locked:
            if edge == "t":
                e["t"] = clamp(se["t"] - dy / z, 0, state.img_h * 3)
            elif edge == "b":
                e["b"] = clamp(se["b"] + dy / z, 0, state.img_h * 3)
            elif edge == "l":
                e["l"] = clamp(se["l"] - dx / z, 0, state.img_w * 3)
            elif edge == "r":
                e["r"] = clamp(se["r"] + dx / z, 0, state.img_w * 3)
            state.ext = e
        else:
            t, b, l, r = se["t"], se["b"], se["l"], se["r"]
            if edge in ("t", "b"):
                dragged = clamp(se["t"] - dy / z, 0, state.img_h * 3) if edge == "t" else clamp(se["b"] + dy / z, 0, state.img_h * 3)
                height = state.img_h + (dragged + se["b"] if edge == "t" else se["t"] + dragged)
                width = round(height * state.custom_ratio)
                if width > state.img_w * 4:
                    width = state.img_w * 4
                    height = round(width / state.custom_ratio)
                if height > state.img_h * 4:
                    height = state.img_h * 4
                    width = round(height * state.custom_ratio)
                if width < state.img_w:
                    width = state.img_w
                    height = round(width / state.custom_ratio)
                total_v = height - state.img_h
                df = min(dragged, total_v)
                if edge == "t":
                    t, b = df, total_v - df
                else:
                    b, t = df, total_v - df
                total_h = width - state.img_w
                total_sum = se["l"] + se["r"]
                if total_sum > 1e-6:
                    l = total_h * (se["l"] / total_sum)
                    r = total_h - l
                else:
                    l = r = total_h / 2
                state.ext = {"t": t, "b": b, "l": l, "r": r}
            else:
                dragged = clamp(se["l"] - dx / z, 0, state.img_w * 3) if edge == "l" else clamp(se["r"] + dx / z, 0, state.img_w * 3)
                width = state.img_w + (dragged + se["r"] if edge == "l" else se["l"] + dragged)
                height = round(width / state.custom_ratio)
                if width > state.img_w * 4:
                    width = state.img_w * 4
                    height = round(width / state.custom_ratio)
                if height > state.img_h * 4:
                    height = state.img_h * 4
                    width = round(height / state.custom_ratio)
                if height < state.img_h:
                    height = state.img_h
                    width = round(height * state.custom_ratio)
                total_h = width - state.img_w
                df = min(dragged, total_h)
                if edge == "l":
                    l, r = df, total_h - df
                else:
                    r, l = df, total_h - df
                total_v = height - state.img_h
                total_sum = se["t"] + se["b"]
                if total_sum > 1e-6:
                    t = total_v * (se["t"] / total_sum)
                    b = total_v - t
                else:
                    t = b = total_v / 2
                state.ext = {"t": t, "b": b, "l": l, "r": r}

        width, height = state.compute_size()
        cw, ch = width * z, height * z
        start_pos = drag["canvas_pos"]
        if edge == "t":
            state.canvas_pos = QPoint(start_pos.x(), round(drag["bottom"] - ch))
        elif edge == "l":
            state.canvas_pos = QPoint(round(drag["right"] - cw), start_pos.y())
        else:
            state.canvas_pos = QPoint(start_pos)
        state.offset["x"] = (drag["img_screen"].x() - state.canvas_pos.x() - (width - state.img_w) / 2 * z) / z
        state.offset["y"] = (drag["img_screen"].y() - state.canvas_pos.y() - (height - state.img_h) / 2 * z) / z
        state.notify("ext")
        self.stage.parentWidget().layout_canvas()

    def _drag_image(self, dx, dy):
        state = outpaint_state
        z = state.zoom
        start = self._drag["start_offset"]
        state.offset["x"] = clamp(start["x"] + dx / z, -(state.ext["l"] + state.ext["r"]) / 2, (state.ext["l"] + state.ext["r"]) / 2)
        state.offset["y"] = clamp(start["y"] + dy / z, -(state.ext["t"] + state.ext["b"]) / 2, (state.ext["t"] + state.ext["b"]) / 2)
        self.stage.parentWidget().layout_canvas()


class OutpaintCompareWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._dragging = False

    def _divider_pos(self):
        state = outpaint_state
        pos = clamp(state.compare["pos"], 4, 96)
        return pos

    def paintEvent(self, event):
        state = outpaint_state
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        rect = self.rect()
        path = QPainterPath()
        path.addRoundedRect(QRectF(rect), 5, 5)
        painter.setClipPath(path)
        painter.fillRect(rect, QColor("#ffffff"))
        target = QRectF(rect)
        painter.drawPixmap(target, state.snapshot, QRectF(state.snapshot.rect()))
        pos = self._divider_pos()
        if state.compare["dir"] == "vertical":
            clip = QRectF(0, 0, rect.width() * pos / 100, rect.height())
        else:
            clip = QRectF(0, 0, rect.width(), rect.height() * pos / 100)
        painter.save()
        painter.setClipRect(clip)
        painter.drawPixmap(target, state.result, QRectF(state.result.rect()))
        painter.restore()

        # Divider
        painter.setPen(QPen(QColor(0, 0, 0, 40), 3))
        if state.compare["dir"] == "vertical":
            x = rect.width() * pos / 100
            painter.drawLine(x, 0, x, rect.height())
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawLine(x, 0, x, rect.height())
            handle = QPointF(x, rect.height() / 2)
        else:
            y = rect.height() * pos / 100
            painter.drawLine(0, y, rect.width(), y)
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawLine(0, y, rect.width(), y)
            handle = QPointF(rect.width() / 2, y)
        painter.setPen(QPen(QColor(0, 0, 0, 30), 1))
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(handle, 17, 17)
        painter.setPen(QPen(QColor(_TEXT_2), 1.8))
        if state.compare["dir"] == "vertical":
            painter.drawLine(handle.x() - 6, handle.y(), handle.x() + 6, handle.y())
            painter.drawLine(handle.x() - 9, handle.y() - 4, handle.x() - 5, handle.y())
            painter.drawLine(handle.x() - 9, handle.y() + 4, handle.x() - 5, handle.y())
            painter.drawLine(handle.x() + 9, handle.y() - 4, handle.x() + 5, handle.y())
            painter.drawLine(handle.x() + 9, handle.y() + 4, handle.x() + 5, handle.y())
        else:
            painter.drawLine(handle.x(), handle.y() - 6, handle.x(), handle.y() + 6)
            painter.drawLine(handle.x() - 4, handle.y() - 9, handle.x(), handle.y() - 5)
            painter.drawLine(handle.x() + 4, handle.y() - 9, handle.x(), handle.y() - 5)
            painter.drawLine(handle.x() - 4, handle.y() + 9, handle.x(), handle.y() + 5)
            painter.drawLine(handle.x() + 4, handle.y() + 9, handle.x(), handle.y() + 5)

        # Tags
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(20, 20, 26, 158))
        left_tag = QRectF(12, 12, 62, 22)
        right_tag = (
            QRectF(12, rect.height() - 34, 48, 22)
            if state.compare["dir"] == "horizontal" else QRectF(rect.width() - 60, 12, 48, 22)
        )
        painter.drawRoundedRect(left_tag, 5, 5)
        painter.drawRoundedRect(right_tag, 5, 5)
        painter.setPen(QColor("#ffffff"))
        setFont(painter, 10.5)
        painter.drawText(left_tag, Qt.AlignCenter, "生成结果")
        painter.drawText(right_tag, Qt.AlignCenter, "原画布")
        painter.end()

    def _near_divider(self, pos):
        state = outpaint_state
        pos_value = self._divider_pos()
        if state.compare["dir"] == "vertical":
            return abs(pos.x() - self.width() * pos_value / 100) <= 18
        return abs(pos.y() - self.height() * pos_value / 100) <= 18

    def mousePressEvent(self, event):
        if not self._near_divider(event.position()):
            return
        self._dragging = True
        self.grabMouse()
        self.setCursor(Qt.ClosedHandCursor)
        self._update_pos(event.position())
        event.accept()

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._update_pos(event.position())
        elif self._near_divider(event.position()):
            self.setCursor(Qt.SizeHorCursor if outpaint_state.compare["dir"] == "vertical" else Qt.SizeVerCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if not self._dragging:
            return
        self._dragging = False
        self.releaseMouse()
        self.setCursor(Qt.ArrowCursor)

    def _update_pos(self, pos):
        state = outpaint_state
        if state.compare["dir"] == "vertical":
            value = pos.x() / max(1, self.width()) * 100
        else:
            value = pos.y() / max(1, self.height()) * 100
        state.compare["pos"] = clamp(value, 4, 96)
        self.update()


class OutpaintEmptyState(QWidget):
    def __init__(self, choose_file, parent=None):
        super().__init__(parent)
        self.choose_file = choose_file
        self.setCursor(Qt.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(7)

        icon = QLabel("⬆", self)
        icon.setFixedSize(56, 56)
        icon.setAlignment(Qt.AlignCenter)
        setFont(icon, 26)
        icon.setStyleSheet(
            "color: %s; background: rgba(255,255,255,.85); border: 1px solid %s; "
            "border-radius: 15px;" % (_ACCENT, _STROKE)
        )
        layout.addWidget(icon, 0, Qt.AlignCenter)
        self.title = QLabel("拖入图片，开始扩图", self)
        setFont(self.title, 14, QFont.DemiBold)
        self.title.setStyleSheet("color: %s; background: transparent;" % _TEXT)
        layout.addWidget(self.title, 0, Qt.AlignCenter)
        self.sub = QLabel("支持 JPG / PNG / WebP，或点击选择文件", self)
        setFont(self.sub, 11.5)
        self.sub.setStyleSheet("color: %s; background: transparent;" % _TEXT_2)
        layout.addWidget(self.sub, 0, Qt.AlignCenter)
        dim = QLabel("上传后自动缩放至整屏可见 · 最大支持 2K 画布 · 可放大滚动查看", self)
        setFont(dim, 10.5)
        dim.setStyleSheet("color: %s; background: transparent;" % _TEXT_3)
        layout.addSpacing(12)
        layout.addWidget(dim, 0, Qt.AlignCenter)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.choose_file()
        super().mousePressEvent(event)

    def sync(self):
        self.title.setText("拖入视频，开始扩图" if outpaint_state.mode == "video" else "拖入图片，开始扩图")
        self.sub.setText(
            "支持 JPG / PNG / WebP / MP4，或点击选择文件"
            if outpaint_state.mode == "video" else "支持 JPG / PNG / WebP，或点击选择文件"
        )


class _ProgressRing(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(54, 54)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(3, 3, 48, 48)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 18), 3.5))
        painter.drawEllipse(rect)
        painter.setPen(QPen(QColor(_ACCENT), 3.5, Qt.SolidLine, Qt.RoundCap))
        span = -360 * outpaint_state.progress
        painter.drawArc(rect, -90 * 16, int(span * 16))
        painter.end()


class OutpaintGeneratingOverlay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._card = QWidget(self)
        self._card.setFixedWidth(250)
        self._card.setStyleSheet("QWidget { background: #ffffff; border: 1px solid %s; border-radius: 14px; }" % _STROKE)
        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(24, 20, 24, 20)
        card_layout.setSpacing(6)
        card_layout.setAlignment(Qt.AlignCenter)
        self._ring = _ProgressRing(self._card)
        card_layout.addWidget(self._ring, 0, Qt.AlignCenter)
        self._title = QLabel("正在生成扩图…", self._card)
        setFont(self._title, 13, QFont.DemiBold)
        self._title.setAlignment(Qt.AlignCenter)
        self._title.setStyleSheet("color: %s; background: transparent;" % _TEXT)
        card_layout.addWidget(self._title)
        self._sub = QLabel(GENERATE_STEPS[0], self._card)
        setFont(self._sub, 11)
        self._sub.setAlignment(Qt.AlignCenter)
        self._sub.setStyleSheet("color: %s; background: transparent;" % _TEXT_3)
        card_layout.addWidget(self._sub)
        self._bar = QFrame(self._card)
        self._bar.setFixedHeight(4)
        self._bar.setStyleSheet("QFrame { background: #f2f2f6; border-radius: 2px; }")
        card_layout.addWidget(self._bar)
        self._pct = QLabel("0%", self._card)
        setFont(self._pct, 10.5)
        self._pct.setAlignment(Qt.AlignCenter)
        self._pct.setStyleSheet("color: %s; background: transparent;" % _TEXT_3)
        card_layout.addWidget(self._pct)

        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignCenter)
        outer.addWidget(self._card, 0, Qt.AlignCenter)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._card.move((self.width() - self._card.width()) // 2, (self.height() - self._card.height()) // 2)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(255, 255, 255, 140))
        painter.end()

    def update_progress(self):
        self._sub.setText(outpaint_state.progress_sub)
        self._pct.setText("%d%%" % round(outpaint_state.progress * 100))
        fraction = outpaint_state.progress
        self._bar.setStyleSheet(
            "QFrame { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            "stop:0 #0f6cbd stop:%0.3f #0f6cbd stop:%0.3f #f2f2f6 stop:1 #f2f2f6); border-radius: 2px; }"
            % (fraction, fraction)
        )
        self._ring.update()
        self.update()


class OutpaintStage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setObjectName("outpaintStage")
        self.setStyleSheet("""
            QWidget#outpaintStage {
                border: 1px solid rgba(15,23,42,.08);
                border-radius: 0px;
            }
            QScrollBar:horizontal { height: 10px; background: transparent; }
            QScrollBar:vertical { width: 10px; background: transparent; }
            QScrollBar::handle:horizontal, QScrollBar::handle:vertical {
                background: rgba(15,23,42,.20); border-radius: 5px; min-height: 24px; min-width: 24px;
            }
            QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
            QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
        """)

        layout = QVBoxLayout(self)
        # Reserve a dedicated top strip for the floating capsules so they never cover the canvas.
        layout.setContentsMargins(0, _TOP_BAR_HEIGHT, 0, 0)
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(False)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        layout.addWidget(self.scroll)

        self.plane = QWidget(self.scroll)
        self.plane.setStyleSheet("QWidget { background: transparent; }")
        self.scroll.setWidget(self.plane)

        self.canvas = OutpaintCanvasWidget(self, self.plane)
        self.compare = OutpaintCompareWidget(self.plane)
        self.empty = OutpaintEmptyState(self.choose_file, self)
        self.generating = OutpaintGeneratingOverlay(self)
        self.generating.hide()
        self.nav_capsule = OutpaintNavCapsule(self)
        self.resolution_capsule = OutpaintResolutionCapsule(self)
        self.zoom_capsule = OutpaintZoomCapsule(self)

        self._drag_over = False

    def choose_file(self):
        file_filter = (
            "视频文件 (*.mp4 *.mov *.avi *.mkv);;图片文件 (*.png *.jpg *.jpeg *.bmp *.webp);;所有文件 (*)"
            if outpaint_state.mode == "video" else
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp);;所有文件 (*)"
        )
        options = QFileDialog.Option.DontUseNativeDialog if os.name == "posix" else QFileDialog.Option(0)
        path, _ = QFileDialog.getOpenFileName(self, "选择扩图文件", "", file_filter, options=options)
        if path:
            self.parentWidget().load_file(path)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._drag_over = True
            self.update()

    def dragLeaveEvent(self, event):
        self._drag_over = False
        self.update()

    def dropEvent(self, event):
        self.dragLeaveEvent(event)
        urls = event.mimeData().urls()
        if urls:
            self.parentWidget().load_file(urls[0].toLocalFile())
        event.acceptProposedAction()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        canvas_rect = QRectF(0, _TOP_BAR_HEIGHT, self.width(), max(0.0, self.height() - _TOP_BAR_HEIGHT))
        painter.fillRect(canvas_rect, QColor("#eceef1"))

        # 顶部标题信息展示行：带透明效果的浅色背景，承载导航、分辨率、缩放三个组件
        header = QRectF(0, 0, self.width(), _TOP_BAR_HEIGHT)
        gradient = QLinearGradient(0, 0, 0, _TOP_BAR_HEIGHT)
        gradient.setColorAt(0, QColor(255, 255, 255, 225))
        gradient.setColorAt(1, QColor(248, 250, 252, 190))
        painter.fillRect(header, gradient)
        painter.setPen(QPen(QColor(15, 23, 42, 16), 1))
        painter.drawLine(QPointF(0, _TOP_BAR_HEIGHT - 0.5), QPointF(self.width(), _TOP_BAR_HEIGHT - 0.5))

        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(_ACCENT) if self._drag_over else QColor(15, 23, 42, 20), 1))
        painter.drawRect(rect)
        painter.end()

    def resize_overlay(self):
        self.empty.setGeometry(self.rect())
        self.generating.setGeometry(self.rect())
        y = 6
        self.nav_capsule.move(14, y)
        self.resolution_capsule.move((self.width() - self.resolution_capsule.width()) // 2, y)
        self.zoom_capsule.move(self.width() - self.zoom_capsule.width() - 14, y)
        for capsule in (self.nav_capsule, self.resolution_capsule, self.zoom_capsule):
            capsule.setFixedHeight(36)
            capsule.raise_()
        if self.generating.isVisible():
            self.generating.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resize_overlay()
        outpaint_state.stage_size = (self.width(), self.height())
        self.parentWidget().layout_canvas(center=True)

    def settle_canvas(self):
        state = outpaint_state
        if not state.has_image:
            return
        width, height = state.compute_size()
        z = state.zoom
        cw, ch = width * z, height * z
        vp = self.scroll.viewport()
        pw = max(cw + PAD * 2, vp.width())
        ph = max(ch + PAD * 2, vp.height())
        pos = state.canvas_pos or QPoint(PAD, PAD)
        ix = pos.x() + (width - state.img_w) / 2 * z + state.offset["x"] * z
        iy = pos.y() + (height - state.img_h) / 2 * z + state.offset["y"] * z
        ivx = ix - self.scroll.horizontalScrollBar().value()
        ivy = iy - self.scroll.verticalScrollBar().value()
        cx, cy = pos.x(), pos.y()
        cx = clamp(cx, PAD, max(PAD, pw - PAD - cw))
        cy = clamp(cy, PAD, max(PAD, ph - PAD - ch))
        state.canvas_pos = QPoint(round(cx), round(cy))
        self.plane.resize(round(pw), round(ph))
        nix = cx + (width - state.img_w) / 2 * z + state.offset["x"] * z
        niy = cy + (height - state.img_h) / 2 * z + state.offset["y"] * z
        self.scroll.horizontalScrollBar().setValue(max(0, round(nix - ivx)))
        self.scroll.verticalScrollBar().setValue(max(0, round(niy - ivy)))
        self.parentWidget().layout_canvas()


class OutpaintStatusbar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(26)
        self.label = QLabel(self)
        self.label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        setFont(self.label, 10.5)
        self.label.setStyleSheet("color: %s; background: transparent;" % _TEXT_3)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.addWidget(self.label)

    def sync(self):
        state = outpaint_state
        if not state.has_image:
            self.label.setText("")
            return
        width, height = state.compute_size()
        pct = lambda d: round(state.ext[d] / ((state.img_w if d in ("l", "r") else state.img_h) or 1) * 100)
        self.label.setText(
            "画布 %d × %d    |    原图 %d × %d    |    扩展 上 %d%% 下 %d%% 左 %d%% 右 %d%%    |    缩放 %d%%"
            % (
                round(width), round(height), state.img_w, state.img_h,
                pct("t"), pct("b"), pct("l"), pct("r"),
                round(state.zoom * 100),
            )
        )


class OutpaintPreviewWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("OutpaintPreviewPage")
        self.setStyleSheet("QWidget#OutpaintPreviewPage { background: #f4f4f9; }")
        self._syncing = False
        self._generate_timer = QTimer(self)
        self._generate_timer.setInterval(30)
        self._generate_timer.timeout.connect(self._on_generate_tick)
        self._generate_start = None
        self._image_anchor = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.stage = OutpaintStage(self)
        layout.addWidget(self.stage, 1)
        self.statusbar = OutpaintStatusbar(self)
        layout.addWidget(self.statusbar)

        nav = self.stage.nav_capsule
        nav.view_buttons["edit"].clicked.connect(self._switch_to_edit)
        nav.view_buttons["compare"].clicked.connect(self._switch_to_compare)
        nav.dir_buttons["vertical"].clicked.connect(self._set_dir_vertical)
        nav.dir_buttons["horizontal"].clicked.connect(self._set_dir_horizontal)

        outpaint_state.changed.connect(self._on_state_changed)
        outpaint_state.image_changed.connect(self._on_image_changed)
        outpaint_state.generate_requested.connect(self.generate)
        self.rebuild()

    def _on_state_changed(self, key: str):
        if key == "zoom":
            self.layout_canvas(center=True)
            self.center_scroll()
        elif key == "mode":
            self.stage.empty.sync()
            self.rebuild(center=False)
        elif key in ("rebuild", "ratio_mode"):
            self.rebuild(center=True)
        elif key == "ext":
            self.layout_canvas(keep_image=True)
        elif key in ("show_outpaint", "ratio", "ratio_lock"):
            self.layout_canvas()
        elif key == "view":
            self.rebuild()
        self.stage.nav_capsule.sync()
        self.stage.resolution_capsule.sync()
        self.stage.zoom_capsule.sync()
        self.statusbar.sync()

    def _on_image_changed(self):
        self.stage.empty.sync()
        self.rebuild(center=True)
        self.stage.nav_capsule.sync()
        self.stage.resolution_capsule.sync()
        self.stage.zoom_capsule.sync()
        self.statusbar.sync()

    def _switch_to_edit(self):
        outpaint_state.view = "edit"
        self.rebuild()

    def _switch_to_compare(self):
        if not outpaint_state.has_result:
            return
        outpaint_state.view = "compare"
        self.rebuild()

    def _set_dir_vertical(self):
        outpaint_state.compare["dir"] = "vertical"
        self._on_state_changed("view")

    def _set_dir_horizontal(self):
        outpaint_state.compare["dir"] = "horizontal"
        self._on_state_changed("view")

    def center_scroll(self):
        vp = self.stage.scroll.viewport()
        self.stage.scroll.horizontalScrollBar().setValue(
            max(0, round((self.stage.plane.width() - vp.width()) / 2))
        )
        self.stage.scroll.verticalScrollBar().setValue(
            max(0, round((self.stage.plane.height() - vp.height()) / 2))
        )

    def rebuild(self, center: bool = False):
        state = outpaint_state
        vp = self.stage.scroll.viewport()
        state.stage_size = (vp.width(), vp.height())
        show_empty = not state.has_image
        self.stage.empty.setVisible(show_empty)
        self.stage.generating.setVisible(state.generating)
        if show_empty:
            self.stage.canvas.hide()
            self.stage.compare.hide()
            return
        if state.view == "compare" and state.has_result:
            self.stage.canvas.hide()
            self.stage.compare.show()
            self.layout_compare()
        else:
            self.stage.compare.hide()
            self.stage.canvas.show()
            self.layout_canvas(center=center)
            if center:
                self.center_scroll()
        self._sync_capsules()
        self.statusbar.sync()

    def _image_offset(self):
        state = outpaint_state
        z = state.zoom
        return QPointF(
            ((state.ext["l"] + state.ext["r"]) / 2 + state.offset["x"]) * z,
            ((state.ext["t"] + state.ext["b"]) / 2 + state.offset["y"]) * z,
        )

    def layout_canvas(self, center: bool = False, keep_image: bool = False):
        state = outpaint_state
        if not state.has_image:
            return
        width, height = state.compute_size()
        z = state.zoom
        cw, ch = width * z, height * z
        vp = self.stage.scroll.viewport()
        if state.canvas_pos is None:
            state.canvas_pos = QPoint(0, 0)
            center = True
        pw = max(cw + PAD * 2, vp.width())
        ph = max(ch + PAD * 2, vp.height())
        self.stage.plane.resize(round(pw), round(ph))
        offset = self._image_offset()
        if center or self._image_anchor is None:
            if center:
                state.canvas_pos = QPoint(round((pw - cw) / 2), round((ph - ch) / 2))
            self._image_anchor = QPointF(state.canvas_pos.x(), state.canvas_pos.y()) + offset
        elif keep_image:
            # 保持原图在画布中的屏幕位置固定，只让四周扩图区域随之变化
            state.canvas_pos = QPoint(
                round(self._image_anchor.x() - offset.x()),
                round(self._image_anchor.y() - offset.y()),
            )
        else:
            self._image_anchor = QPointF(state.canvas_pos.x(), state.canvas_pos.y()) + offset
        self.stage.canvas.move(state.canvas_pos)
        self.stage.canvas.resize(max(1, round(cw)), max(1, round(ch)))
        self.stage.canvas.update()
        self._sync_capsules()
        self.statusbar.sync()

    def layout_compare(self):
        state = outpaint_state
        width, height = state.compute_size()
        z = state.zoom
        w, h = max(1, round(width * z)), max(1, round(height * z))
        vp = self.stage.scroll.viewport()
        pw = max(w + PAD * 2, vp.width())
        ph = max(h + PAD * 2, vp.height())
        self.stage.plane.resize(round(pw), round(ph))
        self.stage.compare.move(round((pw - w) / 2), round((ph - h) / 2))
        self.stage.compare.resize(w, h)
        self.stage.compare.update()
        self.statusbar.sync()
        self._sync_capsules()

    def load_file(self, path: str):
        if outpaint_state.generating:
            return
        viewport = self.stage.scroll.viewport()
        stage_size = (viewport.width(), viewport.height())
        if path.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
            pixmap = self._extract_video_frame(path)
            if pixmap is None:
                return
            outpaint_state.file_is_video = True
            outpaint_state.load_file(path, stage_size, pixmap=pixmap)
        else:
            outpaint_state.load_file(path, stage_size)

    @staticmethod
    def _extract_video_frame(path: str):
        try:
            import cv2
            capture = cv2.VideoCapture(path)
            ok, frame = capture.read()
            capture.release()
            if not ok:
                return None
            height, width, channels = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = QImage(rgb.data, width, height, width * channels, QImage.Format_RGB888)
            return QPixmap.fromImage(image.copy())
        except Exception:
            return None

    def generate(self):
        state = outpaint_state
        if not state.has_image or state.generating:
            return
        state.generating = True
        if state.view == "compare":
            state.view = "edit"
            self.rebuild()
        self.stage.generating.setVisible(True)
        self.stage.generating.raise_()
        self.stage.generating.update_progress()
        import time
        self._generate_start = time.monotonic()
        self._generate_timer.start()
        self._sync_capsules()

    def _sync_capsules(self):
        self.stage.nav_capsule.sync()
        self.stage.resolution_capsule.sync()
        self.stage.zoom_capsule.sync()

    def _on_generate_tick(self):
        import time
        state = outpaint_state
        elapsed = (time.monotonic() - self._generate_start) * 1000
        progress = clamp(elapsed / 1700, 0.0, 1.0)
        state.progress = progress
        state.progress_sub = GENERATE_STEPS[min(len(GENERATE_STEPS) - 1, int(progress * len(GENERATE_STEPS)))]
        self.stage.generating.update_progress()
        if progress >= 1:
            self._generate_timer.stop()
            state.result_w = round(state.compute_size()[0])
            state.result_h = round(state.compute_size()[1])
            state.result_ox = state.offset["x"]
            state.result_oy = state.offset["y"]
            state.result = state.build_result_image()
            state.snapshot = state.build_snapshot()
            state.generating = False
            state.view = "compare"
            self.stage.generating.hide()
            self.rebuild()

    def download_result(self):
        state = outpaint_state
        if not state.has_result:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存扩图结果",
            "outpaint-%dx%d.jpg" % (state.result_w, state.result_h),
            "图片文件 (*.jpg *.jpeg *.png)",
        )
        if path:
            state.result.save(path)
