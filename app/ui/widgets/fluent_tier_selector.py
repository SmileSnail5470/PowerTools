from typing import Any
from PySide6.QtCore import Qt, Signal, QPropertyAnimation, QVariantAnimation, QEasingCurve, QPoint, QPointF, QRectF, QTimer, QByteArray, QSize
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QLinearGradient, QPen
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QWidget, QFrame, QLabel, QPushButton, QHBoxLayout, QVBoxLayout, QSizePolicy, QGraphicsDropShadowEffect


TEXT_PRIMARY = QColor("#141821")
TEXT_SECONDARY = QColor("#5B6472")
ITEM_IDLE = QColor("#545F71")


def _bezier_easing() -> QEasingCurve:
    curve = QEasingCurve(QEasingCurve.Type.BezierSpline)
    curve.addCubicBezierSegment(QPointF(0.22, 1.0), QPointF(0.36, 1.0), QPointF(1.0, 1.0))
    return curve


def _rgba(rgb: tuple[int, int, int], alpha: float) -> QColor:
    return QColor(rgb[0], rgb[1], rgb[2], int(round(alpha * 255)))


def _lerp_color(a: QColor, b: QColor, progress: float) -> QColor:
    return QColor(
        int(round(a.red() + (b.red() - a.red()) * progress)),
        int(round(a.green() + (b.green() - a.green()) * progress)),
        int(round(a.blue() + (b.blue() - a.blue()) * progress)),
        int(round(a.alpha() + (b.alpha() - a.alpha()) * progress)),
    )


class _FluentIconBox(QWidget):
    def __init__(self, rgb: tuple[int, int, int], parent=None):
        super().__init__(parent)
        self.setFixedSize(36, 36)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._rgb = rgb
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
            'stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
            '<polyline points="2 17 12 22 22 17"/>'
            '<polyline points="2 12 12 17 22 12"/>'
            '</svg>'
        )
        self._renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        self._shadow = QGraphicsDropShadowEffect(self)
        self._shadow.setBlurRadius(10)
        self._shadow.setXOffset(0)
        self._shadow.setYOffset(4)
        self.setGraphicsEffect(self._shadow)
        self.set_accent(rgb)

    def set_accent(self, rgb: tuple[int, int, int]):
        self._rgb = rgb
        self._shadow.setColor(_rgba(rgb, 0.36))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        path = QPainterPath()
        path.addRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 11, 11)
        gradient = QLinearGradient(0, 0, rect.width(), rect.height())
        gradient.setColorAt(0, _rgba(self._rgb, 0.95))
        gradient.setColorAt(1, _rgba(self._rgb, 0.78))
        painter.fillPath(path, gradient)
        inner = QPainterPath()
        inner.addRoundedRect(rect.adjusted(1, 1, -1, -1), 10, 10)
        painter.setPen(QPen(QColor(255, 255, 255, 115), 1))
        painter.drawPath(inner)
        self._renderer.render(painter, QRectF(8.5, 8.5, 19, 19))
        painter.end()


class _FluentStatusPill(QWidget):
    def __init__(self, rgb: tuple[int, int, int], soft: QColor, text: str, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._rgb = rgb
        self._soft = soft
        self._text = text
        self._opacity = 1.0
        font = QFont()
        font.setPixelSize(10)
        font.setWeight(QFont.Weight.DemiBold)
        self.setFont(font)
        self._shadow = QGraphicsDropShadowEffect(self)
        self._shadow.setBlurRadius(2)
        self._shadow.setXOffset(0)
        self._shadow.setYOffset(1)
        self.setGraphicsEffect(self._shadow)
        self.set_accent(rgb, soft)

    def set_text(self, text: str):
        self._text = text
        self.updateGeometry()
        self.update()

    def set_opacity(self, opacity: float):
        self._opacity = opacity
        self.update()

    def set_accent(self, rgb: tuple[int, int, int], soft: QColor):
        self._rgb = rgb
        self._soft = soft
        self._shadow.setColor(_rgba(rgb, 0.06))
        self.updateGeometry()
        self.update()

    def sizeHint(self):
        metrics = QFontMetrics(self.font())
        width = 9 + 9 + 5 + metrics.horizontalAdvance(self._text) + 9
        return QSize(int(width), 22)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self._opacity)
        rect = self.rect().adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        painter.fillPath(path, self._soft)
        painter.setPen(QPen(_rgba(self._rgb, 0.16), 1))
        painter.drawPath(path)

        cy = rect.center().y()
        dot_x = 9 + 4.5
        metrics = QFontMetrics(self.font())
        text_w = metrics.horizontalAdvance(self._text)
        text_x = dot_x + 4.5 + 5
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_rgba(self._rgb, 0.2))
        painter.drawEllipse(QPointF(dot_x, cy), 4.5, 4.5)
        painter.setBrush(_rgba(self._rgb, 1.0))
        painter.drawEllipse(QPointF(dot_x, cy), 2.5, 2.5)
        painter.setPen(_rgba(self._rgb, 1.0))
        painter.drawText(QRectF(text_x, 0, text_w, self.height()),
                         Qt.AlignmentFlag.AlignVCenter, self._text)
        painter.end()


class _FluentOptionButton(QPushButton):
    def __init__(self, text: str, rgb: tuple[int, int, int], parent=None):
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setStyleSheet(f"""
            QPushButton {{
                font-size: 12.5px;
                border: none;
                background: transparent;
            }}
        """)
        self.setMinimumHeight(33)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._rgb = rgb
        self._hover_progress = 0.0
        self._press_scale = 1.0
        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setDuration(180)
        self._hover_anim.setEasingCurve(QEasingCurve(QEasingCurve.Type.OutQuad))
        self._hover_anim.valueChanged.connect(self._on_hover_value)
        self._press_anim = QVariantAnimation(self)
        self._press_anim.setDuration(120)
        self._press_anim.setEasingCurve(QEasingCurve(QEasingCurve.Type.OutQuad))
        self._press_anim.valueChanged.connect(self._on_press_value)

    def set_accent(self, rgb: tuple[int, int, int]):
        self._rgb = rgb
        self.update()

    def _on_hover_value(self, value):
        self._hover_progress = float(value)
        self.update()

    def _on_press_value(self, value):
        self._press_scale = float(value)
        self.update()

    def _animate_hover(self, target: float):
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_progress)
        self._hover_anim.setEndValue(target)
        self._hover_anim.start()

    def enterEvent(self, event):
        self._animate_hover(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._animate_hover(0.0)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_anim.stop()
            self._press_anim.setStartValue(self._press_scale)
            self._press_anim.setEndValue(0.96)
            self._press_anim.start()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_anim.stop()
            self._press_anim.setStartValue(self._press_scale)
            self._press_anim.setEndValue(1.0)
            self._press_anim.start()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if abs(self._press_scale - 1.0) > 0.0005:
            cx, cy = self.width() / 2.0, self.height() / 2.0
            painter.translate(cx, cy)
            painter.scale(self._press_scale, self._press_scale)
            painter.translate(-cx, -cy)
        font = self.font()
        checked = self.isChecked()
        font.setWeight(QFont.Weight.DemiBold if checked else QFont.Weight.Normal)
        painter.setFont(font)
        if checked:
            color = _rgba(self._rgb, 1.0)
        else:
            color = _lerp_color(ITEM_IDLE, TEXT_PRIMARY, self._hover_progress)
        painter.setPen(color)
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())
        painter.end()


class _FluentTrack(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._on_resize = None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 9, 9)
        gradient = QLinearGradient(0, 0, 0, rect.height())
        gradient.setColorAt(0, QColor(217, 229, 246, 184))
        gradient.setColorAt(1, QColor(227, 236, 250, 209))
        painter.fillPath(path, gradient)
        painter.setPen(QPen(QColor(15, 108, 189, 20), 1))
        painter.drawPath(path)
        inner = QPainterPath()
        inner.addRoundedRect(self.rect().adjusted(1, 1, -1, -1), 8, 8)
        painter.setClipPath(inner)
        inset = QLinearGradient(0, 1, 0, 5)
        inset.setColorAt(0, QColor(15, 23, 42, 13))
        inset.setColorAt(1, QColor(15, 23, 42, 0))
        painter.fillRect(self.rect(), inset)
        painter.end()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._on_resize is not None:
            self._on_resize()


class _FluentThumb(QWidget):
    def __init__(self, rgb: tuple[int, int, int], parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._rgb = rgb
        self._shadow = QGraphicsDropShadowEffect(self)
        self._shadow.setBlurRadius(8)
        self._shadow.setXOffset(0)
        self._shadow.setYOffset(3)
        self.setGraphicsEffect(self._shadow)
        self.set_accent(rgb)

    def set_accent(self, rgb: tuple[int, int, int]):
        self._rgb = rgb
        self._shadow.setColor(_rgba(rgb, 0.18))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 7, 7)
        gradient = QLinearGradient(0, 0, 0, rect.height())
        gradient.setColorAt(0, QColor("#FFFFFF"))
        gradient.setColorAt(1, QColor("#F9FBFF"))
        painter.fillPath(path, gradient)
        painter.setPen(QPen(_rgba(self._rgb, 0.22), 1))
        painter.drawPath(path)
        inner = QPainterPath()
        inner.addRoundedRect(self.rect().adjusted(1, 1, -1, -1), 6, 6)
        painter.setPen(QPen(QColor("#FFFFFF"), 1))
        painter.drawPath(inner)
        painter.end()


class _FluentDescLabel(QLabel):
    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self._opacity = 1.0

    def setOpacity(self, opacity: float):
        self._opacity = float(opacity)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self._opacity)
        painter.setFont(self.font())
        painter.setPen(TEXT_SECONDARY)
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())
        painter.end()


class FluentTierSelectorCard(QFrame):
    tier_changed = Signal(str)

    def __init__(self, tiers: dict[str, dict[str, Any]], keys: tuple[str, ...], parent=None):
        super().__init__(parent)
        self.setObjectName("fluentTierSelectorCard")
        self._tiers = tiers
        self._keys = keys
        self._active_index = 0
        self._hover_progress = 0.0
        self._text_generation = 0
        first_rgb = tiers[keys[0]]["accent_rgb"]
        self._accent_from = first_rgb
        self._accent_to = first_rgb
        self._soft_from = QColor(tiers[keys[0]]["accent_soft"])
        self._soft_to = self._soft_from
        self._current_rgb = first_rgb
        self._current_soft = self._soft_from

        self.setStyleSheet(f"""
            QFrame#fluentTierSelectorCard {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #EEF5FF, stop:0.52 #F4F8FF, stop:1 #EBF3FF);
                border-radius: 9px;
            }}
            QLabel#fluentTierTitle {{
                font-size: 13px;
                font-weight: 600;
                color: #141821;
                background: transparent;
            }}
            QLabel#fluentTierDesc {{
                font-size: 10px;
                color: #5B6472;
                background: transparent;
            }}
        """)

        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setDuration(280)
        self._hover_anim.setEasingCurve(QEasingCurve(QEasingCurve.Type.OutQuad))
        self._hover_anim.valueChanged.connect(self._apply_hover_progress)

        self._accent_anim = QVariantAnimation(self)
        self._accent_anim.setDuration(280)
        self._accent_anim.setEasingCurve(QEasingCurve(QEasingCurve.Type.OutQuad))
        self._accent_anim.valueChanged.connect(self._apply_accent_progress)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 17)
        layout.setSpacing(15)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(12)
        self._icon_box = _FluentIconBox(first_rgb, self)
        header.addWidget(self._icon_box)

        content = QWidget(self)
        content.setStyleSheet("background: transparent;")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(3)
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)
        self._title = QLabel(self.tr("按模型能力选择"), content)
        self._title.setObjectName("fluentTierTitle")
        title_font = self._title.font()
        title_font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 99)
        self._title.setFont(title_font)
        title_row.addWidget(self._title)
        title_row.addStretch(1)
        self._pill = _FluentStatusPill(first_rgb, self._soft_from, self.tr(tiers[keys[0]]["badge"]), content)
        title_row.addWidget(self._pill)
        content_layout.addLayout(title_row)

        self._desc_text = self.tr(tiers[keys[0]]["hint"])
        self._desc = _FluentDescLabel(self._desc_text, content)
        self._desc.setObjectName("fluentTierDesc")
        self._desc.setWordWrap(False)
        content_layout.addWidget(self._desc)
        header.addWidget(content, 1)
        layout.addLayout(header)

        self._track = _FluentTrack(self)
        track_layout = QHBoxLayout(self._track)
        track_layout.setContentsMargins(4, 4, 4, 4)
        track_layout.setSpacing(0)

        self._thumb = _FluentThumb(first_rgb, self._track)
        self._thumb_anim = QPropertyAnimation(self._thumb, b"pos", self)
        self._thumb_anim.setDuration(280)
        self._thumb_anim.setEasingCurve(_bezier_easing())
        self._track._on_resize = lambda: self._move_thumb(False)

        self._buttons: list[_FluentOptionButton] = []
        for index, key in enumerate(keys):
            button = _FluentOptionButton(self.tr(tiers[key]["label"]), first_rgb, self._track)
            button.setChecked(index == 0)
            button.clicked.connect(lambda checked=False, i=index: self._on_item_clicked(i))
            track_layout.addWidget(button, 1)
            self._buttons.append(button)
        layout.addWidget(self._track)

        self._desc_opacity_anim = QVariantAnimation(self)
        self._desc_opacity_anim.setDuration(160)
        self._desc_opacity_anim.setEasingCurve(QEasingCurve(QEasingCurve.Type.OutQuad))
        self._desc_opacity_anim.valueChanged.connect(self._desc.setOpacity)

        self._elide_desc()
        self._move_thumb(False)

    def _on_item_clicked(self, index: int):
        self.set_active_index(index)
        self.tier_changed.emit(self._keys[index])

    def set_active_index(self, index: int, animate: bool = True):
        if index < 0 or index >= len(self._keys):
            return
        changed = index != self._active_index
        self._active_index = index
        for i, button in enumerate(self._buttons):
            button.blockSignals(True)
            button.setChecked(i == index)
            button.blockSignals(False)
        self._move_thumb(animate)
        tier = self._tiers[self._keys[index]]
        rgb = tier["accent_rgb"]
        soft = QColor(tier["accent_soft"])
        if changed:
            self._accent_from = self._current_rgb
            self._soft_from = self._current_soft
            self._accent_to = rgb
            self._soft_to = soft
            self._accent_anim.stop()
            self._accent_anim.setStartValue(0.0)
            self._accent_anim.setEndValue(1.0)
            self._accent_anim.start()
            self._swap_text(index)

    def _apply_accent_progress(self, progress: float):
        p = float(progress)
        rgb = (
            int(round(self._accent_from[0] + (self._accent_to[0] - self._accent_from[0]) * p)),
            int(round(self._accent_from[1] + (self._accent_to[1] - self._accent_from[1]) * p)),
            int(round(self._accent_from[2] + (self._accent_to[2] - self._accent_from[2]) * p)),
        )
        soft = _lerp_color(self._soft_from, self._soft_to, p)
        self._current_rgb = rgb
        self._current_soft = soft
        self._icon_box.set_accent(rgb)
        self._pill.set_accent(rgb, soft)
        self._thumb.set_accent(rgb)
        for button in self._buttons:
            button.set_accent(rgb)

    def _thumb_geometry(self, index: int):
        segment_width = (self._track.width() - 10.0) / len(self._keys)
        return (
            int(round(5 + index * segment_width)),
            5,
            int(round(segment_width)),
            max(1, self._track.height() - 10),
        )

    def _move_thumb(self, animate: bool):
        x, y, w, h = self._thumb_geometry(self._active_index)
        self._thumb.setFixedSize(w, h)
        target = QPoint(x, y)
        self._thumb_anim.stop()
        if not animate:
            self._thumb.move(target)
            return
        self._thumb_anim.setStartValue(self._thumb.pos())
        self._thumb_anim.setEndValue(target)
        self._thumb_anim.start()

    def _animate_hover(self, target: float):
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_progress)
        self._hover_anim.setEndValue(target)
        self._hover_anim.start()

    def _apply_hover_progress(self, value):
        self._hover_progress = float(value)
        self.update()

    def _fade_desc(self, target: float, duration: int = 160):
        self._desc_opacity_anim.stop()
        self._desc_opacity_anim.setDuration(duration)
        self._desc_opacity_anim.setStartValue(self._desc._opacity)
        self._desc_opacity_anim.setEndValue(target)
        self._desc_opacity_anim.start()

    def _swap_text(self, index: int):
        self._text_generation += 1
        generation = self._text_generation
        self._fade_desc(0.0)
        QTimer.singleShot(120, lambda: self._apply_text(index, generation))

    def _apply_text(self, index: int, generation: int):
        if generation != self._text_generation:
            return
        key = self._keys[index]
        self._pill.set_text(self.tr(self._tiers[key]["badge"]))
        self._desc_text = self.tr(self._tiers[key]["hint"])
        self._elide_desc()
        self._fade_desc(1.0)

    def _elide_desc(self):
        metrics = QFontMetrics(self._desc.font())
        available = max(1, self._desc.width())
        self._desc.setText(metrics.elidedText(self._desc_text, Qt.TextElideMode.ElideRight, available))

    def paintEvent(self, event):
        super().paintEvent(event)
        p = self._hover_progress
        border = QColor(15, 108, 189, int(round((0.14 + 0.10 * p) * 255)))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 9, 9)
        painter.setPen(QPen(border, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        inner = QPainterPath()
        inner.addRoundedRect(self.rect().adjusted(1, 1, -1, -1), 8, 8)
        painter.setPen(QPen(QColor(255, 255, 255, int(round((0.9 + 0.05 * p) * 255))), 1))
        painter.drawPath(inner)
        painter.end()

    def enterEvent(self, event):
        self._animate_hover(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._animate_hover(0.0)
        super().leaveEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._move_thumb(False)
        self._elide_desc()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide_desc()
