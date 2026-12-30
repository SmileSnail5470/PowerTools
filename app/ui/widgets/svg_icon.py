from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QPushButton, QWidget


# Lucide 风格线性图标（24×24 viewBox，圆角端点与连接）
ICON_PATHS = {
    "undo": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    "download": '<path d="M12 3v12m0 0-4-4m4 4 4-4"/><path d="M5 19h14"/>',
    "arrow_up": '<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/>',
    "arrow_down": '<path d="M12 5v14"/><path d="m19 12-7 7-7-7"/>',
    "arrow_left": '<path d="M19 12H5"/><path d="m12 19-7-7 7-7"/>',
    "arrow_right": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
}


def svg_renderer(icon_key: str, color: str, stroke_width: float = 1.8) -> QSvgRenderer:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="%s" stroke-width="%s" stroke-linecap="round" stroke-linejoin="round">%s</svg>'
        % (color, stroke_width, ICON_PATHS[icon_key])
    )
    return QSvgRenderer(QByteArray(svg.encode("utf-8")))


class SvgIcon(QWidget):
    def __init__(self, icon_key: str, color: str = "#5d5d68", size: int = 12, stroke_width: float = 1.8, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._renderer = svg_renderer(icon_key, color, stroke_width)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        self._renderer.render(painter, QRectF(self.rect()).adjusted(1, 1, -1, -1))
        painter.end()


class SvgIconButton(QPushButton):
    def __init__(self, icon_key: str, tooltip: str, parent=None, width: int = 26, height: int = 26,
                 icon_size: int = 15, normal_color: str = "#5d5d68", hover_color: str = "#1a1a1f",
                 disabled_color: str = "#cbd5e1", hover_bg=None):
        super().__init__(parent)
        self.setToolTip(tooltip)
        self.setFixedSize(width, height)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover, True)
        self._icon_size = icon_size
        self._hover_bg = hover_bg if hover_bg is not None else QColor(0, 0, 0, 14)
        self._renderers = {
            "normal": svg_renderer(icon_key, normal_color),
            "hover": svg_renderer(icon_key, hover_color),
            "disabled": svg_renderer(icon_key, disabled_color),
        }

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        enabled = self.isEnabled()
        hovered = enabled and self.underMouse()
        if hovered:
            painter.setPen(Qt.NoPen)
            painter.setBrush(self._hover_bg)
            painter.drawRoundedRect(QRectF(self.rect()), 6, 6)
        state = "disabled" if not enabled else ("hover" if hovered else "normal")
        size = self._icon_size
        target = QRectF((self.width() - size) / 2, (self.height() - size) / 2, size, size)
        self._renderers[state].render(painter, target)
        painter.end()
