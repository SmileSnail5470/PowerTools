import os
import random
from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsBlurEffect, QGraphicsPixmapItem, QGraphicsScene


MAX_PREVIEW = 2048
PAD = 48
DIRS = ("t", "b", "l", "r")
DIR_LABEL = {"t": "上", "b": "下", "l": "左", "r": "右"}
PRESETS = [
    {"label": "自由", "value": "free"},
    {"label": "原始", "value": "orig"},
    {"label": "1:1", "value": 1.0},
    {"label": "4:3", "value": 4 / 3},
    {"label": "3:4", "value": 3 / 4},
    {"label": "16:9", "value": 16 / 9},
    {"label": "9:16", "value": 9 / 16},
    {"label": "21:9", "value": 21 / 9},
    {"label": "3:2", "value": 1.5},
    {"label": "2:3", "value": 2 / 3},
]
GENERATE_STEPS = ["分析画面结构", "延展边缘内容", "融合光照与纹理", "超分辨率增强"]


def clamp(value, low, high):
    return min(high, max(low, value))


def ratio_to_pair(ratio: float):
    best = [round(ratio * 100), 100]
    err = float("inf")
    for d in range(1, 41):
        n = round(ratio * d)
        if n >= 1 and abs(n / d - ratio) < err:
            err = abs(n / d - ratio)
            best = [n, d]
    return best


class OutpaintState(QObject):
    changed = Signal(str)
    image_changed = Signal()
    generate_requested = Signal()
    status_message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = "image"
        self.ratio_mode = "auto"
        self.custom_ratio = None
        self.ratio_locked = True
        self.ext = {"t": 0.0, "b": 0.0, "l": 0.0, "r": 0.0}
        self.offset = {"x": 0.0, "y": 0.0}
        self.zoom = 1.0
        self.canvas_pos = None
        # Pixmaps are created lazily; this module is imported before QApplication exists.
        self.pixmap = None
        self.img_w = 0
        self.img_h = 0
        self.file_name = ""
        self.file_path = ""
        self.file_is_video = False
        self.show_outpaint = True
        self.link_dirs = False
        self.outpaint_color = "#0f6cbd"
        self.generating = False
        self.result = None
        self.snapshot = None
        self.result_w = 0
        self.result_h = 0
        self.result_ox = 0.0
        self.result_oy = 0.0
        self.view = "edit"
        self.compare = {"pos": 50.0, "dir": "vertical"}
        self.prompt = ""
        self.count = 1
        self.progress = 0.0
        self.progress_sub = GENERATE_STEPS[0]
        self.stage_size = (800, 600)
        self._syncing = False

    @property
    def has_image(self) -> bool:
        return self.pixmap is not None and not self.pixmap.isNull() and self.img_w > 0 and self.img_h > 0

    @property
    def has_result(self) -> bool:
        return self.result is not None and not self.result.isNull()

    def notify(self, key: str = "state"):
        if not self._syncing:
            self.changed.emit(key)

    def compute_size(self):
        if not self.has_image:
            return 0.0, 0.0
        return (
            self.img_w + self.ext["l"] + self.ext["r"],
            self.img_h + self.ext["t"] + self.ext["b"],
        )

    def fit_zoom(self, stage_size=None):
        sw, sh = stage_size or self.stage_size
        width, height = self.compute_size()
        if not width or not height:
            return 1.0
        return clamp(min((sw - PAD * 2) / width, (sh - PAD * 2) / height), 0.05, 4.0)

    def calc_initial_zoom(self, stage_size=None):
        width, height = self.compute_size()
        if not width or not height:
            return 1.0
        fit = self.fit_zoom(stage_size)
        cap = min(MAX_PREVIEW / width, MAX_PREVIEW / height)
        return clamp(min(fit, cap), 0.05, 2.0)

    def set_zoom(self, zoom: float, notify: bool = True):
        self.zoom = clamp(zoom, 0.05, 4.0)
        if notify:
            self.notify("zoom")

    def set_mode(self, mode: str):
        if mode != self.mode:
            self.mode = mode
            self.notify("mode")

    def set_prompt(self, prompt: str):
        self.prompt = prompt
        self.notify("prompt")

    def set_ratio_mode(self, mode: str):
        if mode == self.ratio_mode:
            return
        self.ratio_mode = mode
        if mode == "custom":
            self.apply_ratio(self.custom_ratio)
        else:
            self.invalidate_result()
            self.notify("ratio_mode")
            self.notify("ext")

    def set_ext_pct(self, direction: str, pct: float):
        if direction not in DIRS or not self.has_image:
            return
        pct = clamp(pct, 0.0, 200.0)
        if self.link_dirs:
            for key in DIRS:
                base = self.img_w if key in ("l", "r") else self.img_h
                self.ext[key] = base * pct / 100.0
        else:
            base = self.img_w if direction in ("l", "r") else self.img_h
            self.ext[direction] = base * pct / 100.0
        self.invalidate_result()
        self.notify("ext")

    def apply_quick(self, factor: float):
        if not self.has_image:
            return
        for key in DIRS:
            base = self.img_w if key in ("l", "r") else self.img_h
            self.ext[key] = base * factor
        self.offset = {"x": 0.0, "y": 0.0}
        self.canvas_pos = None
        self.invalidate_result()
        self.notify("ext")
        self.notify("rebuild")

    def apply_ratio(self, ratio):
        if ratio is None or ratio == "free":
            self.custom_ratio = None
            self.notify("ratio")
            self.notify("ext")
            self.notify("rebuild")
            return
        ratio = clamp(float(ratio), 0.15, 8.0)
        self.custom_ratio = ratio
        if self.has_image:
            img_w, img_h = self.img_w, self.img_h
            if ratio >= img_w / img_h:
                height = img_h
                width = round(height * ratio)
            else:
                width = img_w
                height = round(width / ratio)
            self.ext = {
                "t": (height - img_h) / 2,
                "b": (height - img_h) / 2,
                "l": (width - img_w) / 2,
                "r": (width - img_w) / 2,
            }
            self.offset = {"x": 0.0, "y": 0.0}
        self.invalidate_result()
        self.notify("ratio")
        self.notify("ext")
        self.notify("rebuild")

    def reset_layout(self):
        if not self.has_image:
            return
        self.offset = {"x": 0.0, "y": 0.0}
        if self.ratio_mode == "custom":
            self.apply_ratio(self.custom_ratio)
        else:
            self.ext = {"t": 0.0, "b": 0.0, "l": 0.0, "r": 0.0}
            self.canvas_pos = None
            self.invalidate_result()
            self.notify("ext")
            self.notify("rebuild")
        self.status_message.emit("已重置画布布局")

    def invalidate_result(self):
        if not self.has_result:
            return
        width, height = self.compute_size()
        if (
            round(width) != self.result_w
            or round(height) != self.result_h
            or self.offset["x"] != self.result_ox
            or self.offset["y"] != self.result_oy
        ):
            self.result = None
            self.snapshot = None
            if self.view == "compare":
                self.view = "edit"
                self.notify("view")

    def load_file(self, file_path: str, stage_size=None, pixmap: QPixmap = None, file_name: str = ""):
        if self.generating or not file_path:
            return False
        image = pixmap if pixmap is not None else QPixmap(file_path)
        if image.isNull():
            self.status_message.emit("文件读取失败，请换一个文件")
            return False
        if stage_size is not None:
            self.stage_size = stage_size
        self.pixmap = image
        self.img_w = image.width()
        self.img_h = image.height()
        self.file_path = file_path
        self.file_name = file_name or os.path.basename(file_path)
        self.file_is_video = False
        self.offset = {"x": 0.0, "y": 0.0}
        self.result = None
        self.snapshot = None
        self.view = "edit"
        self.canvas_pos = None
        self.ext = {
            "t": self.img_h * 0.15,
            "b": self.img_h * 0.15,
            "l": self.img_w * 0.15,
            "r": self.img_w * 0.15,
        }
        self.zoom = self.calc_initial_zoom()
        if self.ratio_mode == "custom":
            self.apply_ratio(self.custom_ratio)
        else:
            self.notify("ext")
            self.notify("rebuild")
        self.image_changed.emit()
        self.status_message.emit(f"已载入 {self.img_w} × {self.img_h}，缩放 {round(self.zoom * 100)}%")
        return True

    def clear_image(self):
        self.pixmap = None
        self.img_w = 0
        self.img_h = 0
        self.file_path = ""
        self.file_name = ""
        self.ext = {"t": 0.0, "b": 0.0, "l": 0.0, "r": 0.0}
        self.offset = {"x": 0.0, "y": 0.0}
        self.canvas_pos = None
        self.result = None
        self.snapshot = None
        self.view = "edit"
        self.image_changed.emit()
        self.notify("rebuild")

    def _outpaint_rgb(self):
        color = QColor(self.outpaint_color)
        if not color.isValid():
            color = QColor("#0f6cbd")
        return color.red(), color.green(), color.blue()

    def build_result_image(self) -> QPixmap:
        width, height = self.compute_size()
        w, h = max(1, round(width)), max(1, round(height))
        ix = (width - self.img_w) / 2 + self.offset["x"]
        iy = (height - self.img_h) / 2 + self.offset["y"]

        canvas = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        canvas.fill(QColor("#ffffff"))
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        # Blurred, slightly enlarged background fill
        bw, bh = max(1, round(w * 1.16)), max(1, round(h * 1.16))
        scaled = self.pixmap.scaled(bw, bh, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        scene = QGraphicsScene()
        item = QGraphicsPixmapItem(scaled)
        blur = QGraphicsBlurEffect()
        blur.setBlurRadius(26 / max(0.05, self.zoom))
        item.setGraphicsEffect(blur)
        scene.addItem(item)
        scene.setSceneRect(0, 0, bw, bh)
        blurred = QImage(bw, bh, QImage.Format_ARGB32_Premultiplied)
        blurred.fill(QColor("#ffffff"))
        bp = QPainter(blurred)
        scene.render(bp)
        bp.end()
        painter.drawImage(QRectF(-w * 0.08, -h * 0.08, bw, bh), blurred)

        # Feathered original image in the centre
        layer = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        layer.fill(Qt.transparent)
        lp = QPainter(layer)
        lp.setRenderHint(QPainter.SmoothPixmapTransform)
        lp.drawPixmap(QRectF(ix, iy, self.img_w, self.img_h), self.pixmap, QRectF(self.pixmap.rect()))
        lp.setCompositionMode(QPainter.CompositionMode_DestinationIn)
        fw = min(46, self.img_w * 0.1)
        fh = min(46, self.img_h * 0.1)
        masks = [
            (ix, 0, ix + fw, 0),
            (ix + self.img_w, 0, ix + self.img_w - fw, 0),
            (0, iy, 0, iy + fh),
            (0, iy + self.img_h, 0, iy + self.img_h - fh),
        ]
        bounds = QRectF(0, 0, w, h)
        for x1, y1, x2, y2 in masks:
            gradient = QLinearGradient(x1, y1, x2, y2)
            gradient.setColorAt(0.0, QColor(0, 0, 0, 0))
            gradient.setColorAt(1.0, QColor(0, 0, 0, 255))
            lp.fillRect(bounds, gradient)
        lp.end()
        painter.drawImage(0, 0, layer)

        # Subtle film grain, matching the prototype
        noise = QImage(64, 64, QImage.Format_ARGB32)
        for y in range(64):
            for x in range(64):
                value = random.randint(0, 255)
                noise.setPixelColor(x, y, QColor(value, value, value, random.randint(0, 12)))
        painter.setOpacity(0.5)
        painter.fillRect(bounds, QBrush(noise))
        painter.setOpacity(1.0)
        painter.end()
        return QPixmap.fromImage(canvas)

    def build_snapshot(self) -> QPixmap:
        width, height = self.compute_size()
        w, h = max(1, round(width)), max(1, round(height))
        r, g, b = self._outpaint_rgb()
        canvas = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        canvas.fill(QColor(r, g, b, round(255 * 0.17)))
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setOpacity(0.25)
        painter.setPen(QPen(QColor(255, 255, 255, 140), 6))
        for i in range(-h, w + 1, 16):
            painter.drawLine(i, 0, i + h, h)
        painter.setOpacity(1.0)
        ix = (width - self.img_w) / 2 + self.offset["x"]
        iy = (height - self.img_h) / 2 + self.offset["y"]
        painter.drawPixmap(QRectF(ix, iy, self.img_w, self.img_h), self.pixmap, QRectF(self.pixmap.rect()))
        painter.end()
        return QPixmap.fromImage(canvas)


outpaint_state = OutpaintState()
