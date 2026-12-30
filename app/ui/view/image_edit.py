import json
import logging
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Optional
from PySide6.QtCore import Qt, QPoint, QRect, Signal, Property, QPropertyAnimation, QEasingCurve, QTimer, QVariantAnimation, QFile, QIODevice, QDir
from PySide6.QtWidgets import (
    QVBoxLayout, QWidget, QLabel, QHBoxLayout, QStackedWidget, QStackedLayout, QLineEdit, QFileDialog, QButtonGroup, QPushButton, 
    QFrame, QGridLayout, QScrollArea, QMessageBox, QGraphicsDropShadowEffect, QSizePolicy, QDialog
)
from PySide6.QtGui import QFont, QColor, QAction, QPixmap, QImage, QPainter, QPen, QPainterPath
from app.ui.library.qfluentwidgets import (
    setFont, HeaderCardWidget, ScrollArea, PushButton, CaptionLabel, FlowLayout, LineEdit, FluentIcon, TeachingTip, InfoBarIcon, 
    TeachingTipTailPosition, MessageBox
)
from app.ui.widgets.gradient_header_widget import GradientHeader
from app.ui.widgets.custom_card_group_widget import StyleCard
from app.ui.widgets.image_preview_widget import SyncImageViewer, ImageNavigationWidget, ScrollBar
from app.ui.widgets.status_bar_widget import StatusInfoWidget
from app.ui.widgets.task_info_messagebox_widget import TaskInfoMessageBox
from app.ui.widgets.image_edit_settings import ParameterSettingsCard
from app.ui.widgets.outpaint_preview import OutpaintPreviewWidget
from app.ui.widgets.outpaint_state import outpaint_state
from app.ui.common.event_bus import global_event_bus
from app.controllers.task_manager import global_task_manager
from app.ui.common.task_params import bind_widget_to_param, LayeredTaskParams
from app.ui.common.task_status import TaskStatusModel
from app.ui.common.utils import get_file_type, global_backend_info_cache
from app.ui.common.config import cfg
from app.workers.image_edit_work import ImageEditWork, ImageEditUIParams, resolve_outpaint_lora
from app.workers.work_base import _resolve_hardware_variant
from app.license.globals import feature_gate


image_edit_params = LayeredTaskParams(params=ImageEditUIParams())
image_edit_task_status_model = TaskStatusModel()
# 当前批次已提交的任务 future，用于支持一次性取消
image_edit_active_futures = []

logger = logging.getLogger(__name__)



_DEMO_SUMMARIES = {
    "透明婚纱角色立绘": "以透明背景呈现粉白渐变婚纱、花束与精致饰品的动漫角色全身立绘。",
    "editorial portrait": "在阳光温室中拍摄植物学家肖像，突出自然肤质、亚麻服饰与柔和晨光。",
    "任务三视图": "生成单角色写实设定图，统一展示头肩细节及正侧背三视图。",
    "全景图": "保留人物与观景塔，将城市广场扩展为完整、无缝的 360 度全景。",
    "跑鞋广告": "保留跑鞋设计，将其置于晨光下的公园跑道，呈现专业运动广告摄影。",
    "室内抓拍人像": "保留人物面容与穿搭，重绘为拆快递时温暖自然的室内抓拍。",
    "发型编辑": "保持人物和构图不变，将盘发局部改为蓬松的大波浪长卷发。",
    "老照片修复": "修复老照片的清晰度与细节，并以自然、克制的色彩还原场景。",
    "多人合照": "融合六张人物参考，生成复古情景喜剧风格的酒吧合影。",
    "局部编辑：圈选": "依据彩色框选标注，移除手表、修改发色并替换局部衣料。",
    "局部编辑：掩码": "在指定区域补入骑乘姿态的牛仔，并匹配原场景。",
    "局部编辑：涂抹": "在涂抹标注区域添加佩戴装备、漂浮于水中的潜水员。",
    "kawaii 风格的可爱小猫": "生成圆润可爱的橘猫贴纸，搭配黑色描边、粉色腮红与柔和渐变。",
    "多图合成": "结合人物、猫和鸟的参考图，生成三者同处一景的合成图像。",
}


def _load_demo_image(image_directory: str, image_name: str) -> QPixmap:
    resource_directory = f":/powertools/images/image_edit/{image_directory}"
    resource_path = f"{resource_directory}/{image_name}"
    pixmap = QPixmap(resource_path)
    if not pixmap.isNull():
        return pixmap
    stem = Path(image_name).stem
    matches = [name for name in QDir(resource_directory).entryList(QDir.Filter.Files) if Path(name).stem == stem]
    if len(matches) == 1:
        resource_path = f"{resource_directory}/{matches[0]}"
        pixmap = QPixmap(resource_path)
        if not pixmap.isNull():
            return pixmap
    elif len(matches) > 1:
        raise RuntimeError(f"Ambiguous demo image resource for {image_name!r}")
    raise FileNotFoundError(f"Unable to load demo image resource {resource_path!r}")


def _load_demo_cases() -> dict:
    cases_file = QFile(":/powertools/images/image_edit/demo_cases.json")
    if not cases_file.open(QIODevice.OpenModeFlag.ReadOnly):
        raise OSError(f"Unable to open image-edit demo cases: {cases_file.errorString()}")
    try:
        cases = json.loads(bytes(cases_file.readAll()).decode("utf-8"))
    finally:
        cases_file.close()
    if not isinstance(cases, dict):
        raise ValueError("Image-edit demo cases must be a JSON object")
    for category in ("precision", "general"):
        if not isinstance(cases.get(category), list):
            raise ValueError(f"Image-edit demo cases need a {category!r} array")
    return cases


def _build_demo_items(cases: list[dict], image_directory: str, category: str):
    items = []
    for index, case in enumerate(cases, 1):
        if not isinstance(case, dict):
            raise ValueError(f"Demo case {index} in {category!r} must be an object")
        title = case.get("title")
        prompt = case.get("prompt")
        inputs = case.get("inputs") or []
        outputs = case.get("outputs")
        if not isinstance(title, str) or not isinstance(prompt, str):
            raise ValueError(f"Demo case {index} in {category!r} needs title and prompt strings")
        if not isinstance(inputs, list) or not all(isinstance(name, str) for name in inputs):
            raise ValueError(f"Demo case {title!r} has invalid inputs")
        if not isinstance(outputs, list) or not outputs or not all(isinstance(name, str) for name in outputs):
            raise ValueError(f"Demo case {title!r} needs at least one output image")
        input_images = [_load_demo_image(image_directory, name) for name in inputs]
        output_image = _load_demo_image(image_directory, outputs[0])
        is_edit = bool(input_images)
        subtitle = _DEMO_SUMMARIES.get(title.strip())
        if subtitle is None:
            subtitle = (prompt.strip().splitlines() or [title])[0][:100]
        items.append({
            "title": title,
            "prompt": prompt,
            "subtitle": subtitle,
            "model": category,
            "model_name": category,
            "mode": "edit" if is_edit else "t2i",
            "mode_label": "图像编辑 · Image Editing" if is_edit else "文生图 · Text-to-Image",
            "input_images": input_images,
            "input_image": input_images[0] if input_images else QPixmap(),
            "output_image": output_image,
        })
    return items


def _iter_partitions(count: int):
    if count <= 0:
        yield []
        return
    for first in range(1, count + 1):
        for rest in _iter_partitions(count - first):
            yield [first] + rest


def _justified_layout(aspects: list[float], groups: list[int], length: int, gap: int):
    rects, start, y = [], 0, 0.0
    for count in groups:
        row_aspects = aspects[start:start + count]
        row_height = (length - gap * (count - 1)) / sum(row_aspects)
        x = 0.0
        for aspect in row_aspects:
            rects.append((x, y, aspect * row_height, row_height))
            x += aspect * row_height + gap
        y += row_height + gap
        start += count
    return rects, y - gap


def _compose_reference_preview(reference_paths: list[str], canvas_size: int = 2048) -> Optional[str]:
    images = []
    for path in reference_paths:
        image = QImage(path)
        images.append(image)
    gap = max(4, round(canvas_size * 0.006))
    aspects = [image.width() / image.height() for image in images]
    best = None
    for transposed in (False, True):
        layout_aspects = [1 / aspect for aspect in aspects] if transposed else aspects
        for groups in _iter_partitions(len(images)):
            rects, extent = _justified_layout(layout_aspects, groups, canvas_size, gap)
            # 兼顾整体接近正方形与各图大小均衡，避免出现一张大图配一排小图
            log_areas = [math.log(w * h) for _, _, w, h in rects]
            mean_area = sum(log_areas) / len(log_areas)
            area_spread = math.sqrt(sum((v - mean_area) ** 2 for v in log_areas) / len(log_areas))
            score = abs(math.log(canvas_size / extent)) + 0.5 * area_spread
            if best is None or score < best[0] - 1e-9:
                best = (score, transposed, layout_aspects, groups, extent)
    _, transposed, layout_aspects, groups, extent = best
    length = canvas_size
    if extent > canvas_size:
        length = max(gap * len(images), round(canvas_size * canvas_size / extent))
    rects, extent = _justified_layout(layout_aspects, groups, length, gap)
    if transposed:
        rects = [(y, x, h, w) for x, y, w, h in rects]
        width, height = round(extent), length
    else:
        width, height = length, round(extent)
    canvas = QImage(max(1, width), max(1, height), QImage.Format_RGB32)
    canvas.fill(QColor("#ffffff"))
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)
    for image, (x, y, w, h) in zip(images, rects):
        target = QRect(round(x), round(y), max(1, round(x + w) - round(x)), max(1, round(y + h) - round(y)))
        scaled = image.scaled(target.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        painter.drawImage(target.topLeft(), scaled)
    painter.end()
    cache_root = cfg.get(cfg.cachePath)
    output_dir = Path(cache_root) / "image_edit" / "reference_previews"
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.exception("Unable to create reference preview directory %s", output_dir)
        return None
    stem = Path(reference_paths[0]).stem
    output_path = output_dir / f"{stem}_{len(images)}refs_{uuid.uuid4().hex[:8]}.jpg"
    if not canvas.save(str(output_path), "JPG", 92):
        logger.warning("Unable to save reference preview image %s", output_path)
        return None
    return str(output_path)


def _draw_contain(painter: QPainter, pixmap: QPixmap, target: QRect):
    if pixmap.isNull() or target.isEmpty():
        return
    scaled = pixmap.scaled(target.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    scaled_rect = QRect(0, 0, scaled.width(), scaled.height())
    scaled_rect.moveCenter(target.center())
    painter.drawPixmap(scaled_rect, scaled)


def _apply_demo_shadow(widget: QWidget):
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(24)
    shadow.setOffset(0, 7)
    shadow.setColor(QColor(16, 24, 40, 24))
    widget.setGraphicsEffect(shadow)


class ShowcaseArtworkWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(280, 250)
        self.setCursor(Qt.OpenHandCursor)
        self.output_image = QPixmap()
        self.input_image = QPixmap()
        self._compare_percent = 50.0
        self._opacity = 1.0
        self._fade_animation = QPropertyAnimation(self, b"artworkOpacity", self)
        self._fade_animation.setDuration(450)
        self._fade_animation.setEasingCurve(QEasingCurve.OutCubic)
        self._compare_animation = QPropertyAnimation(self, b"comparePercent", self)
        self._compare_animation.setDuration(1250)
        self._compare_animation.setEasingCurve(QEasingCurve.OutCubic)

    def _get_artwork_opacity(self):
        return self._opacity

    def _set_artwork_opacity(self, value):
        self._opacity = value
        self.update()

    artworkOpacity = Property(float, _get_artwork_opacity, _set_artwork_opacity)

    def set_artwork(self, output_image: QPixmap, input_image: Optional[QPixmap] = None):
        self.output_image = output_image
        self.input_image = input_image if input_image is not None else QPixmap()
        self._compare_animation.stop()
        self._compare_percent = 50.0
        self._set_artwork_opacity(0.35)
        self._fade_animation.stop()
        self._fade_animation.setStartValue(0.35)
        self._fade_animation.setEndValue(1.0)
        self._fade_animation.start()
        self.update()

    def start_auto_sweep(self):
        if self.input_image.isNull():
            return
        self._compare_animation.stop()
        self._compare_animation.setStartValue(self._compare_percent)
        self._compare_animation.setKeyValueAt(0.5, 100.0)
        self._compare_animation.setEndValue(50.0)
        self._compare_animation.start()

    def _get_compare_percent(self):
        return self._compare_percent

    def _set_compare_percent(self, value):
        self._compare_percent = max(0.0, min(100.0, value))
        self.update()

    comparePercent = Property(float, _get_compare_percent, _set_compare_percent)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, 12, 12)
        painter.setClipPath(clip_path)
        painter.fillPath(clip_path, QColor("#e9edf3"))
        painter.setOpacity(self._opacity)
        _draw_contain(painter, self.output_image, rect)
        if not self.input_image.isNull():
            clip_width = round(rect.width() * self._compare_percent / 100)
            painter.save()
            painter.setClipRect(QRect(rect.left(), rect.top(), clip_width, rect.height()))
            _draw_contain(painter, self.input_image, rect)
            painter.restore()
            line_x = rect.left() + clip_width
            painter.setPen(QPen(QColor(255, 255, 255, 235), 2))
            painter.drawLine(line_x, rect.top(), line_x, rect.bottom())
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255, 238))
            painter.drawEllipse(QPoint(line_x, rect.center().y()), 21, 21)
            painter.setPen(QPen(QColor("#1f2937"), 2))
            painter.drawLine(line_x - 6, rect.center().y() - 6, line_x - 10, rect.center().y())
            painter.drawLine(line_x - 10, rect.center().y(), line_x - 6, rect.center().y() + 6)
            painter.drawLine(line_x + 6, rect.center().y() - 6, line_x + 10, rect.center().y())
            painter.drawLine(line_x + 10, rect.center().y(), line_x + 6, rect.center().y() + 6)
            self._draw_badge(painter, rect.adjusted(14, 14, -14, -14), "原图 · Input", left=True)
            self._draw_badge(painter, rect.adjusted(14, 14, -14, -14), "编辑后 · Output", left=False)

    @staticmethod
    def _draw_badge(painter, rect, text, left):
        painter.save()
        setFont(painter, 9, QFont.DemiBold)
        width = painter.fontMetrics().horizontalAdvance(text) + 22
        badge = QRect(rect.left() if left else rect.right() - width, rect.top(), width, 27)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 155))
        painter.drawRoundedRect(badge, 13, 13)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(badge, Qt.AlignCenter, text)
        painter.restore()

    def mousePressEvent(self, event):
        if not self.input_image.isNull():
            self.setCursor(Qt.ClosedHandCursor)
            self._set_from_position(event.position().x())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if not self.input_image.isNull() and event.buttons() & Qt.LeftButton:
            self._set_from_position(event.position().x())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self.setCursor(Qt.OpenHandCursor)
        super().mouseReleaseEvent(event)

    def _set_from_position(self, x):
        if self.width() > 0:
            self._set_compare_percent(x * 100 / self.width())


class _ElidedLabel(QLabel):
    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self._full_text = text
        self.setToolTip(text)
        self.setWordWrap(False)
        self.setMinimumWidth(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_elided_text()

    def update_elided_text(self):
        self.setText(self.fontMetrics().elidedText(self._full_text, Qt.ElideRight, self.contentsRect().width()))


class DemoGalleryCard(QPushButton):
    def __init__(self, item, selected: bool, parent=None):
        super().__init__(parent)
        self.item = item
        self.setObjectName("demoGalleryCard")
        self.setCursor(Qt.PointingHandCursor)
        self.setCheckable(True)
        self.setChecked(selected)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.setStyleSheet("""
            QPushButton#demoGalleryCard {
                text-align: left;
                background: #ffffff;
                border: 1px solid rgba(15,23,42,0.16);
                border-radius: 18px;
            }
            QPushButton#demoGalleryCard:hover {
                border-color: rgba(99,102,241,0.35);
            }
            QPushButton#demoGalleryCard:checked {
                border: 2px solid #0067c0;
            }
            QLabel { background: transparent; border: none; }
        """)
        self._shadow = QGraphicsDropShadowEffect(self)
        self._shadow.setBlurRadius(34 if selected else 26)
        self._shadow.setOffset(0, 9 if selected else 6)
        self._shadow.setColor(QColor(16, 24, 40, 30 if selected else 18))
        self.setGraphicsEffect(self._shadow)
        self._hover_progress = 0.0
        self._hover_animation = QVariantAnimation(self)
        self._hover_animation.setDuration(320)
        self._hover_animation.setEasingCurve(QEasingCurve.OutCubic)
        self._hover_animation.valueChanged.connect(self._update_hover_effect)
        self._hover_position_animation = QPropertyAnimation(self, b"pos", self)
        self._hover_position_animation.setDuration(320)
        self._hover_position_animation.setEasingCurve(QEasingCurve.OutCubic)
        self._resting_position = self.pos()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        self.artwork = _DemoThumbnail(item["output_image"], item["mode"], selected, self)
        layout.addWidget(self.artwork)

        content = QWidget(self)
        content.setAttribute(Qt.WA_TransparentForMouseEvents)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(4, 0, 4, 4)
        content_layout.setSpacing(6)

        model_name = "精细编辑" if item["model"] == "precision" else "通用编辑"
        model = QLabel(model_name, content)
        model.setStyleSheet(
            "color: %s; background: %s; border-radius: 8px; padding: 2px 6px;" %
            (("#6246ea", "#ede9fe") if item["model"] == "precision" else ("#0d9488", "#ccfbf1"))
        )
        model.setAlignment(Qt.AlignCenter)
        setFont(model, 9, QFont.DemiBold)
        content_layout.addWidget(model, 0, Qt.AlignLeft | Qt.AlignVCenter)

        title = _ElidedLabel(item["title"], content)
        title.setStyleSheet("color: #14151a; background: transparent;")
        setFont(title, 11, QFont.DemiBold)
        title.update_elided_text()
        content_layout.addWidget(title)

        subtitle = QLabel(item["subtitle"], content)
        subtitle.setWordWrap(True)
        subtitle.setMaximumHeight(39)
        subtitle.setStyleSheet("color: #525866; background: transparent;")
        setFont(subtitle, 9)
        content_layout.addWidget(subtitle)
        layout.addWidget(content)

        self._update_hover_effect(0.0)
        self._update_minimum_height()

    def _update_minimum_height(self):
        layout = self.layout()
        if layout is not None and self.artwork.width() > 0:
            target_height = layout.sizeHint().height()
            if self.minimumHeight() != target_height:
                self.setMinimumHeight(target_height)

    def _update_hover_effect(self, progress):
        self._hover_progress = float(progress)
        selected = self.isChecked()
        start_blur = 34 if selected else 26
        start_offset = 9 if selected else 6
        start_alpha = 30 if selected else 18
        self._shadow.setBlurRadius(start_blur + (38 - start_blur) * self._hover_progress)
        self._shadow.setOffset(0, start_offset + (12 - start_offset) * self._hover_progress)
        self._shadow.setColor(QColor(16, 24, 40, round(start_alpha + 14 * self._hover_progress)))

    def set_selected(self, selected):
        self.setChecked(selected)
        self.artwork.set_selected(selected)
        self._update_hover_effect(self._hover_progress)

    def _animate_hover(self, hovered):
        self._hover_animation.stop()
        self._hover_animation.setStartValue(self._hover_progress)
        self._hover_animation.setEndValue(1.0 if hovered else 0.0)
        self._hover_animation.start()
        if hovered:
            self._resting_position = self.pos()
            self.raise_()
        self._hover_position_animation.stop()
        self._hover_position_animation.setStartValue(self.pos())
        self._hover_position_animation.setEndValue(
            self._resting_position + QPoint(0, -4 if hovered else 0)
        )
        self._hover_position_animation.start()

    def enterEvent(self, event):
        self._animate_hover(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._animate_hover(False)
        super().leaveEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.artwork.width() > 0:
            height = round(self.artwork.width() * 10 / 16)
            if self.artwork.height() != height:
                self.artwork.setFixedHeight(height)
            self._update_minimum_height()


class _DemoThumbnail(QWidget):
    def __init__(self, pixmap: QPixmap, mode: str, selected: bool, parent=None):
        super().__init__(parent)
        self.pixmap = pixmap
        self.mode = mode
        self.selected = selected
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def set_selected(self, selected):
        self.selected = selected
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(self.rect(), 12, 12)
        painter.setClipPath(path)
        painter.fillPath(path, QColor("#e9edf3"))
        rect = self.rect()
        _draw_contain(painter, self.pixmap, rect)
        painter.setClipping(False)
        self._draw_badge(painter, rect.adjusted(10, 10, -10, -10), "⇄ 图像编辑" if self.mode == "edit" else "✦ 文生图", left=True)
        if self.selected:
            self._draw_badge(painter, rect.adjusted(10, 10, -10, -10), "正在展示", left=False)

    @staticmethod
    def _draw_badge(painter, bounds, text, left):
        painter.save()
        setFont(painter, 9, QFont.DemiBold if not left else QFont.Medium)
        width = painter.fontMetrics().horizontalAdvance(text) + 20
        badge = QRect(bounds.left() if left else bounds.right() - width, bounds.top(), width, 24)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 140) if left else QColor("#0ea5e9"))
        painter.drawRoundedRect(badge, 12, 12)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(badge, Qt.AlignCenter, text)
        painter.restore()


class DemoShowcaseWidget(QWidget):
    apply_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("demoShowcase")
        demo_cases = _load_demo_cases()
        self.items = _build_demo_items(demo_cases["precision"], "precision_edit", "precision")
        self.items.extend(_build_demo_items(demo_cases["general"], "general_edit", "general"))
        if not self.items:
            raise ValueError("No image-edit demo cases are available")
        self.active_item = self.items[1]
        self.model_filter = "all"
        self.setStyleSheet("QWidget#demoShowcase { background: #f8fafc; color: #14151a; }")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setVerticalScrollBar(ScrollBar(Qt.Vertical, self.scroll))
        self.scroll.setHorizontalScrollBar(ScrollBar(Qt.Horizontal, self.scroll))
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea { background: #f8fafc; border: none; } QScrollArea > QWidget > QWidget { background: #f8fafc; }")
        content = QWidget(self.scroll)
        content.setStyleSheet("background: #f8fafc;")
        self.content_layout = QVBoxLayout(content)
        self.content_layout.setContentsMargins(16, 16, 18, 20)
        self.content_layout.setSpacing(17)
        self._build_header(content)
        self._build_hero(content)
        self._build_gallery(content)
        self.scroll.setWidget(content)
        root.addWidget(self.scroll)
        self._select_item(self.active_item)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._refresh_geometry)

    def _refresh_geometry(self):
        if not self.isVisible():
            return
        self.content_layout.activate()
        self.scroll.widget().layout().activate()
        self.hero.layout().activate()
        self.scroll.updateGeometry()
        self.hero.updateGeometry()
        self.update()

    def _build_header(self, parent):
        header = QFrame(parent)
        header.setStyleSheet("""
            QFrame {
                background: #ffffff;
                border: 1px solid rgba(15,23,42,0.08);
                border-radius: 17px;
            }
            QLabel { background: transparent; border: none; }
        """)
        _apply_demo_shadow(header)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(14)
        brand = QHBoxLayout()
        brand.setSpacing(10)

        logo = QLabel("✦", header)
        logo.setFixedSize(38, 38)
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet("color: white; background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #4f46e5,stop:1 #0ea5e9); border-radius: 11px;")
        setFont(logo, 20, QFont.Bold)
        brand.addWidget(logo)

        title_layout = QVBoxLayout()
        title_layout.setSpacing(2)
        title = QLabel("从案例开始，快速了解图像编辑和图像生成", header)
        title.setStyleSheet("color: #14151a; background: transparent;")
        setFont(title, 14, QFont.DemiBold)
        subtitle = QLabel("点击下方精选作品卡片可预览详细信息。", header)
        subtitle.setStyleSheet("color: #64748b;")
        setFont(subtitle, 9)
        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)
        brand.addLayout(title_layout, 1)
        layout.addLayout(brand, 1)

        model_filter = QFrame(header)
        model_filter.setStyleSheet("QFrame { background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 12px; }")
        model_filter_layout = QHBoxLayout(model_filter)
        model_filter_layout.setContentsMargins(3, 3, 3, 3)
        model_filter_layout.setSpacing(2)
        self._model_buttons = {}
        self._model_group = QButtonGroup(self)
        self._model_group.setExclusive(True)
        for value, text, dot_color in (("all", "全部", None), ("precision", "精细编辑", "#8b5cf6"), ("general", "通用编辑", "#14b8a6")):
            button = QPushButton(model_filter)
            button.setCheckable(True)
            button.setChecked(value == self.model_filter)
            button.setCursor(Qt.PointingHandCursor)
            button.setAccessibleName(text)
            button.setMinimumWidth(92 if value != "all" else 82)
            button.setMinimumHeight(30)
            button.setSizePolicy(button.sizePolicy().horizontalPolicy(), button.sizePolicy().verticalPolicy())
            button.setStyleSheet("""
                QPushButton {
                    color: #475569;
                    background: transparent;
                    border: 1px solid transparent;
                    border-radius: 9px;
                    padding: 0;
                    min-height: 30px;
                }
                QPushButton:hover { color: #14151a; background: rgba(255,255,255,0.55); }
                QPushButton:checked {
                    color: #14151a;
                    background: #ffffff;
                    border-color: rgba(15,23,42,0.06);
                }
            """)
            button_layout = QHBoxLayout(button)
            button_layout.setContentsMargins(10, 4, 10, 4)
            button_layout.setSpacing(6)
            button_layout.setAlignment(Qt.AlignCenter)
            if dot_color:
                dot = QLabel(button)
                dot.setFixedSize(8, 8)
                dot.setStyleSheet("background: %s; border-radius: 4px;" % dot_color)
                dot.setAttribute(Qt.WA_TransparentForMouseEvents)
                button_layout.addWidget(dot)
            label = QLabel(text, button)
            label.setAlignment(Qt.AlignCenter)
            label.setMinimumWidth(label.fontMetrics().horizontalAdvance(text) + 2)
            label.setStyleSheet("color: #334155; background: transparent; border: none;")
            label.setAttribute(Qt.WA_TransparentForMouseEvents)
            setFont(label, 11, QFont.Medium)
            button_layout.addWidget(label)
            self._model_group.addButton(button)
            model_filter_layout.addWidget(button)
            button.clicked.connect(lambda checked=False, selected=value: self._set_model_filter(selected))
            self._model_buttons[value] = button
        layout.addWidget(model_filter, 0, Qt.AlignRight | Qt.AlignVCenter)
        self.content_layout.addWidget(header)

    def _build_hero(self, parent):
        self.hero = QFrame(parent)
        self.hero.setStyleSheet("""
            QFrame#demoHero {
                background: #ffffff;
                border: 1px solid rgba(15,23,42,0.08);
                border-radius: 20px;
            }
            QLabel { background: transparent; border: none; }
        """)
        self.hero.setObjectName("demoHero")
        self.hero.setFixedHeight(450)
        layout = QHBoxLayout(self.hero)
        layout.setContentsMargins(14, 14, 18, 14)
        layout.setSpacing(18)

        self.hero_artwork = ShowcaseArtworkWidget(self.hero)
        self.hero_artwork.setMinimumWidth(280)
        self.hero_artwork.setMinimumHeight(360)
        layout.addWidget(self.hero_artwork, 8)

        details = QWidget(self.hero)
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 1, 0, 1)
        details_layout.setSpacing(7)
        badges = QHBoxLayout()
        badges.setSpacing(6)
        self.model_badge = QLabel(details)
        self.model_badge.setStyleSheet("color: #525866; background: #ede9fe; border-radius: 10px; padding: 4px 9px;")
        self.mode_badge = QLabel(details)
        self.mode_badge.setStyleSheet("color: #525866; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 10px; padding: 4px 9px;")
        badges.addWidget(self.model_badge)
        badges.addWidget(self.mode_badge)
        badges.addStretch(1)
        details_layout.addLayout(badges)

        self.hero_title = QLabel(details)
        self.hero_title.setStyleSheet("color: #14151a; background: transparent;")
        self.hero_title.setWordWrap(True)
        setFont(self.hero_title, 16, QFont.DemiBold)
        details_layout.addWidget(self.hero_title)

        self.hero_subtitle = QLabel(details)
        self.hero_subtitle.setWordWrap(True)
        self.hero_subtitle.setStyleSheet("color: #525866;")
        setFont(self.hero_subtitle, 10)
        details_layout.addWidget(self.hero_subtitle)

        prompt_frame = QFrame(details)
        prompt_frame.setStyleSheet("""
            QFrame { background: #f8fafc; border: 1px solid rgba(15,23,42,0.08); border-radius: 14px; } 
            QLabel { background: transparent; border: none; }
        """)
        prompt_layout = QVBoxLayout(prompt_frame)
        prompt_layout.setContentsMargins(12, 10, 12, 11)
        prompt_layout.setSpacing(6)
        prompt_heading = QLabel("创意提示词 · PROMPT", prompt_frame)
        prompt_heading.setStyleSheet("color: #868c98;")
        setFont(prompt_heading, 9, QFont.DemiBold)
        prompt_layout.addWidget(prompt_heading)

        prompt_scroll = QScrollArea(prompt_frame)
        prompt_scroll.setWidgetResizable(True)
        prompt_scroll.setFrameShape(QFrame.NoFrame)
        prompt_scroll.setVerticalScrollBar(ScrollBar(Qt.Vertical, prompt_scroll))
        prompt_scroll.setHorizontalScrollBar(ScrollBar(Qt.Horizontal, prompt_scroll))
        prompt_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        prompt_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        prompt_scroll.setStyleSheet("QScrollArea { background: #f8fafc; border: none; }")
        prompt_content = QWidget(prompt_scroll)
        prompt_content.setStyleSheet("background: #f8fafc;")
        prompt_content_layout = QVBoxLayout(prompt_content)
        prompt_content_layout.setContentsMargins(0, 0, 4, 0)
        prompt_content_layout.setSpacing(0)
        self.hero_prompt = QLabel(prompt_content)
        self.hero_prompt.setStyleSheet("color: #14151a; background: transparent;")
        self.hero_prompt.setWordWrap(True)
        self.hero_prompt.setTextInteractionFlags(Qt.TextSelectableByMouse)
        setFont(self.hero_prompt, 10)
        prompt_content_layout.addWidget(self.hero_prompt)
        prompt_content_layout.addStretch(1)
        prompt_scroll.setWidget(prompt_content)
        prompt_layout.addWidget(prompt_scroll, 1)
        details_layout.addWidget(prompt_frame)

        action_row = QHBoxLayout()
        self.counter = QLabel(details)
        self.counter.setStyleSheet("color: #868c98;")
        setFont(self.counter, 9)
        action_row.addWidget(self.counter)
        action_row.addStretch(1)
        self.sweep_button = QPushButton("自动对比", details)
        self.sweep_button.setCursor(Qt.PointingHandCursor)
        self.sweep_button.setStyleSheet("""
            QPushButton { color: #475569; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 9px; padding: 6px 8px; }
            QPushButton:hover { background: #e0f2fe; border-color: #bae6fd; }
        """)
        self.sweep_button.clicked.connect(self.hero_artwork.start_auto_sweep)
        action_row.addWidget(self.sweep_button)
        self.previous_button = QPushButton("‹", details)
        self.next_button = QPushButton("›", details)
        for button in (self.previous_button, self.next_button):
            button.setFixedSize(34, 34)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet("""
                QPushButton { color: #334155; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; font-size: 20px; }
                QPushButton:hover { background: #eff6ff; border-color: #bfdbfe; }
            """)
            action_row.addWidget(button)
        details_layout.addLayout(action_row)

        self.apply_button = QPushButton("应用到控制面板", details)
        self.apply_button.setCursor(Qt.PointingHandCursor)
        self.apply_button.setStyleSheet("""
            QPushButton { color: white; background: #0067c0; border: none; border-radius: 10px; padding: 9px 12px; font-weight: 600; }
            QPushButton:hover { background: #005a9e; } QPushButton:pressed { background: #004b83; }
        """)
        details_layout.addWidget(self.apply_button)
        layout.addWidget(details, 4)

        self.previous_button.clicked.connect(lambda: self._navigate(-1))
        self.next_button.clicked.connect(lambda: self._navigate(1))
        self.apply_button.clicked.connect(lambda: self.apply_requested.emit(self.active_item))
        self.content_layout.addWidget(self.hero)
        _apply_demo_shadow(self.hero)

    def _build_gallery(self, parent):
        heading = QHBoxLayout()
        heading_labels = QVBoxLayout()
        heading_labels.setSpacing(2)
        title = QLabel("精选样例陈列 · Curated Gallery", parent)
        title.setStyleSheet("color: #14151a; background: transparent;")
        setFont(title, 13, QFont.DemiBold)
        subtitle = QLabel("选择作品切换主舞台，查看生成效果与编辑前后对比", parent)
        subtitle.setStyleSheet("color: #64748b;")
        setFont(subtitle, 9)
        heading_labels.addWidget(title)
        heading_labels.addWidget(subtitle)
        heading.addLayout(heading_labels, 1)
        self.count_label = QLabel(parent)
        self.count_label.setAlignment(Qt.AlignCenter)
        self.count_label.setStyleSheet("color: #525866; background: #ffffff; border: 1px solid rgba(15,23,42,0.08); border-radius: 10px; padding: 3px 8px;")
        setFont(self.count_label, 11)
        heading.addWidget(self.count_label, 0, Qt.AlignRight | Qt.AlignVCenter)
        self.content_layout.addLayout(heading)

        self.gallery = QWidget(parent)
        self.gallery_grid = QGridLayout(self.gallery)
        self.gallery_grid.setContentsMargins(0, 8, 0, 8)
        self.gallery_grid.setHorizontalSpacing(20)
        self.gallery_grid.setVerticalSpacing(20)
        self.content_layout.addWidget(self.gallery)

    def _visible_items(self):
        return [item for item in self.items if (self.model_filter == "all" or item["model"] == self.model_filter)]

    def _set_model_filter(self, model):
        self.model_filter = model
        self._refresh_filtered_items()

    def _refresh_filtered_items(self):
        visible = self._visible_items()
        if visible and self.active_item not in visible:
            self._select_item(visible[0])
        self._render_gallery()

    def _select_item(self, item):
        self.active_item = item
        self.hero_artwork.set_artwork(item["output_image"], item["input_image"])
        self.model_badge.setText("精细编辑" if item["model"] == "precision" else "通用编辑")
        self.model_badge.setStyleSheet(
            "color: %s; background: %s; border-radius: 10px; padding: 4px 9px;" %
            (("#6246ea", "#ede9fe") if item["model"] == "precision" else ("#0d9488", "#ccfbf1"))
        )
        self.mode_badge.setText(item["mode_label"].split(" · ")[0])
        self.mode_badge.setStyleSheet("color: #525866; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 10px; padding: 4px 9px;")
        self.hero_title.setText(item["title"])
        self.hero_subtitle.setText(item["subtitle"])
        self.hero_prompt.setText(item["prompt"])
        self.sweep_button.setVisible(bool(item["input_images"]))
        visible = self._visible_items()
        display_index = visible.index(item) + 1 if item in visible else 1
        self.counter.setText("%02d / %02d" % (display_index, len(visible)))
        if self.gallery_grid.count():
            self._update_gallery_selection()
        else:
            self._render_gallery()

    def _update_gallery_selection(self):
        for index in range(self.gallery_grid.count()):
            card = self.gallery_grid.itemAt(index).widget()
            selected = card.item is self.active_item
            card.set_selected(selected)

    def _render_gallery(self):
        visible = self._visible_items()
        self.count_label.setText("共 %d 组精选展示" % len(visible))
        while self.gallery_grid.count():
            layout_item = self.gallery_grid.takeAt(0)
            widget = layout_item.widget()
            if widget:
                widget.deleteLater()
        for index, item in enumerate(visible):
            card = DemoGalleryCard(item, item is self.active_item, self.gallery)
            card.clicked.connect(lambda checked=False, selected=item: self._select_item(selected))
            self.gallery_grid.addWidget(card, index // 3, index % 3)
        for column in range(3):
            self.gallery_grid.setColumnStretch(column, 1)

    def _navigate(self, step):
        visible = self._visible_items()
        if not visible:
            return
        index = visible.index(self.active_item) if self.active_item in visible else 0
        self._select_item(visible[(index + step) % len(visible)])


class ModelSelectCard(HeaderCardWidget):
    model_name = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle(self.tr("🤖 编辑模型"))
        self.setBorderRadius(8)

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        self.viewLayout.setContentsMargins(10, 10, 10, 10)
        self.viewLayout.addLayout(main_layout)

        tab_widget = QWidget()
        tab_layout = QHBoxLayout(tab_widget)
        tab_layout.setContentsMargins(4, 4, 4, 4)
        tab_layout.setSpacing(4)
        tab_widget.setStyleSheet("""
            QWidget {
                background-color: #f1f5f9;
                border-radius: 8px;
            }
            QPushButton {
                background-color: transparent;
                color: #7f8c8d;
                padding: 6px 0;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover {
                color: #2c3e50;
                background-color: rgba(255, 255, 255, 0.4);
            }
            QPushButton:checked {
                background-color: #ffffff;
                color: #3498db;
                border: 1px solid rgba(0, 0, 0, 0.03);
            }
        """)
        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(True)
        self.tab_image = QPushButton(self.tr("图片模型"))
        setFont(self.tab_image, fontSize=14, weight=QFont.DemiBold)
        self.tab_image.setCheckable(True)
        self.tab_image.setChecked(True)
        self.tab_video = QPushButton(self.tr("视频模型"))
        setFont(self.tab_video, fontSize=14, weight=QFont.DemiBold)
        self.tab_video.setCheckable(True)
        self.tab_video.setEnabled(False)
        self.tab_group.addButton(self.tab_image, 0)
        self.tab_group.addButton(self.tab_video, 1)
        tab_layout.addWidget(self.tab_image)
        tab_layout.addWidget(self.tab_video)
        main_layout.addWidget(tab_widget)

        self.stacked_widget = QStackedWidget()
        main_layout.addWidget(self.stacked_widget)

        self.all_cards: list[StyleCard] = []

        # 图片模型
        image_container = QWidget()
        image_outer_layout = QVBoxLayout(image_container)
        image_outer_layout.setContentsMargins(0, 6, 0, 6)
        image_outer_layout.setSpacing(8)

        image_cards_widget = QWidget()
        image_layout = FlowLayout(image_cards_widget, isTight=True)
        image_layout.setContentsMargins(0, 0, 0, 4)
        image_layout.setHorizontalSpacing(8)
        image_layout.setVerticalSpacing(8)

        precision_edit_card = StyleCard("#f093fb", self.tr("精细编辑"), self.tr("精准修改，细节出色"), vertical_layout=True)
        precision_edit_card.set_name("precision_edit")
        image_layout.addWidget(precision_edit_card)

        general_edit_card = StyleCard("#667eea", self.tr("通用编辑"), self.tr("智能理解，一般创作"), vertical_layout=True)
        general_edit_card.set_name("general_edit")
        image_layout.addWidget(general_edit_card)

        image_model_card = QFrame()
        image_model_card.setObjectName("imageModelCard")
        image_model_card.setStyleSheet("""
            QFrame#imageModelCard {
                background-color: #f8f9fa;
                border-radius: 8px;
                border: 1px solid #e9ecef;
            }
        """)
        image_model_card_layout = QVBoxLayout(image_model_card)
        image_model_card_layout.setContentsMargins(12, 10, 12, 12)
        image_model_card_layout.setSpacing(8)
        image_model_card_layout.addWidget(image_cards_widget)
        image_outer_layout.addWidget(image_model_card)
        self.stacked_widget.addWidget(image_container)

        self.image_cards = [precision_edit_card, general_edit_card]
        self.all_cards.extend(self.image_cards)

        # 视频模型（占位）
        video_container = QWidget()
        video_layout = QVBoxLayout(video_container)
        video_layout.setContentsMargins(0, 6, 0, 6)
        video_layout.setSpacing(0)

        video_placeholder = QLabel(self.tr("视频编辑模型开发中，敬请期待..."))
        video_placeholder.setStyleSheet("color: #999999; padding: 20px;")
        video_placeholder.setAlignment(Qt.AlignCenter)
        video_layout.addWidget(video_placeholder)
        video_layout.addStretch()
        self.stacked_widget.addWidget(video_container)

        self.video_cards = []

        for card in self.all_cards:
            card.mousePressEvent = lambda event, c=card: self._on_card_clicked(c)

        self.tab_image.toggled.connect(lambda checked: self._on_tab_changed(0, checked))
        self.tab_video.toggled.connect(lambda checked: self._on_tab_changed(1, checked))

        bind_widget_to_param(self, "model_name", image_edit_params, "model.model_name", transform=None)
        self.select_first_interactive()
        global_event_bus.License_update.connect(self.select_first_interactive)
        global_event_bus.imageEdit_TaskFinishedByModel.connect(self._on_task_finished_by_model)
        main_layout.addStretch()

    def _on_tab_changed(self, index, checked):
        if not checked:
            return
        outpaint_state.set_mode("video" if index == 1 else "image")
        self.stacked_widget.setCurrentIndex(index)
        target_pool = self.image_cards if index == 0 else self.video_cards
        if target_pool:
            self._on_card_clicked(target_pool[0])
        content_height = self._get_current_page_height(index)
        self._animate_height_change(content_height + 114)

    def _on_card_clicked(self, clicked_card):
        if not clicked_card.is_interactive():
            return
        current_index = self.stacked_widget.currentIndex()
        active_pool = self.image_cards if current_index == 0 else self.video_cards
        for c in active_pool:
            c.set_selected(False)
        clicked_card.set_selected(True)
        self.model_name.emit(clicked_card.get_name())

    def select_first_interactive(self):
        current_index = self.stacked_widget.currentIndex()
        active_pool = self.image_cards if current_index == 0 else self.video_cards
        if any(c.is_selected for c in active_pool):
            return
        for card in active_pool:
            if card.is_interactive():
                card.set_selected(True)
                self.model_name.emit(card.get_name())
                return
        self.model_name.emit("")

    def _on_task_finished_by_model(self, model_name):
        current_index = self.stacked_widget.currentIndex()
        active_pool = self.image_cards if current_index == 0 else self.video_cards
        for one_card in active_pool:
            if one_card.get_name() != model_name:
                continue
            one_card.UpdateLicenseInfo.emit()
            if not one_card.is_interactive():
                self.model_name.emit("")
                self.select_first_interactive()
            break

    def _animate_height_change(self, target_height: int):
        start_height = self.height()
        self.height_anim = QPropertyAnimation(self, b"maximumHeight")
        self.height_anim.setDuration(250)
        self.height_anim.setStartValue(start_height)
        self.height_anim.setEndValue(target_height)
        self.height_anim.setEasingCurve(QEasingCurve.OutCubic)
        self.height_anim.start()

    def _get_current_page_height(self, index: int):
        widget = self.stacked_widget.widget(index)
        widget.layout().activate()
        return widget.layout().sizeHint().height()


class OutputSettingsCard(HeaderCardWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle(self.tr("💾 输出设置"))
        self.setBorderRadius(8)
        self.viewLayout.setContentsMargins(10, 10, 10, 10)

        output_settings_layout = QVBoxLayout()
        output_settings_layout.setContentsMargins(0, 0, 0, 0)
        output_settings_layout.setSpacing(8)

        save_location_label = CaptionLabel(text=self.tr("保存位置"))
        setFont(save_location_label, 13)
        save_location_label.setStyleSheet("color: #888888;")
        output_settings_layout.addWidget(save_location_label)

        self.save_location_line_edit = LineEdit()
        self.save_location_line_edit.setPlaceholderText(self.tr("选择保存位置"))
        save_location_action = QAction(FluentIcon.FOLDER_ADD.qicon(), "", triggered=self.save_location_browse)
        self.save_location_line_edit.addAction(save_location_action, QLineEdit.TrailingPosition)
        bind_widget_to_param(self.save_location_line_edit, "textChanged", image_edit_params, "io.output_path", transform=None)
        output_settings_layout.addWidget(self.save_location_line_edit)

        self.viewLayout.addLayout(output_settings_layout)

    def save_location_browse(self):
        directory = QFileDialog.getExistingDirectory(
            self, "选择文件夹", "",
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontUseNativeDialog
            if sys.platform == "darwin" else QFileDialog.Option(0)
        )
        if directory:
            self.save_location_line_edit.setText(directory)


class ControlPanelWidget(ScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        view = QWidget(self)
        view.setObjectName('imageEditControlPanel')
        main_layout = QVBoxLayout(view)
        main_layout.setContentsMargins(0, 0, 12, 0)
        main_layout.setSpacing(10)
        main_layout.setAlignment(Qt.AlignTop)

        model_select_card = ModelSelectCard(self)
        self.parameter_settings_card = ParameterSettingsCard(image_edit_params, self)
        model_select_card.model_name.connect(self.parameter_settings_card.set_model)
        self.parameter_settings_card.set_model(image_edit_params.get_param("model.model_name"))
        main_layout.addWidget(model_select_card)
        main_layout.addWidget(self.parameter_settings_card)
        main_layout.addWidget(OutputSettingsCard(self))
        main_layout.addStretch(1)

        self.setWidget(view)
        self.setViewportMargins(0, 0, 0, 0)
        self.setWidgetResizable(True)
        self.enableTransparentBackground()
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def apply_demo_example(self, prompt: str, reference_paths: list[str]):
        self.parameter_settings_card.apply_example(prompt, reference_paths, bool(reference_paths))


class PreviewWidget(QWidget):
    demo_visibility_changed = Signal(bool)
    demo_apply_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ImageEditPreview")

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(5)

        self.view_stack = QStackedWidget(self)
        normal_preview = QWidget(self.view_stack)
        normal_layout = QVBoxLayout(normal_preview)
        normal_layout.setContentsMargins(0, 0, 0, 0)
        normal_layout.setSpacing(5)

        self.stack = QStackedLayout()
        self.stack.setContentsMargins(0, 0, 0, 0)

        self.initial_widget = QWidget(self)
        initial_layout = QVBoxLayout(self.initial_widget)
        self.placeholder_widget = QLabel(self.tr("请输入提示词进行图像编辑"), self.initial_widget)
        self.placeholder_widget.setAlignment(Qt.AlignCenter)
        self.placeholder_widget.setStyleSheet("color: #888888;")
        setFont(self.placeholder_widget, 20)
        initial_layout.addWidget(self.placeholder_widget)

        self.image_viewer = SyncImageViewer(img1="", img2="", parent=self)

        self.stack.addWidget(self.initial_widget)
        self.stack.addWidget(self.image_viewer)

        normal_layout.addLayout(self.stack, 1)

        self.bottom_bar = QWidget(self)
        bottom_layout = QHBoxLayout(self.bottom_bar)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(4)

        self.image_navigation_widget = ImageNavigationWidget(parent=self, task_type="image_edit")
        bottom_layout.addWidget(self.image_navigation_widget, 3)

        self.status_info_widget = StatusInfoWidget(image_edit_task_status_model, self)
        self.status_info_widget.model.set_pipeline_steps(
            names=[self.tr('准备任务'), self.tr('图像编辑'), self.tr('导出结果')]
        )
        self.status_info_widget.cancel_requested.connect(self._cancel_tasks)
        bottom_layout.addWidget(self.status_info_widget, 2)

        self.demo_widget = DemoShowcaseWidget(self.view_stack)
        self.demo_widget.apply_requested.connect(self.demo_apply_requested)
        self.outpaint_preview = OutpaintPreviewWidget(self.view_stack)
        self.view_stack.addWidget(normal_preview)
        self.view_stack.addWidget(self.demo_widget)
        self.view_stack.addWidget(self.outpaint_preview)
        main_layout.addWidget(self.view_stack, 1)
        main_layout.addWidget(self.bottom_bar)

        self.files_preview_info = {}
        self.media_type = "image"

        global_event_bus.imageEdit_InputFileUpdate.connect(self.update_init_preview)
        global_event_bus.imageEdit_TaskFinished.connect(self.update_preview)
        global_event_bus.imageEdit_PreviewFile.connect(self._on_preview_file)
        global_event_bus.imageEdit_ImageNavigationInit.connect(self._on_navigation_init)
        global_event_bus.imageEdit_PreviewMode.connect(self._update_preview_mode)
        global_event_bus.imageEdit_TaskTypeChanged.connect(self._on_task_type_changed)

    def set_demo_visible(self, visible: bool):
        self.view_stack.setCurrentWidget(self.demo_widget if visible else self.view_stack.widget(0))
        self.bottom_bar.setVisible(not visible)
        self.demo_visibility_changed.emit(visible)
        if visible:
            QTimer.singleShot(0, self.demo_widget._refresh_geometry)
            QTimer.singleShot(1, self.demo_widget._refresh_geometry)

    def _on_task_type_changed(self, mode: str):
        if mode == "outpaint":
            if self.view_stack.currentWidget() is self.demo_widget:
                self.set_demo_visible(False)
            self.view_stack.setCurrentWidget(self.outpaint_preview)
            if not outpaint_state.has_image:
                reference_paths = image_edit_params.get_param("task.reference_paths") or []
                if reference_paths and os.path.isfile(reference_paths[0]):
                    self.outpaint_preview.load_file(reference_paths[0])
        elif self.view_stack.currentWidget() is self.outpaint_preview:
            self.view_stack.setCurrentWidget(self.view_stack.widget(0))

    def _update_preview_mode(self, mode):
        if mode == "single":
            self.image_viewer.set_compare_mode(False)

    def _on_navigation_init(self):
        self.image_navigation_widget.clear_images()
        if self.stack.currentIndex() == 0:
            self.stack.setCurrentIndex(1)
            self.image_viewer.init_scene()
        self.status_info_widget.show_pipeline_widget()

    def update_init_preview(self, file_path):
        self.image_navigation_widget.clear_images()
        self.image_viewer.init_scene()
        self.files_preview_info = {}
        self.media_type = "image"
        if not file_path:
            self.placeholder_widget.setText(self.tr("请输入提示词进行图像编辑"))
            self.stack.setCurrentIndex(0)
            image_edit_task_status_model.reset()
            return
        self.status_info_widget.show_pipeline_widget()
        file_type = get_file_type(file_path)
        ext = file_path.lower().split(".")[-1]
        if file_type == "image":
            self.stack.setCurrentIndex(1)
            self.media_type = "image"
        else:
            self.placeholder_widget.setText(self.tr(f"不支持的文件类型: {ext}"))
            self.stack.setCurrentIndex(0)
            image_edit_task_status_model.reset()

    def restore_initial_state(self):
        self.image_navigation_widget.clear_images()
        self.image_viewer.init_scene()
        self.files_preview_info = {}
        self.media_type = "image"
        self.placeholder_widget.setText(self.tr("请输入提示词进行图像编辑"))
        self.stack.setCurrentIndex(0)

    def update_preview(self, input_path, output_path):
        self.files_preview_info[input_path] = output_path
        if self.stack.currentIndex() == 0:
            self.stack.setCurrentIndex(1)
        self.image_navigation_widget.load_images([input_path], self.media_type)
        if image_edit_params.get_param("task.task_type") == "outpaint":
            self.outpaint_preview.set_result(output_path, input_path)

    def _on_preview_file(self, path):
        out = self.files_preview_info.get(path)
        if self.media_type == "image":
            if out and out != path:
                self.image_viewer.set_images(img1=path, img2=out)
            else:
                self.image_viewer.set_images(img1=path, img2=path)

    def _cancel_tasks(self):
        cancelled = 0
        for future in list(image_edit_active_futures):
            if not future.done and global_task_manager.cancel(future.job_id):
                cancelled += 1
        TeachingTip.create(
            target=self.status_info_widget,
            icon=InfoBarIcon.WARNING,
            title=self.tr("通知"),
            content=self.tr("正在取消 {0} 个任务，正在运行的任务将被强制结束").format(cancelled),
            isClosable=True,
            tailPosition=TeachingTipTailPosition.BOTTOM,
            duration=2500,
            parent=self
        )


class _ResourceWarningIcon(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(40, 40)
        self.setStyleSheet("background-color: #fef3c7; border-radius: 10px;")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#d97706"), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(Qt.NoBrush)
        triangle = QPainterPath()
        triangle.moveTo(20, 8)
        triangle.lineTo(31, 29)
        triangle.lineTo(9, 29)
        triangle.closeSubpath()
        painter.drawPath(triangle)
        painter.drawLine(20, 15, 20, 22)
        painter.drawPoint(20, 26)


class _ResourceWarningDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("资源占用提醒"))
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setWindowModality(Qt.WindowModal)
        self.setAttribute(Qt.WA_TranslucentBackground)
        if parent is not None:
            self.setGeometry(QRect(parent.mapToGlobal(QPoint(0, 0)), parent.size()))

        overlay = QWidget(self)
        overlay.setObjectName("resourceWarningOverlay")
        overlay.setStyleSheet("#resourceWarningOverlay { background-color: rgba(17, 24, 39, 115); }")

        overlay_layout = QVBoxLayout(self)
        overlay_layout.setContentsMargins(20, 20, 20, 20)
        overlay_layout.addWidget(overlay)

        overlay_inner_layout = QVBoxLayout(overlay)
        overlay_inner_layout.setContentsMargins(0, 0, 0, 0)
        overlay_inner_layout.addStretch(1)

        available_width = parent.width() - 40 if parent is not None else 420
        card = QFrame(overlay)
        card.setObjectName("resourceWarningCard")
        card.setFixedWidth(min(420, max(300, available_width)))
        card.setStyleSheet("""
            QFrame#resourceWarningCard {
                background-color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 0.8);
                border-radius: 16px;
            }
        """)
        shadow = QGraphicsDropShadowEffect(card)
        shadow.setBlurRadius(25)
        shadow.setOffset(0, 10)
        shadow.setColor(QColor(0, 0, 0, 38))
        card.setGraphicsEffect(shadow)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(28, 28, 28, 28)
        card_layout.setSpacing(0)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 16)
        header_layout.setSpacing(14)
        header_layout.addWidget(_ResourceWarningIcon(card))
        title = QLabel(self.tr("资源占用提醒"), card)
        title.setStyleSheet("color: #111827; font-size: 18px; font-weight: 600;")
        header_layout.addWidget(title)
        header_layout.addStretch(1)
        card_layout.addLayout(header_layout)

        description = QLabel(self.tr("参考图的数量越多或分辨率越高，所需的<strong>显存与物理内存</strong>消耗越大。"), card,)
        description.setWordWrap(True)
        description.setStyleSheet("color: #4b5563; font-size: 14px; line-height: 1.65;")
        card_layout.addWidget(description)
        card_layout.addSpacing(14)

        tips_box = QFrame(card)
        tips_box.setStyleSheet("QFrame { background-color: #f9fafb; border: 1px solid #f3f4f6; border-radius: 10px; }")
        tips_layout = QVBoxLayout(tips_box)
        tips_layout.setContentsMargins(16, 12, 16, 12)
        tips_layout.setSpacing(6)

        tips_title = QLabel(self.tr("优化建议"), tips_box)
        tips_title.setStyleSheet("color: #6b7280; font-size: 12px; font-weight: 600; letter-spacing: 0.5px;")
        tips_layout.addWidget(tips_title)
        for text in (
            self.tr("预留充足的系统运行内存"),
            self.tr("减少单次导入的参考图数量"),
            self.tr("适当降低参考图分辨率"),
        ):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            bullet = QLabel("●", tips_box)
            bullet.setStyleSheet("color: #0d9488; font-size: 8px;")
            row.addWidget(bullet, 0, Qt.AlignVCenter)
            suggestion = QLabel(text, tips_box)
            suggestion.setStyleSheet("color: #4b5563; font-size: 13px;")
            row.addWidget(suggestion, 1)
            tips_layout.addLayout(row)
        card_layout.addWidget(tips_box)
        card_layout.addSpacing(28)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(12)
        cancel_button = QPushButton(self.tr("取消"), card)
        cancel_button.setStyleSheet("""
            QPushButton {
                background-color: #ffffff;
                color: #4b5563;
                border: 1px solid #e5e7eb;
                border-radius: 10px;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #f9fafb; color: #111827; border-color: #d1d5db; }
            QPushButton:pressed { background-color: #f3f4f6; }
        """)
        cancel_button.clicked.connect(self.reject)
        continue_button = QPushButton(self.tr("确认继续"), card)
        continue_button.setDefault(True)
        continue_button.setStyleSheet("""
            QPushButton {
                background-color: #0d9488;
                color: #ffffff;
                border: 1px solid transparent;
                border-radius: 10px;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #0f766e; }
            QPushButton:pressed { background-color: #115e59; }
        """)
        continue_button.clicked.connect(self.accept)
        footer.addWidget(cancel_button, 1)
        footer.addWidget(continue_button, 1)
        card_layout.addLayout(footer)

        overlay_inner_layout.addWidget(card, 0, Qt.AlignHCenter)
        overlay_inner_layout.addStretch(1)

        self.setWindowOpacity(0)
        self._fade_animation = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_animation.setDuration(250)
        self._fade_animation.setStartValue(0.0)
        self._fade_animation.setEndValue(1.0)
        self._fade_animation.setEasingCurve(QEasingCurve.OutCubic)

    def showEvent(self, event):
        super().showEvent(event)
        self._fade_animation.start()


class HeaderWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        header = GradientHeader(parent=self, start=QColor(67, 233, 123), stop=QColor(56, 249, 215))
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(30, 20, 30, 20)
        header_layout.setSpacing(10)

        title_label = QLabel(self.tr("🎨 图像编辑"))
        setFont(title_label, fontSize=24, weight=QFont.DemiBold)
        title_label.setStyleSheet("QLabel { color: white; }")
        header_layout.addWidget(title_label)
        header_layout.addStretch(1)

        self.process_btn = PushButton(text=self.tr("▶️ 开始处理"))
        self.process_btn.setStyleSheet("""
            PushButton {
                background-color: rgba(255, 255, 255, 0.55);
                color: #3b0764;
                padding: 8px 16px;
                border-radius: 8px;
                font-size: 14px;
                font-weight: 500;
                border: 1px solid rgba(255, 255, 255, 0.45);
            }
            PushButton:hover {
                background-color: rgba(255, 255, 255, 0.65);
            }
            PushButton:pressed {
                background-color: rgba(255, 255, 255, 0.50);
            }
        """)
        header_layout.addWidget(self.process_btn)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        main_layout.addWidget(header)

        self.is_batch_task = False
        self.process_btn.clicked.connect(self._on_process)

    def _on_process(self):
        if image_edit_params.get_param("task.task_type") == "outpaint":
            self._on_outpaint_process()
            return
        error_msg = image_edit_params.validate()
        if not cfg.get(cfg.localImageEditEnabled):
            error_msg = self.tr("请在设置页面打开 '图像编辑' 能力开关")
        if error_msg:
            MessageBox(title=self.tr("提醒"), content=error_msg, parent=self.window()).exec()
            return
        if len(image_edit_params.get_param("task.reference_paths") or []) > 1:
            if _ResourceWarningDialog(self.window()).exec() != QDialog.DialogCode.Accepted:
                return
        if "_edited." in image_edit_params.get_param("io.output_path"):
            image_edit_params.set_param("io.output_path", os.path.dirname(image_edit_params.get_param("io.output_path")))
        w = TaskInfoMessageBox(image_edit_params, "image-edit", self.window())
        if not w.exec():
            return

        model_name = image_edit_params.get_param("model.model_name")
        allowed_use, error_msg = feature_gate.can_use(
            feature_name=feature_gate.get_feature_name(model_name),
            return_errmsg=True
        )
        if not allowed_use:
            MessageBox(title=self.tr("提醒"), content=error_msg, parent=self.window()).exec()
            return
        image_edit_params.params._feature_name_ = feature_gate.get_feature_name(model_name)

        output_dir = image_edit_params.get_param("io.output_path")
        reference_paths = image_edit_params.get_param("task.reference_paths")
        input_path = reference_paths[0] if reference_paths else os.path.join(output_dir, "image.png")
        basename = os.path.basename(input_path).rsplit(".", 1)
        output_file = os.path.join(
            output_dir,
            "{0}_edited.{1}".format(basename[0], basename[1] if len(basename) > 1 else "png")
        )
        image_edit_params.set_param("io.output_path", output_file)
        if not reference_paths:
            global_event_bus.imageEdit_PreviewMode.emit("single")
            input_path = output_file
        preview_path = input_path
        if reference_paths and len(reference_paths) > 1:
            preview_path = _compose_reference_preview(reference_paths) or input_path

        self._submit_image_edit_task(input_path, preview_path)

    def _submit_image_edit_task(self, input_path, preview_path):
        global_event_bus.imageEdit_ImageNavigationInit.emit()
        self.is_batch_task = False

        task_instance = ImageEditWork(image_edit_params)
        func, args, kwargs = task_instance.to_worker()

        backend_type, gpu_name = global_backend_info_cache.get(key="backend_info")
        image_edit_task_status_model.start_batch(total=1, backend_type=backend_type, gpu_name=gpu_name)
        image_edit_task_status_model.start_step(name=self.tr("准备任务"))

        image_edit_active_futures.clear()

        def submit_task(func, args, kwargs, input_path, preview_path):
            retry_callback = lambda f=func, a=args, k=kwargs, p=input_path, v=preview_path: submit_task(f, a, k, p, v)
            future = global_task_manager.submit(func, *args, **kwargs)
            image_edit_active_futures.append(future)
            future.finished.connect(lambda result, path=preview_path: self._task_finished(path, result))
            future.failed.connect(
                lambda error, path=input_path, retry=retry_callback: image_edit_task_status_model.report_failure(path, error, retry)
            )
            future.cancelled.connect(
                lambda path=input_path, retry=retry_callback: image_edit_task_status_model.report_failure(path, "任务被取消", retry)
            )
            future.progress.connect(lambda value, msg, path=input_path: self._task_progress(path, value, msg))

        submit_task(func, args, kwargs, input_path, preview_path)

        TeachingTip.create(
            target=self.process_btn,
            icon=InfoBarIcon.SUCCESS,
            title=self.tr("通知"),
            content=self.tr("任务提交成功"),
            isClosable=True,
            tailPosition=TeachingTipTailPosition.BOTTOM,
            duration=2000,
            parent=self
        )

    def _on_outpaint_process(self):
        error_msg = image_edit_params.validate()
        if not cfg.get(cfg.localImageEditEnabled):
            error_msg = self.tr("请在设置页面打开 '图像编辑' 能力开关")
        if not error_msg and not outpaint_state.has_image:
            error_msg = self.tr("请先上传一张图片")
        if error_msg:
            MessageBox(title=self.tr("提醒"), content=error_msg, parent=self.window()).exec()
            return
        model_name = image_edit_params.get_param("model.model_name")
        model_dir = os.path.join(cfg.get(cfg.localAIModelDeps), _resolve_hardware_variant(), "image_edit", model_name)
        outpaint_lora = resolve_outpaint_lora(model_dir)
        if not outpaint_lora:
            MessageBox(
                title=self.tr("提醒"),
                content=self.tr("未找到智能扩图模型文件 outpaint.safetensors 请检查模型目录：\n{0}").format(model_dir),
                parent=self.window(),
            ).exec()
            return
        try:
            cache_path = cfg.get(cfg.cachePath)
            if not cache_path:
                raise OSError("应用缓存目录未配置")
            reference_dir = Path(cache_path) / "image_edit_outpaint"
            reference_dir.mkdir(parents=True, exist_ok=True)
            reference_path = str(reference_dir / (uuid.uuid4().hex + ".png"))
            if not outpaint_state.build_reference_image().save(reference_path, "PNG"):
                raise OSError("无法编码扩图参考图")
        except OSError as exc:
            MessageBox(
                title=self.tr("提醒"),
                content=self.tr("无法生成扩图参考图：{0}").format(exc),
                parent=self.window(),
            ).exec()
            return
        output_dir = image_edit_params.get_param("io.output_path")
        if "_edited." in output_dir:
            output_dir = os.path.dirname(output_dir)
        original_path = outpaint_state.file_path or reference_path
        basename = os.path.basename(original_path).rsplit(".", 1)
        ext = basename[1].lower() if len(basename) > 1 else "png"
        output_file = os.path.join(output_dir, "{0}_edited.{1}".format(basename[0], ext))
        previous_prompt = image_edit_params.get_param("task.prompt")
        previous_reference_paths = image_edit_params.get_param("task.reference_paths")
        previous_aspect_ratio = image_edit_params.get_param("task.aspect_ratio")
        image_edit_params.set_param("task.prompt", outpaint_state.prompt)
        image_edit_params.set_param("task.reference_paths", [reference_path])
        image_edit_params.set_param("task.aspect_ratio", "")
        image_edit_params.set_param("task.outpaint_lora", outpaint_lora)
        image_edit_params.set_param("io.output_path", output_file)
        try:
            w = TaskInfoMessageBox(image_edit_params, "image-edit", self.window())
            if not w.exec():
                return
            allowed_use, error_msg = feature_gate.can_use(feature_name=feature_gate.get_feature_name(model_name), return_errmsg=True)
            if not allowed_use:
                MessageBox(title=self.tr("提醒"), content=error_msg, parent=self.window()).exec()
                return
            image_edit_params.params._feature_name_ = feature_gate.get_feature_name(model_name)
            self._submit_image_edit_task(reference_path, reference_path)
        finally:
            image_edit_params.set_param("task.prompt", previous_prompt)
            image_edit_params.set_param("task.reference_paths", previous_reference_paths)
            image_edit_params.set_param("task.aspect_ratio", previous_aspect_ratio)

    def _task_progress(self, input_path, value, msg):
        if value == "EditStart":
            image_edit_task_status_model.finish_step(name=self.tr("准备任务"))
            image_edit_task_status_model.start_step(name=self.tr("图像编辑"))
        elif value == "EditDone":
            image_edit_task_status_model.finish_step(name=self.tr("图像编辑"))
            image_edit_task_status_model.start_step(name=self.tr("导出结果"))

    def _task_finished(self, input_path, output_path):
        model_name = image_edit_params.get_param("model.model_name")
        if not feature_gate.is_pro:
            try:
                feature_gate.use_feature(feature_name=feature_gate.get_feature_name(model_name))
            except Exception:
                pass
            global_event_bus.imageEdit_TaskFinishedByModel.emit(model_name)
        image_edit_task_status_model.report_success()
        global_event_bus.imageEdit_TaskFinished.emit(input_path, output_path)
        image_edit_task_status_model.finish_step(name=self.tr("导出结果"))


class ImageEdit(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ImageEdit")

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        header = HeaderWidget(self)
        main_layout.addWidget(header, 0, Qt.AlignTop)

        view_layout = QHBoxLayout()
        view_layout.setContentsMargins(0, 0, 0, 0)
        view_layout.setSpacing(0)

        control_panel_widget = ControlPanelWidget(self)
        view_layout.addWidget(control_panel_widget, 3)

        right_content = PreviewWidget(self)
        control_panel_widget.parameter_settings_card.demo_toggled.connect(right_content.set_demo_visible)
        right_content.demo_visibility_changed.connect(control_panel_widget.parameter_settings_card.set_demo_visible)
        right_content.demo_apply_requested.connect(lambda item: self._apply_demo_example(item, control_panel_widget, right_content))
        view_layout.addWidget(right_content, 7)
        
        global_event_bus.imageEdit_TaskTypeChanged.connect(lambda mode: image_edit_params.set_param("task.task_type", mode))

        main_layout.addLayout(view_layout)

    @staticmethod
    def _apply_demo_example(item, control_panel_widget, preview_widget):
        reference_paths = []
        if item["input_images"]:
            try:
                cache_path = cfg.get(cfg.cachePath)
                if not cache_path:
                    raise OSError("The application cache directory is not configured.")
                reference_directory = Path(cache_path) / "image_edit_demo"
                reference_directory.mkdir(parents=True, exist_ok=True)
                for input_image in item["input_images"]:
                    reference_path = str(reference_directory / (uuid.uuid4().hex + ".png"))
                    if not input_image.save(reference_path, "PNG"):
                        raise OSError("Unable to encode a demo reference image as PNG.")
                    reference_paths.append(reference_path)
            except OSError as exc:
                logger.exception("Unable to save reference image for demo case %s", item["title"])
                QMessageBox.warning(
                    preview_widget,
                    preview_widget.tr("无法应用示例"),
                    preview_widget.tr("无法保存示例参考图：{0}").format(exc),
                )
                return
        control_panel_widget.apply_demo_example(item["prompt"], reference_paths)
        preview_widget.set_demo_visible(False)
