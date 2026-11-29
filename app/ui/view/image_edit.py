import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Optional
from PySide6.QtCore import Qt, QPoint, QRect, Signal, Property, QPropertyAnimation, QEasingCurve, QTimer, QVariantAnimation
from PySide6.QtWidgets import (
    QVBoxLayout, QWidget, QLabel, QHBoxLayout, QStackedWidget, QStackedLayout, QLineEdit, QFileDialog, QButtonGroup, QPushButton, 
    QFrame, QGridLayout, QScrollArea, QMessageBox, QGraphicsDropShadowEffect, QSizePolicy
)
from PySide6.QtGui import QFont, QColor, QAction, QPixmap, QPainter, QLinearGradient, QRadialGradient, QPen, QPainterPath
from app.ui.library.qfluentwidgets import (
    setFont, HeaderCardWidget, ScrollArea, PushButton, CaptionLabel, FlowLayout, LineEdit, FluentIcon, TeachingTip, InfoBarIcon, 
    TeachingTipTailPosition, MessageBox
)
from app.ui.widgets.gradient_header_widget import GradientHeader
from app.ui.widgets.custom_card_group_widget import StyleCard
from app.ui.widgets.image_preview_widget import SyncImageViewer, ImageNavigationWidget
from app.ui.widgets.status_bar_widget import StatusInfoWidget
from app.ui.widgets.task_info_messagebox_widget import TaskInfoMessageBox
from app.ui.widgets.image_edit_settings import ParameterSettingsCard
from app.ui.common.event_bus import global_event_bus
from app.controllers.task_manager import global_task_manager
from app.ui.common.task_params import bind_widget_to_param, LayeredTaskParams
from app.ui.common.task_status import TaskStatusModel
from app.ui.common.utils import get_file_type, global_backend_info_cache
from app.ui.common.config import cfg
from app.workers.image_edit_work import ImageEditWork, ImageEditUIParams
from app.license.globals import feature_gate


image_edit_params = LayeredTaskParams(params=ImageEditUIParams())
image_edit_task_status_model = TaskStatusModel()
# 当前批次已提交的任务 future，用于支持一次性取消
image_edit_active_futures = []

logger = logging.getLogger(__name__)


DEMO_SHOWCASE_ITEMS = [
    {
        "id": "qwen-bookstore",
        "model": "qwen",
        "model_name": "精细编辑",
        "mode": "t2i",
        "mode_label": "文生图 · Text-to-Image",
        "title": "赛博新中式书店 · 双语霓虹海报",
        "subtitle": "展现原生多语言文字渲染与复杂视觉层次把控，汉字笔锋与赛博雨夜光影无缝融合。",
        "highlights": ["原生中英双语渲染"],
        "prompt": "霓虹雨夜中的新中式立体书店，门头悬挂发光书法灯牌“云端书局 · CLOUD BOOKS”，暖金色室内灯光透过雕花木窗洒在湿润石板路上，电影级景深与细腻光影。",
    },
    {
        "id": "qwen-cafe-edit",
        "model": "qwen",
        "model_name": "精细编辑",
        "mode": "edit",
        "mode_label": "指令编辑 · Image Editing",
        "title": "日间咖啡馆 → 蓝调夜咖与招牌重绘",
        "subtitle": "精准修改画面时段与环境氛围，并将门头英文招牌替换为发光中文霓虹灯牌。",
        "highlights": ["指令文字精准替换"],
        "prompt": "保持建筑轮廓与窗内阅读人物不变，将晴朗午后转换为深邃蓝调夜晚，把门头招牌“SUNNY DAY CAFE”精准替换为发光霓虹汉字“蓝调夜咖 · BLUE HOUR”。",
    },
    {
        "id": "flux-prism",
        "model": "flux",
        "model_name": "通用编辑",
        "mode": "t2i",
        "mode_label": "文生图 · Text-to-Image",
        "title": "流体玻璃棱镜 · 物理光学焦散艺术",
        "subtitle": "展示透明介质折射率、色散高光与 35mm 大光圈胶片散景的物理级还原。",
        "highlights": ["物理光学焦散"],
        "prompt": "超写实物理光学艺术雕塑，半透明翡翠与琥珀色流体玻璃棱镜，Leica 35mm f/1.4 浅景深镜头，柔和散景光斑与真实焦散折射，电影级胶片质感。",
    },
    {
        "id": "flux-ceramic-edit",
        "model": "flux",
        "model_name": "通用编辑",
        "mode": "edit",
        "mode_label": "指令编辑 · Image Editing",
        "title": "白瓷茶具 · 黄金时刻光影重塑",
        "subtitle": "锁定产品几何轮廓，将平淡棚拍白光重塑为日落黄金时刻的斜射暖光。",
        "highlights": ["商业产品光影重塑"],
        "prompt": "保持白瓷茶壶几何造型与构图完全一致，将平淡的冷白棚拍光线重塑为日落黄金时刻暖阳，增加百叶窗斜射体积光影与温润釉面高光反射。",
    },
    {
        "id": "qwen-oriental-poster",
        "model": "qwen",
        "model_name": "精细编辑",
        "mode": "t2i",
        "mode_label": "文生图 · Text-to-Image",
        "title": "东方水墨烫金 · 新中式茶饮主视觉",
        "subtitle": "兼具平面设计美感与艺术表现力，主标题、英文副标与朱文印章清晰呈现。",
        "highlights": ["端到端海报直出"],
        "prompt": "新中式茶饮品牌视觉海报，旭日满月与层叠水墨远山背景，画面中央立体烫金书法大字“山河清茗”，下方搭配极简英文排版与红色朱文印章。",
    },
    {
        "id": "flux-season-edit",
        "model": "flux",
        "model_name": "通用编辑",
        "mode": "edit",
        "mode_label": "指令编辑 · Image Editing",
        "title": "北欧森林木屋 · 盛夏到初雪黄昏",
        "subtitle": "跨季节全局语义重绘，保留木屋建筑与冷杉林布局，为屋顶和地面覆盖细腻初雪。",
        "highlights": ["跨季节语义迁移"],
        "prompt": "保留北欧三角木屋与冷杉林位置不变，将盛夏晴天迁移为静谧的初雪黄昏，屋顶与地面覆盖蓬松白雪，木屋三角落地窗透出温暖琥珀色灯光。",
    },
]


def _create_demo_artwork(scene_id: str, is_input: bool = False) -> QPixmap:
    width, height = 960, 600
    pixmap = QPixmap(width, height)
    painter = QPainter(pixmap)
    painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)

    palettes = {
        "qwen-bookstore": ("#090d1a", "#35143c", "#fbbf24"),
        "qwen-cafe-edit": ("#bae6fd", "#fed7aa", "#0284c7") if is_input else ("#070b19", "#311042", "#fb7185"),
        "flux-prism": ("#0f3d3e", "#040711", "#2dd4bf"),
        "flux-ceramic-edit": ("#e2e8f0", "#cbd5e1", "#94a3b8") if is_input else ("#451a03", "#1c1917", "#fb923c"),
        "qwen-oriental-poster": ("#fef3c7", "#d6c6a5", "#b45309"),
        "flux-season-edit": ("#7dd3fc", "#dcfce7", "#0f766e") if is_input else ("#172554", "#020617", "#fbbf24"),
    }
    start, end, accent = palettes[scene_id]
    accent_color = QColor(accent)
    background = QLinearGradient(0, 0, width, height)
    background.setColorAt(0, QColor(start))
    background.setColorAt(1, QColor(end))
    painter.fillRect(0, 0, width, height, background)

    glow = QRadialGradient(width * 0.5, height * 0.38, width * 0.58)
    glow.setColorAt(0, accent_color)
    glow.setColorAt(1, QColor(accent_color.red(), accent_color.green(), accent_color.blue(), 0))
    painter.setOpacity(0.34)
    painter.fillRect(0, 0, width, height, glow)
    painter.setOpacity(1)

    if scene_id == "qwen-bookstore":
        painter.setBrush(QColor("#111827"))
        painter.setPen(Qt.NoPen)
        building = QPainterPath()
        building.moveTo(150, 210)
        building.quadTo(480, 105, 810, 210)
        building.lineTo(780, 500)
        building.lineTo(180, 500)
        building.closeSubpath()
        painter.drawPath(building)
        painter.setBrush(QColor("#f59e0b"))
        painter.drawRoundedRect(230, 288, 500, 198, 12, 12)
        painter.setPen(QPen(QColor("#3f2a1a"), 8))
        for x in range(310, 710, 80):
            painter.drawLine(x, 292, x, 486)
        for y in range(350, 480, 46):
            painter.drawLine(236, y, 724, y)
        painter.setBrush(QColor("#090d16"))
        painter.setPen(QPen(QColor("#fbbf24"), 3))
        painter.drawRoundedRect(270, 218, 420, 72, 12, 12)
        painter.setPen(QColor("#fef3c7"))
        painter.setFont(QFont("Microsoft YaHei", 28, QFont.Bold))
        painter.drawText(285, 250, 390, 34, Qt.AlignCenter, "云端书局")
        painter.setFont(QFont("Segoe UI", 13, QFont.DemiBold))
        painter.setPen(QColor("#7dd3fc"))
        painter.drawText(285, 277, 390, 18, Qt.AlignCenter, "CLOUD BOOKS  ·  QWEN IMAGE")
        painter.setPen(QPen(QColor(251, 191, 36, 110), 3))
        for x in range(150, 860, 62):
            painter.drawLine(x, 520, x + 24, 510 + (x % 28))
    elif scene_id == "qwen-cafe-edit":
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#1e293b" if not is_input else "#cbd5e1"))
        painter.drawRect(170, 135, 620, 380)
        painter.setBrush(QColor("#be123c" if not is_input else "#0284c7"))
        painter.drawPolygon([QPoint(145, 225), QPoint(815, 225), QPoint(855, 275), QPoint(105, 275)])
        painter.setBrush(QColor("#f59e0b" if not is_input else "#f8fafc"))
        painter.drawRect(220, 280, 520, 208)
        painter.setBrush(QColor("#090d16" if not is_input else "#ffffff"))
        painter.drawRoundedRect(260, 165, 440, 68, 8, 8)
        painter.setPen(QColor("#ffe4e6" if not is_input else "#0f172a"))
        painter.setFont(QFont("Segoe UI", 22, QFont.Bold))
        painter.drawText(270, 177, 420, 48, Qt.AlignCenter, "蓝调夜咖" if not is_input else "SUNNY DAY CAFE")
        painter.setBrush(QColor("#0f172a" if not is_input else "#475569"))
        painter.drawEllipse(410, 325, 50, 50)
        painter.drawRoundedRect(380, 370, 110, 125, 38, 38)
    elif scene_id == "flux-prism":
        painter.setBrush(QColor(7, 15, 28, 180))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(280, 115, 400, 360)
        for index in range(8):
            color = QColor("#2dd4bf" if index % 2 else "#fb923c")
            color.setAlpha(150 - index * 10)
            painter.setPen(QPen(color, max(3, 18 - index * 2)))
            painter.setBrush(Qt.NoBrush)
            painter.save()
            painter.translate(480, 300)
            painter.rotate(index * 9)
            painter.drawEllipse(-245, -132, 490, 264)
            painter.restore()
        painter.setPen(QColor("#d1fae5"))
        painter.setFont(QFont("Consolas", 13, QFont.DemiBold))
        painter.drawText(32, 548, "FLUX.2 PRO  ·  LEICA 35MM F/1.4  ·  CAUSTIC REFRACTION")
    elif scene_id == "flux-ceramic-edit":
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#292524" if not is_input else "#94a3b8"))
        painter.drawRect(0, 410, width, 190)
        if not is_input:
            painter.setBrush(QColor(253, 186, 116, 65))
            for offset in range(-300, 1050, 160):
                painter.drawPolygon([
                    QPoint(offset, 0),
                    QPoint(offset + 65, 0),
                    QPoint(offset + 300, 410),
                    QPoint(offset + 235, 410),
                ])
        painter.setBrush(QColor("#f8fafc"))
        painter.setPen(QPen(QColor("#cbd5e1"), 5))
        painter.drawEllipse(344, 198, 260, 260)
        painter.drawEllipse(566, 260, 130, 116)
        painter.drawEllipse(300, 276, 95, 92)
        painter.setBrush(QColor("#ffffff"))
        painter.drawRoundedRect(414, 162, 120, 55, 18, 18)
        painter.setPen(QPen(QColor("#e2e8f0"), 5))
        painter.drawArc(392, 216, 170, 220, 20 * 16, 140 * 16)
    elif scene_id == "qwen-oriental-poster":
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#fbbf24"))
        painter.drawEllipse(610, 72, 220, 220)
        painter.setBrush(QColor("#475569"))
        painter.drawPolygon([
            QPoint(0, 420), QPoint(230, 250), QPoint(420, 420),
            QPoint(630, 225), QPoint(960, 450), QPoint(960, 600), QPoint(0, 600),
        ])
        painter.setPen(QColor("#7c2d12"))
        painter.setFont(QFont("Microsoft YaHei", 44, QFont.Bold))
        painter.drawText(80, 115, 470, 240, Qt.AlignCenter, "山河\n清茗")
        painter.setFont(QFont("Segoe UI", 13, QFont.DemiBold))
        painter.drawText(100, 370, 430, 28, Qt.AlignCenter, "MOUNTAINS · TEA · TIME")
        painter.setBrush(QColor("#b91c1c"))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(740, 466, 68, 68, 8, 8)
        painter.setPen(QColor("#fff7ed"))
        painter.setFont(QFont("Microsoft YaHei", 22, QFont.Bold))
        painter.drawText(740, 466, 68, 68, Qt.AlignCenter, "印")
    else:
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#0f172a"))
        painter.drawPolygon([
            QPoint(0, 390), QPoint(240, 150), QPoint(460, 405),
            QPoint(700, 180), QPoint(960, 410), QPoint(960, 600), QPoint(0, 600),
        ])
        for x in range(35, 930, 78):
            painter.setBrush(QColor("#064e3b" if is_input else "#0f172a"))
            painter.drawPolygon([
                QPoint(x, 438), QPoint(x + 36, 270 + x % 75), QPoint(x + 72, 438),
            ])
        painter.setBrush(QColor("#78350f"))
        painter.drawRect(350, 318, 260, 190)
        painter.setBrush(QColor("#92400e"))
        painter.drawPolygon([
            QPoint(315, 330), QPoint(480, 210), QPoint(645, 330),
        ])
        painter.setBrush(QColor("#fbbf24"))
        painter.drawRect(445, 370, 72, 90)
        painter.setBrush(QColor("#dbeafe" if is_input else "#f8fafc"))
        painter.drawRect(372, 350, 48, 48)
        painter.drawRect(542, 350, 48, 48)

    painter.end()
    return pixmap


def _draw_cover(painter: QPainter, pixmap: QPixmap, target: QRect):
    if pixmap.isNull() or target.isEmpty():
        return
    scaled = pixmap.scaled(target.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    source_x = max(0, (scaled.width() - target.width()) // 2)
    source_y = max(0, (scaled.height() - target.height()) // 2)
    painter.drawPixmap(target, scaled, QRect(source_x, source_y, target.width(), target.height()))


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
        painter.setOpacity(self._opacity)
        rect = self.rect()
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, 12, 12)
        painter.setClipPath(clip_path)
        _draw_cover(painter, self.output_image, rect)
        if not self.input_image.isNull():
            clip_width = round(rect.width() * self._compare_percent / 100)
            painter.save()
            painter.setClipRect(QRect(rect.left(), rect.top(), clip_width, rect.height()))
            _draw_cover(painter, self.input_image, rect)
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
        painter.setFont(QFont("Microsoft YaHei", 9, QFont.DemiBold))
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
        self.setText(self.fontMetrics().elidedText(
            self._full_text, Qt.ElideRight, self.contentsRect().width()
        ))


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

        badge_row = QHBoxLayout()
        badge_row.setContentsMargins(0, 0, 0, 0)
        badge_row.setSpacing(8)
        model = QLabel(item["model_name"], content)
        model.setStyleSheet(
            "color: %s; background: %s; border-radius: 11px; padding: 2px 10px;" %
            (("#6246ea", "rgba(98,70,234,0.10)") if item["model"] == "qwen" else ("#0d9488", "rgba(13,148,136,0.10)"))
        )
        setFont(model, 9, QFont.DemiBold)
        badge_row.addWidget(model, 0, Qt.AlignLeft)
        highlight = QLabel(item["highlights"][0], content)
        highlight.setStyleSheet("color: #868c98; background: transparent;")
        setFont(highlight, 9)
        highlight.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        badge_row.addWidget(highlight, 1)
        content_layout.addLayout(badge_row)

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
        self.artwork.set_hovered(hovered)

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
        self._zoom = 1.0
        self._zoom_animation = QPropertyAnimation(self, b"zoom", self)
        self._zoom_animation.setDuration(500)
        self._zoom_animation.setEasingCurve(QEasingCurve.OutCubic)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def _get_zoom(self):
        return self._zoom

    def _set_zoom(self, value):
        self._zoom = value
        self.update()

    zoom = Property(float, _get_zoom, _set_zoom)

    def set_hovered(self, hovered):
        self._zoom_animation.stop()
        self._zoom_animation.setStartValue(self._zoom)
        self._zoom_animation.setEndValue(1.05 if hovered else 1.0)
        self._zoom_animation.start()

    def set_selected(self, selected):
        self.selected = selected
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(self.rect(), 12, 12)
        painter.setClipPath(path)
        rect = self.rect()
        target = rect.adjusted(
            round(-rect.width() * (self._zoom - 1) / 2),
            round(-rect.height() * (self._zoom - 1) / 2),
            round(rect.width() * (self._zoom - 1) / 2),
            round(rect.height() * (self._zoom - 1) / 2),
        )
        _draw_cover(painter, self.pixmap, target)
        painter.setClipping(False)
        self._draw_badge(
            painter, rect.adjusted(10, 10, -10, -10),
            "⇄ 图像编辑对比" if self.mode == "edit" else "✦ 文生图", left=True,
        )
        if self.selected:
            self._draw_badge(painter, rect.adjusted(10, 10, -10, -10), "正在展示", left=False)

    @staticmethod
    def _draw_badge(painter, bounds, text, left):
        painter.save()
        painter.setFont(QFont("Microsoft YaHei", 9, QFont.DemiBold if not left else QFont.Medium))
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
        self.items = []
        for item in DEMO_SHOWCASE_ITEMS:
            item = dict(item)
            item["output_image"] = _create_demo_artwork(item["id"])
            item["input_image"] = _create_demo_artwork(item["id"], True) if item["mode"] == "edit" else QPixmap()
            self.items.append(item)
        self.active_item = self.items[0]
        self.model_filter = "all"
        self.setStyleSheet("QWidget#demoShowcase { background: #f4f5f8; color: #14151a; }")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        content = QWidget(self.scroll)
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
                background: rgba(255,255,255,0.82);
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
        setFont(title, 14, QFont.DemiBold)
        subtitle = QLabel("点击下方精选作品卡片可预览详细信息。", header)
        subtitle.setStyleSheet("color: #64748b;")
        setFont(subtitle, 9)
        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)
        brand.addLayout(title_layout, 1)
        layout.addLayout(brand, 1)

        model_filter = QFrame(header)
        model_filter.setStyleSheet("QFrame { background: rgba(0,0,0,0.045); border: 1px solid rgba(0,0,0,0.06); border-radius: 12px; }")
        model_filter_layout = QHBoxLayout(model_filter)
        model_filter_layout.setContentsMargins(3, 3, 3, 3)
        model_filter_layout.setSpacing(2)
        self._model_buttons = {}
        self._model_group = QButtonGroup(self)
        self._model_group.setExclusive(True)
        for value, text, dot_color in (("all", "全部模型", None), ("qwen", "精细编辑", "#8b5cf6"), ("flux", "通用编辑", "#14b8a6")):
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
                background: rgba(255,255,255,0.82);
                border: 1px solid rgba(15,23,42,0.08);
                border-radius: 20px;
            }
            QLabel { background: transparent; border: none; }
        """)
        self.hero.setObjectName("demoHero")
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
        self.mode_badge = QLabel(details)
        badges.addWidget(self.model_badge)
        badges.addWidget(self.mode_badge)
        badges.addStretch(1)
        details_layout.addLayout(badges)

        self.hero_title = QLabel(details)
        self.hero_title.setWordWrap(True)
        setFont(self.hero_title, 16, QFont.DemiBold)
        details_layout.addWidget(self.hero_title)

        self.hero_subtitle = QLabel(details)
        self.hero_subtitle.setWordWrap(True)
        self.hero_subtitle.setStyleSheet("color: #525866;")
        setFont(self.hero_subtitle, 10)
        details_layout.addWidget(self.hero_subtitle)

        prompt_frame = QFrame(details)
        prompt_frame.setStyleSheet("QFrame { background: rgba(255,255,255,0.9); border: 1px solid rgba(15,23,42,0.08); border-radius: 14px; } QLabel { background: transparent; border: none; }")
        prompt_layout = QVBoxLayout(prompt_frame)
        prompt_layout.setContentsMargins(12, 10, 12, 11)
        prompt_layout.setSpacing(6)
        prompt_heading = QLabel("创意提示词 · PROMPT", prompt_frame)
        prompt_heading.setStyleSheet("color: #868c98;")
        setFont(prompt_heading, 9, QFont.DemiBold)
        prompt_layout.addWidget(prompt_heading)
        self.hero_prompt = QLabel(prompt_frame)
        self.hero_prompt.setWordWrap(True)
        self.hero_prompt.setTextInteractionFlags(Qt.TextSelectableByMouse)
        setFont(self.hero_prompt, 10)
        prompt_layout.addWidget(self.hero_prompt)
        details_layout.addWidget(prompt_frame)

        details_layout.addStretch(1)
        action_row = QHBoxLayout()
        self.counter = QLabel(details)
        self.counter.setStyleSheet("color: #868c98;")
        setFont(self.counter, 9)
        action_row.addWidget(self.counter)
        action_row.addStretch(1)
        self.sweep_button = QPushButton("自动对比", details)
        self.sweep_button.setCursor(Qt.PointingHandCursor)
        self.sweep_button.setStyleSheet("QPushButton { color: #475569; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 9px; padding: 6px 8px; } QPushButton:hover { background: #e0f2fe; border-color: #bae6fd; }")
        self.sweep_button.clicked.connect(self.hero_artwork.start_auto_sweep)
        action_row.addWidget(self.sweep_button)
        self.previous_button = QPushButton("‹", details)
        self.next_button = QPushButton("›", details)
        for button in (self.previous_button, self.next_button):
            button.setFixedSize(34, 34)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet("QPushButton { color: #334155; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; font-size: 20px; } QPushButton:hover { background: #eff6ff; border-color: #bfdbfe; }")
            action_row.addWidget(button)
        details_layout.addLayout(action_row)

        self.apply_button = QPushButton("应用到控制面板", details)
        self.apply_button.setCursor(Qt.PointingHandCursor)
        self.apply_button.setStyleSheet("QPushButton { color: white; background: #0067c0; border: none; border-radius: 10px; padding: 9px 12px; font-weight: 600; } QPushButton:hover { background: #005a9e; } QPushButton:pressed { background: #004b83; }")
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
        title = QLabel("精选作品陈列 · Curated Gallery", parent)
        setFont(title, 13, QFont.DemiBold)
        subtitle = QLabel("选择作品切换主舞台，查看生成效果与编辑前后对比", parent)
        subtitle.setStyleSheet("color: #64748b;")
        setFont(subtitle, 9)
        heading_labels.addWidget(title)
        heading_labels.addWidget(subtitle)
        heading.addLayout(heading_labels, 1)
        self.count_label = QLabel(parent)
        self.count_label.setStyleSheet("color: #525866; background: rgba(255,255,255,0.8); border: 1px solid rgba(15,23,42,0.08); border-radius: 10px; padding: 5px 9px;")
        setFont(self.count_label, 9)
        heading.addWidget(self.count_label)
        self.content_layout.addLayout(heading)

        self.gallery = QWidget(parent)
        self.gallery_grid = QGridLayout(self.gallery)
        self.gallery_grid.setContentsMargins(8, 8, 8, 8)
        self.gallery_grid.setHorizontalSpacing(20)
        self.gallery_grid.setVerticalSpacing(20)
        self.content_layout.addWidget(self.gallery)

    def _visible_items(self):
        return [
            item for item in self.items
            if (self.model_filter == "all" or item["model"] == self.model_filter)
        ]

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
        self.model_badge.setText(item["model_name"])
        self.model_badge.setStyleSheet(
            "color: %s; background: %s; border-radius: 10px; padding: 4px 9px;" %
            (("#6246ea", "rgba(98,70,234,0.10)") if item["model"] == "qwen" else ("#0d9488", "rgba(13,148,136,0.10)"))
        )
        self.mode_badge.setText(item["mode_label"].split(" · ")[0])
        self.mode_badge.setStyleSheet("color: #525866; background: rgba(0,0,0,0.045); border: 1px solid rgba(0,0,0,0.06); border-radius: 10px; padding: 4px 9px;")
        self.hero_title.setText(item["title"])
        self.hero_subtitle.setText(item["subtitle"])
        self.hero_prompt.setText(item["prompt"])
        self.sweep_button.setVisible(not item["input_image"].isNull())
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

    def apply_demo_example(self, prompt: str, reference_path: str):
        self.parameter_settings_card.apply_example(
            prompt,
            [reference_path] if reference_path else [],
            bool(reference_path),
        )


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

        bottom_layout = QHBoxLayout()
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

        normal_layout.addLayout(bottom_layout)

        self.demo_widget = DemoShowcaseWidget(self.view_stack)
        self.demo_widget.apply_requested.connect(self.demo_apply_requested)
        self.view_stack.addWidget(normal_preview)
        self.view_stack.addWidget(self.demo_widget)
        main_layout.addWidget(self.view_stack, 1)

        self.files_preview_info = {}
        self.media_type = "image"

        global_event_bus.imageEdit_InputFileUpdate.connect(self.update_init_preview)
        global_event_bus.imageEdit_TaskFinished.connect(self.update_preview)
        global_event_bus.imageEdit_PreviewFile.connect(self._on_preview_file)
        global_event_bus.imageEdit_ImageNavigationInit.connect(self._on_navigation_init)
        global_event_bus.imageEdit_PreviewMode.connect(self._update_preview_mode)

    def set_demo_visible(self, visible: bool):
        self.view_stack.setCurrentWidget(self.demo_widget if visible else self.view_stack.widget(0))
        self.demo_visibility_changed.emit(visible)
        if visible:
            QTimer.singleShot(0, self.demo_widget._refresh_geometry)
            QTimer.singleShot(1, self.demo_widget._refresh_geometry)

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
        error_msg = image_edit_params.validate()
        if not cfg.get(cfg.localImageEditEnabled):
            error_msg = self.tr("请在设置页面打开 '图像编辑' 能力开关")
        if error_msg:
            MessageBox(title=self.tr("提醒"), content=error_msg, parent=self.window()).exec()
            return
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

        global_event_bus.imageEdit_ImageNavigationInit.emit()
        self.is_batch_task = False

        task_instance = ImageEditWork(image_edit_params)
        func, args, kwargs = task_instance.to_worker()

        backend_type, gpu_name = global_backend_info_cache.get(key="backend_info")
        image_edit_task_status_model.start_batch(total=1, backend_type=backend_type, gpu_name=gpu_name)
        image_edit_task_status_model.start_step(name=self.tr("准备任务"))

        image_edit_active_futures.clear()

        def submit_task(func, args, kwargs, input_path):
            retry_callback = lambda f=func, a=args, k=kwargs, p=input_path: submit_task(f, a, k, p)
            future = global_task_manager.submit(func, *args, **kwargs)
            image_edit_active_futures.append(future)
            future.finished.connect(lambda result, path=input_path: self._task_finished(path, result))
            future.failed.connect(
                lambda error, path=input_path, retry=retry_callback: image_edit_task_status_model.report_failure(path, error, retry)
            )
            future.cancelled.connect(
                lambda path=input_path, retry=retry_callback: image_edit_task_status_model.report_failure(path, "任务被取消", retry)
            )
            future.progress.connect(lambda value, msg, path=input_path: self._task_progress(path, value, msg))

        submit_task(func, args, kwargs, input_path)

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
        right_content.demo_apply_requested.connect(
            lambda item: self._apply_demo_example(
                item, control_panel_widget, right_content
            )
        )
        view_layout.addWidget(right_content, 7)

        main_layout.addLayout(view_layout)

    @staticmethod
    def _apply_demo_example(item, control_panel_widget, preview_widget):
        reference_path = ""
        if not item["input_image"].isNull():
            try:
                cache_path = cfg.get(cfg.cachePath)
                if not cache_path:
                    raise OSError("The application cache directory is not configured.")
                reference_directory = Path(cache_path) / "image_edit_demo"
                reference_directory.mkdir(parents=True, exist_ok=True)
                reference_path = str(reference_directory / (uuid.uuid4().hex + ".png"))
                if not item["input_image"].save(reference_path, "PNG"):
                    raise OSError("Unable to encode the demo reference image as PNG.")
            except OSError as exc:
                logger.exception("Unable to save reference image for demo case %s", item["title"])
                QMessageBox.warning(
                    preview_widget,
                    preview_widget.tr("无法应用示例"),
                    preview_widget.tr("无法保存示例参考图：{0}").format(exc),
                )
                return

        control_panel_widget.apply_demo_example(item["prompt"], reference_path)
        preview_widget.set_demo_visible(False)
