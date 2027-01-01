from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPoint, QPointF, QPropertyAnimation, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetrics, QGuiApplication, QHelpEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QAbstractItemView, QApplication, QGraphicsDropShadowEffect, QLabel, QToolTip, QWidget


TOOLTIP_BG = QColor(255, 255, 255, int(round(255 * 0.88)))
TOOLTIP_BEAK_BG = QColor(255, 255, 255, int(round(255 * 0.95)))
TOOLTIP_BORDER = QColor(0, 0, 0, int(round(255 * 0.08)))
TOOLTIP_TEXT_COLOR = QColor("#242424")
TOOLTIP_INSET_HIGHLIGHT = QColor(255, 255, 255, int(round(255 * 0.7)))
TOOLTIP_SHADOW_COLOR = QColor(0, 0, 0, int(round(255 * 0.08)))

TOOLTIP_BORDER_WIDTH = 1
TOOLTIP_RADIUS = 6.0
TOOLTIP_PADDING_H = 10
TOOLTIP_PADDING_V = 6
TOOLTIP_FONT_SIZE = 12
TOOLTIP_LINE_HEIGHT = int(round(TOOLTIP_FONT_SIZE * 1.4))
TOOLTIP_MAX_WIDTH = 520
TOOLTIP_GAP = 10
TOOLTIP_SHOW_DELAY = 250
TOOLTIP_BEAK = 5.0
TOOLTIP_SHADOW_MARGIN = 28
TOOLTIP_SHADOW_BLUR = 24
TOOLTIP_SHADOW_OFFSET_Y = 8
TOOLTIP_CURSOR_CLEARANCE = 4
TOOLTIP_POINT_GAP = TOOLTIP_SHADOW_MARGIN + TOOLTIP_CURSOR_CLEARANCE
TOOLTIP_FONT_FAMILIES = [
    "Segoe UI Variable",
    "Segoe UI",
    "Microsoft YaHei",
    "PingFang SC",
]
TOOLTIP_ARROW_MARGIN = 12.0


class _ToolTipCard(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.body_rect = QRectF()
        self.direction = "top"
        self.arrow_pos = 0.0

    def paintEvent(self, event):
        if self.body_rect.isEmpty():
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        body = self.body_rect
        body_path = QPainterPath()
        body_path.addRoundedRect(
            body.adjusted(0.5, 0.5, -0.5, -0.5),
            TOOLTIP_RADIUS,
            TOOLTIP_RADIUS,
        )
        beak_path = self._beak_path(body)
        union_path = body_path.united(beak_path) if not beak_path.isEmpty() else body_path

        # 半透明亚克力背景
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(TOOLTIP_BG)
        painter.drawPath(body_path)
        if not beak_path.isEmpty():
            painter.setBrush(TOOLTIP_BEAK_BG)
            painter.drawPath(beak_path)

        # 外描边
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(TOOLTIP_BORDER, TOOLTIP_BORDER_WIDTH))
        painter.drawPath(union_path)

        # 顶部内高光：inset 0 1px 0 rgba(255, 255, 255, 0.7)
        painter.save()
        painter.setClipRect(
            QRectF(body.left(), body.top(), body.width(), TOOLTIP_RADIUS + 2)
        )
        highlight_path = QPainterPath()
        inset = TOOLTIP_BORDER_WIDTH + 0.4
        highlight_path.addRoundedRect(
            body.adjusted(inset, inset, -inset, -inset),
            max(TOOLTIP_RADIUS - inset, 0.0),
            max(TOOLTIP_RADIUS - inset, 0.0),
        )
        painter.setPen(QPen(TOOLTIP_INSET_HIGHLIGHT, 1))
        painter.drawPath(highlight_path)
        painter.restore()
        painter.end()

    def _beak_path(self, body: QRectF) -> QPainterPath:
        path = QPainterPath()
        if self.direction == "top":
            tip = QPointF(self.arrow_pos, body.bottom() + TOOLTIP_BEAK)
            left = QPointF(self.arrow_pos - TOOLTIP_BEAK, body.bottom() - 0.8)
            right = QPointF(self.arrow_pos + TOOLTIP_BEAK, body.bottom() - 0.8)
        elif self.direction == "bottom":
            tip = QPointF(self.arrow_pos, body.top() - TOOLTIP_BEAK)
            left = QPointF(self.arrow_pos - TOOLTIP_BEAK, body.top() + 0.8)
            right = QPointF(self.arrow_pos + TOOLTIP_BEAK, body.top() + 0.8)
        elif self.direction == "left":
            tip = QPointF(body.right() + TOOLTIP_BEAK, self.arrow_pos)
            left = QPointF(body.right() - 0.8, self.arrow_pos - TOOLTIP_BEAK)
            right = QPointF(body.right() - 0.8, self.arrow_pos + TOOLTIP_BEAK)
        else:
            tip = QPointF(body.left() - TOOLTIP_BEAK, self.arrow_pos)
            left = QPointF(body.left() + 0.8, self.arrow_pos - TOOLTIP_BEAK)
            right = QPointF(body.left() + 0.8, self.arrow_pos + TOOLTIP_BEAK)
        path.moveTo(tip)
        path.lineTo(left)
        path.lineTo(right)
        path.closeSubpath()
        return path


class FluentToolTip(QWidget):
    def __init__(self, text: str = "", parent=None):
        super().__init__(parent=parent)
        self._text = ""
        self._duration = 1000
        self._direction = "top"
        self._body_w = 0
        self._body_h = 0
        self._arrow_local = 0.0

        flags = (
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        if hasattr(Qt.WindowType, "WindowTransparentForInput"):
            flags |= Qt.WindowType.WindowTransparentForInput
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._card = _ToolTipCard(self)
        self._card.setGeometry(0, 0, 1, 1)

        self._shadow = QGraphicsDropShadowEffect(self._card)
        self._shadow.setBlurRadius(TOOLTIP_SHADOW_BLUR)
        self._shadow.setOffset(0, TOOLTIP_SHADOW_OFFSET_Y)
        self._shadow.setColor(TOOLTIP_SHADOW_COLOR)
        self._card.setGraphicsEffect(self._shadow)

        self._font = QFont()
        self._font.setFamilies(TOOLTIP_FONT_FAMILIES)
        self._font.setPixelSize(TOOLTIP_FONT_SIZE)
        self._font.setWeight(QFont.Weight.Normal)

        self.label = QLabel(self._card)
        self.label.setFont(self._font)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setStyleSheet("color: #242424; background: transparent;")
        self.label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self.opacityAni = QPropertyAnimation(self, b"windowOpacity", self)
        self.opacityAni.setDuration(150)
        self.opacityAni.setEasingCurve(QEasingCurve.Type.OutCubic)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.hide)

        if text:
            self.setText(text)

    def text(self) -> str:
        return self._text

    def setText(self, text: str):
        text = "" if text is None else str(text)
        if text == self._text and self._body_w > 0:
            return
        self._text = text
        self._relayout()

    def duration(self) -> int:
        return self._duration

    def setDuration(self, duration: int):
        self._duration = int(duration)

    def _relayout(self):
        text = self._text or " "
        self.label.setWordWrap(False)
        self.label.setMinimumSize(0, 0)
        self.label.setMaximumSize(16777215, 16777215)
        self.label.setText(text)

        fm = QFontMetrics(self._font)
        lines = text.split("\n") if text else [""]
        max_line_w = max((fm.horizontalAdvance(line) for line in lines), default=0)

        if max_line_w > TOOLTIP_MAX_WIDTH:
            self.label.setWordWrap(True)
            self.label.setFixedWidth(TOOLTIP_MAX_WIDTH)
            text_w = TOOLTIP_MAX_WIDTH
            text_h = self.label.heightForWidth(TOOLTIP_MAX_WIDTH)
            if text_h <= 0:
                text_h = fm.boundingRect(QRect(0, 0, TOOLTIP_MAX_WIDTH, 0), Qt.TextFlag.TextWordWrap, text).height()
            text_h = max(text_h, TOOLTIP_LINE_HEIGHT)
        else:
            self.label.adjustSize()
            text_w = max(self.label.width(), 1)
            text_h = max(self.label.height(), TOOLTIP_LINE_HEIGHT * len(lines))

        self.label.setFixedSize(text_w, text_h)

        self._body_w = (text_w + 2 * TOOLTIP_PADDING_H + 2 * TOOLTIP_BORDER_WIDTH)
        self._body_h = (text_h + 2 * TOOLTIP_PADDING_V + 2 * TOOLTIP_BORDER_WIDTH)

        m = TOOLTIP_SHADOW_MARGIN
        total_w = self._body_w + 2 * m
        total_h = self._body_h + 2 * m
        self.resize(total_w, total_h)
        self._card.setGeometry(0, 0, total_w, total_h)
        self.label.move(
            m + TOOLTIP_BORDER_WIDTH + TOOLTIP_PADDING_H,
            m + TOOLTIP_BORDER_WIDTH + TOOLTIP_PADDING_V,
        )
        self._card.body_rect = QRectF(m, m, self._body_w, self._body_h)
        self._update_card_arrow()
        self._card.update()

    def _update_card_arrow(self):
        self._card.direction = self._direction
        self._card.arrow_pos = TOOLTIP_SHADOW_MARGIN + self._arrow_local

    def showEvent(self, e):
        self.opacityAni.stop()
        self.setWindowOpacity(0.0)
        self.opacityAni.setStartValue(0.0)
        self.opacityAni.setEndValue(1.0)
        self.opacityAni.start()
        self.timer.stop()
        if self._duration > 0:
            self.timer.start(self._duration + self.opacityAni.duration())
        super().showEvent(e)

    def hideEvent(self, e):
        self.timer.stop()
        self.opacityAni.stop()
        super().hideEvent(e)

    @staticmethod
    def _direction_from_position(position) -> str:
        name = getattr(position, "name", "")
        if not name and isinstance(position, str):
            name = position
        name = str(name).upper()
        if name in ("BOTTOM", "BOTTOM_LEFT", "BOTTOM_RIGHT"):
            return "bottom"
        if name == "LEFT":
            return "left"
        if name == "RIGHT":
            return "right"
        return "top"

    def _clamp_body_pos(self, body_x, body_y, avail: QRect, margin: int):
        min_x = avail.left() + margin
        max_x = max(min_x, avail.right() - margin - self._body_w + 1)
        min_y = avail.top() + margin
        max_y = max(min_y, avail.bottom() - margin - self._body_h + 1)
        return max(min_x, min(body_x, max_x)), max(min_y, min(body_y, max_y))

    def _apply_position(self, body_x, body_y, direction, anchor_x, anchor_y):
        self._direction = direction
        if direction in ("top", "bottom"):
            arrow = anchor_x - body_x
            max_arrow = max(TOOLTIP_ARROW_MARGIN, self._body_w - TOOLTIP_ARROW_MARGIN)
            self._arrow_local = max(
                TOOLTIP_ARROW_MARGIN, min(float(arrow), max_arrow)
            )
        else:
            arrow = anchor_y - body_y
            max_arrow = max(TOOLTIP_ARROW_MARGIN, self._body_h - TOOLTIP_ARROW_MARGIN)
            self._arrow_local = max(
                TOOLTIP_ARROW_MARGIN, min(float(arrow), max_arrow)
            )
        m = TOOLTIP_SHADOW_MARGIN
        self.move(int(round(body_x - m)), int(round(body_y - m)))
        self._update_card_arrow()

    def _keep_away_from_cursor(self, body_x, body_y, direction):
        cursor = QCursor.pos()
        clearance = TOOLTIP_CURSOR_CLEARANCE
        shadow = TOOLTIP_SHADOW_MARGIN
        if direction == "top":
            max_bottom = cursor.y() - clearance - shadow
            if body_y + self._body_h > max_bottom:
                body_y = max_bottom - self._body_h
        elif direction == "bottom":
            min_top = cursor.y() + clearance + shadow
            if body_y < min_top:
                body_y = min_top
        elif direction == "left":
            max_right = cursor.x() - clearance - shadow
            if body_x + self._body_w > max_right:
                body_x = max_right - self._body_w
        else:
            min_left = cursor.x() + clearance + shadow
            if body_x < min_left:
                body_x = min_left
        return body_x, body_y

    def _place_relative_to_rect(self, rect: QRect, direction: str = "top"):
        cx = rect.center().x()
        cy = rect.center().y()
        screen = QGuiApplication.screenAt(QPoint(cx, cy)) or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
        margin = 4
        body_w, body_h = self._body_w, self._body_h

        def body_pos(dir_name: str):
            if dir_name == "top":
                return cx - body_w // 2, rect.top() - TOOLTIP_GAP - body_h
            if dir_name == "bottom":
                return cx - body_w // 2, rect.bottom() + 1 + TOOLTIP_GAP
            if dir_name == "left":
                return rect.left() - TOOLTIP_GAP - body_w, cy - body_h // 2
            return rect.right() + 1 + TOOLTIP_GAP, cy - body_h // 2

        def fits(x, y):
            return (
                x >= avail.left() + margin
                and x + body_w <= avail.right() - margin + 1
                and y >= avail.top() + margin
                and y + body_h <= avail.bottom() - margin + 1
            )

        body_x, body_y = body_pos(direction)
        if not fits(body_x, body_y):
            opposite = {
                "top": "bottom",
                "bottom": "top",
                "left": "right",
                "right": "left",
            }[direction]
            alt_x, alt_y = body_pos(opposite)
            if fits(alt_x, alt_y):
                direction = opposite
                body_x, body_y = alt_x, alt_y

        body_x, body_y = self._clamp_body_pos(body_x, body_y, avail, margin)
        self._apply_position(body_x, body_y, direction, cx, cy)

    def adjustPosForRect(self, rect: QRect, position="TOP"):
        if rect is None or rect.isEmpty():
            self.adjustPosForPoint(QCursor.pos())
            return
        self._place_relative_to_rect(rect, self._direction_from_position(position))

    def adjustPos(self, widget, position=None, *args):
        if isinstance(position, QRect):
            # ItemViewToolTipDelegate: adjustPos(view, itemRect, tooltipType)
            item_rect = position
            if isinstance(widget, QWidget) and item_rect.isValid():
                view = widget
                viewport = view.viewport() if isinstance(view, QAbstractItemView) else None
                if viewport is not None:
                    top_left = viewport.mapToGlobal(item_rect.topLeft())
                else:
                    top_left = view.mapToGlobal(item_rect.topLeft())
                self._place_relative_to_rect(QRect(top_left, item_rect.size()), "top")
            else:
                self.adjustPosForPoint(QCursor.pos())
            return
        if widget is None or not isinstance(widget, QWidget) or not widget.isWidgetType():
            return
        direction = self._direction_from_position(position)
        top_left = widget.mapToGlobal(QPoint(0, 0))
        self._place_relative_to_rect(QRect(top_left, widget.size()), direction)

    def adjustPosForPoint(self, point: QPoint):
        body_w, body_h = self._body_w, self._body_h
        screen = QGuiApplication.screenAt(point) or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
        margin = 4
        space_above = point.y() - avail.top() - margin
        space_below = avail.bottom() - point.y() - margin
        if (space_above >= body_h + TOOLTIP_POINT_GAP + TOOLTIP_BEAK or space_above >= space_below):
            direction = "top"
            body_y = point.y() - TOOLTIP_POINT_GAP - body_h
        else:
            direction = "bottom"
            body_y = point.y() + TOOLTIP_POINT_GAP
        body_x = point.x() - body_w // 2
        body_x, body_y = self._keep_away_from_cursor(body_x, body_y, direction)
        body_x, body_y = self._clamp_body_pos(body_x, body_y, avail, margin)
        self._apply_position(body_x, body_y, direction, point.x(), point.y())


def _cursor_inside_widget(widget) -> bool:
    try:
        if widget is None or not widget.isVisible():
            return False
        return widget.rect().contains(widget.mapFromGlobal(QCursor.pos()))
    except RuntimeError:
        return False


class FluentToolTipManager(QObject):
    def __init__(self, app: QApplication):
        super().__init__(app)
        self._app = app
        self._tooltip: FluentToolTip | None = None
        self._target = None
        self._hover_widget = None
        self._hover_owner = None
        self._hover_text = ""
        self._hover_anchor = None
        self._shown_owner = None
        self._shown_text = ""
        self._shown_anchor = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._show_pending)
        app.installEventFilter(self)

    def _tooltip_widget(self) -> FluentToolTip:
        if self._tooltip is None:
            self._tooltip = FluentToolTip("", None)
        return self._tooltip

    def _is_tooltip_object(self, obj) -> bool:
        if self._tooltip is None or not isinstance(obj, QWidget):
            return False
        try:
            return obj is self._tooltip or self._tooltip.isAncestorOf(obj)
        except RuntimeError:
            return False

    @staticmethod
    def _is_managed_widget(obj) -> bool:
        if not isinstance(obj, QWidget):
            return False
        widget = obj
        while isinstance(widget, QWidget):
            try:
                if widget.property("_fluent_tooltip_managed"):
                    return True
            except RuntimeError:
                return False
            if widget.isWindow():
                break
            widget = widget.parentWidget()
        return False

    @staticmethod
    def _item_view_for(obj):
        if not isinstance(obj, QWidget):
            return None, None
        if isinstance(obj, QAbstractItemView):
            return obj, obj.viewport()
        parent = obj.parentWidget()
        if isinstance(parent, QAbstractItemView):
            return parent, parent.viewport()
        return None, None

    def _item_view_info(self, obj, event=None):
        view, viewport = self._item_view_for(obj)
        if view is None or viewport is None:
            return "", None
        if isinstance(event, QHelpEvent):
            pos = event.pos() if obj is viewport else viewport.mapFrom(view, event.pos())
        elif event is not None and hasattr(event, "position"):
            p = event.position().toPoint()
            pos = p if obj is viewport else viewport.mapFrom(view, p)
        else:
            pos = viewport.mapFromGlobal(QCursor.pos())
        index = view.indexAt(pos)
        if not index.isValid():
            return "", None
        text = index.data(Qt.ItemDataRole.ToolTipRole)
        if not text:
            return "", None
        item_rect = view.visualRect(index)
        if not item_rect.isValid() or item_rect.isEmpty():
            return str(text), None
        top_left = viewport.mapToGlobal(item_rect.topLeft())
        return str(text), QRect(top_left, item_rect.size())

    def _resolve_tooltip(self, obj, event=None):
        if not isinstance(obj, QWidget):
            return "", None, None
        item_text, item_rect = self._item_view_info(obj, event)
        if item_text:
            return item_text, obj, item_rect
        # 支持子控件继承父控件上的 tooltip（与常见桌面端行为一致）
        widget = obj
        while isinstance(widget, QWidget):
            try:
                text = widget.toolTip()
            except RuntimeError:
                return "", None, None
            if text:
                return str(text), widget, None
            if widget.isWindow():
                break
            widget = widget.parentWidget()
        return "", None, None

    def eventFilter(self, obj, event):
        etype = event.type()

        if etype == QEvent.Type.ToolTip:
            if (
                not isinstance(obj, QWidget)
                or self._is_tooltip_object(obj)
                or self._is_managed_widget(obj)
            ):
                return False
            text, owner, anchor = self._resolve_tooltip(obj, event)
            if text:
                self._show_now(owner or obj, text, anchor)
                return True
            return False

        if etype == QEvent.Type.Enter:
            if (
                not isinstance(obj, QWidget)
                or self._is_tooltip_object(obj)
                or self._is_managed_widget(obj)
            ):
                return False
            text, owner, anchor = self._resolve_tooltip(obj, event)
            if text:
                self._schedule(obj, owner or obj, text, anchor)
            else:
                self._maybe_hide_when_cursor_left()
            return False

        if etype == QEvent.Type.MouseMove:
            if not isinstance(obj, QWidget) or self._is_tooltip_object(obj):
                return False
            view, _ = self._item_view_for(obj)
            if view is None or self._is_managed_widget(obj):
                return False
            text, owner, anchor = self._resolve_tooltip(obj, event)
            if not text:
                self._hide_tooltip()
                return False
            owner = owner or obj
            if self._tooltip is not None and self._tooltip.isVisible():
                if (
                    self._shown_owner is owner
                    and self._shown_text == text
                    and self._shown_anchor == anchor
                ):
                    return False
                self._hide_tooltip()
            self._schedule(obj, owner, text, anchor)
            return False

        if etype == QEvent.Type.Leave:
            if self._is_tooltip_object(obj):
                return False
            if isinstance(obj, QWidget) and self._is_managed_widget(obj):
                return False
            owner = self._hover_owner or self._shown_owner
            if owner is not None:
                if not _cursor_inside_widget(owner):
                    self._hide_tooltip()
            else:
                self._cancel_pending()
            return False

        if etype in (QEvent.Type.Hide, QEvent.Type.Destroy):
            if obj is self._hover_owner or obj is self._shown_owner or obj is self._hover_widget:
                self._hide_tooltip()
            return False

        if etype in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.Wheel,
            QEvent.Type.KeyPress,
            QEvent.Type.ApplicationDeactivate,
        ):
            self._hide_tooltip()
        return False

    def _maybe_hide_when_cursor_left(self):
        owner = self._hover_owner or self._shown_owner
        if owner is not None and not _cursor_inside_widget(owner):
            self._hide_tooltip()
        elif owner is None:
            self._cancel_pending()

    def _cancel_pending(self):
        self._timer.stop()
        self._hover_widget = None
        self._hover_owner = None
        self._hover_text = ""
        self._hover_anchor = None

    def _schedule(self, widget, owner, text: str, anchor=None):
        if self._tooltip is not None and self._tooltip.isVisible():
            if (
                self._shown_owner is owner
                and self._shown_text == text
                and self._shown_anchor == anchor
            ):
                return
            self._hide_tooltip()
        if (
            self._timer.isActive()
            and self._hover_owner is owner
            and self._hover_text == text
            and self._hover_anchor == anchor
        ):
            self._hover_widget = widget
            return
        self._hover_widget = widget
        self._hover_owner = owner
        self._hover_text = text
        self._hover_anchor = anchor
        self._timer.start(TOOLTIP_SHOW_DELAY)

    def _show_pending(self):
        self._timer.stop()
        owner = self._hover_owner
        text = self._hover_text
        anchor = self._hover_anchor
        if owner is None or not text:
            return
        if not _cursor_inside_widget(owner):
            self._hide_tooltip()
            return
        try:
            if not owner.isEnabled():
                return
        except RuntimeError:
            return
        view, _ = self._item_view_for(self._hover_widget)
        if view is not None:
            fresh, fresh_anchor = self._item_view_info(self._hover_widget)
            if not fresh:
                self._hide_tooltip()
                return
            if fresh != text or fresh_anchor != anchor:
                self._schedule(self._hover_widget, owner, fresh, fresh_anchor)
                return
            text = fresh
            anchor = fresh_anchor
        self._show_tooltip(owner, text, anchor)

    def _show_now(self, owner, text: str, anchor=None):
        if (
            self._tooltip is not None
            and self._tooltip.isVisible()
            and self._shown_owner is owner
            and self._shown_text == text
            and self._shown_anchor == anchor
        ):
            return
        self._timer.stop()
        self._show_tooltip(owner, text, anchor)

    def _show_tooltip(self, owner, text: str, anchor=None):
        tooltip = self._tooltip_widget()
        if (
            tooltip.isVisible()
            and self._shown_owner is owner
            and self._shown_text == text
            and self._shown_anchor == anchor
        ):
            return
        QToolTip.hideText()
        tooltip.setDuration(-1)
        tooltip.setText(text)
        if anchor is not None and anchor.isValid() and not anchor.isEmpty():
            tooltip.adjustPosForRect(anchor, "TOP")
        elif isinstance(owner, QWidget):
            tooltip.adjustPos(owner, "TOP")
        else:
            tooltip.adjustPosForPoint(QCursor.pos())
        tooltip.show()
        self._target = owner
        self._shown_owner = owner
        self._shown_text = text
        self._shown_anchor = anchor

    def _hide_tooltip(self):
        self._cancel_pending()
        self._shown_owner = None
        self._shown_text = ""
        self._shown_anchor = None
        self._target = None
        if self._tooltip is not None:
            try:
                if self._tooltip.isVisible():
                    self._tooltip.hide()
            except RuntimeError:
                self._tooltip = None


_manager_instance: FluentToolTipManager | None = None


def _patch_qfluentwidgets_tooltips():
    try:
        from app.ui.library.qfluentwidgets.components.widgets import tool_tip as q_tool_tip
    except Exception:
        return

    q_tool_tip.ToolTip = FluentToolTip
    q_tool_tip.ItemViewToolTip = FluentToolTip

    def _patch_leave_guard(cls):
        if getattr(cls, "_fluent_tooltip_leave_patched", False):
            return
        original_event_filter = cls.eventFilter

        def _event_filter(self, obj, event):
            if event.type() == QEvent.Type.Leave:
                parent = self.parent()
                if isinstance(parent, QWidget):
                    try:
                        if parent.isVisible() and parent.rect().contains(
                            parent.mapFromGlobal(QCursor.pos())
                        ):
                            return False
                    except RuntimeError:
                        pass
            return original_event_filter(self, obj, event)

        cls.eventFilter = _event_filter
        cls._fluent_tooltip_leave_patched = True

    filter_cls = q_tool_tip.ToolTipFilter
    if not getattr(filter_cls, "_fluent_tooltip_patched", False):
        original_init = filter_cls.__init__

        def _patched_init(self, parent, showDelay=300, position=q_tool_tip.ToolTipPosition.TOP):
            try:
                showDelay = max(0, min(int(showDelay), TOOLTIP_SHOW_DELAY))
            except (TypeError, ValueError):
                showDelay = TOOLTIP_SHOW_DELAY
            original_init(self, parent, showDelay, position)
            try:
                if parent is not None:
                    parent.setProperty("_fluent_tooltip_managed", True)
            except Exception:
                pass

        filter_cls.__init__ = _patched_init
        filter_cls._fluent_tooltip_patched = True

    _patch_leave_guard(filter_cls)
    try:
        _patch_leave_guard(q_tool_tip.ItemViewToolTipDelegate)
    except Exception:
        pass

    try:
        from app.ui.library.qfluentwidgets.components.material import acrylic_tool_tip as q_acrylic
        q_acrylic.AcrylicToolTip = FluentToolTip
    except Exception:
        pass


def install_fluent_tooltips(app: QApplication) -> FluentToolTipManager:
    global _manager_instance
    _patch_qfluentwidgets_tooltips()
    if _manager_instance is None:
        _manager_instance = FluentToolTipManager(app)
    return _manager_instance
