"""Custom-painted widgets: comparison canvas, sparkline, stat cards, bar chart."""
from collections import deque

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from . import theme as T


def qimage(rgb):
    """Wrap a contiguous HxWx3 uint8 array (kept alive by the caller) as a QImage."""
    rgb = np.ascontiguousarray(rgb)
    img = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QtGui.QImage.Format_RGB888)
    img._keep = rgb  # keep the buffer alive as long as the image
    return img


def pill(p, x, y, text, color, align_right=False):
    f = p.font()
    f.setPointSizeF(8.5)
    f.setBold(True)
    p.setFont(f)
    fm = QtGui.QFontMetrics(f)
    w, h = fm.horizontalAdvance(text) + 18, fm.height() + 8
    if align_right:
        x -= w
    r = QtCore.QRectF(x, y, w, h)
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(QtGui.QColor(10, 12, 18, 200))
    p.drawRoundedRect(r, h / 2, h / 2)
    p.setBrush(QtGui.QColor(color))
    p.drawEllipse(QtCore.QPointF(x + 9, y + h / 2), 3, 3)
    p.setPen(QtGui.QColor(T.TEXT))
    p.drawText(r.adjusted(14, 0, 0, 0), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, text)


class CompareCanvas(QtWidgets.QWidget):
    """Shows two equally sized images as a draggable split, side by side, or one alone.
    Mouse wheel zooms around the cursor, drag pans, double-click fits."""

    zoomChanged = QtCore.pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 320)
        self.setMouseTracking(True)
        self.left = self.right = None
        self.left_label = self.right_label = ""
        self.mode = "split"
        self.split = 0.5
        self.fit = True
        self.zoom = 1.0
        self.center = QtCore.QPointF(0.5, 0.5)  # view centre in content coordinates (0..1)
        self._drag = None
        self.placeholder = "Choose a source on the left and press Play"

    # ---- data
    def set_images(self, left, right, left_label="", right_label=""):
        self.left = qimage(left) if left is not None else None
        self.right = qimage(right) if right is not None else None
        self.left_label, self.right_label = left_label, right_label
        self.update()

    def clear(self, text=None):
        self.left = self.right = None
        if text:
            self.placeholder = text
        self.update()

    def set_mode(self, mode):
        self.mode = mode
        self.update()

    def set_zoom(self, z):
        if z is None:
            self.fit = True
        else:
            self.fit = False
            self.zoom = max(0.1, min(z, 32.0))
        self.zoomChanged.emit(self.current_scale())
        self.update()

    # ---- geometry
    def _two_up(self):
        return self.mode in ("side", "heatmap") and self.left is not None

    def content_size(self):
        if self.right is None:
            return QtCore.QSizeF(1, 1)
        w, h = self.right.width(), self.right.height()
        return QtCore.QSizeF(2 * w + 12 if self._two_up() else w, h)

    def current_scale(self):
        cs = self.content_size()
        if self.fit:
            return min((self.width() - 24) / cs.width(), (self.height() - 24) / cs.height())
        return self.zoom

    def _origin(self, s):
        cs = self.content_size()
        if self.fit:
            return QtCore.QPointF((self.width() - cs.width() * s) / 2, (self.height() - cs.height() * s) / 2)
        return QtCore.QPointF(self.width() / 2 - self.center.x() * cs.width() * s,
                              self.height() / 2 - self.center.y() * cs.height() * s)

    def _split_x(self, s, o):
        return o.x() + self.split * self.right.width() * s

    # ---- painting
    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(T.CANVAS))
        if self.right is None:
            p.setPen(QtGui.QColor(T.MUTED))
            f = p.font()
            f.setPointSizeF(11)
            p.setFont(f)
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, self.placeholder)
            return
        s = self.current_scale()
        o = self._origin(s)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, s < 1.0)
        w, h = self.right.width() * s, self.right.height() * s
        if self._two_up():
            r1 = QtCore.QRectF(o.x(), o.y(), w, h)
            r2 = QtCore.QRectF(o.x() + w + 12 * s, o.y(), w, h)
            p.drawImage(r1, self.left)
            p.drawImage(r2, self.right)
            self._labels(p, r1, self.left_label, T.BASE)
            self._labels(p, r2, self.right_label, T.ACCENT)
        else:
            r = QtCore.QRectF(o.x(), o.y(), w, h)
            p.drawImage(r, self.right)
            if self.mode == "split" and self.left is not None:
                sx = self._split_x(s, o)
                p.save()
                p.setClipRect(QtCore.QRectF(r.left(), r.top(), max(0, sx - r.left()), r.height()))
                p.drawImage(r, self.left)
                p.restore()
                self._handle(p, sx, r)
                vis = r.intersected(QtCore.QRectF(self.rect()))
                pill(p, vis.left() + 12, vis.top() + 12, self.left_label.upper(), T.BASE)
                pill(p, vis.right() - 12, vis.top() + 12, self.right_label.upper(), T.ACCENT, align_right=True)
            else:
                self._labels(p, r, self.right_label, T.ACCENT)
        # zoom badge
        f = p.font()
        f.setPointSizeF(8.5)
        f.setBold(False)
        p.setFont(f)
        text = f"{s * 100:.0f}%  ·  wheel to zoom · drag to pan · double-click to fit"
        fm = QtGui.QFontMetrics(f)
        br = QtCore.QRectF(self.width() - fm.horizontalAdvance(text) - 34, self.height() - fm.height() - 18,
                           fm.horizontalAdvance(text) + 22, fm.height() + 8)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(10, 12, 18, 200))
        p.drawRoundedRect(br, br.height() / 2, br.height() / 2)
        p.setPen(QtGui.QColor(T.MUTED))
        p.drawText(br, QtCore.Qt.AlignCenter, text)

    def _labels(self, p, r, text, color):
        vis = r.intersected(QtCore.QRectF(self.rect()))
        if text and not vis.isEmpty():
            pill(p, vis.left() + 12, vis.top() + 12, text.upper(), color)

    def _handle(self, p, x, r):
        top, bot = max(r.top(), 0), min(r.bottom(), self.height())
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 230), 2))
        p.drawLine(QtCore.QPointF(x, top), QtCore.QPointF(x, bot))
        c = QtCore.QPointF(x, (top + bot) / 2)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(255, 255, 255))
        p.drawEllipse(c, 15, 15)
        p.setPen(QtGui.QPen(QtGui.QColor(T.BG), 2))
        for d in (-1, 1):
            p.drawLine(c + QtCore.QPointF(5 * d, -5), c + QtCore.QPointF(9 * d, 0))
            p.drawLine(c + QtCore.QPointF(9 * d, 0), c + QtCore.QPointF(5 * d, 5))

    # ---- interaction
    def _near_handle(self, pos):
        if self.mode != "split" or self.right is None or self.left is None:
            return False
        s = self.current_scale()
        return abs(pos.x() - self._split_x(s, self._origin(s))) < 18

    def mousePressEvent(self, e):
        if self.right is None:
            return
        if self._near_handle(e.pos()):
            self._drag = ("split", None)
        else:
            if self.fit:  # start panning from the fitted view
                self.zoom, self.fit = self.current_scale(), False
            self._drag = ("pan", (e.pos(), QtCore.QPointF(self.center)))
            self.setCursor(QtCore.Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.right is None:
            return
        if self._drag is None:
            self.setCursor(QtCore.Qt.SplitHCursor if self._near_handle(e.pos()) else QtCore.Qt.OpenHandCursor)
            return
        s = self.current_scale()
        if self._drag[0] == "split":
            o = self._origin(s)
            self.split = min(1.0, max(0.0, (e.pos().x() - o.x()) / (self.right.width() * s)))
        else:
            start, c0 = self._drag[1]
            cs = self.content_size()
            d = e.pos() - start
            self.center = QtCore.QPointF(c0.x() - d.x() / (cs.width() * s), c0.y() - d.y() / (cs.height() * s))
        self.update()

    def mouseReleaseEvent(self, _e):
        self._drag = None
        self.setCursor(QtCore.Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, _e):
        self.set_zoom(None)

    def wheelEvent(self, e):
        if self.right is None:
            return
        s = self.current_scale()
        o = self._origin(s)
        cs = self.content_size()
        pos = QtCore.QPointF(e.pos())
        # content point under the cursor stays fixed
        cx, cy = (pos.x() - o.x()) / (cs.width() * s), (pos.y() - o.y()) / (cs.height() * s)
        factor = 1.25 if e.angleDelta().y() > 0 else 0.8
        ns = max(0.1, min(s * factor, 32.0))
        self.fit, self.zoom = False, ns
        self.center = QtCore.QPointF(cx - (pos.x() - self.width() / 2) / (cs.width() * ns),
                                     cy - (pos.y() - self.height() / 2) / (cs.height() * ns))
        self.zoomChanged.emit(ns)
        self.update()


class Sparkline(QtWidgets.QWidget):
    def __init__(self, color, n=240, fmt="{:.1f}", parent=None):
        super().__init__(parent)
        self.color = QtGui.QColor(color)
        self.values = deque(maxlen=n)
        self.second = deque(maxlen=n)
        self.second_color = QtGui.QColor(T.BASE)
        self.fmt = fmt
        self.setMinimumHeight(56)

    def push(self, v, second=None):
        self.values.append(v)
        if second is not None:
            self.second.append(second)
        self.update()

    def reset(self):
        self.values.clear()
        self.second.clear()
        self.update()

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(1, 4, -1, -2)
        vals = [v for v in list(self.values) + list(self.second) if v is not None]
        if len(self.values) < 2 or not vals:
            p.setPen(QtGui.QColor(T.MUTED))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "waiting for data")
            return
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-6:
            lo, hi = lo - 1, hi + 1
        pad = (hi - lo) * 0.12
        lo, hi = lo - pad, hi + pad
        n = max(len(self.values), len(self.second), 2)  # fill the width, then scroll

        def path(series):
            pts = [QtCore.QPointF(r.left() + r.width() * (i + n - len(series)) / (n - 1),
                                  r.bottom() - (v - lo) / (hi - lo) * r.height())
                   for i, v in enumerate(series)]
            pp = QtGui.QPainterPath(pts[0])
            for q in pts[1:]:
                pp.lineTo(q)
            return pp, pts

        if len(self.second) >= 2:
            pp, _ = path(list(self.second))
            p.setPen(QtGui.QPen(self.second_color, 1.4))
            p.drawPath(pp)
        pp, pts = path(list(self.values))
        fill = QtGui.QPainterPath(pp)
        fill.lineTo(pts[-1].x(), r.bottom())
        fill.lineTo(pts[0].x(), r.bottom())
        g = QtGui.QLinearGradient(0, r.top(), 0, r.bottom())
        c = QtGui.QColor(self.color)
        c.setAlpha(90)
        g.setColorAt(0, c)
        c.setAlpha(0)
        g.setColorAt(1, c)
        p.fillPath(fill, g)
        p.setPen(QtGui.QPen(self.color, 2))
        p.drawPath(pp)
        p.setBrush(self.color)
        p.drawEllipse(pts[-1], 3, 3)


class StatCard(QtWidgets.QFrame):
    def __init__(self, title, color=T.TEXT, big=False, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        self.title = QtWidgets.QLabel(title.upper())
        self.title.setObjectName("cardTitle")
        self.value = QtWidgets.QLabel("—")
        self.value.setObjectName("bigValue" if big else "value")
        self.value.setStyleSheet(f"color: {color};")
        self.sub = QtWidgets.QLabel("")
        self.sub.setObjectName("muted")
        lay.addWidget(self.title)
        lay.addWidget(self.value)
        lay.addWidget(self.sub)

    def set(self, value, sub=None, color=None):
        self.value.setText(value)
        if sub is not None:
            self.sub.setText(sub)
        if color:
            self.value.setStyleSheet(f"color: {color};")


class BarChart(QtWidgets.QWidget):
    """Horizontal grouped bars: rows of (label, [(value, color, text)])."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []
        self.ref_line = None   # (value, label)
        self.setMinimumHeight(160)

    def set_rows(self, rows, ref_line=None):
        self.rows, self.ref_line = rows, ref_line
        per = max((len(b) for _, b in rows), default=1)
        self.setMinimumHeight(max(160, len(rows) * (per * 16 + 14) + 30))
        self.update()

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        if not self.rows:
            p.setPen(QtGui.QColor(T.MUTED))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "Run a test to see results")
            return
        label_w, right_pad = 150, 110
        values = [v for _, bars in self.rows for v, _, _ in bars] + ([self.ref_line[0]] if self.ref_line else [])
        vmin, vmax = min(0.0, min(values)), max(0.0, max(values))
        span = (vmax - vmin) or 1.0
        x0 = label_w
        avail = self.width() - label_w - right_pad
        zero = x0 + avail * (-vmin) / span
        y = 10
        f = p.font()
        f.setPointSizeF(9)
        p.setFont(f)
        for label, bars in self.rows:
            block = len(bars) * 16
            p.setPen(QtGui.QColor(T.TEXT))
            p.drawText(QtCore.QRectF(0, y, label_w - 12, block), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, label)
            for i, (v, color, text) in enumerate(bars):
                by = y + i * 16
                end = x0 + avail * (v - vmin) / span
                left, right = min(zero, end), max(zero, end)
                if right - left < 2:
                    right = left + 2
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(QtGui.QColor(color))
                p.drawRoundedRect(QtCore.QRectF(left, by + 2, right - left, 12), 3, 3)
                p.setPen(QtGui.QColor(T.MUTED))
                p.drawText(QtCore.QRectF(right + 6, by, self.width() - right - 6, 16),
                           QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, text)
            y += block + 14
        if vmin < 0:
            p.setPen(QtGui.QPen(QtGui.QColor(T.BORDER), 1))
            p.drawLine(QtCore.QPointF(zero, 4), QtCore.QPointF(zero, y - 10))
        if self.ref_line:
            v, text = self.ref_line
            x = x0 + avail * (v - vmin) / span
            p.setPen(QtGui.QPen(QtGui.QColor(T.GOOD), 1.2, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(x, 4), QtCore.QPointF(x, self.height() - 16))
            p.setPen(QtGui.QColor(T.GOOD))
            p.drawText(QtCore.QRectF(x - 80, self.height() - 16, 160, 16), QtCore.Qt.AlignCenter, text)


class Segmented(QtWidgets.QWidget):
    """A row of mutually exclusive toggle buttons."""
    changed = QtCore.pyqtSignal(str)

    def __init__(self, options, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QtWidgets.QButtonGroup(self)
        self.buttons = {}
        for i, (key, text) in enumerate(options):
            b = QtWidgets.QPushButton(text)
            b.setCheckable(True)
            b.setObjectName("seg")
            b.setProperty("pos", "first" if i == 0 else "last" if i == len(options) - 1 else "mid")
            b.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[key] = b
        self.set(options[0][0])

    def set(self, key):
        self.buttons[key].setChecked(True)

    def setEnabledKey(self, key, on):
        self.buttons[key].setEnabled(on)
