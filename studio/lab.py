"""Lab: speed stress test and quality sweep, with exportable results."""
import csv
import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from . import theme as T
from .engine import BICUBIC, LANCZOS, NEAREST, Engine, psnr, resize_plane, ssim
from .media import FrameReader
from .widgets import BarChart
from .worker import even

SPEED_HEIGHTS = [144, 240, 360, 480, 720, 1080]
SCENARIOS = [
    (144, 288, "144p → 288p", "2×"),
    (240, 480, "240p → 480p", "2×"),
    (360, 480, "360p → 480p", "1.33×"),
    (360, 720, "360p → 720p", "2×"),
    (480, 720, "480p → 720p", "1.5×"),
    (540, 1080, "540p → 1080p", "2×"),
    (720, 1080, "720p → 1080p", "1.5×"),
    (270, 1080, "270p → 1080p", "4×"),
]
METHODS = [("Nearest", NEAREST), ("Bicubic", BICUBIC), ("Lanczos", LANCZOS)]


def fsrcnn_y(engine, y, w, h):
    passes = 0
    while y.shape[1] < w or y.shape[0] < h:
        y = engine.upscale2x(y)
        passes += 1
    return resize_plane(y, w, h, LANCZOS), passes


class LabWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int, str)
    row = QtCore.pyqtSignal(dict)
    done = QtCore.pyqtSignal(str)

    def __init__(self, kind, source, parent=None):
        super().__init__(parent)
        self.kind, self.source = kind, source
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def _frames(self, count):
        src = self.source
        every = max(1, (src.frames or count) // count)
        reader = FrameReader(src, even(src.width), even(src.height), 0, every=every)
        frames = []
        try:
            while len(frames) < count:
                f = reader.read()
                if f is None:
                    break
                frames.append(np.array(f[0]))
        finally:
            reader.close()
        if not frames:
            raise RuntimeError("could not decode frames from the source")
        return frames

    def run(self):
        engine = None
        try:
            engine = Engine()
            if self.kind == "speed":
                self._speed(engine)
            else:
                self._quality(engine)
        except Exception as e:
            self.done.emit(f"error: {e}")
            return
        finally:
            if engine:
                engine.set_threads(0)
                engine.close()

    def _speed(self, engine):
        y_native = self._frames(1)[0]
        n = engine.num_procs
        thread_sets = sorted({1, max(1, n // 2), n})
        aspect = self.source.width / self.source.height
        cases = [(h, t) for h in SPEED_HEIGHTS for t in thread_sets]
        for i, (h, t) in enumerate(cases):
            if self._cancel:
                self.done.emit("cancelled")
                return
            w = even(h * aspect)
            self.progress.emit(i, len(cases), f"{w}x{h} → {2 * w}x{2 * h} on {t} thread(s)")
            y = resize_plane(y_native, w, h, BICUBIC)
            engine.set_threads(t)
            engine.upscale2x(y)                       # warm-up (allocates buffers)
            times = []
            start = time.perf_counter()
            while len(times) < 12 and (len(times) < 2 or time.perf_counter() - start < 1.0):
                t0 = time.perf_counter()
                engine.upscale2x(y)
                times.append(time.perf_counter() - t0)
                if time.perf_counter() - start > 4.0:  # very slow case: one or two runs are enough
                    break
            ms = float(np.median(times)) * 1000
            self.row.emit({"input": f"{w}x{h}", "output": f"{2 * w}x{2 * h}", "height": h, "threads": t,
                           "ms": ms, "fps": 1000 / ms, "mpx": (4 * w * h) / (ms * 1000), "runs": len(times)})
            engine.close()  # free the large buffers before the next size
        self.done.emit(f"speed test finished ({len(cases)} cases)")

    def _quality(self, engine):
        src = self.source
        scen = [s for s in SCENARIOS if s[1] <= src.height]
        if not scen:
            self.done.emit("error: this source is too small for the quality sweep (needs at least 288p)")
            return
        self.progress.emit(0, len(scen), "decoding frames ...")
        frames = self._frames(8)
        aspect = src.width / src.height
        for i, (ih, oh, label, factor) in enumerate(scen):
            if self._cancel:
                self.done.emit("cancelled")
                return
            ow, iw = even(oh * aspect), even(ih * aspect)
            self.progress.emit(i, len(scen), f"{label} on {len(frames)} frames")
            acc = {k: [] for k in ["Nearest", "Bicubic", "Lanczos", "FSRCNN"]}
            acc_s = {k: [] for k in acc}
            passes = 0
            for y in frames:
                gt = resize_plane(y, ow, oh, LANCZOS)
                low = resize_plane(gt, iw, ih, BICUBIC)
                outs = {name: resize_plane(low, ow, oh, m) for name, m in METHODS}
                outs["FSRCNN"], passes = fsrcnn_y(engine, low, ow, oh)
                for k, img in outs.items():
                    acc[k].append(psnr(img, gt))
                    acc_s[k].append(ssim(img, gt))
            r = {"scenario": f"{label} ({factor})", "input": f"{iw}x{ih}", "output": f"{ow}x{oh}", "passes": passes,
                 "frames": len(frames)}
            for k in acc:
                r[f"psnr_{k}"] = float(np.mean(acc[k]))
                r[f"ssim_{k}"] = float(np.mean(acc_s[k]))
            self.row.emit(r)
            engine.close()
        self.done.emit(f"quality sweep finished ({len(scen)} scenarios, {len(frames)} frames each)")


class LabCard(QtWidgets.QFrame):
    def __init__(self, title, desc, columns, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.columns = columns
        self.rows = []
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)
        head = QtWidgets.QHBoxLayout()
        tl = QtWidgets.QVBoxLayout()
        t = QtWidgets.QLabel(title)
        t.setStyleSheet("font-size: 13pt; font-weight: 700;")
        d = QtWidgets.QLabel(desc)
        d.setObjectName("muted")
        d.setWordWrap(True)
        tl.addWidget(t)
        tl.addWidget(d)
        head.addLayout(tl, 1)
        self.run_btn = QtWidgets.QPushButton("Run")
        self.run_btn.setObjectName("primary")
        self.copy_btn = QtWidgets.QPushButton("Copy Markdown")
        self.csv_btn = QtWidgets.QPushButton("Save CSV…")
        for b in (self.copy_btn, self.csv_btn):
            b.setEnabled(False)
        self.copy_btn.clicked.connect(self.copy_markdown)
        self.csv_btn.clicked.connect(self.save_csv)
        for b in (self.copy_btn, self.csv_btn, self.run_btn):
            head.addWidget(b, 0, QtCore.Qt.AlignTop)
        lay.addLayout(head)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumHeight(8)
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("muted")
        lay.addWidget(self.progress)
        lay.addWidget(self.status)
        body = QtWidgets.QHBoxLayout()
        self.table = QtWidgets.QTableWidget(0, len(columns))
        self.table.setHorizontalHeaderLabels([c[1] for c in columns])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(260)
        self.chart = BarChart()
        body.addWidget(self.table, 3)
        body.addWidget(self.chart, 2)
        lay.addLayout(body)

    def reset(self):
        self.rows = []
        self.table.setRowCount(0)
        self.chart.set_rows([])
        self.copy_btn.setEnabled(False)
        self.csv_btn.setEnabled(False)

    def add_row(self, r, cells):
        self.rows.append(r)
        i = self.table.rowCount()
        self.table.insertRow(i)
        for j, (text, color) in enumerate(cells):
            item = QtWidgets.QTableWidgetItem(text)
            if color:
                item.setForeground(QtGui.QColor(color))
            if j > 0:
                item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.table.setItem(i, j, item)
        self.copy_btn.setEnabled(True)
        self.csv_btn.setEnabled(True)

    def markdown(self):
        heads = [c[1] for c in self.columns]
        lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
        for i in range(self.table.rowCount()):
            lines.append("| " + " | ".join(self.table.item(i, j).text() for j in range(len(heads))) + " |")
        return "\n".join(lines)

    def copy_markdown(self):
        QtWidgets.QApplication.clipboard().setText(self.markdown())
        self.status.setText("Copied table as Markdown.")

    def save_csv(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save results", "results.csv", "CSV (*.csv)")
        if not path:
            return
        keys = list(self.rows[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
        self.status.setText(f"Saved {path}")


class LabPage(QtWidgets.QWidget):
    busyChanged = QtCore.pyqtSignal(bool)

    def __init__(self, get_source, parent=None):
        super().__init__(parent)
        self.get_source = get_source
        self.worker = None
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        inner.setObjectName("root")
        lay = QtWidgets.QVBoxLayout(inner)
        lay.setContentsMargins(24, 20, 24, 24)
        lay.setSpacing(18)
        self.src_lbl = QtWidgets.QLabel()
        self.src_lbl.setObjectName("chip")
        top = QtWidgets.QHBoxLayout()
        h = QtWidgets.QLabel("Lab")
        h.setStyleSheet("font-size: 18pt; font-weight: 700;")
        top.addWidget(h)
        top.addSpacing(12)
        top.addWidget(self.src_lbl)
        top.addStretch(1)
        lay.addLayout(top)

        self.speed = LabCard(
            "Speed stress test",
            "Times one FSRCNN 2× pass on a real frame at every input size from 144p to 1080p, on 1 thread, "
            "half and all cores. The dashed line marks 30 fps real time.",
            [("input", "Input"), ("output", "Output"), ("threads", "Threads"), ("ms", "ms / frame"),
             ("fps", "FPS"), ("mpx", "Mpx/s"), ("rt", "Real-time 30 fps")])
        self.quality = LabCard(
            "Quality sweep",
            "Downscales frames of the source to each input size, upscales back with every method and scores "
            "against the original (Y channel, 8 frames). Higher is better. Δ is FSRCNN minus the best classic method.",
            [("scenario", "Scenario"), ("Nearest", "Nearest"), ("Bicubic", "Bicubic"), ("Lanczos", "Lanczos"),
             ("FSRCNN", "FSRCNN"), ("delta", "Δ dB"), ("ssim", "SSIM bicubic → FSRCNN")])
        self.speed.run_btn.clicked.connect(lambda: self.start("speed"))
        self.quality.run_btn.clicked.connect(lambda: self.start("quality"))
        lay.addWidget(self.speed)
        lay.addWidget(self.quality)
        lay.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self._speed_rows = {}
        self._quality_rows = []

    def refresh_source(self):
        s = self.get_source()
        ok = s is not None and not s.live
        self.src_lbl.setText(f"Source: {s.label}" if s else "No source")
        for c in (self.speed, self.quality):
            c.run_btn.setEnabled(ok and self.worker is None)
        if s is not None and s.live:
            self.src_lbl.setText(f"Source: {s.label} — pick a video file to run tests")

    def start(self, kind):
        src = self.get_source()
        if src is None or src.live or self.worker is not None:
            return
        card = self.speed if kind == "speed" else self.quality
        card.reset()
        if kind == "speed":
            self._speed_rows = {}
        else:
            self._quality_rows = []
        self.worker = LabWorker(kind, src, self)
        self.worker.progress.connect(lambda i, n, t: (card.progress.setMaximum(n), card.progress.setValue(i),
                                                     card.status.setText(t)))
        self.worker.row.connect(self.on_speed_row if kind == "speed" else self.on_quality_row)
        self.worker.done.connect(lambda msg: self.finished(card, msg))
        for c in (self.speed, self.quality):
            c.run_btn.setEnabled(False)
        self.busyChanged.emit(True)
        self.worker.start()

    def finished(self, card, msg):
        card.progress.setValue(card.progress.maximum())
        card.status.setText(msg)
        self.worker.wait()
        self.worker = None
        self.busyChanged.emit(False)
        self.refresh_source()

    def on_speed_row(self, r):
        rt = r["fps"] >= 30
        r["rt"] = "yes" if rt else "no"
        self.speed.add_row(r, [(r["input"], None), (r["output"], None), (str(r["threads"]), None),
                               (f"{r['ms']:.1f}", None), (f"{r['fps']:.1f}", T.ACCENT), (f"{r['mpx']:.1f}", None),
                               ("✓ yes" if rt else "✗ no", T.GOOD if rt else T.BAD)])
        self._speed_rows.setdefault(r["input"], []).append(r)
        palette = [T.MUTED, T.ACCENT_2, T.ACCENT]
        rows = []
        for inp, rs in self._speed_rows.items():
            bars = [(x["fps"], palette[min(k, 2)], f"{x['fps']:.1f} fps · {x['threads']}T") for k, x in enumerate(rs)]
            rows.append((f"{inp} → 2×", bars))
        self.speed.chart.set_rows(rows, ref_line=(30.0, "30 fps"))

    def on_quality_row(self, r):
        best_classic = max(r["psnr_Bicubic"], r["psnr_Lanczos"])
        delta = r["psnr_FSRCNN"] - best_classic
        r["delta_db"] = delta
        cells = [(r["scenario"], None)]
        for k in ["Nearest", "Bicubic", "Lanczos"]:
            cells.append((f"{r['psnr_' + k]:.2f}", None))
        cells.append((f"{r['psnr_FSRCNN']:.2f}", T.ACCENT))
        cells.append((f"{delta:+.2f}", T.GOOD if delta > 0 else T.BAD))
        cells.append((f"{r['ssim_Bicubic']:.3f} → {r['ssim_FSRCNN']:.3f}", None))
        self.quality.add_row(r, cells)
        self._quality_rows.append(r)
        rows = [(x["scenario"].split(" (")[0],
                 [(x["delta_db"], T.GOOD if x["delta_db"] > 0 else T.BAD, f"{x['delta_db']:+.2f} dB")])
                for x in self._quality_rows]
        self.quality.chart.set_rows(rows, ref_line=None)

    def shutdown(self):
        if self.worker:
            self.worker.cancel()
            self.worker.wait(10000)
