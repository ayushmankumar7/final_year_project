"""FSRCNN Studio - real-time video super-resolution demo and test bench.

    python -m studio
"""
import sys
import threading
import time
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets

from . import theme as T
from .lab import LabPage
from .media import ROOT, Source, discover, have_ffmpeg, list_cameras, probe, probe_camera
from .widgets import CompareCanvas, Segmented, Sparkline, StatCard
from .worker import PipelineWorker, Settings, make_plan

INPUT_HEIGHTS = [None, 144, 240, 270, 288, 360, 480, 540, 720, 1080]
OUTPUT_HEIGHTS = [288, 360, 480, 540, 720, 1080, 1440, 2160]
SCENARIOS = [
    ("360p → 480p", 360, 480, "1.33×"),
    ("360p → 720p", 360, 720, "2×"),
    ("480p → 720p", 480, 720, "1.5×"),
    ("480p → 1080p", 480, 1080, "2.25×"),
    ("540p → 1080p", 540, 1080, "2×"),
    ("720p → 1080p", 720, 1080, "1.5×"),
    ("CCTV QCIF → CIF", 144, 288, "2×"),
    ("270p → 1080p  · extreme", 270, 1080, "4×"),
    ("720p → 1440p  · extreme", 720, 1440, "2×"),
    ("1080p → 4K  · extreme", 1080, 2160, "2×"),
]
DEFAULT_SOURCE = "Jellyfish"


def hlabel(text):
    if text is None:
        return "Native"
    return {2160: "2160p (4K)", 1440: "1440p (2K)"}.get(text, f"{text}p")


def section(text):
    lbl = QtWidgets.QLabel(text.upper())
    lbl.setObjectName("section")
    return lbl


class MainWindow(QtWidgets.QMainWindow):
    camerasFound = QtCore.pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FSRCNN Studio")
        icon = ROOT / "ffsa.ico"
        if icon.exists():
            self.setWindowIcon(QtGui.QIcon(str(icon)))
        self.source = None
        self.latest_serial = 0
        self.recording = False
        self.last_result = None
        self._ui_fps = 0.0
        self._ui_t = None

        self.worker = PipelineWorker(self)
        self.worker.frameReady.connect(self.on_frame)
        self.worker.message.connect(self.toast)
        self.worker.failed.connect(self.on_error)
        self.worker.stateChanged.connect(self.on_play_state)

        root = QtWidgets.QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        h = QtWidgets.QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(self._build_sidebar())
        center = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)
        cv.addWidget(self._build_header())
        self.pages = QtWidgets.QStackedWidget()
        self.pages.addWidget(self._build_live())
        self.lab = LabPage(lambda: self.source)
        self.lab.busyChanged.connect(self.on_lab_busy)
        self.pages.addWidget(self.lab)
        cv.addWidget(self.pages, 1)
        h.addWidget(center, 1)
        self.statsbar = self._build_stats()
        h.addWidget(self.statsbar)

        self.statusBar().setStyleSheet(f"background: {T.PANEL}; color: {T.MUTED}; border-top: 1px solid {T.BORDER};")
        for key, fn in (("Space", self.toggle_play), ("Right", self.worker.step), ("Left", self.step_back),
                        ("F", lambda: self.canvas.set_zoom(None)), ("R", self.toggle_record)):
            QtWidgets.QShortcut(QtGui.QKeySequence(key), self, fn)

        self.resize(1600, 920)
        self.load_sources()
        self.worker.start()
        self.camerasFound.connect(self.add_cameras)
        threading.Thread(target=lambda: self.camerasFound.emit(list_cameras()), daemon=True).start()

    # ------------------------------------------------------------------ layout
    def _build_sidebar(self):
        w = QtWidgets.QWidget()
        w.setObjectName("sidebar")
        w.setFixedWidth(310)
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(20, 20, 20, 16)
        v.setSpacing(8)
        brand = QtWidgets.QLabel("FSRCNN <span style='color:%s'>Studio</span>" % T.ACCENT)
        brand.setObjectName("brand")
        sub = QtWidgets.QLabel("Real-time video super-resolution\nengine in pure C · B.Tech project")
        sub.setObjectName("brandSub")
        v.addWidget(brand)
        v.addWidget(sub)
        v.addSpacing(10)

        v.addWidget(section("Source"))
        self.source_box = QtWidgets.QComboBox()
        self.source_box.currentIndexChanged.connect(self.on_source_changed)
        v.addWidget(self.source_box)
        row = QtWidgets.QHBoxLayout()
        open_btn = QtWidgets.QPushButton("Open video…")
        open_btn.clicked.connect(self.open_file)
        row.addWidget(open_btn)
        v.addLayout(row)
        self.source_info = QtWidgets.QLabel("")
        self.source_info.setObjectName("hint")
        self.source_info.setWordWrap(True)
        v.addWidget(self.source_info)

        v.addWidget(section("Scenario"))
        self.scenario_box = QtWidgets.QComboBox()
        self.scenario_box.addItem("Custom")
        for name, _i, _o, f in SCENARIOS:
            self.scenario_box.addItem(f"{name}   ({f})")
        self.scenario_box.currentIndexChanged.connect(self.on_scenario)
        v.addWidget(self.scenario_box)
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(8)
        self.in_box = QtWidgets.QComboBox()
        for x in INPUT_HEIGHTS:
            self.in_box.addItem(hlabel(x), x)
        self.out_box = QtWidgets.QComboBox()
        for x in OUTPUT_HEIGHTS:
            self.out_box.addItem(hlabel(x), x)
        for b in (self.in_box, self.out_box):
            b.currentIndexChanged.connect(self.on_custom_size)
        il, ol = QtWidgets.QLabel("Input"), QtWidgets.QLabel("Output")
        il.setObjectName("hint")
        ol.setObjectName("hint")
        grid.addWidget(il, 0, 0)
        grid.addWidget(ol, 0, 1)
        grid.addWidget(self.in_box, 1, 0)
        grid.addWidget(self.out_box, 1, 1)
        v.addLayout(grid)
        self.plan_lbl = QtWidgets.QLabel("")
        self.plan_lbl.setObjectName("hint")
        self.plan_lbl.setWordWrap(True)
        self.plan_lbl.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(self.plan_lbl)

        v.addWidget(section("Compare against"))
        self.compare_box = QtWidgets.QComboBox()
        self.compare_box.addItems(["Bicubic", "Lanczos", "Nearest", "Ground truth"])
        self.compare_box.currentIndexChanged.connect(self.push_settings)
        v.addWidget(self.compare_box)

        v.addWidget(section("Performance"))
        n = max(1, QtCore.QThread.idealThreadCount())
        trow = QtWidgets.QHBoxLayout()
        self.threads = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.threads.setRange(1, n)
        self.threads.setValue(n)
        self.threads_lbl = QtWidgets.QLabel(f"{n} threads")
        self.threads_lbl.setObjectName("hint")
        self.threads_lbl.setMinimumWidth(70)
        self.threads.valueChanged.connect(lambda x: (self.threads_lbl.setText(f"{x} thread{'s' * (x > 1)}"),
                                                     self.push_settings()))
        trow.addWidget(self.threads, 1)
        trow.addWidget(self.threads_lbl)
        v.addLayout(trow)
        self.pacing = Segmented([("rt", "Real-time"), ("all", "Every frame")])
        self.pacing.changed.connect(lambda _k: self.push_settings())
        v.addWidget(self.pacing)
        pace_hint = QtWidgets.QLabel("Real-time keeps the source clock and drops frames when the model "
                                     "falls behind. Every frame runs flat out.")
        pace_hint.setObjectName("hint")
        pace_hint.setWordWrap(True)
        v.addWidget(pace_hint)
        self.loop_box = QtWidgets.QCheckBox("Loop video")
        self.loop_box.setChecked(True)
        self.loop_box.toggled.connect(self.push_settings)
        v.addWidget(self.loop_box)

        v.addWidget(section("Capture"))
        cap = QtWidgets.QHBoxLayout()
        self.rec_btn = QtWidgets.QPushButton("● Record")
        self.rec_btn.setObjectName("record")
        self.rec_btn.clicked.connect(self.toggle_record)
        snap = QtWidgets.QPushButton("Snapshot")
        snap.clicked.connect(self.snapshot)
        cap.addWidget(self.rec_btn)
        cap.addWidget(snap)
        v.addLayout(cap)
        v.addStretch(1)
        keys = QtWidgets.QLabel("Space play/pause · ←/→ step · F fit · R record")
        keys.setObjectName("hint")
        v.addWidget(keys)
        return w

    def _build_header(self):
        w = QtWidgets.QWidget()
        w.setStyleSheet(f"background: {T.BG}; border-bottom: 1px solid {T.BORDER};")
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(16, 6, 16, 0)
        self.tab_group = QtWidgets.QButtonGroup(self)
        for i, name in enumerate(["Live", "Lab"]):
            b = QtWidgets.QPushButton(name)
            b.setObjectName("tab")
            b.setCheckable(True)
            b.setChecked(i == 0)
            b.clicked.connect(lambda _=False, k=i: self.show_page(k))
            self.tab_group.addButton(b)
            h.addWidget(b)
        h.addStretch(1)
        procs = QtCore.QThread.idealThreadCount()
        self.engine_chip = QtWidgets.QLabel(f"C engine · OpenMP · {procs} cores")
        self.engine_chip.setObjectName("chip")
        h.addWidget(self.engine_chip)
        return w

    def _build_live(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(16, 12, 16, 12)
        v.setSpacing(10)
        bar = QtWidgets.QHBoxLayout()
        self.view_seg = Segmented([("split", "Split"), ("side", "Side by side"), ("single", "FSRCNN only"),
                                   ("heatmap", "Error heatmap")])
        self.view_seg.changed.connect(self.on_view)
        bar.addWidget(self.view_seg)
        bar.addStretch(1)
        self.zoom_seg = Segmented([("fit", "Fit"), ("1", "100%"), ("2", "200%"), ("4", "400%"), ("8", "800%")])
        self.zoom_seg.changed.connect(lambda k: self.canvas.set_zoom(None if k == "fit" else float(k)))
        bar.addWidget(self.zoom_seg)
        v.addLayout(bar)
        frame = QtWidgets.QFrame()
        frame.setObjectName("card")
        fl = QtWidgets.QVBoxLayout(frame)
        fl.setContentsMargins(1, 1, 1, 1)
        self.canvas = CompareCanvas()
        fl.addWidget(self.canvas)
        v.addWidget(frame, 1)
        tr = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("▶  Play")
        self.play_btn.setObjectName("primary")
        self.play_btn.setMinimumWidth(110)
        self.play_btn.clicked.connect(self.toggle_play)
        step = QtWidgets.QPushButton("Step ›")
        step.setObjectName("icon")
        step.clicked.connect(self.worker.step)
        self.seek = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.seek.sliderReleased.connect(lambda: self.worker.seek(self.seek.value()))
        self.seek.actionTriggered.connect(self.on_seek_action)
        self.time_lbl = QtWidgets.QLabel("")
        self.time_lbl.setObjectName("hint")
        self.time_lbl.setMinimumWidth(170)
        self.time_lbl.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        tr.addWidget(self.play_btn)
        tr.addWidget(step)
        tr.addWidget(self.seek, 1)
        tr.addWidget(self.time_lbl)
        v.addLayout(tr)
        return w

    def _build_stats(self):
        w = QtWidgets.QWidget()
        w.setObjectName("statsbar")
        w.setFixedWidth(300)
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(16, 20, 16, 16)
        v.setSpacing(12)
        v.addWidget(section("Live metrics"))
        self.fps_card = StatCard("Throughput", T.ACCENT, big=True)
        self.fps_spark = Sparkline(T.ACCENT)
        self.fps_card.layout().addWidget(self.fps_spark)
        v.addWidget(self.fps_card)
        self.lat_card = StatCard("Model latency")
        v.addWidget(self.lat_card)
        self.q_card = StatCard("Quality vs ground truth", T.ACCENT)
        self.q_spark = Sparkline(T.ACCENT)
        self.q_card.layout().addWidget(self.q_spark)
        v.addWidget(self.q_card)
        self.res_card = StatCard("Pipeline")
        v.addWidget(self.res_card)
        v.addStretch(1)
        legend = QtWidgets.QLabel(f"<span style='color:{T.ACCENT}'>●</span> FSRCNN &nbsp; "
                                  f"<span style='color:{T.BASE}'>●</span> baseline")
        legend.setObjectName("hint")
        v.addWidget(legend)
        return w

    # ------------------------------------------------------------------ sources
    def load_sources(self):
        self.source_box.blockSignals(True)
        self.source_box.clear()
        clips = discover() if have_ffmpeg() else []
        default = 0
        for i, s in enumerate(clips):
            self.source_box.addItem(s.label, s)
            if DEFAULT_SOURCE.lower() in s.name.lower():
                default = i
        self.source_box.blockSignals(False)
        if not have_ffmpeg():
            self.canvas.clear("ffmpeg was not found on PATH - install it to decode video")
            return
        if not clips:
            self.canvas.clear("No videos found - run  python tools/prepare_video.py  or use Open video…")
            return
        self.source_box.setCurrentIndex(default)
        self.on_source_changed(default)
        self.scenario_box.setCurrentIndex(1)

    def add_cameras(self, names):
        for n in names:
            self.source_box.addItem(f"Camera: {n}", ("camera", n))

    def open_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open video", str(ROOT / "share"),
            "Video (*.mp4 *.mkv *.mov *.avi *.webm *.y4m *.yuv);;All files (*)")
        if not path:
            return
        try:
            s = probe(path)
        except (ValueError, OSError) as e:
            self.on_error(str(e))
            return
        self.source_box.addItem(s.label, s)
        self.source_box.setCurrentIndex(self.source_box.count() - 1)

    def on_source_changed(self, idx):
        data = self.source_box.itemData(idx)
        if data is None:
            return
        if isinstance(data, tuple) and data[0] == "camera":
            self.toast(f"Opening camera {data[1]} …")
            QtWidgets.QApplication.processEvents()
            try:
                data = probe_camera(data[1])
            except (ValueError, OSError, Exception) as e:
                self.on_error(f"Camera unavailable: {e}")
                return
            self.source_box.setItemData(idx, data)
        self.source = data
        frames = f" · {data.frames} frames" if data.frames else " · live"
        self.source_info.setText(f"{data.width}×{data.height} · {data.fps:.2f} fps{frames}")
        self.seek.setEnabled(not data.live)
        self.seek.setRange(0, max(0, data.frames - 1))
        self.fps_spark.reset()
        self.q_spark.reset()
        self.lab.refresh_source()
        self.push_settings()

    # ------------------------------------------------------------------ settings
    def on_scenario(self, idx):
        if idx <= 0:
            return
        _, ih, oh, _f = SCENARIOS[idx - 1]
        for box, val in ((self.in_box, ih), (self.out_box, oh)):
            box.blockSignals(True)
            box.setCurrentIndex(max(0, box.findData(val)))
            box.blockSignals(False)
        self.push_settings()

    def on_custom_size(self):
        ih, oh = self.in_box.currentData(), self.out_box.currentData()
        match = [i + 1 for i, s in enumerate(SCENARIOS) if s[1] == ih and s[2] == oh]
        self.scenario_box.blockSignals(True)
        self.scenario_box.setCurrentIndex(match[0] if match else 0)
        self.scenario_box.blockSignals(False)
        self.push_settings()

    def on_view(self, key):
        self.canvas.set_mode(key)
        self.push_settings()

    def current_settings(self):
        if self.source is None:
            return None
        view = next(k for k, b in self.view_seg.buttons.items() if b.isChecked())
        return Settings(self.source, self.in_box.currentData(), self.out_box.currentData(),
                        self.compare_box.currentText(), view,
                        self.pacing.buttons["rt"].isChecked(), self.threads.value(), self.loop_box.isChecked())

    def push_settings(self, *_):
        s = self.current_settings()
        if s is None:
            return
        plan = make_plan(s.source, s.in_h, s.out_h)
        gt = (f"<span style='color:{T.GOOD}'>● ground truth available</span> — input is made by "
              f"downscaling the {s.source.height}p source, so quality can be measured")
        nogt = (f"<span style='color:{T.MUTED}'>○ no ground truth</span> — the source is smaller than the "
                f"output, so this is true upscaling (no PSNR)")
        warn = ""
        if plan.passes == 0:
            warn = f"<br><span style='color:{T.BAD}'>Output must be larger than the input.</span>"
        elif plan.out_w * plan.out_h >= 3840 * 2000 or plan.passes >= 2:
            warn = f"<br><span style='color:{T.BASE}'>Extreme setting: expect low frame rates.</span>"
        self.plan_lbl.setText(
            f"<b>{plan.in_w}×{plan.in_h} → {plan.out_w}×{plan.out_h}</b> &nbsp;·&nbsp; {plan.out_h / plan.in_h:.2f}×"
            f"<br>{plan.describe()}<br>{gt if plan.ground_truth else nogt}{warn}")
        has_gt = plan.ground_truth
        self.view_seg.setEnabledKey("heatmap", has_gt)
        if not has_gt and s.view == "heatmap":
            self.view_seg.set("split")
            self.canvas.set_mode("split")
            s = self.current_settings()
        if not has_gt and s.compare == "Ground truth":
            self.compare_box.blockSignals(True)
            self.compare_box.setCurrentIndex(0)
            self.compare_box.blockSignals(False)
            s = self.current_settings()
        self.worker.configure(s)

    # ------------------------------------------------------------------ playback
    def toggle_play(self):
        if self.source is None or self.pages.currentIndex() != 0:
            return
        self.worker.play(self.play_btn.text().endswith("Play"))

    def on_play_state(self, playing):
        self.play_btn.setText("❚❚  Pause" if playing else "▶  Play")

    def step_back(self):
        if self.last_result and not self.source.live:
            self.worker.play(False)
            self.worker.seek(max(0, self.last_result.index - 2))
            self.worker.step()

    def on_seek_action(self, action):
        if action in (QtWidgets.QAbstractSlider.SliderPageStepAdd, QtWidgets.QAbstractSlider.SliderPageStepSub):
            QtCore.QTimer.singleShot(0, lambda: self.worker.seek(self.seek.value()))

    def on_frame(self, r):
        if r.serial < self.latest_serial:
            return
        self.latest_serial = r.serial
        self.last_result = r
        self.canvas.set_images(r.left, r.right, r.left_label, r.right_label)
        now = time.perf_counter()
        if self._ui_t is not None:
            self._ui_fps = 0.9 * self._ui_fps + 0.1 / max(now - self._ui_t, 1e-6)
        self._ui_t = now

        p = r.plan
        if r.pipeline_fps > 0:
            rt = r.pipeline_fps / r.source_fps if r.source_fps else 0
            self.fps_card.set(f"{r.pipeline_fps:.1f} fps", f"{rt:.2f}× real time · source {r.source_fps:.0f} fps")
            self.fps_spark.push(r.pipeline_fps)
        else:
            self.fps_card.set("paused", f"source {r.source_fps:.0f} fps")
        self.lat_card.set(f"{r.model_ms:.1f} ms",
                          f"{p.passes} pass{'es' * (p.passes != 1)} · {r.threads} threads · "
                          f"{1000 / max(r.model_ms, 1e-3):.0f} fps model-only")
        if r.psnr_sr is not None:
            d = r.psnr_sr - r.psnr_base
            col = T.GOOD if d >= 0 else T.BAD
            self.q_card.set(f"{r.psnr_sr:.2f} dB",
                            f"<span style='color:{T.BASE}'>{r.base_name} {r.psnr_base:.2f} dB</span> · "
                            f"<span style='color:{col}'>Δ {d:+.2f} dB</span>")
            self.q_card.sub.setTextFormat(QtCore.Qt.RichText)
            self.q_spark.push(r.psnr_sr, r.psnr_base)
        else:
            self.q_card.set("n/a", "no ground truth for this setting")
        self.res_card.set(f"{p.in_w}×{p.in_h} → {p.out_w}×{p.out_h}",
                          f"dropped {r.dropped} frame{'s' * (r.dropped != 1)} · display {self._ui_fps:.0f} fps")
        self.res_card.value.setStyleSheet("font-size: 11pt; font-weight: 600;")
        if not self.seek.isSliderDown() and r.total:
            self.seek.blockSignals(True)
            self.seek.setValue(min(r.index - 1, self.seek.maximum()))
            self.seek.blockSignals(False)
        t = (r.index - 1) / r.source_fps if r.source_fps else 0
        total = f" / {r.total}" if r.total else ""
        self.time_lbl.setText(f"frame {r.index}{total} · {int(t // 60):02d}:{t % 60:04.1f}")

    # ------------------------------------------------------------------ capture
    def toggle_record(self):
        if self.source is None:
            return
        if not self.recording:
            out = ROOT / "share" / "test" / "recordings"
            out.mkdir(parents=True, exist_ok=True)
            s = self.current_settings()
            plan = make_plan(s.source, s.in_h, s.out_h)
            name = f"{s.source.name.replace(' ', '_')}_{plan.in_h}p_to_{plan.out_h}p_{s.view}_{time.strftime('%H%M%S')}.mp4"
            self.worker.start_recording(str(out / name))
            self.recording = True
            self.rec_btn.setText("■ Stop")
        else:
            self.worker.stop_recording()
            self.recording = False
            self.rec_btn.setText("● Record")
        self.rec_btn.setProperty("recording", "true" if self.recording else "false")
        self.rec_btn.style().unpolish(self.rec_btn)
        self.rec_btn.style().polish(self.rec_btn)

    def snapshot(self):
        out = ROOT / "share" / "test" / "snapshots"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
        self.canvas.grab().save(str(path))
        self.toast(f"Saved {path}")

    # ------------------------------------------------------------------ misc
    def show_page(self, k):
        self.pages.setCurrentIndex(k)
        self.statsbar.setVisible(k == 0)
        if k == 1:
            self.worker.play(False)
            self.lab.refresh_source()

    def on_lab_busy(self, busy):
        self.source_box.setEnabled(not busy)
        if busy:
            self.worker.play(False)

    def toast(self, text):
        self.statusBar().showMessage(text, 8000)

    def on_error(self, text):
        self.toast(text)
        QtWidgets.QMessageBox.warning(self, "FSRCNN Studio", text)

    def closeEvent(self, e):
        self.lab.shutdown()
        self.worker.shutdown()
        super().closeEvent(e)


def main():
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("FSRCNN Studio")
    app.setStyle("Fusion")
    app.setStyleSheet(T.STYLESHEET)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
