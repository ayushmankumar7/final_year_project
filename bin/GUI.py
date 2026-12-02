"""GUI for the FSRCNN x2 video upscaler: convert a video, then compare the result.

    python bin/GUI.py [input]

Input can be raw YUV420 (.yuv) or, if ffmpeg is installed, any video file
(.mp4, .y4m, .avi, ...). After converting, a side-by-side viewer opens:
FSRCNN vs the low-resolution input (nearest / bicubic) or the ground truth,
with pixel zoom, playback and PSNR.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXE = HERE / ("fsrcnn.exe" if sys.platform == "win32" else "fsrcnn")
PRESETS = [("QCIF 176x144", 176, 144), ("CIF 352x288", 352, 288), ("Custom", None, None)]
VIDEO_FILTER = "Video (*.yuv *.y4m *.mp4 *.mkv *.avi *.mov *.webm);;Raw YUV420 (*.yuv);;All files (*)"


def size_from_name(path):
    m = re.findall(r"(\d+)x(\d+)", Path(path).stem)
    return tuple(map(int, m[-1])) if m else None


# --------------------------------------------------------------------------- video access

class YuvClip:
    """Random access to frames of a raw I420 file."""

    def __init__(self, path, w, h):
        self.path, self.w, self.h = Path(path), w, h
        self.fsz = w * h * 3 // 2
        self.frames = self.path.stat().st_size // self.fsz
        self.data = (np.memmap(self.path, np.uint8, "r", shape=(self.frames * self.fsz,))
                     if self.frames else None)

    def planes(self, i):
        w, h, base = self.w, self.h, i * self.fsz
        y = self.data[base:base + w * h].reshape(h, w)
        u = self.data[base + w * h:base + w * h * 5 // 4].reshape(h // 2, w // 2)
        v = self.data[base + w * h * 5 // 4:base + self.fsz].reshape(h // 2, w // 2)
        return y, u, v


def yuv_to_rgb(y, u, v):
    """BT.601 limited-range YUV420 -> RGB (chroma upsampled by replication)."""
    h, w = y.shape
    u = np.repeat(np.repeat(u, 2, 0), 2, 1)[:h, :w].astype(np.float32) - 128
    v = np.repeat(np.repeat(v, 2, 0), 2, 1)[:h, :w].astype(np.float32) - 128
    yy = (y.astype(np.float32) - 16) * 1.164
    rgb = np.stack([yy + 1.596 * v, yy - 0.392 * u - 0.813 * v, yy + 2.017 * u], axis=-1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def resize(plane, w, h, method):
    return np.asarray(Image.fromarray(np.ascontiguousarray(plane)).resize((w, h), method))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


# --------------------------------------------------------------------------- viewer

class ViewerWindow(QtWidgets.QWidget):
    def __init__(self, low_path, lw, lh, out_path, ref_path=None):
        super().__init__()
        self.setWindowTitle(f"Compare - {Path(out_path).name}")
        self.W, self.H = 2 * lw, 2 * lh
        self.low = YuvClip(low_path, lw, lh)
        self.out = YuvClip(out_path, self.W, self.H)
        self.ref = YuvClip(ref_path, self.W, self.H) if ref_path else None
        if self.ref and self.ref.frames == 0:
            self.ref = None
        self.frames = min([self.low.frames, self.out.frames] + ([self.ref.frames] if self.ref else []))

        self.sources = ["FSRCNN (this project)", "Input - bicubic", "Input - nearest"]
        if self.ref:
            self.sources.append("Ground truth")
        self.cache = {}

        # two image panes, each with its own source selector
        self.panes = []
        pane_row = QtWidgets.QHBoxLayout()
        for default in (1, 0):  # left: bicubic, right: FSRCNN
            combo = QtWidgets.QComboBox()
            combo.addItems(self.sources)
            combo.setCurrentIndex(default)
            label = QtWidgets.QLabel()
            scroll = QtWidgets.QScrollArea()
            scroll.setWidget(label)
            scroll.setAlignment(QtCore.Qt.AlignCenter)
            info = QtWidgets.QLabel()
            col = QtWidgets.QVBoxLayout()
            col.addWidget(combo)
            col.addWidget(scroll, 1)
            col.addWidget(info)
            pane_row.addLayout(col)
            combo.currentIndexChanged.connect(self.render)
            self.panes.append((combo, label, scroll, info))
        # keep both panes scrolled to the same spot
        (_, _, s0, _), (_, _, s1, _) = self.panes
        for a, b in ((s0, s1), (s1, s0)):
            a.horizontalScrollBar().valueChanged.connect(b.horizontalScrollBar().setValue)
            a.verticalScrollBar().valueChanged.connect(b.verticalScrollBar().setValue)

        # controls
        self.zoom = QtWidgets.QComboBox()
        self.zoom.addItems(["1x", "2x", "3x", "4x", "6x"])
        self.zoom.setCurrentIndex(1)
        self.zoom.currentIndexChanged.connect(self.render)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, max(self.frames - 1, 0))
        self.slider.valueChanged.connect(self.render)
        self.frame_lbl = QtWidgets.QLabel()
        self.play_btn = QtWidgets.QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle_play)
        save_btn = QtWidgets.QPushButton("Save PNG...")
        save_btn.clicked.connect(self.save_png)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.next_frame)
        QtWidgets.QShortcut(QtGui.QKeySequence("Space"), self, self.toggle_play)
        QtWidgets.QShortcut(QtGui.QKeySequence("Right"), self, lambda: self.slider.setValue(self.slider.value() + 1))
        QtWidgets.QShortcut(QtGui.QKeySequence("Left"), self, lambda: self.slider.setValue(self.slider.value() - 1))

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(self.play_btn)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.frame_lbl)
        controls.addWidget(QtWidgets.QLabel("Zoom"))
        controls.addWidget(self.zoom)
        controls.addWidget(save_btn)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(pane_row, 1)
        layout.addLayout(controls)
        layout.addWidget(QtWidgets.QLabel(
            f"Input {lw}x{lh} -> output {self.W}x{self.H}, {self.frames} frames.   "
            "Space: play/pause   Arrows: step   Scroll to pan when zoomed"))
        self.resize(min(4 * self.W + 90, 1700), min(2 * self.H + 170, 1000))
        self.render()

    def frame_yuv(self, src, i):
        """(Y, U, V) of frame i for a source, at output resolution."""
        key = (src, i)
        if key not in self.cache:
            if src.startswith("FSRCNN"):
                yuv = self.out.planes(i)
            elif src == "Ground truth":
                yuv = self.ref.planes(i)
            else:
                method = Image.BICUBIC if "bicubic" in src else Image.NEAREST
                y, u, v = self.low.planes(i)
                yuv = (resize(y, self.W, self.H, method),
                       resize(u, self.W // 2, self.H // 2, method),
                       resize(v, self.W // 2, self.H // 2, method))
            if len(self.cache) > 64:
                self.cache.clear()
            self.cache[key] = yuv
        return self.cache[key]

    def render(self):
        if self.frames == 0:
            self.frame_lbl.setText("no frames")
            return
        i = self.slider.value()
        z = int(self.zoom.currentText()[:-1])
        self.frame_lbl.setText(f"frame {i + 1}/{self.frames}")
        for combo, label, _scroll, info in self.panes:
            src = combo.currentText()
            rgb = np.ascontiguousarray(yuv_to_rgb(*self.frame_yuv(src, i)))
            img = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                               QtGui.QImage.Format_RGB888)
            # nearest-neighbour zoom so individual pixels stay visible
            pix = QtGui.QPixmap.fromImage(img).scaled(
                img.width() * z, img.height() * z, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.FastTransformation)
            label.setPixmap(pix)
            label.resize(pix.size())
            if self.ref and src != "Ground truth":
                p = psnr(self.frame_yuv(src, i)[0], self.ref.planes(i)[0])
                info.setText(f"Y-PSNR vs ground truth: {p:.2f} dB")
            else:
                info.setText("")

    def next_frame(self):
        self.slider.setValue((self.slider.value() + 1) % max(self.frames, 1))

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText("Play")
        else:
            self.timer.start()
            self.play_btn.setText("Pause")

    def save_png(self):
        i = self.slider.value()
        default = Path(self.out.path).with_name(f"compare_{i + 1:04d}.png")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save comparison", str(default), "PNG (*.png)")
        if path:
            self.save_comparison(path, i)

    def save_comparison(self, path, i):
        """Save the two panes side by side at native resolution."""
        imgs = [yuv_to_rgb(*self.frame_yuv(c.currentText(), i)) for c, *_ in self.panes]
        gap = np.full((self.H, 8, 3), 255, np.uint8)
        Image.fromarray(np.concatenate([imgs[0], gap, imgs[1]], axis=1)).save(path)


# --------------------------------------------------------------------------- converter

class ConverterWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FSRCNN x2 Video Upscaler")
        self.proc = None
        self.job = None
        self.viewers = []
        self.buf = ""

        self.in_edit = QtWidgets.QLineEdit()
        self.ref_edit = QtWidgets.QLineEdit()
        self.ref_edit.setPlaceholderText("optional: original high-res .yuv (enables ground-truth view and PSNR)")
        self.out_edit = QtWidgets.QLineEdit()
        buttons = []
        for slot in (self.browse_input, self.browse_ref, self.browse_output):
            b = QtWidgets.QPushButton("Browse...")
            b.clicked.connect(slot)
            buttons.append(b)

        self.preset = QtWidgets.QComboBox()
        self.preset.addItems([p[0] for p in PRESETS])
        self.w_spin = QtWidgets.QSpinBox()
        self.h_spin = QtWidgets.QSpinBox()
        for s, v in ((self.w_spin, 176), (self.h_spin, 144)):
            s.setRange(2, 8192)
            s.setSingleStep(2)
            s.setValue(v)
        self.preset.currentIndexChanged.connect(self.apply_preset)
        self.apply_preset(0)

        self.progress = QtWidgets.QProgressBar()
        self.status = QtWidgets.QLabel("Pick a video. Tip: python tools/prepare_video.py makes a test clip.")
        self.convert_btn = QtWidgets.QPushButton("Convert")
        self.convert_btn.clicked.connect(self.convert)
        self.view_btn = QtWidgets.QPushButton("View result")
        self.view_btn.clicked.connect(self.open_viewer)

        size_row = QtWidgets.QHBoxLayout()
        size_row.addWidget(self.preset)
        size_row.addWidget(self.w_spin)
        size_row.addWidget(QtWidgets.QLabel("x"))
        size_row.addWidget(self.h_spin)
        size_row.addStretch(1)

        grid = QtWidgets.QGridLayout(self)
        rows = [("Input video", self.in_edit), ("Reference", self.ref_edit), ("Output .yuv", self.out_edit)]
        for r, ((text, edit), btn) in enumerate(zip(rows, buttons)):
            grid.addWidget(QtWidgets.QLabel(text), r, 0)
            grid.addWidget(edit, r, 1)
            grid.addWidget(btn, r, 2)
        grid.addWidget(QtWidgets.QLabel("Input size (.yuv)"), 3, 0)
        grid.addLayout(size_row, 3, 1, 1, 2)
        grid.addWidget(self.progress, 4, 0, 1, 3)
        grid.addWidget(self.status, 5, 0, 1, 3)
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch(1)
        btn_row.addWidget(self.convert_btn)
        btn_row.addWidget(self.view_btn)
        grid.addLayout(btn_row, 6, 0, 1, 3)
        self.resize(720, 240)

    # ---- form helpers
    def apply_preset(self, idx):
        _, w, h = PRESETS[idx]
        custom = w is None
        self.w_spin.setEnabled(custom)
        self.h_spin.setEnabled(custom)
        if not custom:
            self.w_spin.setValue(w)
            self.h_spin.setValue(h)

    def set_size(self, w, h):
        idx = next(i for i, (_, pw, ph) in enumerate(PRESETS) if (pw, ph) == (w, h) or pw is None)
        self.preset.setCurrentIndex(idx)
        self.w_spin.setValue(w)
        self.h_spin.setValue(h)

    def set_input(self, path):
        """Fill in size, output and reference from the input's file name where possible."""
        self.in_edit.setText(path)
        p = Path(path)
        size = size_from_name(p) if p.suffix.lower() == ".yuv" else None
        if size:
            self.set_size(*size)
            ow, oh = 2 * size[0], 2 * size[1]
            stem = re.sub(r"_low_\d+x\d+$", "", p.stem)
            self.out_edit.setText(str(p.with_name(f"{stem}_fsrcnn_{ow}x{oh}.yuv")))
            ref = p.with_name(f"{stem}_ref_{ow}x{oh}.yuv")
            self.ref_edit.setText(str(ref) if ref.exists() else "")
        else:
            self.out_edit.setText(str(p.with_name(p.stem + "_x2.yuv")))

    def browse_input(self):
        start = ROOT / "share" / "test"
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Input video", str(start if start.exists() else ROOT / "share"), VIDEO_FILTER)
        if path:
            self.set_input(path)

    def browse_ref(self):
        start = Path(self.in_edit.text()).parent if self.in_edit.text() else ROOT
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Reference (ground truth)", str(start),
                                                        "Raw YUV420 (*.yuv)")
        if path:
            self.ref_edit.setText(path)

    def browse_output(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Output video", self.out_edit.text(),
                                                        "Raw YUV420 (*.yuv)")
        if path:
            self.out_edit.setText(path)

    # ---- conversion
    def prepare_input(self, src):
        """Return (yuv_path, w, h). Non-YUV inputs are decoded with ffmpeg first."""
        p = Path(src)
        if p.suffix.lower() == ".yuv":
            return p, self.w_spin.value(), self.h_spin.value()
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is needed to read non-.yuv files")
        info = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
             "-of", "json", str(p)], check=True, capture_output=True, text=True).stdout)["streams"][0]
        w, h = int(info["width"]) & ~1, int(info["height"]) & ~1
        yuv = Path(self.out_edit.text()).with_name(f"{p.stem}_input_{w}x{h}.yuv")
        self.status.setText(f"Decoding {p.name} with ffmpeg ...")
        QtWidgets.QApplication.processEvents()
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-vf", f"crop={w}:{h}:0:0",
                        "-pix_fmt", "yuv420p", "-f", "rawvideo", str(yuv)], check=True)
        self.set_size(w, h)
        return yuv, w, h

    def convert(self):
        src, dst = self.in_edit.text().strip(), self.out_edit.text().strip()
        if not src or not dst:
            self.status.setText("Choose an input and an output file first.")
            return
        if not EXE.exists():
            self.status.setText(f"{EXE.name} not found - build the project first (scons).")
            return
        try:
            yuv, w, h = self.prepare_input(src)
        except (RuntimeError, OSError, subprocess.CalledProcessError, KeyError, IndexError) as e:
            self.status.setText(f"error: could not read input ({e})")
            return
        self.job = (str(yuv), w, h, dst)

        self.buf = ""
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.on_output)
        self.proc.finished.connect(self.on_finished)
        self.progress.setValue(0)
        self.convert_btn.setEnabled(False)
        self.status.setText(f"Upscaling {w}x{h} -> {2 * w}x{2 * h} ...")
        self.proc.start(str(EXE), ["-s", f"{w}x{h}", str(yuv), dst])

    def on_output(self):
        # Output arrives in arbitrary chunks; only handle complete lines.
        self.buf += bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        *lines, self.buf = re.split(r"[\r\n]", self.buf)
        self.handle_lines(lines)

    def handle_lines(self, lines):
        for line in lines:
            m = re.fullmatch(r"frame (\d+)/(\d+)", line.strip())
            if m:
                done, total = map(int, m.groups())
                self.progress.setMaximum(max(total, 1))
                self.progress.setValue(done)
            elif line.startswith(("error", "warning", "done")):
                self.status.setText(line)

    def on_finished(self, code, _status):
        self.handle_lines([self.buf])
        self.buf = ""
        self.convert_btn.setEnabled(True)
        if code != 0:
            if not self.status.text().startswith("error"):
                self.status.setText(f"Conversion failed (exit code {code}).")
            return
        self.open_viewer()

    # ---- viewer
    def open_viewer(self):
        dst = self.out_edit.text().strip()
        if self.job and self.job[3] == dst:
            yuv, w, h, _ = self.job
        else:  # view an earlier conversion without re-running it
            yuv, w, h = self.in_edit.text().strip(), self.w_spin.value(), self.h_spin.value()
        if not (yuv.lower().endswith(".yuv") and Path(yuv).exists() and Path(dst).exists()):
            self.status.setText("Nothing to view yet - convert first.")
            return
        ref = self.ref_edit.text().strip()
        try:
            v = ViewerWindow(yuv, w, h, dst, ref if ref and Path(ref).exists() else None)
        except (OSError, ValueError) as e:
            self.status.setText(f"error: cannot open viewer ({e})")
            return
        v.show()
        self.viewers.append(v)


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = ConverterWindow()
    if len(sys.argv) > 1:
        w.set_input(sys.argv[1])
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
