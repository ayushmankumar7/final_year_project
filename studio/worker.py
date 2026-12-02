"""Live pipeline: decode -> (degrade) -> FSRCNN -> compare -> display, in a worker thread."""
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PyQt5 import QtCore

from .engine import (BICUBIC, LANCZOS, NEAREST, Engine, abs_error, error_heatmap, fsrcnn_passes, fsrcnn_resize,
                     heatmap_gain, psnr, resize_yuv)
from .media import FrameReader, Recorder, Source

BASELINES = {"Bicubic": BICUBIC, "Lanczos": LANCZOS, "Nearest": NEAREST}


def even(x):
    return max(2, int(round(x / 2.0)) * 2)


@dataclass(frozen=True)
class Plan:
    in_w: int
    in_h: int
    out_w: int
    out_h: int
    decode_w: int
    decode_h: int
    ground_truth: bool
    passes: int

    @property
    def scale(self):
        return self.out_h / self.in_h

    def describe(self):
        if self.passes == 0:
            how = "no upscaling needed (output is not larger than input)"
        else:
            exact = self.in_w * 2 ** self.passes == self.out_w and self.in_h * 2 ** self.passes == self.out_h
            how = f"{self.passes} FSRCNN pass{'es' if self.passes > 1 else ''} (x{2 ** self.passes})" + \
                  ("" if exact else " + Lanczos resample")
        return how


def make_plan(src: Source, in_h: Optional[int], out_h: int) -> Plan:
    aspect = src.width / src.height
    native_h = src.height
    if in_h is None or in_h >= native_h:
        iw, ih = even(src.width), even(src.height)
    else:
        iw, ih = even(in_h * aspect), even(in_h)
    ow, oh = even(out_h * aspect), even(out_h)
    gt = src.height >= oh and src.width >= ow - 2 and (iw, ih) != (ow, oh)
    dw, dh = (ow, oh) if gt else (iw, ih)
    return Plan(iw, ih, ow, oh, dw, dh, gt, fsrcnn_passes(iw, ih, ow, oh))


@dataclass(frozen=True)
class Settings:
    source: Source
    in_h: Optional[int]
    out_h: int
    compare: str = "Bicubic"        # Bicubic | Lanczos | Nearest | Ground truth
    view: str = "split"             # split | side | single | heatmap
    realtime: bool = True
    threads: int = 0
    loop: bool = True


@dataclass
class FrameResult:
    serial: int
    index: int
    total: int
    left: Optional[np.ndarray]
    right: np.ndarray
    left_label: str
    right_label: str
    plan: Plan
    model_ms: float
    pipeline_fps: float
    source_fps: float
    dropped: int
    psnr_sr: Optional[float]
    psnr_base: Optional[float]
    base_name: str
    threads: int


class PipelineWorker(QtCore.QThread):
    frameReady = QtCore.pyqtSignal(object)
    message = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)
    stateChanged = QtCore.pyqtSignal(bool)   # playing?

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._settings = None
        self._playing = False
        self._step = False
        self._seek = None
        self._rerender = False
        self._quit = False
        self._record = None          # (path, ) request
        self._stop_record = False
        self.recorder = None
        self.serial = 0
        self._rec_index = None

    # ---- control API (GUI thread)
    def configure(self, settings: Settings):
        with self._lock:
            old = self._settings
            self._settings = settings
            if old is None or old.source != settings.source:
                self._seek = 0
            self._rerender = True
        self._wake.set()

    def play(self, on=True):
        with self._lock:
            self._playing = on
        self.stateChanged.emit(on)
        self._wake.set()

    def step(self):
        with self._lock:
            self._playing = False
            self._step = True
        self.stateChanged.emit(False)
        self._wake.set()

    def seek(self, frame):
        with self._lock:
            self._seek = max(0, int(frame))
            self._rerender = True
        self._wake.set()

    def start_recording(self, path):
        with self._lock:
            self._record = path
        self._wake.set()

    def stop_recording(self):
        with self._lock:
            self._stop_record = True
        self._wake.set()

    def shutdown(self):
        with self._lock:
            self._quit = True
        self._wake.set()
        self.wait(5000)

    # ---- worker thread
    def run(self):
        try:
            self.engine = Engine()
        except Exception as e:  # missing DLL etc.
            self.failed.emit(str(e))
            return
        reader = None
        plan = None
        last = None
        t0 = idx0 = 0
        dropped = 0
        fps_ema = 0.0
        last_emit = None
        threads = None

        while True:
            with self._lock:
                if self._quit:
                    break
                s = self._settings
                playing, step, seek, rerender = self._playing, self._step, self._seek, self._rerender
                self._step = False
                self._seek = None
                self._rerender = False
                rec_req, self._record = self._record, None
                rec_stop, self._stop_record = self._stop_record, False
            if s is None:
                self._wake.wait(0.1)
                self._wake.clear()
                continue

            if rec_stop and self.recorder:
                self.recorder.close()
                self.message.emit(f"Saved {self.recorder.frames} frames to {self.recorder.path}")
                self.recorder = None

            if threads != s.threads:
                self.engine.set_threads(s.threads)
                threads = s.threads

            new_plan = make_plan(s.source, s.in_h, s.out_h)
            if reader is None or new_plan.decode_w != plan.decode_w or new_plan.decode_h != plan.decode_h \
                    or reader.src != s.source or seek is not None:
                start = seek if seek is not None else (reader.index if reader else 0)
                if s.source.live:
                    start = 0
                if reader:
                    reader.close()
                try:
                    reader = FrameReader(s.source, new_plan.decode_w, new_plan.decode_h, start)
                except OSError as e:
                    self.failed.emit(f"cannot start ffmpeg: {e}")
                    reader = None
                    with self._lock:
                        self._settings = None
                    continue
                last = None
                rerender = True
                t0, idx0, dropped = time.perf_counter(), reader.index, 0
            if new_plan != plan:
                rerender = True
                t0, idx0 = time.perf_counter(), reader.index
            plan = new_plan

            if rec_req:
                self._open_recorder(rec_req, s, plan, last)

            want_new = playing or step or last is None
            if not want_new and not rerender:
                self._wake.wait(0.05)
                self._wake.clear()
                t0, idx0 = time.perf_counter(), reader.index   # pause does not count as "behind"
                continue

            if want_new:
                if playing and s.realtime and not s.source.live:
                    # drop frames to stay on the source's clock
                    behind = (time.perf_counter() - t0) * s.source.fps - (reader.index - idx0)
                    while behind > 1.5 and reader.skip():
                        dropped += 1
                        behind -= 1
                frame = reader.read()
                if frame is None:
                    if s.source.live:
                        self.failed.emit("camera stopped: " + (reader.error_text() or "no frames"))
                        reader.close()
                        reader = None
                        self.play(False)
                        with self._lock:
                            self._settings = None
                        continue
                    if s.loop and reader.index > 0:
                        with self._lock:
                            self._seek = 0
                        continue
                    err = reader.error_text()
                    if err and reader.index == 0:
                        self.failed.emit(err)
                    self.play(False)
                    continue
                last = frame
            if last is None:
                continue

            result = self._process(s, plan, last, reader, dropped)
            now = time.perf_counter()
            if last_emit is not None and want_new and playing:
                inst = 1.0 / max(now - last_emit, 1e-6)
                fps_ema = inst if fps_ema == 0 else 0.85 * fps_ema + 0.15 * inst
            if want_new:
                last_emit = now
            result.pipeline_fps = fps_ema if playing else 0.0
            self.frameReady.emit(result)

            if playing and s.realtime and not s.source.live:
                due = t0 + (reader.index - idx0) / s.source.fps
                delay = due - time.perf_counter()
                if delay > 0:
                    self._wake.wait(delay)
                    self._wake.clear()

        if reader:
            reader.close()
        if self.recorder:
            self.recorder.close()
        self.engine.close()

    def _open_recorder(self, path, s, plan, last):
        w = plan.out_w * (1 if s.view == "single" else 2)
        try:
            self._rec_index = None
            self.recorder = Recorder(path, w, plan.out_h, s.source.fps)
            self.message.emit(f"Recording {w}x{plan.out_h} to {path}")
        except OSError as e:
            self.failed.emit(f"cannot record: {e}")

    def _process(self, s, plan, frame, reader, dropped):
        gt = None
        if plan.ground_truth:
            gt = frame
            low = resize_yuv(gt, plan.in_w, plan.in_h, BICUBIC)
        else:
            low = frame
        t = time.perf_counter()
        sr, _ = fsrcnn_resize(self.engine, low, plan.out_w, plan.out_h)
        model_ms = (time.perf_counter() - t) * 1000

        base_name = s.compare if s.compare in BASELINES else "Bicubic"
        base = resize_yuv(low, plan.out_w, plan.out_h, BASELINES[base_name])
        psnr_sr = psnr(sr[0], gt[0]) if gt is not None else None
        psnr_base = psnr(base[0], gt[0]) if gt is not None else None

        if s.view == "heatmap" and gt is not None:
            # same gain for both sides, set by the baseline's error, so they are directly comparable
            gain = heatmap_gain(abs_error(base[0], gt[0]))
            left = error_heatmap(base[0], gt[0], gain)
            right = error_heatmap(sr[0], gt[0], gain)
            ll, rl = f"{base_name} error  ×{gain:.0f}", f"FSRCNN error  ×{gain:.0f}"
        else:
            right, rl = self.engine.to_rgb(sr), "FSRCNN"
            if s.view == "single":
                left, ll = None, ""
            elif s.compare == "Ground truth" and gt is not None:
                left, ll = self.engine.to_rgb(gt), "Ground truth"
            else:
                left, ll = self.engine.to_rgb(base), base_name
        if self.recorder:
            # repeat the frame for any dropped ones so the recording keeps real-time speed
            repeat = max(1, reader.index - self._rec_index) if self._rec_index is not None else 1
            self._rec_index = reader.index
            img = right if left is None else np.hstack([left, right])
            for _ in range(min(repeat, 120)):
                self.recorder.write(img)

        self.serial += 1
        total = s.source.frames
        return FrameResult(self.serial, reader.index, total, left, right, ll, rl, plan, model_ms, 0.0,
                           s.source.fps, dropped, psnr_sr, psnr_base, base_name, self.engine.threads)
