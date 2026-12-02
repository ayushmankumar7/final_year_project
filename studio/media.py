"""Video sources (files, raw YUV, cameras) decoded through ffmpeg, and MP4 recording."""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".y4m", ".yuv"}
NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def have_ffmpeg():
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


@dataclass
class Source:
    name: str
    kind: str              # "file", "yuv" or "camera"
    path: str              # file path or camera device name
    width: int = 0
    height: int = 0
    fps: float = 30.0
    frames: int = 0        # 0 = unknown / live

    @property
    def live(self):
        return self.kind == "camera"

    @property
    def label(self):
        if self.kind == "camera":
            return f"Camera: {self.name}"
        return f"{self.name}  ({self.width}x{self.height})" if self.width else self.name


def _pretty(stem):
    s = re.sub(r"_(\d+)s_\d+MB$", "", stem)
    s = re.sub(r"_(\d{3,4})$", r" \1p", s)
    return s.replace("_", " ").strip()


def _yuv_size(path):
    stem = Path(path).stem.lower()
    m = re.findall(r"(\d+)x(\d+)", stem)
    if m:
        return tuple(map(int, m[-1]))
    if "qcif" in stem:
        return 176, 144
    if "cif" in stem:
        return 352, 288
    return None


def probe(path):
    """Describe a video file; raw .yuv needs its size in the name (e.g. clip_640x360.yuv)."""
    p = Path(path)
    if p.suffix.lower() == ".yuv":
        size = _yuv_size(p)
        if not size:
            raise ValueError("raw .yuv files need the size in the name, e.g. clip_640x360.yuv")
        w, h = size
        return Source(_pretty(p.stem), "yuv", str(p), w, h, 30.0, p.stat().st_size // (w * h * 3 // 2))
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
         "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_packets", "-of", "json", str(p)],
        capture_output=True, text=True, creationflags=NO_WINDOW)
    if out.returncode != 0 or not json.loads(out.stdout or "{}").get("streams"):
        raise ValueError(f"cannot read video: {p.name}")
    s = json.loads(out.stdout)["streams"][0]

    def rate(r):
        try:
            a, b = r.split("/")
            return float(a) / float(b) if float(b) else 0.0
        except (ValueError, AttributeError):
            return 0.0
    fps = rate(s.get("avg_frame_rate")) or rate(s.get("r_frame_rate")) or 30.0
    return Source(_pretty(p.stem), "file", str(p), int(s["width"]), int(s["height"]), fps,
                  int(s.get("nb_read_packets") or 0))


def discover():
    """Test clips shipped with / downloaded into the project."""
    found = []
    for folder in (ROOT / "share" / "downloads", ROOT / "share"):
        if not folder.exists():
            continue
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in VIDEO_EXT and f.is_file():
                try:
                    found.append(probe(f))
                except (ValueError, OSError, KeyError):
                    pass
    return found


def list_cameras():
    """Camera names (Windows DirectShow). Listing does not switch any camera on."""
    if sys.platform != "win32" or not have_ffmpeg():
        return []
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                             capture_output=True, text=True, timeout=8, creationflags=NO_WINDOW)
    except (subprocess.TimeoutExpired, OSError):
        return []
    return re.findall(r'"([^"]+)" \(video\)', out.stderr)


def probe_camera(name):
    """Open the camera briefly to learn its resolution."""
    out = subprocess.run(["ffprobe", "-v", "error", "-f", "dshow", "-i", f"video={name}", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height", "-of", "json"],
                         capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW)
    s = json.loads(out.stdout or "{}").get("streams")
    if not s:
        raise ValueError(f"cannot open camera '{name}'")
    return Source(name, "camera", name, int(s[0]["width"]), int(s[0]["height"]), 30.0, 0)


class FrameReader:
    """Decodes a source to I420 frames of exactly (w, h) through an ffmpeg pipe."""

    def __init__(self, source, w, h, start_frame=0, every=1):
        self.src, self.w, self.h = source, w, h
        self.fsz = w * h * 3 // 2
        self.index = start_frame
        self._err = tempfile.TemporaryFile()
        cmd = ["ffmpeg", "-v", "error", "-nostdin"]
        if source.kind == "camera":
            cmd += ["-f", "dshow", "-rtbufsize", "64M", "-i", f"video={source.path}"]
        else:
            if source.kind == "yuv":
                cmd += ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{source.width}x{source.height}",
                        "-r", str(source.fps)]
            if start_frame > 0:
                cmd += ["-ss", f"{start_frame / source.fps:.4f}"]
            cmd += ["-i", source.path]
        filters = []
        if every > 1:
            filters.append(f"select='not(mod(n\\,{every}))'")
        if (w, h) != (source.width, source.height):
            filters.append(f"scale={w}:{h}:flags=lanczos")
        if filters:
            cmd += ["-vf", ",".join(filters)]
        if every > 1:
            cmd += ["-fps_mode", "passthrough"]
        cmd += ["-an", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self._err, stdin=subprocess.DEVNULL,
                                     bufsize=self.fsz * 2, creationflags=NO_WINDOW)
        # Live sources: a reader thread keeps only the newest frame, so a slow
        # model drops frames instead of falling further and further behind.
        self._latest = None
        self._cond = threading.Condition()
        self._eof = False
        if source.live:
            threading.Thread(target=self._pump, daemon=True).start()

    def _read_raw(self):
        buf = self.proc.stdout.read(self.fsz)
        return buf if buf and len(buf) == self.fsz else None

    def _pump(self):
        while True:
            buf = self._read_raw()
            with self._cond:
                if buf is None:
                    self._eof = True
                    self._cond.notify_all()
                    return
                self._latest = buf
                self._cond.notify_all()

    def _split(self, buf):
        w, h = self.w, self.h
        a = np.frombuffer(buf, np.uint8)
        y = a[:w * h].reshape(h, w)
        u = a[w * h:w * h * 5 // 4].reshape(h // 2, w // 2)
        v = a[w * h * 5 // 4:].reshape(h // 2, w // 2)
        return y, u, v

    def read(self):
        """Next frame as (y, u, v), or None at the end of the stream."""
        if self.src.live:
            with self._cond:
                while self._latest is None and not self._eof:
                    self._cond.wait(1.0)
                buf, self._latest = self._latest, None
            if buf is None:
                return None
        else:
            buf = self._read_raw()
            if buf is None:
                return None
        self.index += 1
        return self._split(buf)

    def skip(self):
        """Discard one frame (cheaper than read when catching up)."""
        if self._read_raw() is None:
            return False
        self.index += 1
        return True

    def error_text(self):
        try:
            self._err.seek(0)
            return self._err.read().decode(errors="replace").strip()[-400:]
        except (OSError, ValueError):
            return ""

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.stdout.close()
            self.proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass
        self._err.close()


class Recorder:
    """Writes RGB frames to an H.264 MP4 through ffmpeg."""

    def __init__(self, path, w, h, fps):
        self.path, self.w, self.h = path, w, h
        self.frames = 0
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)

    def write(self, rgb):
        if rgb.shape[:2] != (self.h, self.w):
            return
        try:
            self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
            self.frames += 1
        except (BrokenPipeError, OSError):
            pass

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
