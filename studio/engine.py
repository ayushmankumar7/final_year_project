"""ctypes wrapper around the C FSRCNN library, plus any-size upscaling on top of it."""
import ctypes as ct
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
LIB_NAME = {"win32": "fsrcnn.dll", "darwin": "fsrcnn.dylib"}.get(sys.platform, "fsrcnn.so")

NEAREST, BILINEAR, BICUBIC, LANCZOS = Image.NEAREST, Image.BILINEAR, Image.BICUBIC, Image.LANCZOS

_lib = None


def load_library():
    global _lib
    if _lib is not None:
        return _lib
    path = ROOT / "bin" / LIB_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - build the project first (run 'scons' in {ROOT})")
    lib = ct.CDLL(str(path))
    vp, i = ct.c_void_p, ct.c_int
    lib.fsrcnn_create.argtypes = [i, i]
    lib.fsrcnn_create.restype = vp
    lib.fsrcnn_destroy.argtypes = [vp]
    lib.fsrcnn_upscale_plane.argtypes = [vp, vp, i, vp, i]
    lib.fsrcnn_set_threads.argtypes = [i]
    lib.fsrcnn_get_threads.restype = i
    lib.fsrcnn_num_procs.restype = i
    lib.fsrcnn_i420_to_rgb.argtypes = [vp, i, vp, vp, i, i, i, vp, i]
    _lib = lib
    return lib


def _ptr(a):
    return a.ctypes.data_as(ct.c_void_p)


class Engine:
    """One engine per worker thread (contexts are not shared between threads)."""

    MAX_CONTEXTS = 3

    def __init__(self):
        self.lib = load_library()
        self._ctx = OrderedDict()

    # threads are a process-wide setting of the library
    @property
    def num_procs(self):
        return self.lib.fsrcnn_num_procs()

    @property
    def threads(self):
        return self.lib.fsrcnn_get_threads()

    def set_threads(self, n):
        self.lib.fsrcnn_set_threads(int(n))

    def _context(self, w, h):
        key = (w, h)
        if key in self._ctx:
            self._ctx.move_to_end(key)
            return self._ctx[key]
        while len(self._ctx) >= self.MAX_CONTEXTS:
            _, old = self._ctx.popitem(last=False)
            self.lib.fsrcnn_destroy(old)
        ctx = self.lib.fsrcnn_create(w, h)
        if not ctx:
            raise MemoryError(f"not enough memory for a {w}x{h} FSRCNN pass")
        self._ctx[key] = ctx
        return ctx

    def upscale2x(self, y):
        """One FSRCNN pass on an 8-bit luma plane: (h, w) -> (2h, 2w)."""
        y = np.ascontiguousarray(y, dtype=np.uint8)
        h, w = y.shape
        out = np.empty((2 * h, 2 * w), np.uint8)
        self.lib.fsrcnn_upscale_plane(self._context(w, h), _ptr(y), w, _ptr(out), 2 * w)
        return out

    def to_rgb(self, yuv):
        y, u, v = (np.ascontiguousarray(p) for p in yuv)
        h, w = y.shape
        rgb = np.empty((h, w, 3), np.uint8)
        self.lib.fsrcnn_i420_to_rgb(_ptr(y), w, _ptr(u), _ptr(v), u.shape[1], w, h, _ptr(rgb), 3 * w)
        return rgb

    def close(self):
        while self._ctx:
            _, ctx = self._ctx.popitem()
            self.lib.fsrcnn_destroy(ctx)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- resizing

def resize_plane(p, w, h, method):
    if p.shape == (h, w):
        return p
    return np.asarray(Image.fromarray(np.ascontiguousarray(p)).resize((w, h), method))


def resize_yuv(yuv, w, h, method):
    y, u, v = yuv
    cw, ch = (w + 1) // 2, (h + 1) // 2
    return resize_plane(y, w, h, method), resize_plane(u, cw, ch, method), resize_plane(v, cw, ch, method)


def fsrcnn_passes(in_w, in_h, out_w, out_h):
    n = 0
    while in_w < out_w or in_h < out_h:
        in_w, in_h, n = 2 * in_w, 2 * in_h, n + 1
    return n


def fsrcnn_resize(engine, yuv, w, h):
    """Upscale to any size: repeated 2x FSRCNN passes on luma until the target is
    reached, then an exact Lanczos resample to (w, h). Chroma is resized bicubically.
    Returns (yuv, passes)."""
    y, u, v = yuv
    passes = 0
    while y.shape[1] < w or y.shape[0] < h:
        y = engine.upscale2x(y)
        passes += 1
    y = resize_plane(y, w, h, LANCZOS)
    cw, ch = (w + 1) // 2, (h + 1) // 2
    return (y, resize_plane(u, cw, ch, BICUBIC), resize_plane(v, cw, ch, BICUBIC)), passes


# --------------------------------------------------------------------------- metrics

def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse <= 1e-10 else float(10 * np.log10(255.0 ** 2 / mse))


def _box(x, r):
    """Mean over (2r+1)^2 windows, 'valid' region, via integral image."""
    s = np.pad(x, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    k = 2 * r + 1
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / (k * k)


def ssim(a, b, r=3):
    """Mean SSIM on luma with a 7x7 uniform window."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = _box(a, r), _box(b, r)
    va = _box(a * a, r) - ma * ma
    vb = _box(b * b, r) - mb * mb
    cov = _box(a * b, r) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s.mean())


def _inferno_lut():
    stops = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
                      [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]], np.float32)
    x = np.linspace(0, len(stops) - 1, 256)
    lo = np.floor(x).astype(int).clip(0, len(stops) - 2)
    t = (x - lo)[:, None]
    return (stops[lo] * (1 - t) + stops[lo + 1] * t).astype(np.uint8)


_LUT = _inferno_lut()


def heatmap_gain(err_ref):
    """Gain that maps the 99.5th percentile of an error image to near the top of the scale."""
    return 220.0 / max(2.0, float(np.percentile(err_ref, 99.5)))


def abs_error(a, ref):
    return np.abs(a.astype(np.int16) - ref.astype(np.int16))


def error_heatmap(a, ref, gain=6.0):
    """|a - ref| on luma, amplified, as an RGB heat map."""
    err = abs_error(a, ref).astype(np.float32) * gain
    return _LUT[np.clip(err, 0, 255).astype(np.uint8)]
