"""Call the shared library from Python with ctypes.

Build first (scons, or cmake), then:  python test/dll_test.py
"""
import ctypes as ct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIB_NAME = {"win32": "fsrcnn.dll", "darwin": "fsrcnn.dylib"}.get(sys.platform, "fsrcnn.so")


def load():
    lib = ct.CDLL(str(ROOT / "bin" / LIB_NAME))
    lib.fsrcnn_upscale_yuv420_file.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_int,
                                               ct.c_int, ct.c_int]
    lib.fsrcnn_upscale_yuv420_file.restype = ct.c_int
    lib.fsrcnn_strerror.argtypes = [ct.c_int]
    lib.fsrcnn_strerror.restype = ct.c_char_p
    return lib


def main():
    lib = load()
    src = ROOT / "share" / "akiyo_qcif.yuv"
    dst = ROOT / "test" / "output.yuv"
    # Paths must be passed as bytes: a Python str would arrive as wchar_t*.
    n = lib.fsrcnn_upscale_yuv420_file(str(src).encode(), str(dst).encode(), 176, 144, 10, 1)
    if n < 0:
        raise SystemExit(f"error: {lib.fsrcnn_strerror(n).decode()}")
    expected = 10 * 352 * 288 * 3 // 2
    assert dst.stat().st_size == expected, (dst.stat().st_size, expected)
    print(f"ok: {n} frames -> {dst}")


if __name__ == "__main__":
    main()
