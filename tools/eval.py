"""Measure how much FSRCNN improves over plain interpolation.

The clip is downscaled 2x (bicubic), upscaled back with FSRCNN, bicubic and
nearest-neighbour, and each result is compared with the original frames
(PSNR of the Y channel, higher is better).

    python tools/eval.py share/akiyo_qcif.yuv --size 176x144 --frames 30

Requires numpy and Pillow, and a built bin/fsrcnn(.exe).
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "bin" / ("fsrcnn.exe" if sys.platform == "win32" else "fsrcnn")


def read_i420(path, w, h, frames):
    fsz = w * h * 3 // 2
    data = np.fromfile(path, np.uint8)
    n = min(frames, data.size // fsz)
    out = []
    for f in range(n):
        fr = data[f * fsz:(f + 1) * fsz]
        y = fr[:w * h].reshape(h, w)
        u = fr[w * h:w * h * 5 // 4].reshape(h // 2, w // 2)
        v = fr[w * h * 5 // 4:].reshape(h // 2, w // 2)
        out.append((y, u, v))
    return out


def resize(plane, w, h, method):
    return np.asarray(Image.fromarray(plane).resize((w, h), method))


def psnr(a, b, shave=0):
    if shave:
        a, b = a[shave:-shave, shave:-shave], b[shave:-shave, shave:-shave]
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="raw I420 clip used as ground truth")
    ap.add_argument("--size", default="176x144", help="WxH of the input (default 176x144)")
    ap.add_argument("--frames", type=int, default=30, help="frames to evaluate (default 30)")
    args = ap.parse_args()

    w, h = map(int, args.size.lower().split("x"))
    if w % 4 or h % 4:
        sys.exit("width and height must be multiples of 4 so the half-size clip is valid YUV420")
    lw, lh = w // 2, h // 2
    frames = read_i420(args.input, w, h, args.frames)
    if not frames:
        sys.exit("no complete frames in input")

    with tempfile.TemporaryDirectory() as tmp:
        low = Path(tmp) / "low.yuv"
        up = Path(tmp) / "up.yuv"
        with open(low, "wb") as f:
            for y, u, v in frames:
                for p, pw, ph in ((y, lw, lh), (u, lw // 2, lh // 2), (v, lw // 2, lh // 2)):
                    f.write(resize(p, pw, ph, Image.BICUBIC).tobytes())
        subprocess.run([str(EXE), "-q", "-s", f"{lw}x{lh}", str(low), str(up)], check=True)
        sr = read_i420(up, w, h, len(frames))
        lows = read_i420(low, lw, lh, len(frames))

    results = {"FSRCNN": [], "bicubic": [], "nearest": []}
    shaved = {k: [] for k in results}
    for (gt, _, _), (sr_y, _, _), (lo, _, _) in zip(frames, sr, lows):
        cand = {
            "FSRCNN": sr_y,
            "bicubic": resize(lo, w, h, Image.BICUBIC),
            "nearest": resize(lo, w, h, Image.NEAREST),
        }
        for k, img in cand.items():
            results[k].append(psnr(gt, img))
            shaved[k].append(psnr(gt, img, shave=4))

    print(f"{len(frames)} frame(s), {lw}x{lh} -> {w}x{h}, Y-channel PSNR (dB)")
    print(f"{'method':<10}{'full frame':>12}{'4px border cropped':>22}")
    for k in results:
        print(f"{k:<10}{np.mean(results[k]):>12.2f}{np.mean(shaved[k]):>22.2f}")
    gain = np.mean(shaved["FSRCNN"]) - np.mean(shaved["bicubic"])
    print(f"\nFSRCNN vs bicubic: {gain:+.2f} dB")


if __name__ == "__main__":
    main()
