"""Download / convert a video into raw YUV420 test files for the upscaler.

For a fair test the video is used as ground truth: it is downscaled 2x to make
the low-resolution input, which the project then upscales back so the result
can be compared with the real thing.

    python tools/prepare_video.py                      # default: Xiph "hall_monitor" CCTV clip
    python tools/prepare_video.py my_video.mp4 --max-frames 150
    python tools/prepare_video.py https://example.com/clip.y4m --name clip
    python tools/prepare_video.py --hd                 # 1080p clips for FSRCNN Studio

Writes to share/test/<name>/:
    <name>_ref_<W>x<H>.yuv   original frames (ground truth)
    <name>_low_<w>x<h>.yuv   2x downscaled input for fsrcnn
Requires ffmpeg and ffprobe on PATH.
"""
import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = "https://media.xiph.org/video/derf/y4m/hall_monitor_cif.y4m"
# 10-second 1080p clips (about 5 MB each) used by FSRCNN Studio for 360p/480p/720p tests
HD_CLIPS = [f"https://test-videos.co.uk/vids/{p}" for p in (
    "jellyfish/mp4/h264/1080/Jellyfish_1080_10s_5MB.mp4",
    "bigbuckbunny/mp4/h264/1080/Big_Buck_Bunny_1080_10s_5MB.mp4",
    "sintel/mp4/h264/1080/Sintel_1080_10s_5MB.mp4",
)]


def need(tool):
    if not shutil.which(tool):
        sys.exit(f"{tool} not found on PATH - install ffmpeg first")


def download(url, dest):
    if dest.exists():
        print(f"using cached {dest.relative_to(ROOT)}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "fsrcnn-test-prep"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)
    return dest


def probe_size(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"])


def ffmpeg_raw(src, dst, vf, max_frames):
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src)]
    if max_frames:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-vf", vf, "-pix_fmt", "yuv420p", "-f", "rawvideo", str(dst)]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default=DEFAULT_URL, help="video file or http(s) URL")
    ap.add_argument("--name", help="output name (default: from the source file name)")
    ap.add_argument("--max-frames", type=int, default=0, help="limit number of frames")
    ap.add_argument("--hd", action="store_true",
                    help="just download the 1080p test clips for FSRCNN Studio into share/downloads")
    ap.add_argument("--max-width", type=int, default=704,
                    help="shrink larger videos to this ground-truth width first (default 704), "
                         "so a test runs in seconds rather than minutes")
    args = ap.parse_args()
    if args.hd:
        for url in HD_CLIPS:
            download(url, ROOT / "share" / "downloads" / url.rsplit("/", 1)[1])
        print("done - start the app with:  python -m studio")
        return
    need("ffmpeg")
    need("ffprobe")

    src = args.source
    if src.startswith(("http://", "https://")):
        src = download(src, ROOT / "share" / "downloads" / Path(src.split("?")[0]).name)
    src = Path(src)
    if not src.exists():
        sys.exit(f"not found: {src}")
    name = args.name or src.stem.replace("_cif", "")

    w, h = probe_size(src)
    if w > args.max_width:
        h = round(h * args.max_width / w)
        w = args.max_width
    # Ground truth must be a multiple of 4 so the half-size input is valid YUV420.
    W, H = w - w % 4, h - h % 4
    lw, lh = W // 2, H // 2

    out = ROOT / "share" / "test" / name
    out.mkdir(parents=True, exist_ok=True)
    ref = out / f"{name}_ref_{W}x{H}.yuv"
    low = out / f"{name}_low_{lw}x{lh}.yuv"

    scale_ref = f"scale={W}:{H}:flags=lanczos" if (W, H) != probe_size(src) else "null"
    ffmpeg_raw(src, ref, scale_ref, args.max_frames)
    # Downscale the ground truth itself so input and reference line up exactly.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                    "-s", f"{W}x{H}", "-i", str(ref), "-vf", f"scale={lw}:{lh}:flags=bicubic",
                    "-pix_fmt", "yuv420p", "-f", "rawvideo", str(low)], check=True)

    frames = ref.stat().st_size // (W * H * 3 // 2)
    exe = "bin\\fsrcnn.exe" if sys.platform == "win32" else "bin/fsrcnn"
    up = out / f"{name}_fsrcnn_{W}x{H}.yuv"
    print(f"\n{frames} frames ready in {out.relative_to(ROOT)}")
    print(f"  ground truth : {ref.name}  ({W}x{H})")
    print(f"  input        : {low.name}  ({lw}x{lh})")
    print("\nnext:")
    print(f"  {exe} -s {lw}x{lh} {low.relative_to(ROOT)} {up.relative_to(ROOT)}")
    print("  python bin/GUI.py   (input/reference/size are filled in from the file names)")


if __name__ == "__main__":
    main()
