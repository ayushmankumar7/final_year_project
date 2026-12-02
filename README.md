![Github all releases](https://img.shields.io/github/downloads/ayushmankumar7/final_year_project/total?style=plastic)
# B. Tech Final Year Project: FSRCNN video super-resolution in C

Upscale low-resolution CCTV footage 2x (for example QCIF 176x144 to CIF 352x288) with
deep learning, on raw YUV420 video. The network ([FSRCNN](https://arxiv.org/abs/1608.00367))
was trained in Python, and inference is written from scratch in plain C, with no ML
libraries at runtime.

> **Versions**
> - **`master`** (this branch) is the updated version from **2 December 2026**. It fixes bugs, runs about 40× faster, has a
>   proper build and command-line tool, and adds **FSRCNN Studio**, a live desktop demo and test app. See
>   [2026 update](#2026-update) below.
> - **[`legacy-2022`](https://github.com/ayushmankumar7/final_year_project/tree/legacy-2022)** keeps the original
>   final year project exactly as submitted in **2022** (B.Tech, 2018–2022).

## Results

The Akiyo clip in `share/` was downscaled 2x, then upscaled back by each method.
The table shows the Y-channel PSNR against the original (`python tools/eval.py share/akiyo_qcif.yuv --frames 300`):

| Method            | PSNR (dB) |
|-------------------|-----------|
| Nearest neighbour | 29.96     |
| Bicubic           | 31.66     |
| **FSRCNN (this)** | **36.46** |

Speed for QCIF to CIF, 300 frames, 12-thread CPU:

| Version                        | Time   | Frames/s |
|--------------------------------|--------|----------|
| 2022 original                  | 69 s   | 4.3      |
| Current, 1 thread              | 6 s    | 51       |
| Current, all cores (OpenMP)    | 1.3–1.9 s | 155–230 |

## Build

You need a C compiler (GCC/MinGW recommended; Clang and MSVC also work, but MSVC
builds are about 5x slower) and either SCons or CMake.

```
pip install -r requirements.txt
scons            # builds bin/fsrcnn(.exe) and bin/fsrcnn.dll / fsrcnn.so
```

or

```
cmake -S . -B build -G Ninja      # add -DFSRCNN_NATIVE=OFF for a portable binary
cmake --build build
```

## FSRCNN Studio (live demo app)

```
pip install -r requirements.txt
scons                                   # builds the engine (bin/fsrcnn.dll)
python tools/prepare_video.py           # optional: CCTV test clip
python -m studio
```

A desktop app that runs the C engine **live**. Each frame is decoded, upscaled and shown as
the video plays, with no processing step beforehand.

- **Any resolution pair**, for example 360p → 480p, 720p → 1080p, or 1080p → 4K. FSRCNN is a 2× model, so the
  app runs as many 2× passes as needed and then resamples precisely to the target size.
- **Measured against ground truth.** When the source is larger than the output, the input is made by
  downscaling the source, and live PSNR shows FSRCNN against bicubic, Lanczos or nearest.
- **Views:** draggable before/after split, side by side, FSRCNN only, and an error heatmap.
  Wheel to zoom (up to 32×), drag to pan.
- **Real-time or every frame.** Real-time keeps the source clock and drops frames when the model falls
  behind, like a camera would. Every frame runs as fast as possible. A threads slider controls the core count.
- **Live metrics:** throughput, model latency, PSNR and its difference from the baseline, dropped frames.
- **Record** the current view to MP4, and save **snapshots** (`share/test/recordings`, `share/test/snapshots`).
- **Sources:** the test clips in `share/`, any video file, or a webcam (Windows).
- **Lab tab:**
  - *Speed stress test*: 144p to 1080p input, on 1 thread, half and all cores.
  - *Quality sweep*: 8 scenarios, comparing nearest, bicubic, Lanczos and FSRCNN on PSNR and SSIM.
  - Results can be copied as Markdown or saved as CSV.

`python tools/prepare_video.py --hd` downloads three 10-second 1080p test clips (Jellyfish, Big Buck Bunny,
Sintel; about 5 MB each, from test-videos.co.uk). They have ground truth for every scenario up to 1080p.

## Try it on a real CCTV clip

```
python tools/prepare_video.py      # downloads Xiph's "hall_monitor" CIF clip, makes a 176x144 input
python bin/GUI.py share/test/hall_monitor/hall_monitor_low_176x144.yuv
```

Click **Convert**. When it finishes, a viewer opens with two panes side by side
(FSRCNN, bicubic, nearest or the original footage), pixel zoom, playback, per-frame
PSNR against the original, and *Save PNG*. On this clip FSRCNN scores 31.89 dB
against 28.76 dB for bicubic (+3.1 dB). `prepare_video.py` also accepts your own
files or URLs (`python tools/prepare_video.py my.mp4`), and the GUI can open
`.mp4`/`.y4m` files directly (needs ffmpeg).

## Run

Command line:

```
bin/fsrcnn share/akiyo_qcif.yuv akiyo_cif.yuv               # QCIF -> CIF
bin/fsrcnn -s 352x288 input_cif.yuv output_4cif.yuv         # any even size
bin/fsrcnn -s 640x360 -n 100 -t 4 in.yuv out.yuv            # 100 frames, 4 threads
```

The input must be raw planar YUV420 (I420). The frame count is worked out from the
file size. To convert other formats, use ffmpeg:
`ffmpeg -i video.mp4 -pix_fmt yuv420p -f rawvideo in.yuv`, then afterwards
`ffmpeg -f rawvideo -pix_fmt yuv420p -s 352x288 -i out.yuv out.mp4`.

GUI:

```
python bin/GUI.py
```

To view the output, use `etc/yuvplayer.exe` or `ffplay -f rawvideo -pixel_format yuv420p -video_size 352x288 out.yuv`.

From Python, through the shared library: see `test/dll_test.py`.

## How it works

The Y (brightness) channel goes through FSRCNN. U and V are upscaled by pixel replication.

```
conv 5x5   1 -> 56  PReLU   feature extraction
conv 1x1  56 -> 12  PReLU   shrinking
conv 3x3  12 -> 12  PReLU   x4 mapping
conv 1x1  12 -> 56  PReLU   expanding
deconv 9x9 56 -> 1, stride 2 upscaling
```

| File | Purpose |
|------|---------|
| `src/main.c` | Command line tool |
| `src/video.c` | YUV420 file reading/writing, chroma upscaling |
| `src/model.c` | The FSRCNN network |
| `src/ops.c` | Padding, convolution + PReLU, transposed convolution |
| `src/fsrcnn_weights.c` | Weights, generated from `includes/pretrained/*.txt` by `tools/gen_weights.py` |
| `includes/fsrcnn.h` | Public C API (also exported from the DLL) |
| `tools/eval.py` | PSNR comparison against bicubic/nearest |

## 2026 update

- **Fixed:** the bottom border of every frame was built from uninitialised memory, which caused visible artefacts in the last rows.
- **Fixed:** rounding to 8 bits had a gap at exactly 255 and looped 255 times per pixel.
- **Fixed:** the weights were re-read from 15 text files for every frame, and only worked when the program was run from `bin/`. They are now compiled into the binary.
- **Fixed:** the frame size and count were hard-coded (176x144, 300 frames). Any even size now works, and the whole file is processed.
- **Fixed:** the `run()` function exported from the DLL was never defined, and the GUI pointed at a hard-coded `F:\` path.
- **Fixed:** missing files, bad arguments and write errors are now reported instead of ignored.
- **Faster:** float instead of double, vectorisable loops with no bounds checks, a gather-form deconvolution, and OpenMP threads. The output matches the original computation (with the border fix) to within ±1 grey level on 0.002% of pixels.
- Builds with SCons or CMake, on Windows, Linux and macOS.

# Project Completed!
Feel free to fork, clone, contribute to the project. Take this project further. Integrate GPU usability. Do the F you want!!! Enjoyy!!
