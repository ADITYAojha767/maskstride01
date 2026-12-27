<a href="https://maskstride.vercel.app/"><img src="docs/overlap.svg" width="100%" alt="Maskstride — open the live website"></a>

[![Check](https://github.com/Bloodstride-Labs/maskstride/actions/workflows/check.yml/badge.svg)](https://github.com/Bloodstride-Labs/maskstride/actions/workflows/check.yml) · [Image lab](https://maskstride.vercel.app/#vision) · [Mask overlap](https://maskstride.vercel.app/#demo) · [Downloads](https://github.com/Bloodstride-Labs/maskstride/releases/latest) · [Benchmarks](BENCHMARKS.md) · [Architecture](ARCHITECTURE.md)

**Maskstride is a computer vision library written in Blood.** Select colors, segment images, clean binary masks, label connected components, and score entire batches with IoU and Dice. The Python interface accepts NumPy arrays. The same Blood code runs in the browser through WebAssembly.

## 0.3.0 candidate

Build this branch to use [camera capture, file processing and contours](docs/video-and-contours.md). The public downloads below remain at 0.2.0 until release.

```sh
python -m pip install -r requirements.txt
python build.py
python process_video.py --pattern --limit 120 --output outlines.mp4
```

```python
import maskstride as ms

with ms.VideoCapture("outlines.mp4") as video:
    for frame in video:
        gray = ms.cvtColor(frame, ms.COLOR_BGR2GRAY)
        _, mask = ms.threshold(gray, 0, 255, ms.THRESH_OTSU)
        curves, hierarchy = ms.findContours(mask, ms.RETR_EXTERNAL, ms.CHAIN_APPROX_SIMPLE)
        print([ms.contourArea(c) for c in curves])
```

For camera input, enumerate devices with `python process_video.py --list-cameras`. Opening a camera is explicit. PyAV supplies FFmpeg I/O, and Blood performs the image processing, contour tracing and geometry. The browser preview processes local video and optional camera frames on device.

## Try the published 0.2.0 release

Install from the GitHub release. Both Python wheels require an x86-64-v3 CPU and 64-bit Python 3.10 or later. The Linux wheel was built and tested on Ubuntu 24.04 and makes no manylinux compatibility claim. The npm archive uses WebAssembly SIMD and exposes image processing and single-pair scores. See [the JavaScript example](wasm/README.md).

```sh
# Windows
python -m pip install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.2.0/maskstride-0.2.0-py3-none-win_amd64.whl
# Linux
python -m pip install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.2.0/maskstride-0.2.0-py3-none-linux_x86_64.whl
```

```sh
npm install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.2.0/maskstride-0.2.0.tgz
```

### Process a photograph

```python
import maskstride as ms

bgr = ms.imread("photo.jpg")
if bgr is None:
    raise FileNotFoundError("photo.jpg")
gray = ms.cvtColor(bgr, ms.COLOR_BGR2GRAY)
cutoff, binary = ms.threshold(gray, 0, 255, ms.THRESH_BINARY | ms.THRESH_OTSU)
mask = ms.morphologyEx(binary, ms.MORPH_OPEN)
n, labels, stats, centers = ms.connectedComponentsWithStats(mask)
print(n - 1, "foreground regions", ms.measure(mask))
ms.imwrite("mask.png", mask)
```

[Supported operations and differences from OpenCV](docs/vision.md) · [Command-line example](segment.py) · [Release notes](CHANGELOG.md)

OpenCV is used only for reference tests. The native kernels process uint8 images. Pillow provides file decoding and encoding. From a clone, run `python segment.py photo.jpg mask.png` to create a binary mask and print a JSON report.

### Portable Windows folder

For **Windows x64 with x86-64-v3 support** (including AVX2), unpack the Windows release archive and open a terminal inside the extracted directory. Use a 64-bit Python installation and run `python -m pip install -r requirements.txt`, then `python -m unittest -v`. The module and DLL must stay together. This is a portable folder, not a PyPI package.

```python
import numpy as np
import maskstride as ms

a = np.array([[1, 1], [0, 0]], dtype=np.uint8)
b = np.array([[0, 1], [1, 0]], dtype=np.uint8)
print(ms.pairwise(a, b))                 # [[0.33333333]]
print(ms.pairwise(a, b, metric="dice"))  # [[0.5]]
```

For a tracker, cache the previous frame and reuse the result.

```python
previous = ms.pack(np.stack([a, b]))
current = ms.pack(np.stack([b, a]))
scores = ms.pairwise(previous, current)
for start, rows in ms.blocks(previous, current, rows=1):
    print(start, rows)
```

- Use H × W or N × H × W bool or uint8 arrays. Nonzero means foreground. Threshold floating-point model outputs first. Strided arrays may require a copy.
- Matrices are float64. Each row corresponds to a left mask and each column to a right mask. Both masks empty gives zero. Spatial dimensions must match and be positive. Empty batches are supported.
- `pack` takes an immutable snapshot. Keep the original arrays unchanged during a call. `blocks` bounds output allocation by row count. Use `packed.areas` and `packed.nbytes` to inspect a batch.
- This CPU release handles uint8 images and binary masks. It leaves model inference, tracking assignments and COCO crowd rules to the caller.

## Performance

The candidate had lower median latency than OpenCV in all 18 existing CPU comparisons on one Intel Core i5-13420H laptop. The narrowest difference was 3.9% lower median latency for binary thresholding. OpenCV had the better p95 for that case. These are local workflow measurements, not a general ranking of the libraries.

| Workload | Maskstride | OpenCV |
| --- | ---: | ---: |
| Foreground count and box, eight masks | 0.442 ms | 0.708 ms |
| Binary threshold, eight masks | 0.369 ms | 0.384 ms |
| Full segmentation pipeline, eight photos | 36.32 ms | 47.16 ms |
| One 128 × 128 pair including packing | 53.55 µs | 89.30 µs |
| 184 comparisons across eight scenes including packing | 9.15 ms | 42.51 ms |

[All 15 overlap comparisons](BENCHMARKS.md) · [Three image workflows](docs/vision.md#measurements) · [Raw overlap samples](results.json) · [Raw image samples](vision-results.json)

The Rust package ultrafast-pycocotools won the prepared 32 × 32 object comparison. Camera and video throughput are outside these benchmark claims.

## Build from source

Use [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25), Clang 16+ and 64-bit Python 3.12. On Windows install MSVC C++ Build Tools, Windows SDK and LLVM with lld-link. Put the toolchain on PATH. Start in the repository root.

```sh
python -m pip install -r requirements.txt
python build.py
python -m unittest -v
```

The build runs Blood check, lint and tests, then produces a shared library beside the adapter. The optimized CPython 3.11+ path also builds a small C buffer adapter from Python development headers. All kernels are in Blood. Set MASKSTRIDE_CTYPES=1 to exercise the ctypes path. For differential tests, install the additional packages in bench-requirements.txt. Blood users can call `pack`, `single` and `pairwise` in the [native package](native/lib.blood) directly. C callers can use the [generated header](maskstride.h). The foreign interface reserves 0 for traps and negative results for errors. Most calls return 1 on success. Labeling returns the label count and thresholding returns the cutoff plus one. Contour status 2 requests larger buffers using the two returned sizes. Do not consume partial image results.

For the interactive example, use LLVM with wasm-ld on PATH, Node.js for the smoke check and a WebAssembly SIMD browser.

```sh
cd native
blood build maskstride --target wasm32-unknown-unknown --emit cdylib -o ../site/maskstride.wasm
cd ..
node verify_wasm.js
node wasm/test.mjs
python -m http.server 8000 --directory site
```

Open http://localhost:8000. The static site uses no upload service. All demo inputs stay in your browser.

## Contributing

[Maintenance and release process](MAINTAINING.md) · [Security reporting](SECURITY.md)

[Report a reproducible problem](https://github.com/Bloodstride-Labs/maskstride/issues) or [share benchmark results](CONTRIBUTING.md). Hardware diversity and realistic mask batches are particularly useful. [Bloodstride Labs](https://bloodstride-labs.vercel.app) also maintains a [research roadmap](https://github.com/Bloodstride-Labs/.github/blob/main/PROJECTS.md).

[MIT](LICENSE) · Harshit Gupta · [Blood runtime license](site/BLOOD-LICENSE.txt)
