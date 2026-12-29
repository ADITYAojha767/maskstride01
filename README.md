<a href="https://maskstride.vercel.app/"><img src="docs/overlap.svg" width="100%" alt="Maskstride — open the live website"></a>

[![Check](https://github.com/Bloodstride-Labs/maskstride/actions/workflows/check.yml/badge.svg)](https://github.com/Bloodstride-Labs/maskstride/actions/workflows/check.yml) · [Image lab](https://maskstride.vercel.app/#vision) · [Mask overlap](https://maskstride.vercel.app/#demo) · [Downloads](https://github.com/Bloodstride-Labs/maskstride/releases/latest) · [Benchmarks](BENCHMARKS.md) · [Architecture](ARCHITECTURE.md)

**Maskstride 0.3.0** is a computer vision library written in Blood. Open a camera or video, segment a frame, trace outlines and holes, and compare batches of masks with IoU or Dice. Try the [interactive lab](https://maskstride.vercel.app/#vision) with a local video. The browser processes the frames on your device.

**Try it offline** · [Count bright objects in a tiny image](examples/first-run.mjs) · [Find an open starter task](https://github.com/Bloodstride-Labs/maskstride/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+-linked%3Apr+label%3A%22good+first+issue%22)

Generate a grayscale image in memory and separate foreground regions without a camera. From this checkout with Node.js 22+, run `node examples/first-run.mjs`. Expect `2 objects, 8 pixels`.

**[Open the workbench · Measure objects in a photo](https://maskstride.vercel.app/workbench/)**

Separate foreground from background, inspect each detected object and download a binary PNG mask with a JSON measurement table. Use a PNG, JPEG or WebP up to four megapixels and 16 MiB. Bright or dark pixels can form the foreground. The area filter affects the table only.

For a local preview, run `python -m http.server 8000 --bind 127.0.0.1 --directory site` from this checkout and open [the local workbench](http://127.0.0.1:8000/workbench/). Run `node tests/workbench.mjs` to exercise the sample and error cases.

## Measure objects and trace outlines in grayscale image files

Load a binary PGM image and export a foreground count, bounding box, component count and per-contour geometry. Use an explicit threshold for repeatable comparisons or let Otsu choose it.

~~~sh
node tools/objects.mjs examples/input.pgm 127
~~~

Run from the repository root with Node.js 22 or newer. The result goes to standard output. Redirect it to a new file to use it in another tool. The command accepts regular files up to 64 MiB. Provide one P5 image with maxval 255, at most 4,194,304 pixels and up to 20,000 foreground components. The optional cutoff is auto or 0–255. External contour areas are geometric areas and may differ from the number of foreground pixels.

Import the named function `run` from `./tools/objects.mjs` for programmatic use. See [the workflow tests](tests/workflow.mjs) for input and output examples.

## Track a short sequence from a checkout

Use Node 22+ with the current source tree. These APIs are newer than the 0.3.0 packages. The example uses the same test image twice to verify persistent IDs.

~~~sh
node tools/track.mjs 0.25 1 examples/input.pgm examples/input.pgm
~~~

Supply 1–500 grayscale P5 frames in chronological order with identical dimensions. Each frame uses Otsu thresholding and eight-connected components. The JSON event table contains zero-based frames, persistent IDs, births, matches and exits. Observations include a box, area and centroid. An exit records the last observed frame. Each input file is limited to 8 MiB and 4,194,304 pixels.

For binary images call vision.measureComponents(image, 4 or 8). It reports foreground objects in label order, excluding background and holes. Object IDs are local to each frame. Create a persistent session with vision.createTracker({minIoU: 0.25, maxMissed: 1}). Push one array of [x,y,width,height] boxes per frame, including an empty list for a missed frame. Coordinates must be nonnegative signed 32-bit integers and sizes positive. Call finish() once at the end to flush active tracks.

The Blood kernel projects each box with constant velocity from its last two observations. In ascending track ID order it takes the highest IoU still available at or above the threshold, breaking ties by detection order. This greedy policy can switch identities during merged detections, abrupt turns or long occlusions. It does not infer hidden objects. The tracker keeps at most 1,024 active tracks and accepts up to 1,024 detections per frame. Use a threshold in (0,1] and a missed-frame budget from 0 to 10,000. An invalid frame leaves the session unchanged.

For C callers ms_associate accepts eight int32 words per track (x, y, width, height, dx, dy, elapsed frames between observations, frames since last observation), four per detection and a separate output buffer of track count plus detection count. Both elapsed counts must be positive. On success it returns 1 and writes zero-based detection indices or −1 in the track prefix. The tail is scratch. Invalid inputs return −1 before writes.

## Install

Use a **64-bit x86-64-v3 CPU** with AVX2 and **CPython 3.11 or newer** for the native packages. We recommend Python 3.12+ for current camera enumeration support. The Linux build was tested on Ubuntu 24.04. For JavaScript, use a WebAssembly SIMD runtime such as Node.js 18+.

Install [Maskstride 0.3.0 from PyPI](https://pypi.org/project/maskstride/0.3.0/) on Windows x64 or Linux x64 with glibc 2.36+. Both wheels require an x86-64-v3 processor.

```sh
python -m pip install maskstride==0.3.0
```

For JavaScript, install [Maskstride on npm](https://www.npmjs.com/package/maskstride) with Node.js 18+ or a bundler targeting browsers with WebAssembly SIMD.

```sh
npm install maskstride@0.3.0
```

Use `npm install maskstride` to follow the latest release. Save this example as `example.mjs` and run `node example.mjs` to check an installation.

```js
import { load } from "maskstride";

const overlap = await load();
const a = Uint8Array.of(1, 1, 0, 0);
const b = Uint8Array.of(0, 1, 1, 0);
console.log(overlap(a, b));          // 0.3333333333333333
console.log(overlap(a, b, "dice"));  // 0.5
```

<details>
<summary>Install Python wheels directly from the GitHub release</summary>

```sh
# Windows x64

[![Star maskstride on GitHub](https://img.shields.io/github/stars/Bloodstride-Labs/maskstride?style=flat&label=Star%20on%20GitHub&color=ef4b37)](https://github.com/Bloodstride-Labs/maskstride)
python -m pip install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.3.0/maskstride-0.3.0-cp311-abi3-win_amd64.whl

# Linux x64
python -m pip install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.3.0/maskstride-0.3.0-cp311-abi3-linux_x86_64.whl
```

</details>

[JavaScript examples](wasm/README.md) · [Image API](docs/vision.md) · [Camera, video and contours](docs/video-and-contours.md)

## Reject incomplete video exports

When a capture manifest specifies a frame count, pass `--expected-frames 795` or `expected_frames=795` to process. The count applies to the processed segment, including any explicit limit. A mismatch discards both staged outputs before either is published. This detects early EOF even when the decoder reports no error. The check does not detect dropped frames replaced by duplicates. Use an independent source count, particularly for variable-rate recordings.

## Track components through video

From a current checkout, run python build.py first and install the media requirements. Try a camera-free lossless example with two fresh output paths.

~~~sh
python process_video.py --pattern --limit 60 --mode mask --threshold 127 --codec FFV1 --output segmented.mkv --tracks events.jsonl --min-pixels 16 --max-missed 2
~~~

Replace --pattern with --input clip.mp4 for a local recording. Omitting --threshold selects Otsu independently on each frame. A fixed cutoff from 0 to 255 selects pixels strictly above its integer part before morphological opening. Gray mode ignores the cutoff and rejects tracking. An output FPS override changes playback speed without adding or dropping frames.

Each JSON line is a birth, match or exit, with zero-based frame and stable track ID. Bounds, centroid and area refer to the cleaned component mask. The pixel filter is independent of the outline area filter. Use ms.ComponentTracker directly to consume masks without writing video. The same native association rule and limits apply as in the JavaScript tracker. Frame size must stay fixed. The source version stages outputs beside their destinations, flushes the encoders, then publishes the track file followed by the video. Use a local filesystem supporting hard links and fresh paths. See [failure handling](docs/video-and-contours.md#end-of-input-and-publication). No audio is copied.

## Process a video

Generate a four-second test clip with traced outlines. This example leaves the camera off. Use a new output path.

```sh
python -m maskstride.process_video --pattern --limit 120 --output outlines.mp4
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

Use `python -m maskstride.process_video --list-cameras` to list available devices. Start capture explicitly with `--camera INDEX --limit 120 --output capture.mp4`. PyAV provides video codecs and device access. The Blood kernels handle segmentation, contour tracing and geometry. Video exports are silent.

## Process a photograph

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

For **Windows x64 with x86-64-v3 support** (including AVX2), unpack the Windows release archive and open a terminal inside the extracted directory. Use 64-bit CPython 3.11+ and run `python -m pip install -r requirements.txt`, then `python -m unittest -v`. Keep the extracted module, buffer adapter and DLL together.

## Compare masks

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

Maskstride 0.3.0 had lower median latency than the OpenCV workflows in 18 of 18 comparisons and lower p95 latency in 17 of 18. These measurements come from one Intel Core i5-13420H laptop running Windows. The narrowest median lead was 3.9% for binary thresholding, where OpenCV won at p95. Compare all workloads and both statistics in the [interactive benchmark explorer](https://maskstride.vercel.app/#bench).

| Workload | Maskstride | OpenCV |
| --- | ---: | ---: |
| Foreground count and box, eight masks | 0.442 ms | 0.708 ms |
| Binary threshold, eight masks | 0.369 ms | 0.384 ms |
| Full segmentation pipeline, eight photos | 36.32 ms | 47.16 ms |
| One 128 × 128 pair including packing | 53.55 µs | 89.30 µs |
| 184 comparisons across eight scenes including packing | 9.15 ms | 42.51 ms |

[All 15 overlap comparisons](BENCHMARKS.md) · [Three image workflows](docs/vision.md#measurements) · [Raw overlap samples](results.json) · [Raw image samples](vision-results.json)

The Rust package ultrafast-pycocotools won the prepared 32 × 32 object comparison. Each displayed value is a median over 30 overlap samples or 100 image samples. Camera and video throughput are outside these benchmark claims.

### Other measured competitors

Median times in milliseconds for a full batch. Each overlap row comes from the same 30-sample run across all six workflows.

| Overlap | Maskstride | OpenCV | NumPy | Packed NumPy | pycocotools | ultrafast-pycocotools (Rust) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single · raw | 0.0536 | 0.0893 | 0.0945 | 0.1579 | 0.2537 | 0.0988 |
| COCO8-Seg · raw | 9.1473 | 42.5069 | 160.2230 | 112.2850 | 148.1560 | 89.1381 |
| COCO8-Seg · prepared | 0.4983 | 38.7976 | 149.8308 | 80.2053 | 2.4758 | 0.8894 |
| Crowded · prepared | 0.6833 | 84.5921 | 428.5227 | 276.2572 | 1.4155 | 0.5860 |

A [separate image comparison](compare_images.py) times count and bounds and fixed thresholding on eight binary masks. The four methods ran in shuffled order in one process using the COCO8-Seg fixture, with four warmups and 100 measured samples each. Every output matched OpenCV. Values are batch medians in milliseconds. This comparison includes allocating the results. The original segmentation pipeline above has only an OpenCV reference.

| Operation | Maskstride | OpenCV | NumPy | Pillow |
| --- | ---: | ---: | ---: | ---: |
| measure | 0.4495 | 0.6960 | 7.4804 | 10.0238 |
| threshold | 1.4576 | 1.4774 | 8.3274 | 8.2333 |

After the native build, install the versions in [bench-requirements.txt](bench-requirements.txt) and run `python compare_images.py path/to/coco8-seg.zip` to collect a new [raw report](image-comparison.json). Keep separately collected timings in separate tables.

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

[Contribution guide](CONTRIBUTING.md) · [Maintenance and release process](MAINTAINING.md) · [Security reporting](SECURITY.md)

[Report a reproducible problem](https://github.com/Bloodstride-Labs/maskstride/issues) or [share benchmark results](CONTRIBUTING.md). Hardware diversity and realistic mask batches are particularly useful. [Bloodstride Labs](https://bloodstride-labs.vercel.app) also maintains a [research roadmap](https://github.com/Bloodstride-Labs/.github/blob/main/PROJECTS.md).

[MIT](LICENSE) · Harshit Gupta · [Blood runtime license](site/BLOOD-LICENSE.txt)

## More from Bloodstride Labs

[Explore all Bloodstride libraries](https://bloodstride-labs.vercel.app/#projects)

## Validate an encoded video before delivery

Add `--verify-output` to the video command or pass `verify_output=True` to process. After the encoder closes, Maskstride decodes the staged file and checks every frame’s dimensions, frame count and playback rate (0.1 percent relative tolerance). Neither video nor tracking output is published on failure. This costs a second sequential decode and one frame of extra working storage. Use `--expected-frames` separately to catch a short input. These checks do not establish pixel accuracy or camera reliability.

## Reject sustained blank or saturated segmentation

Add `--coverage 0.01 0.95 --max-bad-run 4` to mask or outline processing to allow at most four consecutive frames outside the inclusive 1–95% foreground range. In Python supply coverage and max_bad_run to process. The Blood counter measures after morphology and before outlines. A passing frame resets the streak. Failure removes staged video and tracking outputs. On success the summary reports the extrema, total violations and longest streak. Choose limits on representative input. Empty masks can be correct, so this check is disabled by default.

## Restrict a video job to a region

```sh
python process_video.py --pattern --limit 30 --roi 80 40 320 180 --mode mask --codec FFV1 --verify-output --output region.mkv
```

The rectangle uses x, y, width and height in source pixels. The pipeline crops before thresholding, morphology, contours and tracking. Coverage is measured on the crop. Coordinates in the tracking sidecar refer to the crop. Add its origin to return to source coordinates. Every frame must contain the full rectangle. A later mismatch cancels both staged outputs. Some codecs require even dimensions.

## Count objects crossing a line

```sh
python process_video.py --input clip.avi --mode mask --tracks events.jsonl --line 320 0 320 360 --output counted.mkv --codec FFV1
```

Pass two different points in frame coordinates, or crop coordinates with ROI. The infinite line uses the sign of the cross product from the first point toward the second. In the example, moving left is positive. A match changing sides gains a crossing field with direction and the previous off-line frame. On-line observations do not change the last side. A missed observation keeps history only while its track ID survives. Reversals count again, and the summary reports both directions. With no line the existing event format is unchanged. These are centroid transitions, not estimates of object identity accuracy.

## Count a finite gate and suppress centroid jitter

Add `--line 320 80 320 280 --segment --dead-band 3` to a command with tracking enabled. A crossing must intersect the finite segment, including either endpoint. Centroids at most three pixels from the supporting line are ignored until the track leaves that band. The measurement uses straight-line interpolation between successive off-band observations. Lost frames can therefore hide a turn. Exiting a track clears its history. Use segment=True and dead_band=3 in process or CrossingCounter. Omitting both options preserves infinite-line behavior.

## Measure time inside a polygon

Use [zone dwell tracking](docs/video-and-contours.md#measure-time-inside-a-zone) to report cumulative observed frames and seconds per object. Supply a simple polygon, explicit frame rate and tracking output. Missed detections add no time.
