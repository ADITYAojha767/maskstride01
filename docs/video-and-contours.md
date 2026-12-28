# Camera, video and contours

This guide covers Maskstride 0.3.0. [Install the wheel](../README.md#install) or build the tagged source with Python 3.12 and Blood 0.0.25.

## Run a video through the library

```sh
python process_video.py --pattern --limit 120 --output outlines.mp4
python process_video.py --input outlines.mp4 --mode mask --codec FFV1 --output masks.mkv
python process_video.py --list-cameras
python process_video.py --camera 0 --limit 150 --output capture.mp4
```

The first two commands require no camera. The last one opens a physical or virtual video device and writes a local recording. Choose an available index and a fresh output path. Camera sessions require a frame limit in the CLI. Stop with Ctrl+C. The writer flushes buffered packets on context exit. Use `python -m maskstride.process_video` in place of `python process_video.py` after installing the candidate wheel.

Modes are `gray` (luminance), `mask` (Otsu and 3 × 3 opening) and `outline` (the same processing followed by external contour tracing and drawing). The default outline area cutoff is 16 square pixels. Use `--min-area` to adjust. Otsu picks a cutoff for each frame. For the same cutoff on every frame, pass `--threshold` with a value from 0 to 255: pixels above it are foreground. `gray` makes no mask and does not use the value. For persistent IDs, use --tracks with a fresh JSONL path in mask or outline mode. See [video tracking](../README.md#track-components-through-video).

## Read, transform and write

```python
import maskstride as ms

with ms.VideoCapture("input.mp4") as source:
    width = int(source.get(ms.CAP_PROP_FRAME_WIDTH))
    height = int(source.get(ms.CAP_PROP_FRAME_HEIGHT))
    fps = source.get(ms.CAP_PROP_FPS) or 30
    with ms.VideoWriter("result.mkv", "FFV1", fps, (width, height)) as writer:
        for frame in source:
            gray = ms.cvtColor(frame, ms.COLOR_BGR2GRAY)
            _, mask = ms.threshold(gray, 0, 255, ms.THRESH_OTSU)
            curves, hierarchy = ms.findContours(mask, ms.RETR_EXTERNAL, ms.CHAIN_APPROX_SIMPLE)
            ms.drawContours(frame, curves, -1, (0, 80, 255))
            writer.write(frame)
```

Use `ms.VideoCapture.test_pattern(size=(320, 240), fps=25, frames=30)` for a finite generated feed. The Python adapter uses [PyAV](https://pyav.org/docs/stable/api/_globals.html) for FFmpeg capture, decoding and encoding. The image operations and tracing run in Blood. OpenCV is only a test and benchmark dependency.

- **Devices.** `ms.listCameras()` enumerates inputs. `ms.VideoCapture(0)` or `ms.VideoCapture.camera(0, size=(640, 480), fps=30)` explicitly opens a device. Windows also accepts a DirectShow friendly name via `.camera("Name")`. Use PyAV 19.1+ for Windows enumeration. Linux uses V4L2, macOS uses AVFoundation. Device support, formats, rates, drivers and permissions depend on the host and its [FFmpeg build](https://ffmpeg.org/ffmpeg-devices.html). Enumeration does not establish that the camera can deliver frames.
- **Reading.** Only local file paths and explicit camera inputs are accepted. Frames are H × W × 3 uint8 BGR arrays. `read()` returns `(True, frame)` or `(False, None)`. Inspect `last_error` to distinguish a decoding error from EOF. The iterator raises on decoding errors. Separate `grab()` and `retrieve()` calls are supported. `release()` is idempotent. Use a context manager for deterministic cleanup.
- **Position.** Width, height, FPS, frame count, current frame number and time in milliseconds are available via `get()`. Unknown values return zero. Frame counts inferred from duration may be approximate. `set(ms.CAP_PROP_POS_FRAMES, n)` positions a local file by decoding forward, reopening for a backward move. This is linear in the distance replayed. A live source cannot seek.
- **Writing.** Output is constant-rate video without audio. Provide `--fps` if the rate is unknown. Use FFV1 with Matroska for pixel-exact masks. MJPG with AVI, mp4v with MP4 and avc1/H264 with MP4 are lossy and require even dimensions here. Encoder availability varies. Fresh paths are required unless the Python caller explicitly passes `overwrite=True`. Device reads may block while waiting for the next frame.
- **Browser preview.** Select a local compatible video or explicitly start the camera. Preview frames have a maximum side of 640 pixels at up to 12 samples per second. Browser camera access requires HTTPS or localhost. Stop closes tracks and revokes object URLs. Hiding the tab ends camera capture. The contour overlay leaves the downloadable binary mask unchanged. There is no video upload, audio capture or browser recording.

## Contour semantics

`findContours(mask, mode, method, offset=(dx, dy))` expects a single-channel uint8 image. Every nonzero pixel is foreground. It leaves the input intact. The return value is a tuple of int32 contours in (N, 1, 2) layout and a (1, count, 4) hierarchy. An empty image foreground returns `((), None)`. Indexes are next sibling, previous sibling, first child and parent, with −1 for absent links.

| Operation | Supported behavior |
| --- | --- |
| Retrieval | `RETR_EXTERNAL` selects outermost shapes. `RETR_LIST` flattens all curves. `RETR_CCOMP` gives a two-level hierarchy. `RETR_TREE` preserves nesting. |
| Approximation | `CHAIN_APPROX_NONE` emits the boundary walk. `CHAIN_APPROX_SIMPLE` removes intermediate horizontal, vertical and diagonal points. |
| Geometry | `contourArea(curve, oriented=False)` measures polygon area through pixel centers. Use `countNonZero` for actual pixel counts. `arcLength(curve, closed)` uses Euclidean distances. `boundingRect` accepts int32 contours or a uint8 mask. |
| Drawing | `drawContours(image, curves, index, color, thickness=1)` draws 8-connected, one-pixel outlines in place. Use a negative index for all. Input points must lie inside the image. Filled polygons, clipping and antialiasing are outside this API. |

The tracer follows directed boundary edges, preferring diagonal foreground at a four-edge junction. A scan tracks containment at vertical crossings. Iterative preorder traversal avoids recursion on nested islands. The native implementation uses two 32-bit edge marks per input pixel plus storage proportional to the traced outline. Input size is capped at 268,435,455 pixels in the native adapter and 4,194,304 in the WebAssembly adapter. Extremely fragmented images can require substantial memory. The supported subset follows the [OpenCV hierarchy convention](https://docs.opencv.org/4.x/d9/d8b/tutorial_py_contours_hierarchy.html).

### Drawing contours from a crop onto the full image

NumPy slices are indexed as `[row_start:row_stop, col_start:col_stop]`, while `offset=(dx, dy)` uses `(x, y)` column-then-row order. Pass the crop origin `(x, y)` so returned contours map directly back to full-image coordinates:

```python
import numpy as np
import maskstride as ms

mask = np.zeros((12, 16), dtype=np.uint8)
mask[4:7, 6:10] = 255

# Crop starts at x = 4 (col), y = 3 (row)
crop = mask[3:9, 4:12]
curves, _ = ms.findContours(crop, ms.RETR_EXTERNAL, ms.CHAIN_APPROX_SIMPLE, offset=(4, 3))

rect = ms.boundingRect(curves[0])  # (6, 4, 4, 3) in full-image coordinates
canvas = np.zeros((12, 16, 3), dtype=np.uint8)
ms.drawContours(canvas, curves, -1, (0, 255, 0), thickness=1)
assert rect == (6, 4, 4, 3)
assert tuple(canvas[4, 6]) == (0, 255, 0)
```

The contour already contains the full-image coordinates. Adding the crop origin again would shift the outline four columns right and three rows down.
