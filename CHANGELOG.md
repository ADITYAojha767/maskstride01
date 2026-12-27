# Changes

## Unreleased · 0.3.0 candidate

- Optimized Blood grayscale conversion, thresholding, measurement, 3 × 3 morphology and connected components. Added an optional CPython buffer bridge and retained the ctypes path.
- Added contour extraction, hierarchy, polygon area, arc length, bounds and one-pixel outline drawing.
- Added local file and camera capture, video writing, a streaming example and a browser video preview.
- Added new differential tests, raw timings and archived previous measurements. The candidate wheel uses CPython 3.11+ stable ABI. PyAV handles codec I/O.

## 0.2.0

- Added native color conversion, in-range selection, Otsu and fixed thresholds, bytewise operations, grayscale morphology, nearest-neighbor resize and joint foreground measurements.
- Added connected components with 4- or 8-neighbor connectivity, bounding rectangles, areas and centroids.
- Added file codecs through Pillow and a command-line photo segmentation example.
- Added a WebAssembly image API, interactive browser image lab, and an OpenCV differential suite using real and synthetic inputs.
- Preserved the pairwise IoU, Dice, prepared batches and blockwise interfaces.

## 0.1.0

Initial native and WebAssembly mask-overlap release, Python and JavaScript adapters, and a CPU comparison with five library workflows.
