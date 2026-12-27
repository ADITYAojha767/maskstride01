# Maskstride

**Architecture · Computer vision · Blood · CPU first**

Maskstride helps developers compare the shapes that segmentation models find in images. A tracker can match objects across consecutive frames. An evaluation tool could compare predicted masks against labeled ones. Both need the same operation, an overlap score for each pair of masks.

The initial design targets that one operation through a Python interface and a native Blood library. The benchmark includes an existing Rust package as an independent comparison.

## Video, contours and the buffer protocol

Capture uses PyAV to hand contiguous BGR frames to the Python adapter. The CLI processes each frame before asking the decoder for the next. It keeps encoder and decoder lifetimes in context managers. Browser media streams use a separate explicit camera control and release tracks on Stop or page exit.

Blood traces directed edges with 8-connected foreground at diagonal junctions. The vertical marks identify adjacent borders and the nesting relation as rows are scanned. Contour arrays are copied into caller-owned memory. If a first allocation is too small the caller gets required capacities and retries.

The CPython stable-ABI bridge in bindings/buffers.c borrows arrays for pack, score, measure and threshold. It releases the GIL during the Blood call and releases buffer views before returning. No image kernels live in the bridge. The standard ctypes path remains available.

## Image processing

The image adapter normalizes strided byte arrays and handles file I/O through Pillow. Blood converts the pixels to grayscale or HSV, selects foreground, applies optional morphology and measures the resulting mask. Connected components use horizontal intervals and a union-find table. A second scan gathers areas, bounding rectangles and coordinate sums. The native output includes background, labels, per-label statistics and centroids.

The browser and npm adapter instantiate the compiled Blood WebAssembly kernel. Each image result is copied into its own typed array before native storage is released. The image lab decodes locally with browser codecs and limits the longest side to 1,280 pixels. See [the supported subset](docs/vision.md).

## The first use case

A tracker has 40 masks from the previous frame and 55 from the current one. It needs 2,200 overlap scores. Maskstride can prepare the current frame once, compare it with the previous frame and reuse it on the next call. The tracker owns identity assignment and decides what score is good enough for a match.

## Components and data flow

```mermaid
flowchart TD
    A["Python client · NumPy arrays"] --> B["Python adapter · shape, type and layout"]
    B --> C["Versioned C interface · borrowed buffers and status codes"]
    C --> D["Blood core · validated mask batches"]
    E["Native Blood client"] --> D
    D --> F["Prepare · pack pixels, count area, record bounds"]
    F --> G["Immutable prepared batch"]
    G --> H["Pair planner · reject disjoint regions"]
    H --> I["Intersection · bitwise AND and count set bits"]
    I --> J["Scoring · IoU or Dice"]
    J --> K["Dense score matrix or bounded row blocks"]
    K --> L["Caller · evaluation or tracking"]
```

| Component | Responsibility | Boundary |
| --- | --- | --- |
| Python adapter | Accept arrays, validate types, document any copies and return NumPy results | Keeps input memory alive until the native call returns |
| C interface | Pass dimensions, element counts, read-only input buffers and exclusive output buffers | Reject invalid sizes and translate native failures into explicit errors |
| Blood core | Own the layout contract, choose a kernel and compute exact intersection counts | Has no Python, model or file-format dependencies |
| Prepared batch | Retain dimensions, per-mask area, bounds and packed pixels | Owns a snapshot that callers can reuse without retaining the source |
| Comparison harness | Feed identical workloads to Blood, Rust and existing libraries | Stays separate from the production dependency graph |

## Public operations

| Operation | Input | Result |
| --- | --- | --- |
| Prepare | A single H × W mask or an N × H × W batch | Read-only packed batch with per-mask pixel counts |
| Compare | Two raw or prepared batches with equal spatial dimensions and a metric | M × N matrix of 64-bit floating-point scores in input order |
| Compare in blocks | The same arguments plus a maximum number of output rows per block | Consecutive blocks with their starting row indices, suitable for large comparisons |

Accept booleans and unsigned 8-bit pixels. Any nonzero value counts as foreground. Callers choose a threshold for floating-point probabilities before passing them in. Allow zero masks in a batch and require positive height and width. Reject mismatched image dimensions even if the flattened lengths match.

Use exact integer counts until the final division. If the intersection has **I** pixels and the two areas are **A** and **B**, then IoU is **I / (A + B − I)** and Dice is **2I / (A + B)**. Define both scores as zero when both masks are empty. This convention must appear in the public documentation because it affects evaluation results.

## How the kernel reduces work

1. **Pack once.** For one contiguous raw pair, skip packing and accumulate the intersection and union directly. For batches, store a row as groups of 64 pixels per 64-bit word. Clear unused bits at the end of every row. Compute area and foreground bounds during the same pass.
2. **Skip work exactly.** Return zero for empty or disjoint masks. Otherwise inspect only intersecting rows and word ranges. Word alignment may include extra pixels, but the bitwise intersection still counts the exact overlap.
3. **Keep the dense path simple.** For full-width overlap, process contiguous words. Test results against independent NumPy counts. The Windows binary targets x86-64-v3 and requires a compatible CPU.
4. **Bound output memory.** A full matrix needs 8 × M × N bytes. At 10,000 masks per side that is 800 MB. A 128-row block needs 10.24 MB for the same 10,000 columns. The caller can consume each block before requesting the next.

A 1920 × 1080 byte mask occupies 2,073,600 bytes. Its packed pixels require 259,200 bytes before metadata. This is a storage calculation. Runtime also depends on packing cost, object density, cache behavior and batch size. For tiny batches or very sparse masks, direct scans or run-length encoding may win.

## Reliability and ownership

- Check dimension products, lengths, alignment and output capacity before allocating or writing. Use checked arithmetic throughout size calculations.
- Keep prepared storage private and immutable. Avoid global caches. Keep in-memory snapshots within the same version. Never reuse a prepared batch after changing its dimensions.
- Treat a native trap as a failed operation. Discard partial results and propagate a specific error. Do not silently substitute another backend.
- Check all kernels against an independent pixel-by-pixel reference. Include widths 1, 31, 32, 33, 63, 64, 65 and 129, empty and full masks, odd strides, transposed views, mixed byte values, non-overlapping shapes and randomized batches.
- Require symmetry under transposition, scores in [0, 1], self-overlap of one for nonempty masks and equivalence between full and blockwise output.

## Benchmark design

The question is how long it takes to return the same score matrix for the same masks. Report these three workflows separately.

| Workflow | Included in the timer |
| --- | --- |
| First comparison | Starting from the same raw arrays, include conversion, packing or encoding, allocation and scoring |
| Repeated comparison | Both batches already prepared in each library’s preferred format. Report preparation time and memory alongside query time |
| Tracking | Retain the previous batch, prepare one new frame, compute scores and rotate the batches |

Compare against [NumPy](https://numpy.org/) byte and packed-bit operations, [OpenCV](https://opencv.org/) bitwise intersection and counting, [COCO mask utilities](https://github.com/cocodataset/cocoapi) and [ultrafast-pycocotools](https://github.com/developer0hye/ultrafast-pycocotools) in Rust. Use the same empty-mask policy and disable crowd-specific scoring. Compare only operations each baseline supports.

Use small and large batches, sparse objects, dense shapes, disjoint pairs and real [COCO8-Seg annotations](https://docs.ultralytics.com/datasets/segment/coco8-seg/). A larger independent dataset is necessary before making a general performance claim. Verify every result before timing. Record CPU, compiler flags, versions, worker counts, input seed, sample count and raw timings. Peak memory is a future measurement. Warm up each method, rotate the order and report median and p95 latency with raw samples.

A speedup is the competitor’s median time divided by Blood’s median time. Report losses and ties. Any headline must identify the workload, hardware, comparator and whether preparation was included.

## Scope and open decisions

The first milestone covers binary masks, reusable preparation and exact pairwise IoU and Dice on one CPU thread. A later release could add streaming best-match selection, mask suppression or support for compressed inputs if benchmarks show a need. GPU execution, model inference, image decoding and a general tensor framework remain outside this design.
