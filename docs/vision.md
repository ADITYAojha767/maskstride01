# Image processing with Maskstride 0.3.0 candidate

[Image lab](https://maskstride.vercel.app/#vision) · [Python interface](../maskstride.py) · [Blood pixel kernels](../native/vision.blood) · [Component labeling](../native/regions.blood)

The supported workflow starts with unsigned byte images. Select pixels, remove isolated noise, measure each object, and compare masks. The processing kernels are written in Blood. The Python adapter uses NumPy for array interchange and Pillow for file codecs. OpenCV is a test dependency.

## Segment a photo

```python
import maskstride as ms

image = ms.imread("parts.jpg")
if image is None:
    raise FileNotFoundError("parts.jpg")
gray = ms.cvtColor(image, ms.COLOR_BGR2GRAY)
level, binary = ms.threshold(gray, 0, 255, ms.THRESH_BINARY | ms.THRESH_OTSU)
clean = ms.morphologyEx(binary, ms.MORPH_OPEN)
n, labels, stats, centers = ms.connectedComponentsWithStats(clean, connectivity=8)
for i in range(1, n):
    x, y, w, h, area = stats[i]
    if area >= 100:
        print(i, (x, y, w, h), area, centers[i])
if not ms.imwrite("mask.png", clean):
    raise OSError("Could not save mask.png")
```

To run the bundled example from the repository, choose a new output filename.

```sh
python segment.py parts.jpg mask.png --min-area 100
```

The example prints a JSON report. The minimum area filters entries in the report only. Add `--invert` for dark foreground on a light background. Otsu chooses a global cutoff. Regions describe connected foreground pixels. They do not predict object classes.

## Select by color

```python
import maskstride as ms

frame = ms.imread("objects.png")
if frame is None:
    raise FileNotFoundError("objects.png")
hsv = ms.cvtColor(frame, ms.COLOR_BGR2HSV)
blue = ms.inRange(hsv, (100, 80, 40), (130, 255, 255))
clean = ms.morphologyEx(blue, ms.MORPH_CLOSE)
count, box = ms.measure(clean)
print(count, box, ms.pairwise(blue, clean)[0, 0])
```

## Supported behavior

| Function | Contract |
| --- | --- |
| `imread`, `imwrite` | Pillow handles common file formats. Color is BGR. Grayscale and 8-bit unchanged mode are supported, including PNG alpha. Missing files return None. Codec metadata, EXIF handling and rounding can differ from cv2. |
| `cvtColor` | BGR/RGB swaps, BGR or RGB to grayscale or HSV, gray to BGR and BGRA/RGBA to gray. HSV hue uses 0–179. |
| `threshold` | Returns the threshold and output image. Supports binary, inverse binary, truncation, to-zero and inverse to-zero. Use a finite cutoff in 0–255. Otsu requires one channel. Tied optimum cutoffs may differ between implementations. |
| `inRange` | Inclusive integer bounds in 0–255, one value per channel. Returns a single-channel 0/255 mask. |
| `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `absdiff` | Byte operations on identically shaped arrays. |
| `erode`, `dilate`, `morphologyEx` | Grayscale or mask inputs. Opening, closing, gradient, top hat and black hat. Default 3 × 3 rectangle, centered odd flat kernels up to 63 × 63, neutral borders. |
| `countNonZero`, `boundingRect`, `measure` | Single channel. `measure` returns both count and (x, y, width, height) in one pass. Empty foreground gives four zeros. |
| `connectedComponents`, `connectedComponentsWithStats` | Choose 4 or 8 neighbors by keyword. Labels are int32. Background is label 0 and included in the count. Stats rows contain left, top, width, height and area. Centers are float64 (x, y). Empty background has NaN coordinates. Numeric label order may differ from OpenCV. |
| `resize` | Nearest neighbor, `dsize=(width, height)`. Integer floor mapping avoids fractional drift. OpenCV may round a boundary differently at some scale ratios. |

Strided arrays are copied when required. The adapter accepts unsigned 8-bit arrays with one, three or four channels. Single-channel-only operations expect H × W. The overlap interface also accepts booleans and N × H × W stacks. The functions allocate new outputs. See [video and contours](video-and-contours.md) for capture, encoding and outline extraction. GUI, DNN and arbitrary-depth pixel APIs are outside the supported subset.

## Measurements

Eight [COCO8-Seg](https://docs.ultralytics.com/datasets/segment/coco8-seg/) photographs, original sizes, same decoded BGR bytes, one CPU method at a time on an Intel Core i5-13420H running Windows, Python 3.12.15, Blood 0.0.25, OpenCV 5.1.0.95, NumPy 2.5.5. OpenCV threads set to one, OpenCL off. The harness checks grayscale segmentation results, HSV conversion, labels up to an ID permutation, region statistics, centroids and bounds before timing. The timed threshold-only case consumes the binary masks. End-to-end processing starts from photographs.

Times below are milliseconds per batch of eight. Each method gets three warmups and 100 interleaved calls with alternating first position. The timer includes Python calls, output allocation and computation. File decoding, setup and validation are excluded. Lower times are better.

| Operation | Maskstride median | OpenCV median | Maskstride p95 | OpenCV p95 |
| --- | ---: | ---: | ---: | ---: |
| Count and bounding rectangle | 0.442 | 0.708 | 1.689 | 2.507 |
| Binary threshold | 0.369 | 0.384 | 0.666 | 0.609 |
| Gray → Otsu → 3 × 3 opening → labels, stats and centers | 36.323 | 47.161 | 45.434 | 59.305 |

The candidate beat the OpenCV medians on these three cases. OpenCV had a lower p95 on binary thresholding. The 0.015 ms median difference there is small enough to be sensitive to CPU scheduling and power state. These results use the compiled CPython buffer adapter. The image kernels run in Blood on one CPU thread. They do not measure codec, camera or contour performance.

[Previous 0.2.0 data](vision-0.2.0.json) · [Overlap comparison](../BENCHMARKS.md)

[Raw measurements](../vision-results.json) · [Runner](../vision_benchmark.py)

```sh
python -m pip install -r bench-requirements.txt
python build.py
python -m unittest -v
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip -o coco8-seg.zip
python vision_benchmark.py coco8-seg.zip --rounds 100
```

The runner validates the archive checksum. The photographs are not redistributed. These timings apply to this sample on this machine.
