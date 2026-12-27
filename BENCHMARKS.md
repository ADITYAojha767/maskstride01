# CPU mask overlap benchmarks

**Lower is better.** Each sample measures the complete pairwise IoU workflow returning a matrix to Python. The candidate had a lower median and p95 than the OpenCV workflow in all 15 cases. Across all six methods, Maskstride had the lowest median in 14. On the crowded prepared batch, ultrafast-pycocotools took 586.0 µs and Maskstride took 683.25 µs.

The raw-input runner explicitly calls each library’s preparation stage. This includes packing both sides for Maskstride, even for one pair. The direct single-pair convenience path is not used by that timing. The released OpenCV functions run in a Python loop over the matrix. These numbers measure that documented workflow.

[Raw samples](results.json) · [Runner](benchmark.py) · [Three image benchmarks](docs/vision.md#measurements) · [Previous overlap data](docs/overlap-0.1.0.json)

## Median in microseconds

| Workload | Inputs | Maskstride | OpenCV | NumPy | NumPy packed | pycocotools | ultrafast-pycocotools |
| --- | --- |  ---: | ---: | ---: | ---: | ---: | ---: |
| COCO8-Seg | raw | **9147.30** | 42506.85 | 160222.95 | 112285.00 | 148155.95 | 89138.15 |
| COCO8-Seg | prepared | **498.25** | 38797.60 | 149830.85 | 80205.25 | 2475.85 | 889.40 |
| COCO8-Seg | tracking | **4316.95** | 47713.10 | 152006.85 | 93975.60 | 77899.60 | 46127.45 |
| Single | raw | **53.55** | 89.30 | 94.50 | 157.90 | 253.75 | 98.75 |
| Single | prepared | **13.35** | 57.00 | 69.40 | 79.75 | 84.00 | 16.65 |
| Single | tracking | **36.70** | 75.75 | 83.00 | 120.45 | 169.80 | 59.00 |
| Objects | raw | **2841.50** | 28207.35 | 122165.05 | 76418.75 | 43228.10 | 25082.50 |
| Objects | prepared | **282.95** | 26708.95 | 123403.60 | 67386.45 | 962.70 | 413.80 |
| Objects | tracking | **1410.65** | 33105.85 | 136786.15 | 75841.80 | 25835.90 | 14869.40 |
| Crowded | raw | **12146.05** | 262075.75 | 867235.55 | 560736.65 | 166016.65 | 99804.85 |
| Crowded | prepared | 683.25 | 84592.10 | 428522.75 | 276257.15 | 1415.50 | **585.95** |
| Crowded | tracking | **3573.80** | 84502.50 | 430633.80 | 245042.05 | 31105.20 | 23576.85 |
| Noise | raw | **233.30** | 618.85 | 1439.05 | 1205.20 | 17808.10 | 7861.00 |
| Noise | prepared | **75.35** | 515.65 | 1331.50 | 856.90 | 11493.45 | 6139.45 |
| Noise | tracking | **176.35** | 579.55 | 1373.00 | 1061.15 | 15330.95 | 7530.50 |

## 95th percentile in microseconds

| Workload | Inputs | Maskstride | OpenCV | NumPy | NumPy packed | pycocotools | ultrafast-pycocotools |
| --- | --- |  ---: | ---: | ---: | ---: | ---: | ---: |
| COCO8-Seg | raw | **11573.67** | 56171.10 | 189025.52 | 132683.01 | 173706.76 | 124494.50 |
| COCO8-Seg | prepared | **1058.16** | 45931.15 | 165904.78 | 112726.55 | 2898.05 | 1519.88 |
| COCO8-Seg | tracking | **6787.09** | 76893.84 | 249878.57 | 116390.03 | 107714.81 | 70439.40 |
| Single | raw | **85.86** | 134.79 | 118.64 | 282.82 | 323.87 | 140.84 |
| Single | prepared | 19.72 | 75.11 | 95.62 | 97.55 | 112.35 | **18.90** |
| Single | tracking | **49.35** | 98.13 | 92.22 | 141.97 | 211.85 | 78.15 |
| Objects | raw | **3937.70** | 45137.70 | 142662.71 | 98056.92 | 70797.46 | 36350.91 |
| Objects | prepared | **345.68** | 33920.79 | 161264.64 | 105592.07 | 1167.58 | 521.90 |
| Objects | tracking | **2708.00** | 45037.76 | 164485.55 | 91926.83 | 37278.42 | 19916.95 |
| Crowded | raw | **25911.54** | 532788.80 | 1273488.93 | 913687.89 | 253365.20 | 178231.13 |
| Crowded | prepared | 2074.48 | 344815.18 | 1141524.48 | 668426.18 | 3947.34 | **1532.22** |
| Crowded | tracking | **6723.80** | 303939.68 | 1032706.11 | 536450.24 | 95346.19 | 50707.60 |
| Noise | raw | **336.90** | 1096.89 | 2805.17 | 1817.13 | 24121.87 | 11160.80 |
| Noise | prepared | **86.34** | 589.90 | 1486.64 | 1020.53 | 13087.33 | 7064.26 |
| Noise | tracking | **232.78** | 1226.13 | 2746.89 | 2526.94 | 24588.50 | 10807.72 |

## Protocol

- Intel Core i5-13420H, Windows x64, Python 3.12.15, Blood 0.0.25. The host was a shared laptop. CPU speed and background work were uncontrolled. Results varied between runs. Only compare methods measured together. The recorded run uses the CPython buffer bridge and the Blood 0.3.0 candidate kernels. Absolute numbers from different sessions can vary substantially.
- NumPy 2.5.5, OpenCV headless 5.1.0.95, pycocotools 2.0.11 and [ultrafast-pycocotools 0.1.20](https://github.com/developer0hye/ultrafast-pycocotools) (Rust). The last two use their released mask APIs. No custom competitor was written. The NumPy and OpenCV timings include Python orchestration of their operations. The results do not isolate language effects.
- OpenCV threads set to one with OpenCL off. The harness runs one method at a time on CPU. No hardware pinning. All methods start with the same contiguous binary uint8 arrays. The OpenCV and byte NumPy workflows precompute areas and reuse an intersection buffer within each matrix. The packed NumPy workflow uses packbits and bitwise_count. COCO methods encode column-major masks and receive zero crowd flags.
- Raw includes conversion, allocation, encoding or packing and scoring. Prepared excludes preparation of both sides. Tracking reuses only the first side and includes preparation of the second. It models one tracking step without assignment or model inference. All modes exclude fixture generation and disk I/O.
- Before timing each workload and mode, compare every matrix to direct nonzero counts with zero relative tolerance and 1e-12 absolute tolerance. Perform three warmups, then 30 measured calls with rotating execution order. Report the median and linearly interpolated p95 using perf_counter_ns samples. A sample covers the entire workload. The runner does not measure peak memory or isolate native kernel time.

## Workloads

| Case | Masks and dimensions | Pairs | Input |
| --- | --- | ---: | --- |
| COCO8-Seg | Eight batches with 1–9 instances per side at 640 × 640 | 184 | Real polygons, synthetic shifts |
| Single | 1 × 1 at 128 × 128 | 1 | Shifted circle |
| Objects | 16 × 16 at 512 × 512 | 256 | Partly overlapping circles |
| Crowded | 32 × 32 at 640 × 640 | 1,024 | Partly overlapping circles |
| Noise | 4 × 4 at 192 × 192 | 16 | Independent random bits |

The [COCO8-Seg](https://docs.ultralytics.com/datasets/segment/coco8-seg/) sample is tiny. Use the polygon labels from the Ultralytics subset of Microsoft COCO (Lin et al., 2014). Rasterize each normalized polygon at 640 × 640, shift the second set five pixels right and three down with zero padding, and compare within each image only. The shift provides predictable overlap. These are not model predictions. Noise penalizes run-length encoders. No GPU, large real video corpus or general performance guarantee is implied.

## Reproduce

Use Python 3.12, the pinned compiler and the build requirements in [README](README.md). The dataset stays on your machine. The runner verifies the downloaded archive against a fixed SHA-256 digest before reading its labels.

```sh
python -m pip install -r bench-requirements.txt
python build.py
python -m unittest -v
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip -o coco8-seg.zip
python benchmark.py --coco coco8-seg.zip --rounds 30 --output local-results.json
```

Omit `--coco coco8-seg.zip` to run only the four synthetic workloads. The seed is 2718. Use `--cpu` to record a more descriptive processor name. Keep the original measurements intact when submitting results from a new host.
