# CPU mask overlap benchmarks

**What was timed** · A complete pairwise intersection-over-union (IoU) matrix returned to Python. Lower latency wins. The first column of timings uses the native Blood build. The browser demo uses WebAssembly and has no bearing on these measurements.

On this Windows machine, Maskstride had the lowest median in 12 of 15 cases. Its clearest advantage was on batches. For one 128 × 128 pair, OpenCV won from raw arrays and the Rust package won with one or both sides prepared. For the 184 COCO8-Seg comparisons with raw inputs, Maskstride took 4.125 ms, OpenCV 15.994 ms and ultrafast-pycocotools 36.034 ms. That is a 3.88× and 8.74× ratio respectively. Preparing both sides beforehand narrowed the lead over the Rust package to 1.26×.

[Raw samples](results.json) · [Runner](benchmark.py) · [Earlier run before the direct single-pair path](before-direct.json)

## Median in microseconds

| Workload | Inputs | Maskstride | OpenCV | NumPy | NumPy packed | pycocotools | ultrafast-pycocotools |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO8-Seg | raw | **4125.20** | 15993.95 | 70706.55 | 43455.40 | 47945.70 | 36034.35 |
| COCO8-Seg | prepared | **291.35** | 13405.40 | 69014.65 | 31577.65 | 1025.40 | 367.25 |
| COCO8-Seg | tracking | **2246.55** | 14911.95 | 70375.75 | 37142.75 | 24595.55 | 17969.10 |
| Single | raw | 41.80 | **27.65** | 37.40 | 54.60 | 102.10 | 36.55 |
| Single | prepared | 12.25 | 18.45 | 27.50 | 27.10 | 26.25 | **5.90** |
| Single | tracking | 29.25 | 24.15 | 34.50 | 42.30 | 64.60 | **21.90** |
| Objects | raw | **3812.20** | 34820.55 | 136187.40 | 80601.10 | 51883.15 | 31721.35 |
| Objects | prepared | **380.40** | 30818.65 | 132846.85 | 71881.60 | 1055.60 | 449.30 |
| Objects | tracking | **1639.60** | 23709.70 | 118188.25 | 69082.65 | 21221.20 | 11548.00 |
| Crowded | raw | **10255.80** | 180857.85 | 798829.40 | 514722.20 | 149877.50 | 82956.15 |
| Crowded | prepared | **1114.35** | 165875.65 | 769848.75 | 464364.80 | 2885.70 | 1293.30 |
| Crowded | tracking | **5478.55** | 183929.35 | 789381.80 | 483125.45 | 70969.45 | 41432.00 |
| Noise | raw | **402.50** | 703.45 | 1537.50 | 1315.35 | 19533.70 | 8871.95 |
| Noise | prepared | **142.80** | 541.90 | 1354.10 | 876.45 | 11945.85 | 6305.65 |
| Noise | tracking | **278.35** | 538.65 | 1298.20 | 1028.05 | 14666.80 | 6998.90 |

## 95th percentile in microseconds

| Workload | Inputs | Maskstride | OpenCV | NumPy | NumPy packed | pycocotools | ultrafast-pycocotools |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO8-Seg | raw | **5287.15** | 19449.58 | 79183.40 | 51970.21 | 54930.07 | 38863.51 |
| COCO8-Seg | prepared | **445.83** | 17380.62 | 71698.43 | 33464.10 | 1301.61 | 493.17 |
| COCO8-Seg | tracking | **2918.38** | 17941.32 | 75763.48 | 40599.11 | 26628.02 | 20713.83 |
| Single | raw | 72.81 | **44.23** | 55.66 | 73.97 | 131.99 | 48.07 |
| Single | prepared | 23.62 | 32.15 | 37.98 | 47.61 | 44.71 | **8.94** |
| Single | tracking | 50.77 | 34.91 | 38.30 | 57.57 | 92.94 | **32.91** |
| Objects | raw | **6201.86** | 44936.42 | 173792.83 | 98488.49 | 60041.53 | 40547.60 |
| Objects | prepared | 649.07 | 53473.40 | 158926.67 | 87503.18 | 1662.76 | **609.27** |
| Objects | tracking | **2800.18** | 29995.78 | 136734.70 | 77139.80 | 25248.95 | 13880.61 |
| Crowded | raw | **12444.05** | 260827.38 | 884763.15 | 589440.50 | 185069.56 | 110079.35 |
| Crowded | prepared | **1511.63** | 215315.67 | 852956.68 | 522644.42 | 3448.53 | 1564.38 |
| Crowded | tracking | **7435.23** | 263733.29 | 936355.49 | 558572.94 | 99936.88 | 57494.46 |
| Noise | raw | **1014.00** | 1275.59 | 2030.08 | 1801.65 | 24748.78 | 11562.91 |
| Noise | prepared | **238.75** | 833.78 | 1664.88 | 1448.36 | 15270.21 | 8111.99 |
| Noise | tracking | **514.17** | 891.74 | 1821.08 | 1656.74 | 16846.28 | 8350.77 |

## Protocol

- Intel Core i5-13420H, Windows x64, Python 3.12.15, Blood 0.0.25. The host was a shared laptop. CPU speed and background work were uncontrolled. Results varied between runs. The two runs are observations, not an isolated estimate of the direct path's benefit.
- NumPy 2.5.5, OpenCV headless 5.1.0.95, pycocotools 2.0.11 and [ultrafast-pycocotools 0.1.20](https://github.com/developer0hye/ultrafast-pycocotools) (Rust). The last two use their released mask APIs. No custom competitor was written. The NumPy and OpenCV timings include Python orchestration of their operations. These are library workflows, not a language comparison.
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
