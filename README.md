<a href="https://maskstride.vercel.app/"><img src="docs/overlap.svg" width="100%" alt="Maskstride — open the live website"></a>

[![Check](https://github.com/Bloodstride-Labs/maskstride/actions/workflows/check.yml/badge.svg)](https://github.com/Bloodstride-Labs/maskstride/actions/workflows/check.yml) · [Live demo](https://maskstride.vercel.app/#demo) · [Downloads](https://github.com/Bloodstride-Labs/maskstride/releases/latest) · [Benchmarks](BENCHMARKS.md) · [Architecture](ARCHITECTURE.md)

**Pairwise IoU and Dice for segmentation masks, written in Blood.** Compare predicted objects with labeled masks or carry a prepared batch from one video frame into the next. The Python interface accepts NumPy arrays. The same Blood code runs in the browser through WebAssembly.

## Try it

Install from the GitHub release. Both Python wheels require an x86-64-v3 CPU and 64-bit Python 3.10 or later. The Linux wheel was built and tested on Ubuntu 24.04 and makes no manylinux compatibility claim. The npm archive uses WebAssembly SIMD and exposes single-pair scores. See [the JavaScript example](wasm/README.md).

```sh
# Windows
python -m pip install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.1.0/maskstride-0.1.0-py3-none-win_amd64.whl
# Linux
python -m pip install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.1.0/maskstride-0.1.0-py3-none-linux_x86_64.whl
```

```sh
npm install https://github.com/Bloodstride-Labs/maskstride/releases/download/v0.1.0/maskstride-0.1.0.tgz
```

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
- This early release handles binary masks on CPU. It leaves model inference, tracking assignments and COCO crowd rules to the caller.

## Performance

On an Intel Core i5-13420H with Windows, the raw-input benchmark scored 184 pairs across eight COCO8-Seg scenes. It uses real labels and synthetic shifts. Times are medians of 30 samples and include preparation.

| Workflow | Median |
| --- | ---: |
| Maskstride | **4.125 ms** |
| OpenCV | 15.994 ms |
| ultrafast-pycocotools (Rust) | 36.034 ms |
| NumPy packed | 43.455 ms |
| pycocotools | 47.946 ms |
| NumPy | 70.707 ms |

For one raw 128 × 128 pair, OpenCV won. For prepared batches the advantage over run-length encoding can be much smaller. See [all 15 workloads, p95 and limitations](BENCHMARKS.md) and [raw timings](results.json). These numbers compare specific APIs on one laptop.

## Build from source

Use [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25), Clang 16+ and 64-bit Python 3.12. On Windows install MSVC C++ Build Tools, Windows SDK and LLVM with lld-link. Put the toolchain on PATH. Start in the repository root.

```sh
python -m pip install -r requirements.txt
python build.py
python -m unittest -v
```

The build runs Blood check, lint and tests, then produces a shared library beside the adapter. Blood users can call `pack`, `single` and `pairwise` in the [native package](native/lib.blood) directly. C callers can use the [generated header](maskstride.h). The foreign interface returns 1 for success, -1 for invalid inputs and 0 for a trapped call. Never consume an output after a failed call.

For the interactive example, use LLVM with wasm-ld on PATH, Node.js for the smoke check and a WebAssembly SIMD browser.

```sh
cd native
blood build maskstride --target wasm32-unknown-unknown --emit cdylib -o ../site/maskstride.wasm
cd ..
node verify_wasm.js
python -m http.server 8000 --directory site
```

Open http://localhost:8000. The static site uses no upload service. All demo inputs stay in your browser.

## Contributing

[Maintenance and release process](MAINTAINING.md) · [Security reporting](SECURITY.md)

[Report a reproducible problem](https://github.com/Bloodstride-Labs/maskstride/issues) or [share benchmark results](CONTRIBUTING.md). Hardware diversity and realistic mask batches are particularly useful. [Bloodstride Labs](https://bloodstride-labs.vercel.app) also maintains a [research roadmap](https://github.com/Bloodstride-Labs/.github/blob/main/PROJECTS.md).

[MIT](LICENSE) · Harshit Gupta · [Blood runtime license](site/BLOOD-LICENSE.txt)
