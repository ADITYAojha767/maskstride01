"""Reproducible single-process CPU comparison. See BENCHMARKS.md."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
import time
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
import pycocotools.mask as coco
import ultrafast_pycocotools.mask as fast
import maskstride as ms

ARCHIVE = "82c651abd01d556c77769ea834ebff1e77f76a291463e987fb69b63a87e8eb80"
SEED = 2718
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)


def workloads(path):
    rng = np.random.default_rng(SEED)
    if path:
        if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE:
            raise ValueError("Unexpected COCO8-Seg archive checksum")
        pairs = []
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if "/labels/" not in name or not name.endswith(".txt"):
                    continue
                instances = []
                for line in archive.read(name).splitlines():
                    xy = np.asarray(line.split()[1:], np.float64).reshape(-1, 2)
                    mask = np.zeros((640, 640), np.uint8)
                    cv.fillPoly(mask, [np.rint(xy * 639).astype(np.int32)], 1)
                    instances.append(mask)
                a = np.stack(instances)
                b = np.zeros_like(a)
                b[:, 3:, 5:] = a[:, :-3, :-5]
                pairs.append((a, b))
        yield "COCO8-Seg", pairs
    for tag, n, side in [("Single", 1, 128), ("Objects", 16, 512), ("Crowded", 32, 640)]:
        a, b = np.zeros((2, n, side, side), np.uint8)
        for i in range(n):
            x, y = rng.integers(side // 5, side * 4 // 5, 2).tolist()
            r = int(rng.integers(side // 12, side // 5))
            cv.circle(a[i], (x, y), r, 1, -1)
            cv.circle(b[i], (x + 8, y - 3), r + 2, 1, -1)
        yield tag, [(a, b)]
    a, b = rng.integers(0, 2, size=(2, 4, 192, 192), dtype=np.uint8)
    yield "Noise", [(a, b)]


def reference(a, b):
    return np.array([[np.count_nonzero(x & y) / max(np.count_nonzero(x | y), 1)
                      for y in b] for x in a])


def cv_prepare(a):
    return a, np.array([cv.countNonZero(x) for x in a], dtype=np.int64)


def np_prepare(a):
    return a, np.array([np.count_nonzero(x) for x in a], dtype=np.int64)


def packed(a):
    p = np.packbits(a.reshape(len(a), -1), axis=1)
    return p, np.bitwise_count(p).sum(1, dtype=np.int64)


def overlaps(method):
    def score(a, b):
        left, la = a
        right, ra = b
        if method == "opencv":
            tmp = np.empty_like(left[0])
            k = np.array([[cv.countNonZero(cv.bitwise_and(x, y, dst=tmp))
                           for y in right] for x in left])
        elif method == "packed":
            k = np.stack([np.bitwise_count(x & right).sum(1, dtype=np.int64) for x in left])
        else:
            tmp = np.empty_like(left[0])
            k = np.array([[np.count_nonzero(np.bitwise_and(x, y, out=tmp))
                           for y in right] for x in left])
        return k / np.maximum(la[:, None] + ra - k, 1)
    return score


def rle(lib):
    def prepare(x):
        return lib.encode(np.asfortranarray(x.transpose(1, 2, 0)))
    return prepare, lambda a, b: lib.iou(a, b, [0] * len(b))


METHODS = {
    "Maskstride": (ms.pack, ms.pairwise),
    "OpenCV": (cv_prepare, overlaps("opencv")),
    "NumPy": (np_prepare, overlaps("numpy")),
    "NumPy packed": (packed, overlaps("packed")),
    "pycocotools": rle(coco),
    "ultrafast-pycocotools": rle(fast),
}


def operation(pairs, prepare, score, mode):
    # Each prepared side is reused only in the matching workflow.
    prepared = [(prepare(a) if mode != "raw" else a,
                 prepare(b) if mode == "prepared" else b) for a, b in pairs]
    if mode == "raw":
        return lambda: [score(prepare(a), prepare(b)) for a, b in prepared]
    if mode == "tracking":
        return lambda: [score(a, prepare(b)) for a, b in prepared]
    return lambda: [score(a, b) for a, b in prepared]


def run(args):
    data = dict(maskstride=ms.__version__, buffer_adapter=ms._buffers is not None, cpu=args.cpu, system=platform.system(), arch=platform.machine(),
                python=platform.python_version(), seed=SEED, rounds=args.rounds,
                blood=subprocess.check_output(["blood", "--version"], text=True).strip(),
                packages={p: importlib.metadata.version(p) for p in
                          ("numpy", "opencv-python-headless", "pycocotools", "ultrafast-pycocotools")},
                results=[])
    for name, pairs in workloads(args.coco):
        expected = [reference(a, b) for a, b in pairs]
        for mode in ("raw", "prepared", "tracking"):
            fns = {key: operation(pairs, *method, mode) for key, method in METHODS.items()}
            for key, fn in fns.items():
                for actual, want in zip(fn(), expected, strict=True):
                    np.testing.assert_allclose(actual, want, rtol=0, atol=1e-12,
                                               err_msg=f"{name} {mode} {key}")
                for _ in range(3):
                    fn()
            raw = {k: [] for k in fns}
            order = list(fns)
            for i in range(args.rounds):
                start = i % len(order)
                for k in order[start:] + order[:start]:
                    fn = fns[k]
                    t = time.perf_counter_ns()
                    fn()
                    raw[k].append(time.perf_counter_ns() - t)
            stats = {k: dict(median_us=statistics.median(v)/1000,
                             p95_us=float(np.percentile(v, 95))/1000, ns=v)
                     for k, v in raw.items()}
            data["results"].append(dict(case=name, mode=mode,
                                         shapes=[[list(x.shape), list(y.shape)] for x, y in pairs],
                                         pairs=sum(x.size for x in expected), stats=stats))
            print(name, mode, *(f"{k} {v['median_us']:.1f}" for k, v in stats.items()), flush=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, help="Path to coco8-seg.zip")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--cpu", default=platform.processor())
    parser.add_argument("--output", type=Path, default=Path("local-results.json"))
    run(parser.parse_args())
