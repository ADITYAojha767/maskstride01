"""Check and time the same segmentation operations on all eight COCO8-Seg photos."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
import maskstride as ms

SHA = "82c651abd01d556c77769ea834ebff1e77f76a291463e987fb69b63a87e8eb80"
KERNEL = np.ones((3, 3), np.uint8)
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)


def pipeline(lib, img):
    gray = lib.cvtColor(img, lib.COLOR_BGR2GRAY)
    level, mask = lib.threshold(gray, 0, 255, lib.THRESH_BINARY | lib.THRESH_OTSU)
    opened = lib.morphologyEx(mask, lib.MORPH_OPEN, KERNEL)
    return level, opened, lib.connectedComponentsWithStats(opened, connectivity=8)


def validate(img):
    cut, mask, (n, labels, stats, centers) = pipeline(ms, img)
    ref, pixels, (rn, ids, rs, rc) = pipeline(cv, img)
    np.testing.assert_equal(cut, ref)
    np.testing.assert_array_equal(mask, pixels)
    np.testing.assert_equal(n, rn)
    mapping = np.zeros(n, np.int32)
    mapping[labels] = ids
    np.testing.assert_equal(np.unique(mapping).size, n)
    np.testing.assert_array_equal(mapping[labels], ids)
    np.testing.assert_array_equal(stats, rs[mapping])
    np.testing.assert_allclose(centers, rc[mapping], rtol=0, atol=1e-10, equal_nan=True)
    np.testing.assert_equal(ms.measure(mask), (cv.countNonZero(mask), cv.boundingRect(mask)))
    np.testing.assert_array_equal(ms.cvtColor(img, 40), cv.cvtColor(img, 40))
    np.testing.assert_array_equal(ms.threshold(mask, 90, 255, 0)[1], cv.threshold(mask, 90, 255, 0)[1])
    return mask


def run(archive, rounds):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected dataset checksum")
    with zipfile.ZipFile(archive) as z:
        photos = [cv.imdecode(np.frombuffer(z.read(f), dtype=np.uint8), cv.IMREAD_COLOR)
                  for f in sorted(z.namelist()) if f.endswith(".jpg")]
    if len(photos) != 8:
        raise ValueError("Expected eight photographs")
    masks = [validate(i) for i in photos]
    results = {"buffer_adapter": ms._buffers is not None, "platform": platform.system(), "cpu": platform.processor(), "python": platform.python_version(),
               "numpy": np.__version__, "maskstride": ms.__version__, "opencv": cv.__version__,
               "opencv_package": importlib.metadata.version("opencv-python-headless"),
               "images": [list(i.shape) for i in photos], "rounds": rounds, "cases": {}}
    print("Eight photos verified. Timing complete batches of eight.", flush=True)
    for name, inputs, work in [
        ("measure", masks, lambda lib, a: lib.measure(a) if lib is ms else
         (lib.countNonZero(a), lib.boundingRect(a))),
        ("threshold", masks, lambda lib, a: lib.threshold(a, 90, 255, lib.THRESH_BINARY)),
        ("segment", photos, pipeline),
    ]:
        def batch(lib):
            for a in inputs:
                work(lib, a)

        raw = {"Maskstride": [], "OpenCV": []}
        methods = [("Maskstride", ms), ("OpenCV", cv)]
        for _, lib in methods:
            for _ in range(3):
                batch(lib)
        for i in range(rounds):
            for key, lib in (methods if i % 2 == 0 else methods[::-1]):
                t = time.perf_counter_ns()
                batch(lib)
                raw[key].append(time.perf_counter_ns() - t)
        values = {k: {"median_ms": np.median(v)/1e6, "p95_ms": np.percentile(v, 95)/1e6,
                      "ns": v} for k, v in raw.items()}
        print(name, {k: round(v["median_ms"], 4) for k, v in values.items()}, flush=True)
        results["cases"][name] = values
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("local-vision-results.json"))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    args.output.write_text(json.dumps(run(args.archive, args.rounds), indent=2) + "\n", encoding="utf8")
