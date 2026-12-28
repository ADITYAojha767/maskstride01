"""Blood computer vision kernels, video adapters and segmentation metrics."""
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys
import math
import os

import numpy as np

__version__ = "0.3.0"

_buffers = None
if (sys.implementation.name == "cpython" and sys.version_info >= (3, 11)
        and not os.environ.get("MASKSTRIDE_CTYPES")
        and "t" not in getattr(sys, "abiflags", "")):
    try:
        if __package__:
            from . import _msbuffers as _buffers
        else:
            import _msbuffers as _buffers
    except ImportError:
        pass


@lru_cache(maxsize=1)
def _load():
    ext = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    stem = "_maskstride"
    path = Path(__file__).resolve().with_name(stem + ext)
    if C.sizeof(C.c_void_p) != 8:
        raise RuntimeError("Maskstride requires a 64-bit Python")
    if not path.is_file():
        raise RuntimeError(f"Missing {path.name}. Run python build.py first.")
    lib = C.CDLL(str(path))
    ptr, n = C.c_void_p, C.c_size_t
    lib.ms_pack.argtypes = [ptr, n, n, n, ptr, n]
    lib.ms_pairwise.argtypes = [ptr, n, ptr, n, n, n, C.c_uint32, ptr, n]
    lib.ms_single.argtypes = [ptr, n, ptr, n, C.c_uint32, ptr, n]
    u, byte = C.c_uint32, C.c_uint8
    lib.ms_draw.argtypes = [ptr, n, n, n, ptr, n, ptr, n]
    lib.ms_contours.argtypes = [ptr, n, n, n, u, u, ptr, n, ptr, n, ptr, n]
    lib.ms_geometry.argtypes = [ptr, n, u, ptr, n]
    lib.ms_color.argtypes = [ptr, n, u, u, ptr, n]
    lib.ms_threshold.argtypes = [ptr, n, byte, byte, u, ptr, n]
    lib.ms_range.argtypes = [ptr, n] * 4
    lib.ms_bytes.argtypes = [ptr, n, ptr, n, u, ptr, n]
    lib.ms_measure.argtypes = [ptr, n, n, n, ptr, n]
    lib.ms_morph.argtypes = [ptr, n, n, n, ptr, n, n, n, u, ptr, n]
    lib.ms_label.argtypes = [ptr, n, n, n, u, ptr, n]
    lib.ms_associate.argtypes = [ptr, n, ptr, n, C.c_double, ptr, n]
    lib.ms_associate.restype = C.c_int32
    lib.ms_stats.argtypes = [ptr, n, n, n, ptr, n, ptr, n]
    lib.ms_resize.argtypes = [ptr, n, n, n, n, n, n, ptr, n]
    for fn in (lib.ms_pack, lib.ms_pairwise, lib.ms_single, lib.ms_color,
               lib.ms_threshold, lib.ms_range, lib.ms_bytes, lib.ms_measure,
               lib.ms_morph, lib.ms_label, lib.ms_stats, lib.ms_resize, lib.ms_contours, lib.ms_geometry, lib.ms_draw):
        fn.restype = C.c_int32
    lib.blood_last_trap_code.argtypes = []
    lib.blood_last_trap_code.restype = C.c_int32
    return lib


def _check(status, lib):
    if status == 1:
        return
    if status == 0:
        raise RuntimeError(f"Blood trapped with code {lib.blood_last_trap_code()}")
    raise ValueError("Native kernel rejected the shape or packed data")


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Packed:
    """Reusable snapshot. Create with pack() and keep the storage read-only."""
    _words: np.ndarray
    shape: tuple[int, int, int]

    def __post_init__(self):
        n, h, w = self.shape
        x = self._words
        if (not all(type(z) is int and 0 <= z <= 2147483647 for z in (n, h, w))
                or not h or not w or type(x) is not np.ndarray
                or x.shape != (n, 5 + h * ((w + 63) // 64))
                or x.dtype != np.uint64 or not x.flags.c_contiguous
                or not x.flags.aligned or x.flags.writeable):
            raise ValueError("Invalid packed storage")

    @property
    def areas(self):
        return self._words[:, 0].copy()

    @property
    def nbytes(self):
        return self._words.nbytes


def pack(masks):
    """Snapshot one HxW mask or NxHxW masks. Every nonzero byte is foreground."""
    a = np.asarray(masks)
    if a.dtype not in (np.uint8, np.bool_):
        raise TypeError("Expected uint8 or bool masks. Threshold probabilities first.")
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or min(a.shape[1:]) < 1 or max(a.shape) > 2147483647:
        raise ValueError("Expected (N,H,W) or (H,W) with positive height and width")
    a = np.ascontiguousarray(a)
    n, h, w = a.shape
    words = np.empty((n, 5 + h * ((w + 63) // 64)), dtype=np.uint64)
    if n:
        if _buffers is not None:
            status = _buffers.pack(a, h, w, words)
            if status != 1:
                _check(status, _load())
        else:
            lib = _load()
            _check(lib.ms_pack(a.ctypes.data, a.size, h, w, words.ctypes.data, words.size), lib)
    words.flags.writeable = False
    # Shape and layout were established locally. Public Packed() still validates.
    snapshot = object.__new__(Packed)
    object.__setattr__(snapshot, "_words", words)
    object.__setattr__(snapshot, "shape", a.shape)
    return snapshot


def pairwise(left, right, *, metric="iou"):
    """Return a float64 [len(left), len(right)] matrix. Empty vs empty scores 0."""
    if metric not in ("iou", "dice"):
        raise ValueError("Expected metric='iou' or 'dice'")
    lib = _load()
    # A single raw pair can bypass the allocation and packing of two snapshots.
    if (type(left) is np.ndarray and type(right) is np.ndarray
            and left.ndim in (2, 3) and right.ndim in (2, 3)
            and (left.ndim == 2 or len(left) == 1)
            and (right.ndim == 2 or len(right) == 1)
            and left.shape[-2:] == right.shape[-2:] and left.size > 0
            and max(left.shape) <= 2147483647
            and left.dtype in (np.uint8, np.bool_) and right.dtype in (np.uint8, np.bool_)
            and left.flags.c_contiguous and right.flags.c_contiguous):
        result = np.empty((1, 1), dtype=np.float64)
        _check(lib.ms_single(left.ctypes.data, left.size, right.ctypes.data, right.size,
                             metric == "dice", result.ctypes.data, 1), lib)
        return result
    a = left if type(left) is Packed else pack(left)
    b = right if type(right) is Packed else pack(right)
    if a.shape[1:] != b.shape[1:]:
        raise ValueError("Mask height and width must match")
    m, h, w = a.shape
    scores = np.empty((m, b.shape[0]), dtype=np.float64)
    if scores.size:
        x, y = a._words, b._words
        if _buffers is not None:
            _check(_buffers.score(x, y, h, w, metric == "dice", scores), lib)
        else:
            _check(lib.ms_pairwise(x.ctypes.data, x.size, y.ctypes.data, y.size,
                                   h, w, metric == "dice", scores.ctypes.data, scores.size), lib)
    return scores


def blocks(left, right, *, rows=128, metric="iou"):
    """Yield (starting row, scores) without allocating the full score matrix."""
    if type(rows) is not int or rows < 1:
        raise ValueError("rows must be a positive integer")
    if metric not in ("iou", "dice"):
        raise ValueError("Unknown metric")
    a = left if type(left) is Packed else pack(left)
    b = right if type(right) is Packed else pack(right)
    if a.shape[1:] != b.shape[1:]:
        raise ValueError("Mask height and width must match")
    n, h, w = a.shape
    for start in range(0, n, rows):
        part = a._words[start:start + rows]
        yield start, pairwise(Packed(part, (len(part), h, w)), b, metric=metric)


# OpenCV-style entry points. The Python layer checks metadata, allocates arrays
# and translates statuses. Calls use the same kernels exported for WebAssembly.
COLOR_BGR2RGB = COLOR_RGB2BGR = 4
COLOR_BGR2GRAY, COLOR_RGB2GRAY = 6, 7
COLOR_GRAY2BGR = COLOR_GRAY2RGB = 8
COLOR_BGRA2GRAY, COLOR_RGBA2GRAY = 10, 11
COLOR_BGR2HSV, COLOR_RGB2HSV = 40, 41
THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV = range(5)
THRESH_OTSU = 8
MORPH_ERODE, MORPH_DILATE, MORPH_OPEN, MORPH_CLOSE = range(4)
MORPH_GRADIENT, MORPH_TOPHAT, MORPH_BLACKHAT = 4, 5, 6
CC_STAT_LEFT, CC_STAT_TOP, CC_STAT_WIDTH, CC_STAT_HEIGHT, CC_STAT_AREA = range(5)
IMREAD_GRAYSCALE, IMREAD_COLOR, IMREAD_UNCHANGED = 0, 1, -1
INTER_NEAREST = 0
CV_32S = 4


def _integer(value, low, high, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{label} must be an integer")
    if not low <= int(value) <= high:
        raise ValueError(f"{label} must be between {low} and {high}")
    return int(value)


def _image(src, gray=False):
    a = np.asarray(src)
    if a.dtype != np.uint8:
        raise TypeError("Expected a uint8 image")
    if not gray and a.ndim == 3 and a.shape[-1] == 1:
        a = a[:, :, 0]
    if a.ndim != 2 and (gray or a.ndim != 3 or a.shape[-1] not in (3, 4)):
        raise ValueError("Expected HxW" if gray else "Expected HxW, HxWx3 or HxWx4")
    if not a.size or a.shape[0] * a.shape[1] > 2147483647:
        raise ValueError("Image is empty or too large")
    return np.ascontiguousarray(a)


def _ref(a):
    return a.ctypes.data, a.size


def cvtColor(src, code):
    """Convert BGR/RGB(A) to gray or HSV, swap R/B, or expand gray to BGR."""
    a = _image(src)
    c = 1 if a.ndim == 2 else a.shape[-1]
    code = _integer(code, 0, 41, "code")
    if code not in (4, 6, 7, 8, 10, 11, 40, 41) or ((c == 1) != (code == 8)):
        raise ValueError("Unsupported color conversion or channel count")
    shape = a.shape[:2] if code in (6, 7, 10, 11) else (*a.shape[:2], 3)
    out = np.empty(shape, np.uint8)
    lib = _load()
    _check(lib.ms_color(*_ref(a), c, code, *_ref(out)), lib)
    return out


def threshold(src, thresh, maxval, type=THRESH_BINARY):
    """Return (chosen cutoff, result). Otsu is available on grayscale input."""
    if (_buffers is not None and isinstance(src, np.ndarray)
            and src.dtype == np.uint8 and src.flags.c_contiguous and src.ndim == 2
            and 0 < src.size <= 2147483647 and type.__class__ is int and 0 <= type <= 4
            and thresh.__class__ is int and maxval.__class__ is int
            and 0 <= thresh <= 255 and 0 <= maxval <= 255):
        out = np.empty(src.shape, np.uint8)
        status = _buffers.threshold(src, thresh, maxval, type, out)
        if status <= 0:
            _check(status, _load())
        return float(status - 1), out
    mode = _integer(type, 0, 12, "type")
    if mode & 7 > 4:
        raise ValueError("Unknown threshold mode")
    a = _image(src, gray=bool(mode & THRESH_OTSU))
    if not math.isfinite(thresh) or not math.isfinite(maxval) or not 0 <= thresh <= 255:
        raise ValueError("Provide finite values and a threshold in [0, 255]")
    cut = int(thresh)
    high = int(round(min(255, max(0, maxval))))
    out = np.empty_like(a)
    lib = _load()
    n = (_buffers.threshold(a, cut, high, mode, out) if _buffers is not None else
         lib.ms_threshold(*_ref(a), cut, high, mode, *_ref(out)))
    if n <= 0:
        _check(n, lib)
    return float(n - 1), out


def inRange(src, lowerb, upperb):
    """Select pixels inside an inclusive per-channel uint8 interval."""
    a = _image(src)
    c = 1 if a.ndim == 2 else a.shape[2]

    def bound(value):
        b = np.atleast_1d(value)
        if b.shape != (c,) or b.dtype.kind not in "iu" or np.any(b < 0) or np.any(b > 255):
            raise ValueError(f"Provide {c} integer bounds in [0, 255]")
        return np.ascontiguousarray(b, dtype=np.uint8)

    low, high = bound(lowerb), bound(upperb)
    out = np.empty(a.shape[:2], np.uint8)
    lib = _load()
    _check(lib.ms_range(*_ref(a), *_ref(low), *_ref(high), *_ref(out)), lib)
    return out


def _combine(src1, src2, op):
    a = _image(src1)
    b = a if op == 3 else _image(src2)
    if a.shape != b.shape:
        raise ValueError("Source images must have identical shapes")
    out = np.empty_like(a)
    lib = _load()
    _check(lib.ms_bytes(*_ref(a), *_ref(b), op, *_ref(out)), lib)
    return out


def bitwise_and(src1, src2):
    return _combine(src1, src2, 0)


def bitwise_or(src1, src2):
    return _combine(src1, src2, 1)


def bitwise_xor(src1, src2):
    return _combine(src1, src2, 2)


def bitwise_not(src):
    return _combine(src, None, 3)


def absdiff(src1, src2):
    return _combine(src1, src2, 4)


def measure(src):
    """Compute count and (x, y, width, height) in one SIMD pass."""
    a = _image(src, gray=True)
    if _buffers is not None:
        return _buffers.measure(a, *a.shape)
    out = np.empty(5, np.uint64)
    lib = _load()
    _check(lib.ms_measure(*_ref(a), *a.shape, *_ref(out)), lib)
    return int(out[0]), tuple(map(int, out[1:]))


def countNonZero(src):
    return measure(src)[0]


def boundingRect(src):
    if isinstance(src, np.ndarray) and src.dtype == np.int32:
        return tuple(map(int, _geometry(src, True)[2:]))
    return measure(src)[1]


def morphologyEx(src, op, kernel=None, *, iterations=1):
    """Centered grayscale morphology with an odd, flat kernel and neutral border."""
    a = _image(src, gray=True)
    op = _integer(op, 0, 6, "op")
    iterations = _integer(iterations, 0, 2147483647, "iterations")
    k = np.ones((3, 3), np.uint8) if kernel is None else np.asarray(kernel)
    if (k.ndim != 2 or any(x > 63 or x % 2 == 0 for x in k.shape)
            or k.dtype.kind not in "biu" or not k.any()):
        raise ValueError("Expected a nonempty odd kernel, maximum 63x63")
    k = np.ascontiguousarray(k != 0, dtype=np.uint8)
    lib = _load()

    def apply(img, dilate):
        if not iterations:
            return img.copy()
        tmp = np.empty_like(img)
        spare = np.empty_like(img) if iterations > 1 else None
        for _ in range(iterations):
            _check(lib.ms_morph(*_ref(img), *img.shape, *_ref(k), *k.shape,
                                dilate, *_ref(tmp)), lib)
            img, tmp, spare = tmp, spare, tmp
        return img

    if op <= 1:
        return apply(a, op)
    if op == MORPH_GRADIENT:
        return _combine(apply(a, 1), apply(a, 0), 5)
    closing = int(op in (MORPH_CLOSE, MORPH_BLACKHAT))
    target = apply(apply(a, closing), 1 - closing)
    if op <= MORPH_CLOSE:
        return target
    return _combine(a, target, 5) if op == MORPH_TOPHAT else _combine(target, a, 5)


def erode(src, kernel=None, *, iterations=1):
    return morphologyEx(src, MORPH_ERODE, kernel, iterations=iterations)


def dilate(src, kernel=None, *, iterations=1):
    return morphologyEx(src, MORPH_DILATE, kernel, iterations=iterations)


def connectedComponents(image, *, connectivity=8, ltype=CV_32S):
    """Return the label count (including background) and row-major int32 labels."""
    a = _image(image, gray=True)
    if connectivity not in (4, 8) or ltype != CV_32S:
        raise ValueError("Expected 4 or 8 neighbors and CV_32S output")
    labels = np.empty(a.shape, np.int32)
    lib = _load()
    count = lib.ms_label(*_ref(a), *a.shape, int(connectivity), *_ref(labels))
    if count <= 0:
        _check(count, lib)
    return count, labels


def connectedComponentsWithStats(image, *, connectivity=8, ltype=CV_32S):
    """Return count, labels, [left, top, width, height, area] rows and (x,y) centers."""
    count, labels = connectedComponents(image, connectivity=connectivity, ltype=ltype)
    stats = np.empty((count, 5), np.int32)
    centers = np.empty((count, 2), np.float64)
    lib = _load()
    _check(lib.ms_stats(*_ref(labels), *labels.shape, *_ref(stats), *_ref(centers)), lib)
    return count, labels, stats, centers


class ComponentTracker:
    """Match foreground components with the native motion predictor.

    One tracker per sequence. Call push once per binary mask, including
    blank frames. History is bounded and returned events are caller-owned.
    """

    def __init__(self, *, min_iou=0.25, max_missed=1, min_pixels=1):
        if (type(min_iou) not in (int, float) or not 0 < min_iou <= 1 or
                type(max_missed) is not int or not 0 <= max_missed <= 10000 or
                type(min_pixels) is not int or min_pixels < 1):
            raise ValueError("Invalid IoU, missed-frame budget or pixel minimum")
        self._iou = min_iou
        self._missed = max_missed
        self._minimum = min_pixels
        self._frame = 0
        self._serial = 1
        self._active = []
        self._shape = None
        self._finished = False

    def push(self, mask):
        if self._finished:
            raise RuntimeError("Tracker has finished")
        image = _image(mask, gray=True)
        if self._shape is not None and self._shape != image.shape:
            raise ValueError("Frame dimensions changed")
        count, labels = connectedComponents(image, connectivity=8)
        if count > 20001:
            raise ValueError("Too many components")
        stats = np.empty((count, 5), np.int32)
        centers = np.empty((count, 2), np.float64)
        lib = _load()
        _check(lib.ms_stats(*_ref(labels), *labels.shape, *_ref(stats), *_ref(centers)), lib)
        selected = np.flatnonzero(stats[1:, 4] >= self._minimum) + 1
        if len(selected) > 1024:
            raise ValueError("More than 1024 detections")
        boxes = np.ascontiguousarray(stats[selected, :4])
        history = np.empty((len(self._active), 8), np.int32)
        frame = self._frame
        for i, (_, last, previous) in enumerate(self._active):
            when, box = last
            past, old = previous
            history[i] = (*box, box[0] - old[0], box[1] - old[1],
                          max(1, when - past), frame - when)
        out = np.empty(len(history) + len(boxes), np.int32)
        if len(history):
            _check(lib.ms_associate(*_ref(history), *_ref(boxes), self._iou, *_ref(out)), lib)

        active, events = [], []
        serial = self._serial

        def observe(index, key, prior=None):
            box = tuple(map(int, boxes[index]))
            current = (frame, box)
            active.append((key, current, prior or current))
            row = selected[index]
            events.append(dict(id=key, frame=frame, event="match" if prior else "birth",
                               detection=index, box=list(box), area=int(stats[row, 4]),
                               centroid=centers[row].tolist()))

        for i, (key, last, previous) in enumerate(self._active):
            if out[i] >= 0:
                observe(int(out[i]), key, last)
            elif frame - last[0] > self._missed:
                events.append(dict(id=key, frame=frame, event="exit", lastSeen=last[0]))
            else:
                active.append((key, last, previous))
        for i in range(len(boxes)):
            if not len(history) or not out[len(history) + i]:
                observe(i, serial)
                serial += 1
        if len(active) > 1024:
            raise ValueError("More than 1024 active tracks")
        self._shape = image.shape
        self._active = active
        self._serial = serial
        self._frame += 1
        return events

    def finish(self):
        events = [dict(id=key, frame=self._frame, event="exit", lastSeen=last[0])
                  for key, last, _ in self._active]
        self._active.clear()
        self._finished = True
        return events

def resize(src, dsize, *, interpolation=INTER_NEAREST):
    """Resize (width, height) with exact integer nearest-neighbor mapping."""
    a = _image(src)
    if interpolation != INTER_NEAREST or len(dsize) != 2:
        raise ValueError("Use (width, height) and INTER_NEAREST")
    w, h = (_integer(n, 1, 2147483647, "size") for n in dsize)
    if h * w > 2147483647:
        raise ValueError("Image too large")
    c = 1 if a.ndim == 2 else a.shape[2]
    out = np.empty((h, w, *a.shape[2:]), np.uint8)
    lib = _load()
    _check(lib.ms_resize(*_ref(a), *a.shape[:2], c, h, w, *_ref(out)), lib)
    return out


def imread(filename, flags=IMREAD_COLOR):
    """Decode an 8-bit image using Pillow codecs. An unreadable file returns None."""
    from PIL import Image, ImageOps
    if flags not in (IMREAD_COLOR, IMREAD_GRAYSCALE, IMREAD_UNCHANGED):
        raise ValueError("Unsupported read mode")
    try:
        with Image.open(filename) as img:
            if flags == IMREAD_UNCHANGED:
                if img.mode == "L":
                    return np.array(img)
                if "A" in img.getbands() or "transparency" in img.info:
                    return np.array(img.convert("RGBA"))[:, :, [2, 1, 0, 3]].copy()
            else:
                img = ImageOps.exif_transpose(img)
            rgb = np.asarray(img.convert("RGB"))
            return cvtColor(rgb, COLOR_RGB2GRAY if flags == IMREAD_GRAYSCALE else COLOR_RGB2BGR)
    except OSError:
        return None


def imwrite(filename, img):
    """Encode a uint8 grayscale, BGR or BGRA image using a Pillow codec."""
    from PIL import Image
    a = _image(img)
    if a.ndim == 3:
        a = cvtColor(a, COLOR_BGR2RGB) if a.shape[2] == 3 else a[:, :, [2, 1, 0, 3]].copy()
    try:
        Image.fromarray(a).save(filename)
    except OSError:
        return False
    return True


RETR_EXTERNAL, RETR_LIST, RETR_CCOMP, RETR_TREE = range(4)
CHAIN_APPROX_NONE, CHAIN_APPROX_SIMPLE = 1, 2


def findContours(image, mode=RETR_TREE, method=CHAIN_APPROX_SIMPLE, *, offset=(0, 0)):
    """Trace uint8 foreground. Return int32 OpenCV-style points and hierarchy."""
    a = _image(image, gray=True)
    if a.size > 268435455:
        raise ValueError("Image too large for contour indexing")
    mode = _integer(mode, 0, 3, "mode")
    method = _integer(method, 1, 2, "method")
    dx, dy = offset
    dx = _integer(dx, -2147483648, 2147483648 - a.shape[1], "x offset")
    dy = _integer(dy, -2147483648, 2147483648 - a.shape[0], "y offset")
    lib = _load()
    counts = np.empty(2, np.uint64)
    # Allocate for typical outlines first. Retry once with exact capacities
    # for highly fragmented images. The native call never writes past a slice.
    capacity = min(4 * a.size, max(256, a.size // 8))
    rows = min(a.size, max(128, a.size // 128))
    for _ in range(2):
        xy = np.empty((capacity, 1, 2), np.int32)
        meta = np.empty((rows, 6), np.int32)
        status = lib.ms_contours(*_ref(a), *a.shape, mode, method,
                                 *_ref(xy), *_ref(meta), *_ref(counts))
        capacity, rows = map(int, counts) if status in (1, 2) else (0, 0)
        if status == 2:
            continue
        _check(status, lib)
        if rows == 0:
            return (), None
        if xy.shape[0] > 3 * capacity:
            xy = xy[:capacity].copy()
        if dx or dy:
            xy[:capacity] += np.array([dx, dy], dtype=np.int32)
        curves = tuple(xy[first:last] for first, last in meta[:rows, :2])
        return curves, meta[None, :rows, 2:].copy()
    raise RuntimeError("The foreground changed during contour tracing")


def _geometry(contour, closed):
    a = np.asarray(contour)
    if a.dtype != np.int32 or a.ndim not in (2, 3) or a.shape[-1] != 2 or (
            a.ndim == 3 and a.shape[1] != 1):
        raise ValueError("Expected an int32 array of shape (N, 1, 2) or (N, 2)")
    a = np.require(a, requirements=["C", "A"])
    out = np.empty(6, np.float64)
    lib = _load()
    _check(lib.ms_geometry(*_ref(a), bool(closed), *_ref(out)), lib)
    return out


def contourArea(contour, oriented=False):
    """Return the polygon area using pixel-center coordinates."""
    area = float(_geometry(contour, True)[0])
    return area if oriented else abs(area)


def arcLength(curve, closed):
    return float(_geometry(curve, closed)[1])


if __package__:
    from ._media import (
        VideoCapture, VideoWriter, VideoWriter_fourcc, listCameras,
        CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_COUNT,
        CAP_PROP_FPS, CAP_PROP_POS_FRAMES, CAP_PROP_POS_MSEC,
    )
else:
    from maskstride_media import (
        VideoCapture, VideoWriter, VideoWriter_fourcc, listCameras,
        CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_COUNT,
        CAP_PROP_FPS, CAP_PROP_POS_FRAMES, CAP_PROP_POS_MSEC,
    )


def drawContours(image, contours, contourIdx, color, thickness=1):
    """Draw one-pixel contour outlines in place. A negative index selects all."""
    if not isinstance(image, np.ndarray) or not image.flags.writeable:
        raise ValueError("Expected a writable uint8 ndarray")
    if thickness != 1:
        raise ValueError("Only one-pixel outlines are supported")
    a = _image(image)
    channels = a.shape[2] if a.ndim == 3 else 1
    values = np.atleast_1d(color)
    if (values.shape != (channels,) or values.dtype.kind not in "iu"
            or np.any(values < 0) or np.any(values > 255)):
        raise ValueError(f"Expected {channels} integer color values in [0, 255]")
    ink = np.array(values, dtype=np.uint8, copy=True)
    index = _integer(contourIdx, -2147483648, 2147483647, "contourIdx")
    selected = contours if index < 0 else [contours[index]]
    lib = _load()
    for part in selected:
        xy = np.asarray(part)
        if xy.dtype != np.int32 or xy.ndim not in (2, 3) or xy.shape[-1] != 2 or (
                xy.ndim == 3 and xy.shape[1] != 1):
            raise ValueError("Expected int32 contour points")
        xy = np.require(xy, requirements=["C", "A"])
        if np.may_share_memory(a, xy):
            xy = xy.copy()
        _check(lib.ms_draw(*_ref(a), *a.shape[:2], *_ref(ink), *_ref(xy)), lib)
    if a is not image:
        image[...] = a.reshape(image.shape)
    return image
