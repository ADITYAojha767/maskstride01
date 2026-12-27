"""CPU pairwise IoU and Dice scores for binary segmentation masks."""
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

__version__ = "0.1.0"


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
    for fn in (lib.ms_pack, lib.ms_pairwise, lib.ms_single):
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
    """Snapshot one HÃ—W mask or NÃ—HÃ—W masks. Every nonzero byte is foreground."""
    a = np.asarray(masks)
    if a.dtype not in (np.uint8, np.bool_):
        raise TypeError("Expected uint8 or bool masks. Threshold probabilities first.")
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or min(a.shape[1:]) < 1 or max(a.shape) > 2147483647:
        raise ValueError("Expected (N,H,W) or (H,W) with positive height and width")
    a = np.ascontiguousarray(a)
    n, h, w = a.shape
    lib = _load()
    words = np.zeros((n, 5 + h * ((w + 63) // 64)), dtype=np.uint64)
    if n:
        _check(lib.ms_pack(a.ctypes.data, a.size, h, w, words.ctypes.data, words.size), lib)
    words.flags.writeable = False
    return Packed(words, a.shape)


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
    scores = np.zeros((m, b.shape[0]), dtype=np.float64)
    if scores.size:
        x, y = a._words, b._words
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
