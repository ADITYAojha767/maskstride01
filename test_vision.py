"""Behavior tests and optional differential checks against released OpenCV."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import maskstride as ms

try:
    import cv2 as cv
except ImportError:
    cv = None


class Vision(unittest.TestCase):
    def test_pipeline(self):
        image = np.zeros((19, 71, 3), np.uint8)
        image[3:9, 2:10, 2] = 255
        image[11:17, 60:69, 2] = 255
        image[0, 48, 2] = 255
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "example.png"
            self.assertTrue(ms.imwrite(src, image))
            bgr = ms.imread(src)
            np.testing.assert_array_equal(image, bgr)
            hsv = ms.cvtColor(bgr, ms.COLOR_BGR2HSV)
            red = ms.inRange(hsv, (0, 140, 150), (9, 255, 255))
            clean = ms.morphologyEx(red, ms.MORPH_OPEN)
            self.assertEqual(ms.measure(clean), (102, (2, 3, 67, 14)))
            n, labels, stats, centers = ms.connectedComponentsWithStats(clean)
            self.assertEqual(n, 3)
            self.assertEqual(labels.dtype, np.int32)
            np.testing.assert_array_equal(stats[1:], [[2, 3, 8, 6, 48], [60, 11, 9, 6, 54]])
            np.testing.assert_array_equal(centers[1:], [[5.5, 5.5], [64, 13.5]])
            out = Path(folder) / "result.png"
            self.assertTrue(ms.imwrite(out, clean))
            np.testing.assert_array_equal(clean, ms.imread(out, ms.IMREAD_GRAYSCALE))
            self.assertIsNone(ms.imread(Path(folder) / "missing.png"))

    def test_errors(self):
        a = np.zeros((10, 10), np.uint8)
        for f in [lambda: ms.inRange(a, -1, 255),
                  lambda: ms.threshold(a, 1, 255, 7),
                  lambda: ms.connectedComponents(a, connectivity=5),
                  lambda: ms.erode(a, np.ones((4, 4), np.uint8)),
                  lambda: ms.dilate(a, np.zeros((3, 3), np.uint8)),
                  lambda: ms.absdiff(a, a[1:]),
                  lambda: ms.resize(a, (0, 1)),
                  lambda: ms.cvtColor(a, ms.COLOR_BGR2GRAY),
                  lambda: ms.measure(a[:0])]:
            with self.assertRaises(ValueError):
                f()
        with self.assertRaises(TypeError):
            ms.erode(a.astype(float))

    def test_components(self):
        a = np.eye(5, dtype=np.uint8)
        self.assertEqual(ms.connectedComponents(a, connectivity=4)[0], 6)
        self.assertEqual(ms.connectedComponents(a, connectivity=8)[0], 2)
        a.fill(255)
        n, _, stats, centers = ms.connectedComponentsWithStats(a)
        self.assertEqual(n, 2)
        self.assertTrue(np.isnan(centers[0]).all())
        self.assertEqual(stats[0, 4], 0)
        self.assertEqual(ms.boundingRect(ms.bitwise_not(a)), (0, 0, 0, 0))

    def test_alpha_and_noncontiguous(self):
        rng = np.random.default_rng(25)
        bgra = rng.integers(0, 256, (17, 73, 4), np.uint8)[:, ::-1]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "alpha.png"
            self.assertTrue(ms.imwrite(path, bgra))
            np.testing.assert_array_equal(ms.imread(path, -1), bgra)
        self.assertEqual(ms.resize(bgra, (61, 8)).shape, (8, 61, 4))
        self.assertEqual(ms.measure(np.zeros((3, 1), np.uint8)), (0, (0, 0, 0, 0)))


@unittest.skipUnless(cv is not None, "Install opencv-python-headless for reference checks")
class Reference(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2653)

    def test_color_and_range(self):
        for channels in (3, 4):
            bgr = self.rng.integers(0, 256, (173, 437, channels), np.uint8)[:, ::-1]
            for mode in (4, 6, 7, 10, 11, 40, 41):
                np.testing.assert_array_equal(ms.cvtColor(bgr, mode), cv.cvtColor(bgr, mode))
            a = bgr[:, :, 0]
            np.testing.assert_array_equal(ms.cvtColor(a, 8), cv.cvtColor(a, 8))
            np.testing.assert_array_equal(ms.inRange(a, 10, 206), cv.inRange(a, 10, 206))
            lo, hi = (44,)*channels, (194,)*channels
            np.testing.assert_array_equal(ms.inRange(bgr, lo, hi), cv.inRange(bgr, lo, hi))

    def test_threshold_and_boundaries(self):
        for w in [1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 321]:
            a = self.rng.integers(0, 256, (21, w), np.uint8)
            for mode in range(5):
                for cutoff in (0, 73, 255):
                    c, b = ms.threshold(a, cutoff, 209, mode)
                    ref, pixels = cv.threshold(a, cutoff, 209, mode)
                    self.assertEqual(c, ref)
                    np.testing.assert_array_equal(b, pixels)
                    self.assertEqual(ms.measure(b), (cv.countNonZero(pixels), cv.boundingRect(pixels)))
            a[:3, :] = 0
            a[:, :min(w, 51)] = 0
            self.assertEqual(ms.measure(a), (cv.countNonZero(a), cv.boundingRect(a)))
        for a in [np.full((7, 7), 33, np.uint8), self.rng.integers(0, 256, (200, 257), np.uint8)]:
            for mode in [8, 9]:
                cut, b = ms.threshold(a, 0, 255, mode)
                ref, pixels = cv.threshold(a, 0, 255, mode)
                self.assertEqual(cut, ref)
                np.testing.assert_array_equal(b, pixels)

    def test_logic_and_resize(self):
        for shape in [(8, 127), (31, 7, 3), (20, 41, 4)]:
            a, b = self.rng.integers(0, 256, (2, *shape), np.uint8)
            for op in ("bitwise_and", "bitwise_or", "bitwise_xor", "absdiff"):
                np.testing.assert_array_equal(getattr(ms, op)(a, b), getattr(cv, op)(a, b))
            np.testing.assert_array_equal(ms.bitwise_not(a), cv.bitwise_not(a))
            for dsize in ((3, 2), (161, 27), (1, 1)):
                np.testing.assert_array_equal(ms.resize(a, dsize),
                                              cv.resize(a, dsize, interpolation=cv.INTER_NEAREST))

    def test_morphology(self):
        kernels = [np.ones((3, 3), np.uint8), np.ones((3, 5), np.uint8),
                   np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8),
                   np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], np.uint8)]
        for w in (1, 31, 34, 64, 65, 66, 123):
            a = self.rng.integers(0, 256, (13, w), np.uint8)[::-1]
            for k in kernels:
                for iterations in (0, 1, 2, 3):
                    for op in range(7):
                        with self.subTest(width=w, operation=op, iterations=iterations):
                            np.testing.assert_array_equal(
                                ms.morphologyEx(a, op, k, iterations=iterations),
                                cv.morphologyEx(a, op, k, iterations=iterations))

    def test_component_equivalence(self):
        for shape in ((1, 1), (2, 3), (21, 69), (65, 101)):
            for density in (0, .03, .4, .9, 1):
                a = np.uint8(self.rng.random(shape) < density)
                for connectivity in (4, 8):
                    n, l, s, c = ms.connectedComponentsWithStats(a, connectivity=connectivity)
                    rn, rl, rs, rc = cv.connectedComponentsWithStats(a, connectivity=connectivity)
                    self.assertEqual(n, rn)
                    # Numeric IDs may be assigned in different orders.
                    match = np.zeros(n, np.int32)
                    match[l] = rl
                    self.assertEqual(len(np.unique(match)), n)
                    np.testing.assert_array_equal(match[l], rl)
                    np.testing.assert_array_equal(s, rs[match])
                    np.testing.assert_allclose(c, rc[match], rtol=0, atol=1e-12, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
