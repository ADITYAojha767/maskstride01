import unittest
import numpy as np
import maskstride as ms
try:
    import cv2 as cv
except ImportError:
    cv = None


class Contours(unittest.TestCase):
    def test_tree_and_geometry(self):
        a = np.zeros((8, 12), np.uint8)
        a[1:7, 2:10] = 7
        a[2:6, 3:7] = 0
        a[4, 4] = 2
        before = a.copy()
        curves, hierarchy = ms.findContours(a)
        np.testing.assert_array_equal(a, before)
        np.testing.assert_array_equal(hierarchy, [[[-1, -1, 1, -1], [-1, -1, 2, 0], [-1, -1, -1, 1]]])
        self.assertEqual(ms.boundingRect(curves[0]), (2, 1, 8, 6))
        self.assertEqual(ms.contourArea(curves[0], True), -35.0)
        self.assertEqual(ms.arcLength(curves[0], True), 24.0)
        self.assertEqual(ms.contourArea(curves[-1]), 0.0)
        self.assertEqual(len(ms.findContours(a, ms.RETR_EXTERNAL)[0]), 1)
        self.assertEqual(ms.findContours(np.zeros_like(a)), ((), None))
        copy = np.zeros_like(a)
        self.assertIs(ms.drawContours(copy, curves, 0, 212), copy)
        self.assertEqual(ms.countNonZero(copy), 24)
        self.assertEqual(copy[1, 2], 212)

    def test_deep_and_fragmented(self):
        y, x = np.indices((133, 133))
        a = (np.minimum.reduce([x, y, 132-x, 132-y]) % 2).astype(np.uint8)
        c, h = ms.findContours(a)
        self.assertEqual(len(c), 66)
        self.assertEqual(h[0, -1, -1], 64)
        a.fill(0)
        a[::2, ::2] = 255
        c, h = ms.findContours(a)
        self.assertEqual(len(c), 67*67)
        self.assertEqual(h.shape, (1, len(c), 4))
        self.assertTrue(all(t.shape == (1, 1, 2) for t in c))

    def test_reject_invalid(self):
        a = np.ones((3, 3), np.uint8)
        for f in (lambda: ms.findContours(a, 5), lambda: ms.findContours(a, 0, 4),
                  lambda: ms.findContours(a, offset=(2147483647, 0)),
                  lambda: ms.drawContours(a, [np.array([[0, -1]], np.int32)], 0, 0),
                  lambda: ms.contourArea(np.array([1, 2], np.int32))):
            with self.assertRaises(ValueError):
                f()

    @unittest.skipUnless(cv is not None, "Install OpenCV for differential checks")
    def test_opencv(self):
        rng = np.random.default_rng(341)
        masks = [np.ones((1, 1), np.uint8), np.eye(17, dtype=np.uint8),
                 np.zeros((5, 1), np.uint8), np.ones((8, 9), np.uint8)]
        for _ in range(130):
            shape = rng.integers(1, 29, size=2)
            masks.append(np.uint8(rng.random(shape) < rng.random()))
        for i, a in enumerate(masks):
            for mode in range(4):
                for method in (1, 2):
                    offset = (3, 2) if i % 2 else (0, 0)
                    cs, hs = ms.findContours(a, mode, method, offset=offset)
                    ref, hier = cv.findContours(a, mode, method, offset=offset)
                    self.assertTrue(np.array_equal(hs, hier))
                    self.assertEqual(len(cs), len(ref))
                    for curve, want in zip(cs, ref):
                        self.assertTrue(np.array_equal(curve, want))
                    if cs:
                        x, r = cs[0], ref[0]
                        self.assertEqual(ms.contourArea(x, True), cv.contourArea(r, oriented=True))
                        self.assertAlmostEqual(ms.arcLength(x, True), cv.arcLength(r, True), delta=1e-4)
                        self.assertEqual(ms.boundingRect(x), cv.boundingRect(r))
                    if cs and mode == 3:
                        left = np.zeros((a.shape[0]+2, a.shape[1]+3, 3), np.uint8)
                        right = left.copy()
                        ms.drawContours(left, cs, -1, (1, 45, 255))
                        cv.drawContours(right, ref, -1, (1, 45, 255))
                        np.testing.assert_array_equal(left, right)


if __name__ == "__main__":
    unittest.main()
