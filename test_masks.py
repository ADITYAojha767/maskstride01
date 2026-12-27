"""Run with python -m unittest -v after building the native library."""
import unittest
import numpy as np
import maskstride as ms


class Masks(unittest.TestCase):
    def test_reference(self):
        rng = np.random.default_rng(19)
        for w in [1, 2, 31, 32, 33, 63, 64, 65, 97, 127, 128, 129, 511, 1920]:
            for h in (1, 3, 17):
                for prob in (0, .01, .5, 1):
                    with self.subTest(w=w, h=h, prob=prob):
                        x = (rng.random((5, h, w)) < prob)
                        y = (rng.random((3, h, w)) < prob)
                        a = x * rng.integers(1, 256, x.shape, np.uint8)
                        b = y * rng.integers(1, 256, y.shape, np.uint8)
                        pa, pb = ms.pack(a), ms.pack(b)
                        for metric in ("iou", "dice"):
                            np.testing.assert_array_equal(
                                ms.pairwise(a[:1], b[0], metric=metric),
                                ms.pairwise(pa, pb, metric=metric)[:1, :1])
                        np.testing.assert_array_equal(pa.areas, x.sum((1, 2)))
                        inter = (x[:, None] & y).sum((2, 3))
                        union = (x[:, None] | y).sum((2, 3))
                        expected = inter / np.maximum(union, 1)
                        dice = 2 * inter / np.maximum(union + inter, 1)
                        for left, right in ((pa, pb), (x, y), (a, pb)):
                            np.testing.assert_array_equal(ms.pairwise(left, right), expected)
                            np.testing.assert_array_equal(ms.pairwise(right, left, metric="dice").T, dice)

    def test_regions_and_blocks(self):
        a = np.zeros((9, 29, 310), np.uint8)
        for i in range(len(a)):
            a[i, i:i+14, 30*i:30*i+80] = 7
        a = a[:, :, ::-1]
        b = np.roll(a, shift=51, axis=2)
        ref = np.array([[np.count_nonzero(x & y)/np.count_nonzero(x | y)
                         for y in b] for x in a])
        blocks = list(ms.blocks(a, b, rows=4))
        self.assertEqual([i for i, _ in blocks], [0, 4, 8])
        np.testing.assert_array_equal(np.concatenate([s for _, s in blocks]), ref)
        np.testing.assert_array_equal(ms.pairwise(a[0], b), ref[:1])

    def test_empty_and_snapshot(self):
        x = np.ones((2, 7, 61), np.uint8)
        p = ms.pack(x)
        x.fill(0)
        np.testing.assert_array_equal(ms.pairwise(p, p), np.ones((2, 2)))
        np.testing.assert_array_equal(ms.pairwise(x, x), np.zeros((2, 2)))
        self.assertEqual(ms.pairwise(x[:0], p).shape, (0, 2))
        self.assertEqual(ms.pairwise(p, x[:0]).shape, (2, 0))
        self.assertEqual(list(ms.blocks(x[:0], p)), [])

    def test_rejected(self):
        x = np.ones((5, 3), np.uint8)
        for bad in (x[0], x[:0], x[None, None]):
            with self.assertRaises(ValueError):
                ms.pack(bad)
        with self.assertRaises(TypeError):
            ms.pack(x.astype(np.float32))
        with self.assertRaises(ValueError):
            ms.pairwise(x, x.T)
        with self.assertRaises(ValueError):
            ms.pairwise(x, x, metric="typo")
        with self.assertRaises(ValueError):
            list(ms.blocks(x, x, rows=0))
        with self.assertRaises(ValueError):
            ms.Packed(np.ones(8, dtype=np.uint64), (1, 5, 3))


if __name__ == "__main__":
    unittest.main()
