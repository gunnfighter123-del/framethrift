# SPDX-License-Identifier: GPL-2.0-or-later
"""python -m unittest discover tests     (needs the bpy module, or run inside Blender)"""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import framethrift as ft


class Core(unittest.TestCase):
    def test_sample_identity_and_shift(self):
        img = np.random.default_rng(0).random((20, 30, 4), np.float32)
        y, x = np.mgrid[:20, :30].astype(np.float32)
        np.testing.assert_allclose(ft.sample(img, x.ravel(), y.ravel()).reshape(img.shape), img, atol=1e-5)
        got = ft.sample(img, x.ravel() + 1, y.ravel()).reshape(img.shape)
        np.testing.assert_allclose(got[:, :-1], img[:, 1:], atol=1e-5)

    def test_rectangles_cover_every_bad_block(self):
        rng = np.random.default_rng(1)
        for share in (0, .01, .1, .6, 1):
            bad = rng.random((23, 40)) < share
            rects, cost = ft.rectangles(bad, 640, 360, 1500)
            done = np.zeros((360, 640), bool)
            for x0, y0, x1, y1 in rects:
                self.assertTrue(0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 360)
                # only the part with full weight counts, the rest is the feathered seam
                m = ft.ramp(None, y0, y1, 360)[:, None] * ft.ramp(None, x0, x1, 640)[None]
                done[y0:y1, x0:x1] |= m >= 1
            self.assertTrue(done[np.kron(bad, np.ones((16, 16), bool))[:360]].all())

    def test_blur_keeps_constant(self):
        np.testing.assert_allclose(ft.box_blur(np.full((9, 11, 3), .3, np.float32), 2), .3, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
