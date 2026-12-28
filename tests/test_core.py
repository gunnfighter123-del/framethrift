# SPDX-License-Identifier: GPL-2.0-or-later
"""python -m unittest discover tests     (needs the bpy module, or run inside Blender)"""
import contextlib, io, os, sys, unittest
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


class Fake(ft.Job):
    """The scheduling logic without any rendering. easy(f) says whether reuse works on frame f."""
    def __init__(self, start, end, stride, easy, done=()):
        self.a = type("A", (), dict(resume=bool(done), stride=stride, split=.6))()
        self.start, self.end, self.easy, self.done = start, end, easy, set(done)
        self.rejected = self.rest = self.tries = 0
        self.made, self.full_times, self.log, self.overhead = [], [], [], 1
        self.R = type("R", (), dict(spent={}, tmp="/nonexistent"))()

    def exists(self, f): return f in self.done
    def frame(self, f): return type("F", (), dict(f=f))()
    def key(self, f, F=None, kind="key"): self.made.append(f); return F or self.frame(f)
    def plain(self, f): self.made.append(f)
    def finish(self, F, rects): self.made.append(F.f)
    def attempt(self, F, A, B): self.tries += 1; return [], .1 if self.easy(F.f) else 1.


class Schedule(unittest.TestCase):
    def run_job(self, *q, **k):
        j = Fake(*q, **k)
        with contextlib.redirect_stdout(io.StringIO()): j.run()
        return j

    def test_every_frame_once(self):
        for easy in (lambda f: True, lambda f: False, lambda f: f % 7 != 0, lambda f: f > 40):
            for start, end, stride in ((1, 1, 12), (1, 2, 12), (5, 60, 12), (0, 47, 1), (3, 100, 9)):
                j = self.run_job(start, end, stride, easy)
                self.assertEqual(sorted(j.made), list(range(start, end + 1)))

    def test_gives_up_quickly_when_reuse_never_works(self):
        self.assertLess(self.run_job(1, 241, 12, lambda f: False).tries, 241 * .15)

    def test_tries_again_when_the_scene_calms_down(self):
        j = self.run_job(1, 241, 12, lambda f: f > 60)
        self.assertGreater(j.tries, 130)

    def test_resume_fills_only_the_gaps(self):
        done = [f for f in range(1, 50) if not 14 <= f <= 20]
        j = self.run_job(1, 49, 12, lambda f: True, done=done)
        self.assertEqual(set(j.made), set(range(13, 26)))
        self.assertEqual(self.run_job(1, 49, 12, lambda f: True, done=range(1, 50)).made, [])


if __name__ == "__main__":
    unittest.main()
