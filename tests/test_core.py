# SPDX-License-Identifier: GPL-2.0-or-later
"""python -m unittest discover tests     (needs the bpy module, or run inside Blender)"""
import contextlib, io, os, shutil, sys, tempfile, unittest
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

    def test_repair_covers_every_bad_cell_and_never_uses_masked_pixels(self):
        rng = np.random.default_rng(1)
        for share in (0, .01, .1, .6, 1):
            bad = rng.random((45, 80)) < share
            full = lambda c: np.kron(c, np.ones((ft.CELL, ft.CELL), bool))[:356, :640]
            m = ft.weight(bad, 356, 640)
            self.assertTrue((m[full(bad)] > .999).all())
            on = np.kron(ft.opened(bad), np.ones((ft.FINE, ft.FINE), bool))[:356, :640]
            closed = ft.spread((~on).astype(np.float32), ft.BLUR) > 0
            self.assertTrue((m[closed & ~full(bad)] < 1e-6).all())

    def test_exr_files_come_back(self):
        import bpy
        rng, d = np.random.default_rng(7), tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        img = np.concatenate([rng.random((37, 53, 4), np.float32) * 3, np.zeros((37, 53, 1), np.float32) + .25], 2)
        ft.write_exr(d + "/a.exr", {c: img[..., k] for k, c in enumerate("RGBA")})
        im = bpy.data.images.load(d + "/a.exr")
        im.alpha_mode = "CHANNEL_PACKED"
        px = np.empty(37 * 53 * 4, np.float32)
        im.pixels.foreach_get(px)
        np.testing.assert_allclose(px.reshape(37, 53, 4)[::-1], img[..., :4], atol=2e-3)
        ft.write_exr(d + "/b.exr", {"Layer.Combined." + c: img[..., k] for k, c in enumerate("RGBA")} | {"Layer.Mist.Z": img[..., 4]})
        im = bpy.data.images.load(d + "/b.exr")
        len(im.pixels)                                       # Blender opens the file only now
        self.assertEqual(im.type, "MULTILAYER")

    def test_strips_cover_every_closed_square_once(self):
        rng = np.random.default_rng(6)
        for share in (0, .02, .5, 1):
            on = rng.random((30, 50)) < share
            n = np.zeros(on.shape, int)
            for x, y, x2, y2 in zip(*ft.strips(on)):
                n[y:y2, x:x2] += 1
            np.testing.assert_array_equal(n, on)

    def test_light_of_one_key_frame_is_corrected_by_the_small_render(self):
        rng = np.random.default_rng(5)
        H, W, k = 160, 240, 4
        obj = np.ones((H, W), np.int32)
        obj[:, 120:] = 2
        lone = np.zeros((H, W), bool)
        lone[80:] = True
        right = np.full((H, W, 4), .3, np.float32)
        img = right.copy()
        img[80:, :120, :3] *= .92                          # darker in the only key frame that saw it
        small = ft.tone(right)[::k, ::k] + rng.normal(0, .01, (H // k, W // k, 3)).astype(np.float32)
        before = img.copy()
        left = ft.settle(img, small - ft.tone(ft.shrink(img, k)), obj, lone, k, .05)
        self.assertLess(np.abs(img[88:, :120, :3] / .3 - 1).max(), .025)
        np.testing.assert_array_equal(img[~lone], before[~lone])
        self.assertLess(np.abs(img[80:, 120:, :3] / .3 - 1).max(), .02)      # the other thing was right already
        self.assertLess(np.abs(left[22:, :30].mean()), .003)
        bright = np.full((H, W, 4), 5, np.float32)
        ft.settle(bright, np.zeros((H // k, W // k, 3), np.float32), obj, lone, k, .05)
        self.assertEqual(bright.min(), 5)
        ft.VIEW[:] = 2., 16.
        try:
            np.testing.assert_allclose(ft.untone(ft.tone(np.array([[0., .3, 5.]], np.float32))), [[0, .3, 5]], rtol=1e-4)
        finally:
            ft.VIEW[:] = 1., 1.

    def test_spread_is_a_moving_maximum(self):
        x = np.random.default_rng(2).random((9, 14), np.float32)
        want = np.array([[x[max(0, i - 2):i + 3, max(0, j - 2):j + 3].max() for j in range(14)] for i in range(9)])
        np.testing.assert_array_equal(ft.spread(x, 2), want)

    def test_compiled_loops_equal_numpy(self):
        if not ft.NATIVE:
            self.skipTest("no compiled library for this system")
        rng = np.random.default_rng(3)
        img, x, y = rng.random((37, 53, 4), np.float32), rng.uniform(-3, 56, 4000), rng.uniform(-3, 40, 4000)
        work = lambda: [ft.sample(img, x, y)] + [ft.box_blur(q, r) for q in (img, img[..., 0]) for r in (1, 5, 64)]
        a, lib = work(), ft.NATIVE
        try:
            ft.NATIVE = None
            b = work()
        finally:
            ft.NATIVE = lib
        for p, q in zip(a, b):
            np.testing.assert_allclose(p, q, atol=2e-5)

    def test_rasteriser_nearest_triangle_and_near_plane(self):
        if not ft.NATIVE:
            self.skipTest("no compiled library for this system")
        # clip matrix of a camera at the origin looking down -z, near .1, far 100
        n, f = .1, 100.
        M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, -1, 0]], np.float32)
        far = [[-9, -9, -5], [9, -9, -5], [0, 20, -5]]
        close = [[-.5, -.5, -1], [.5, -.5, -1], [0, .5, -1]]
        floor = [[-50, -1, 10], [50, -1, 10], [0, -1, -90]]           # starts behind the camera
        _, i, u, v = ft.raster(np.array([far, close, floor], np.float32), M, 64, 64)
        self.assertEqual((i[32, 32], i[2, 32]), (1, 0))
        self.assertEqual(i[63, 2], 2)
        p = np.array(floor)
        b = np.array([u[63, 2], v[63, 2], 1 - u[63, 2] - v[63, 2]])
        x, y, z = b @ p
        np.testing.assert_allclose([x / -z, y / -z], [(2.5 / 64) * 2 - 1, 1 - (63.5 / 64) * 2], atol=1e-3)

    def test_wall_right_beside_the_camera_stays_in_place(self):
        """A long wall that passes the camera is a huge sliver on the screen. Every point must fall into its own pixel."""
        W, H, a = 640, 360, .13
        M = np.array([[1.8, 0, 0, 0], [0, 3.2, 0, 0], [0, 0, -1.0002, -.02], [0, 0, -1, 0]], np.float32)
        turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        quads = [[(x, -1.5, 100), (x, -1.5, -100), (x, 1.2, -100), (x, 1.2, 100)] for x in (-.05, 1.5)] + [[(-3, -.05, 100), (3, -.05, 100), (3, -.05, -100), (-3, -.05, -100)]]
        for q in quads:
            tri = (np.array([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]) @ turn.T).astype(np.float32)
            _, i, u, v = ft.raster(tri, M, W, H)
            y, x = np.nonzero(i >= 0)
            self.assertGreater(len(x), 1000)
            t, u, v = tri[i[y, x]].astype(float), u[y, x].astype(float), v[y, x].astype(float)
            p = u[:, None] * t[:, 0] + v[:, None] * t[:, 1] + (1 - u - v)[:, None] * t[:, 2]
            c = np.c_[p, np.ones(len(p))] @ M.T.astype(float)
            off = np.hypot((c[:, 0] / c[:, 3] * .5 + .5) * W - .5 - x, (.5 - c[:, 1] / c[:, 3] * .5) * H - .5 - y)
            self.assertLess(off.max(), .05)

    def test_orthographic_nearest_wins(self):
        if not ft.NATIVE:
            self.skipTest("no compiled library for this system")
        M = np.diag([1, 1, -2 / 99.9, 1]).astype(np.float32)
        M[2, 3] = -100.1 / 99.9
        near, far = ([[-1, -1, z], [1, -1, z], [0, 1, z]] for z in (-2, -9))
        for order, want in (((near, far), 0), ((far, near), 1)):
            _, i, u, v = ft.raster(np.array(order, np.float32), M, 32, 32)
            self.assertEqual(i[20, 16], want)
        d = ft.distance(M)
        self.assertAlmostEqual(float(np.array([0, 0, -9, 1]) @ d), 8.9, places=4)

    def test_compiled_pull_equals_numpy(self):
        """A floor in front of an open sky, seen from two places; one triangle is missing in the key frame."""
        if not ft.NATIVE:
            self.skipTest("no compiled library for this system")
        W, H, n, f = 96, 64, .1, 100.

        def view(x, turn, tri, table, ortho=False):
            c, q = np.cos(turn), np.sin(turn)
            V = np.array([[c, 0, -q, 0], [0, 1, 0, 0], [q, 0, c, 0], [0, 0, 0, 1]]) @ np.array([[1, 0, 0, -x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
            P = np.array([[1, 0, 0, 0], [0, 1.5, 0, 0], [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, -1, 0]])
            if ortho:
                P = np.array([[.3, 0, 0, 0], [0, .45, 0, 0], [0, 0, -2 / (f - n), -(f + n) / (f - n)], [0, 0, 0, 1.]])
            F = object.__new__(ft.Frame)
            F.M, F.geo = (P @ V).astype(np.float32), object.__new__(ft.Geometry)
            F.geo.tri, F.geo.table = np.array(tri, np.float32), table
            _, F.id, F.u, F.v = ft.raster(F.geo.tri, F.M, W, H)
            F.locate()
            F.img, F.look = np.random.default_rng(4).random((H, W, 4), np.float32), None
            return F
        floor = [[[-9, -1, 5], [9, -1, 5], [9, -1, -30]], [[-9, -1, 5], [9, -1, -30], [-9, -1, -30]]]
        box, gone = [[[-1, -1, -4], [1, -1, -4], [0, 1, -4]]], [[[1, -1, -3], [2, -1, -3], [2, 0, -3]]]
        for ortho in (False, True):
            T = view(0, 0, box + floor + gone, dict(box=(0, 1), floor=(1, 2), gone=(3, 1)), ortho)
            K = view(.4, .1, floor + box, dict(floor=(0, 2), box=(2, 1)), ortho)
            self.assertTrue((~T.hit).any())
            a, oa = ft.pull(T, K)
            lib, ft.NATIVE = ft.NATIVE, None
            try:
                b, ob = ft.pull(T, K)
            finally:
                ft.NATIVE = lib
            self.assertGreater((oa == ob).mean(), .999)
            self.assertGreater(oa[T.hit].mean(), .2)
            self.assertGreater(oa[~T.hit].mean(), .2, 'background, ortho %s' % ortho)
            self.assertFalse(oa[T.obj == 2].any())
            self.assertLess((np.abs(a - b)[oa & ob] > 1e-3).mean(), .005)       # single against double precision

    def test_tone_follows_the_exposure(self):
        old = ft.VIEW[:]
        try:
            dark = np.full((1, 1, 3), .001, np.float32)
            ft.VIEW[:] = 64., 16.
            self.assertAlmostEqual(float(ft.tone(dark).max()), .064 ** .5, places=5)
            ft.VIEW[:] = 1., 16.
            self.assertGreater(float((ft.tone(dark * 4000) - ft.tone(dark * 2000)).max()), .3)
        finally:
            ft.VIEW[:] = old

    def test_blur_keeps_constant(self):
        np.testing.assert_allclose(ft.box_blur(np.full((9, 11, 3), .3, np.float32), 2), .3, atol=1e-6)


class Fake(ft.Job):
    """The scheduling logic without any rendering. easy(f) says whether reuse works on frame f."""
    def __init__(self, start, end, stride, easy, done=()):
        self.a = type("A", (), dict(resume=bool(done), stride=stride, split=.5, audit=0))()
        self.start, self.end, self.easy, self.done = start, end, easy, set(done)
        self.rejected = self.rest = self.tries = 0
        self.made, self.full_times, self.log, self.overhead, self.t_full = [], [], [], 0, 1e9
        self.R = type("R", (), dict(spent={}, tmp="/nonexistent", seeking=0., hook=print))()

    def sort_out(self): pass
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

    def test_gives_up_when_checking_costs_more_than_rendering(self):
        j = Fake(1, 241, 12, lambda f: True)
        j.t_full = 1e-12
        with contextlib.redirect_stdout(io.StringIO()): j.run()
        self.assertEqual(sorted(j.made), list(range(1, 242)))
        self.assertLess(j.tries, 241 * .15)

    def test_resume_fills_only_the_gaps(self):
        done = [f for f in range(1, 50) if not 14 <= f <= 20]
        j = self.run_job(1, 49, 12, lambda f: True, done=done)
        self.assertEqual(set(j.made), set(range(13, 26)))
        self.assertEqual(self.run_job(1, 49, 12, lambda f: True, done=range(1, 50)).made, [])


if __name__ == "__main__":
    unittest.main()
