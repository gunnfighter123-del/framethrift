# SPDX-License-Identifier: GPL-2.0-or-later
"""Motion blur for framethrift. framethrift.py loads this by itself when the scene has motion blur switched on.

Blurring a finished picture cannot work well: what is behind a moving edge is not in the picture. So nothing is blurred
here. The key frames are path traced sharp, and every output frame is exposed like film: for many moments while the
shutter is open the real geometry says which surface each pixel sees, the key frames say what colour it has, and the
moments are averaged. The audit and the repairs are ordinary Cycles renders with motion blur, so shadows, reflections
and lights that move are caught and path traced as before.
"""
import copy, ctypes, math, os, time
from concurrent.futures import ThreadPoolExecutor
import bpy
import numpy as np

try:
    ft                                  # framethrift.py puts itself here when it loads this file
except NameError:
    import framethrift as ft

STEP = 1.0          # the fastest thing in the picture moves about this many pixels between two moments
MOMENTS = 64        # but never more moments than this


class Key(ctypes.Structure):
    _fields_ = [(k, ctypes.c_void_p) for k in ("img", "w", "M", "far", "tri", "map", "obj", "want")]


def load():
    lib = ft.library("motion")
    if lib:
        p, i, n, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
        lib.moment.argtypes = [p, p, f, n, p, i, i, p, p, p]
        lib.expose.argtypes = [p, p, p, p, p, i, i, i, i, i, f, f, p, p]
        lib.moment.restype = lib.expose.restype = None
    return lib


LIB = load()


def pointer(x):
    return x.ctypes.data


class Shutter:
    """Geometry and camera at a few times while the shutter is open, like Cycles stores them, and in between."""

    def __init__(self, R, T):
        r, S = R.S.render, R.S
        still = {ob.name_full for ob in S.objects if not ob.cycles.use_motion_blur}
        moving = [ob.cycles.motion_steps for ob in S.objects if ob.cycles.use_motion_blur]
        half = min(2 ** (max(moving, default=1) - 1), 4)          # Cycles: that many steps before and after the middle
        self.half, self.tri, self.lens, self.pose = half, [], [], []
        R.look_through(T.f)
        for k in range(-half, half + 1):
            R.seek(T.middle + k / half * .5 * r.motion_blur_shutter)
            g = T.geo if k == 0 else ft.Geometry()
            if g is not T.geo and list(g.table.items()) != list(T.geo.table.items()):
                j = T.geo.remap(g)                                 # something appeared or changed its shape: keep it still
                tri = np.where((j >= 0)[:, None, None], g.tri[np.maximum(j, 0)] if len(g.tri) else T.geo.tri, T.geo.tri)
            else:
                tri = g.tri
            for key, (s, n) in T.geo.table.items() if still and k else ():
                if key[0] in still:
                    tri[s:s + n] = T.geo.tri[s:s + n]
            self.tri.append(np.ascontiguousarray(tri, np.float32))
            P, C = R.lens()
            self.lens.append(np.array(P))
            self.pose.append(C.decompose())
        if S.camera.name_full in still:
            self.lens, self.pose = [[q[half]] * len(q) for q in (self.lens, self.pose)]
        c = r.motion_blur_shutter_curve
        c.initialize()
        self.curve = lambda x: max(c.evaluate(c.curves[0], x), 0)

    def at(self, x):
        """x in 0..1 through the opening. Returns the two steps around it, the position between them, and the camera."""
        x = x * 2 * self.half
        i = min(int(x), 2 * self.half - 1)
        s = x - i
        (l0, r0, _), (l1, r1, _) = self.pose[i], self.pose[i + 1]
        C = r0.slerp(r1, s).to_matrix().to_4x4()
        C.translation = l0.lerp(l1, s)
        return i, s, (self.lens[i] * (1 - s) + self.lens[i + 1] * s) @ np.array(C.inverted())

    def travel(self, T, W, H):
        """How many pixels the fastest visible things cover while the shutter is open."""
        def where(x):
            i, s, M = self.at(x)
            j = T.id[T.hit][::7]
            tri = self.tri[i][j] * (1 - s) + self.tri[i + 1][j] * s
            p = np.einsum("nk,nkc->nc", T.bary[::7], tri)
            h = np.c_[p, np.ones(len(p))] @ M.T
            if not T.hit.all():                                    # the background, by its directions in the middle
                h = np.r_[h, np.c_[self.far, np.zeros(len(self.far))] @ M.T]
            w = np.where(np.abs(h[:, 3]) < 1e-6, 1e-6, h[:, 3])
            return h[:, :2] / w[:, None] * (W / 2, H / 2), h[:, 3] > 1e-4
        q = np.array([(x, y, z, 1) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, .5)]) @ np.linalg.inv(T.M).T
        q = (q[:, :3] / q[:, 3:]).reshape(-1, 2, 3)
        self.far = q[:, 1] - q[:, 0]
        at = [where(x) for x in np.linspace(0, 1, 2 * self.half + 1)]
        d = sum(np.where(a[1] & b[1], np.hypot(*(a[0] - b[0]).T), 0) for a, b in zip(at, at[1:]))
        return float(np.quantile(d, .998)) if len(d) else 0.


def expose(R, T, A, B):
    """Frame T from key frames A and B. Same results as framethrift.combine: image, holes, places where the keys disagree."""
    H, W = T.id.shape
    S = Shutter(R, T)
    far = S.travel(T, W, H)
    n = 1 if far < .3 else min(max(math.ceil(far / STEP), 4), MOMENTS)
    t = (T.f - A.f) / (B.f - A.f)
    owner, keep, keys = T.geo.owner(), [], (Key * 2)()
    for q, K in zip(keys, (A, B)):
        img = K.img if K.look is None else K.look
        want = np.array([K.keys.index(k) if k in K.geo.table else -2 for k in T.keys] + [-1], np.int32)
        tri = K.geo.tri if len(K.geo.tri) else np.zeros((1, 3, 3))
        part = [np.ascontiguousarray(x, d) for x, d in ((img, np.float32), (K.w, np.float32), (K.M, np.float32), (ft.distance(K.M), np.float32), (tri, np.float32),
                                                        (T.geo.remap(K.geo), np.int64), (K.obj, np.int32), (want, np.int32))]
        keep.append(part)
        for (name, _), x in zip(Key._fields_, part):
            setattr(q, name, pointer(x))
    C = img.shape[2]
    when = (np.arange(n) + .5) / n
    share = np.array([S.curve(x) for x in when])
    share = share / share.sum() if share.sum() > 0 else np.full(n, 1 / n)
    workers = min(os.cpu_count() or 1, 16)
    acc = np.zeros((H, W, 5 * C + 4), np.float32)
    seen = [(np.empty((H, W), np.int64), np.empty((H, W), np.float32), np.empty((H, W), np.float32)) for _ in range(min(n, workers))]

    def look(j, see):
        i, s, M = S.at(when[j])
        M32 = np.ascontiguousarray(M, np.float32)
        LIB.moment(pointer(S.tri[i]), pointer(S.tri[i + 1]), s, len(T.geo.tri), pointer(M32), W, H, *map(pointer, see))
        return j, see, np.ascontiguousarray(np.linalg.inv(M), np.float64)

    def shade(batch, y0, y1):
        for j, see, I in batch:
            LIB.expose(*map(pointer, see), pointer(owner), pointer(I), W, H, C, y0, y1, share[j], t, ctypes.byref(keys), pointer(acc))
    with ThreadPoolExecutor(workers) as pool:
        for j in range(0, n, len(seen)):
            batch = list(pool.map(look, range(j, min(j + len(seen), n)), seen))
            rows = [H * k // (workers * 3) for k in range(workers * 3 + 1)]
            list(pool.map(lambda k: shade(batch, *k), zip(rows, rows[1:])))
    T.moments = n
    both_a, both_b, only_a, only_b, lost = (acc[..., C * k:C * k + C] for k in range(5))
    both, na, nb, none = (acc[..., 5 * C + k] for k in range(4))
    img = both_a * (1 - t) + both_b * t
    base = img.copy()
    for only, m, c in ((only_a, na, both_a), (only_b, nb, both_b)):
        if m.any():                    # seen by one key frame only: borrow the brightness change from the neighbourhood
            gain = np.ones((H, W, 3), np.float32)
            for r in (64, 16):
                near = ft.box_blur(both, r) > .02
                q = ft.box_blur(base[..., :3], r) / np.maximum(ft.box_blur(c[..., :3], r), 1e-6)
                gain[near] = q[near]
            img[..., :3] += only[..., :3] * np.clip(gain, .25, 4)
            img[..., 3:] += only[..., 3:]
    known = 1 - none
    img = np.where((known > .02)[..., None], img / np.maximum(known, .02)[..., None], lost / np.maximum(none, 1e-6)[..., None])
    todo = known <= .02
    for _ in range(2):
        ft.mend(img, todo, T.obj)
    if T.f in (A.f, B.f):              # its own key frame is exact, the other one may differ
        return img, none, np.zeros((H, W), bool)
    most = both > .5
    a, b = (ft.tone(c / np.maximum(both, 1e-6)[..., None]) * most[..., None] for c in (both_a, both_b))
    low = ft.box_blur(a - b, 12) / np.maximum(ft.box_blur(most.astype(np.float32), 12), 1e-3)[..., None]
    a -= low
    return img, none, most_moved(a, b, most, R.limit)


def most_moved(a, b, where, limit):
    return ft.box_blur(np.maximum(ft.beyond(a, b), ft.beyond(b, a)) * where, 1) > limit * .6


class Renderer(ft.Renderer):
    eye = None

    def go(self, t):
        f = math.floor(t)
        self.S.frame_set(f, subframe=t - f)
        if self.eye and t != f:
            self.S.camera = self.eye

    def look_through(self, f):
        """Around a cut between cameras, stay with the camera of frame f while the shutter is open."""
        if any(m.camera for m in self.S.timeline_markers):
            self.seek(f)
            self.eye = self.S.camera

    # The mask hangs on the camera, with the very same movement, so that it stays in place while the shutter is open.

    def place(self, co):
        eye = np.linalg.inv(np.array(self.S.camera.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world, np.float64))
        return co @ eye[:3, :3].T + eye[:3, 3]

    def hang(self, ob):
        eye = ob.parent = self.S.camera
        ob.cycles.use_motion_blur, ob.cycles.motion_steps = eye.cycles.use_motion_blur, eye.cycles.motion_steps

    def sharp(self, fn, *q):
        """The same render with the shutter open for no time at all."""
        self.S.render.use_motion_blur = False
        try:
            return fn(*q)
        finally:
            self.S.render.use_motion_blur = True


class BlurJob(ft.Job):
    motion_blur, renderer = True, Renderer

    def __init__(self, args, seek=None):
        S = bpy.context.scene
        super().__init__(args)
        why = ("there is no compiled library for this system in native/" if LIB is None else
               "rolling shutter is not supported" if S.cycles.rolling_shutter_type != "NONE" else
               "simulation nodes have no state between two frames" if ft.simulates(S) else "")
        if why:
            print(f"framethrift: every frame is rendered in full, because {why}", flush=True)
            self.rest = math.inf
        self.R.limit = args.threshold
        if any(m.users and getattr(m, "displacement_method", "BUMP") != "BUMP" for m in bpy.data.materials):
            S.render.use_persistent_data = False       # Cycles displaces twice when motion blur is switched in a kept scene
        r = S.render
        self.offset = {"START": .5, "END": -.5}.get(r.motion_blur_position, 0) * r.motion_blur_shutter

    def go(self, f):
        self.R.look_through(f)
        self.R.seek(f)

    def frame(self, f):
        self.R.look_through(f)
        F = self.timed("visibility", ft.Frame, self.R, f + self.offset)
        F.f, F.middle = f, f + self.offset
        return F

    def combine(self, F, A, B):
        return expose(self.R, F, A, B)

    def key(self, f, F=None, kind="key"):
        """A sharp key frame. It is not an output frame yet."""
        F = F or self.frame(f)
        F.img = F.look = None
        self.R.look_through(f)
        self.R.seek(F.middle)
        t = time.time()
        F.img = self.timed(kind, self.R.sharp, self.R.full)
        self.full_times.append(time.time() - t)
        self.t_full = min(self.full_times)
        return F

    def doubt(self, K):
        if K.look is None:
            self.R.look_through(K.f)
            at, K.f = K.f, K.middle                                # compare() goes to K.f
            self.R.sharp(super().doubt, K)
            K.f = at

    def out(self, F, how, share):
        super().out(F, how, share + getattr(F, "extra", 0))
        self.done.add(F.f)

    def reject(self):
        """A key frame is an extra render here, so failing costs more: rest longer."""
        super().reject()
        if self.rest:
            self.rest = max(self.rest, 4 * self.a.stride)

    def expose_key(self, K, other):
        if K.f in self.done:
            return
        F = copy.copy(K)
        F.extra = 1.                                               # its sharp render counts too
        bad, share = self.attempt(F, *sorted((K, other), key=lambda q: q.f))
        if share > self.a.split:
            self.reject()
        if share + self.overhead > .9:
            self.plain(K.f)
        else:
            self.finish(F, bad)

    def segment(self, A, B):
        between = range(A.f + 1, B.f)
        self.expose_key(A, B)
        if not self.rest and between:
            if self.a.audit:
                self.doubt(B)
            mid = (A.f + B.f) // 2
            F, bad, share, pays = self.tried(mid, A, B)
            if share > self.a.split or not pays:
                self.reject()
                if not self.rest:
                    M = self.key(mid, F, "full")
                    self.segment(A, M)
                    self.segment(M, B)
                    return
            else:
                self.rejected = 0
                self.finish(F, bad)
                for f in between:
                    if f != mid:
                        F, bad, share, _ = self.tried(f, A, B)
                        if share + self.overhead > .9:
                            self.plain(f)
                        else:
                            self.finish(F, bad)
        for f in between:
            if f not in self.done:
                self.plain(f)
                self.rest = max(self.rest - 1, 0)

    def loop(self):
        self.done = set()
        a, A, before = self.start, None, None
        while a <= self.end:
            b = min(a + self.a.stride, self.end)
            if self.a.resume and all(self.exists(f) for f in range(a, b + 1)):
                a, A = (b if b < self.end else b + 1), None
            elif self.rest or a == b:
                if a not in self.done:
                    if A and before:                               # its sharp render exists, so finish it the cheap way if that works
                        self.expose_key(A, before)
                    else:
                        self.plain(a)
                self.rest = max(self.rest - 1, 0)
                a, A = a + 1, None
            else:
                A = A or self.key(a)
                if not hasattr(self, "overhead"):
                    self.measure_overhead(A)
                B = self.key(b)
                self.segment(A, B)
                self.sprinkle()
                before, A, a = A, B, b
