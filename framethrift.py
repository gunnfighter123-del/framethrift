# SPDX-License-Identifier: GPL-2.0-or-later
"""framethrift: render a Blender/Cycles animation by path tracing only what cannot be reused.

    blender -b scene.blend -P framethrift.py -- --out frames/

For every frame it
  1. renders a 1-sample visibility buffer (triangle id + barycentrics), so each pixel knows exactly
     which surface point it shows and where that point was in the neighbouring key frames,
  2. pulls the colour from the two key frames,
  3. checks itself: occlusion test, disagreement between the two key frames, and a small
     low-resolution render of the real frame (the audit) that catches moving shadows, reflections and flashes,
  4. path traces only the blocks that failed. If too much failed, the frame is rendered in full
     and becomes a new key frame.
Needs nothing but Blender (numpy is bundled).
"""
import argparse, json, math, os, shutil, sys, tempfile, time
import bpy
import numpy as np

BLOCK = 16          # repair granularity, pixels
PAD = 12            # extra border rendered around a repair, hides the seam and feeds the denoiser
FEATHER = 8
GEOMETRY = {"MESH", "CURVE", "SURFACE", "FONT", "META"}


# ---------------------------------------------------------------- small image helpers

def tone(c):
    """Perceptual-ish space in which errors are measured."""
    return np.sqrt(np.clip(c[..., :3], 0, 1))


def box_blur(x, r):
    """Separable box blur with edge clamping. x: (H, W) or (H, W, C)."""
    for axis in (0, 1):
        n = x.shape[axis]
        c = np.cumsum(np.concatenate([np.zeros_like(x.take([0], axis)), x], axis), axis, dtype=np.float64)
        hi, lo = np.minimum(np.arange(n) + r + 1, n), np.maximum(np.arange(n) - r, 0)
        shape = [1] * x.ndim
        shape[axis] = n
        x = ((c.take(hi, axis) - c.take(lo, axis)) / (hi - lo).reshape(shape)).astype(np.float32)
    return x


def sample(img, x, y):
    """Catmull-Rom lookup at pixel coordinates, clamped to the local range so edges do not ring."""
    H, W = img.shape[:2]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)

    def weights(t):
        return (((-.5 * t + 1) * t - .5) * t, (1.5 * t - 2.5) * t * t + 1,
                ((-1.5 * t + 2) * t + .5) * t, (.5 * t - .5) * t * t)
    wx, wy = weights(fx), weights(fy)
    flat = img.reshape(-1, img.shape[2])
    out = np.zeros((len(x), img.shape[2]), np.float32)
    lo = hi = None
    for j in range(4):
        row = np.clip(y0 + j - 1, 0, H - 1) * W
        for i in range(4):
            v = flat[row + np.clip(x0 + i - 1, 0, W - 1)]
            out += v * (wx[i] * wy[j])[:, None]
            if i in (1, 2) and j in (1, 2):
                lo = v if lo is None else np.minimum(lo, v)
                hi = v if hi is None else np.maximum(hi, v)
    return np.clip(out, lo, hi)


# ---------------------------------------------------------------- Blender side

class Geometry:
    """World-space triangles of one frame, grouped by object instance."""

    def __init__(self):
        dg = bpy.context.evaluated_depsgraph_get()
        cache, parts, self.table, start = {}, [], {}, 0
        for inst in dg.object_instances:
            ob = inst.object
            if ob.type not in GEOMETRY or not ob.visible_camera:
                continue
            key = (ob.name_full, inst.parent.name_full if inst.is_instance and inst.parent else "",
                   tuple(inst.persistent_id) if inst.is_instance else ())
            src = ob.original.as_pointer(), ob.data.as_pointer() if ob.data else 0
            if src not in cache:
                me = ob.to_mesh()
                if me is None or not len(me.polygons):
                    cache[src] = None
                else:
                    co = np.empty(len(me.vertices) * 3, np.float32)
                    me.vertices.foreach_get("co", co)
                    me.calc_loop_triangles()
                    ix = np.empty(len(me.loop_triangles) * 3, np.int32)
                    me.loop_triangles.foreach_get("vertices", ix)
                    cache[src] = co.reshape(-1, 3)[ix]
                ob.to_mesh_clear()
            soup = cache[src]
            if soup is None:
                continue
            m = np.array(inst.matrix_world, np.float32)
            parts.append((soup @ m[:3, :3].T + m[:3, 3]).astype(np.float32))
            n = len(soup) // 3
            self.table[key] = (start, n)
            start += n
        self.tri = np.concatenate(parts).reshape(-1, 3, 3) if parts else np.zeros((0, 3, 3), np.float32)

    def remap(self, other):
        """Per triangle of self: index of the same triangle in other, or -1."""
        out = np.full(len(self.tri), -1, np.int64)
        for key, (s, n) in self.table.items():
            o = other.table.get(key)
            if o and o[1] == n:
                out[s:s + n] = np.arange(o[0], o[0] + n)
        return out

    def owner(self):
        out = np.zeros(len(self.tri), np.int32)
        for i, (s, n) in enumerate(self.table.values()):
            out[s:s + n] = i
        return out


class Renderer:
    def __init__(self, scene, args):
        self.S, self.args = scene, args
        self.tmp = tempfile.mkdtemp(prefix="framethrift-")
        self.spent = dict(key=0., full=0., repair=0., visibility=0., audit=0., total=0.)
        r = scene.render
        r.use_persistent_data = True
        r.use_file_extension = True
        r.use_border = r.use_crop_to_border = False
        self.view = r.image_settings.file_format, r.image_settings.color_depth
        self.W = r.resolution_x * r.resolution_percentage // 100
        self.H = r.resolution_y * r.resolution_percentage // 100
        r.resolution_x, r.resolution_y, r.resolution_percentage = self.W, self.H, 100
        # the viewport depsgraph is what Python can read: make it agree with the render
        for ob in bpy.data.objects:
            for m in ob.modifiers:
                m.show_viewport = m.show_render
                if hasattr(m, "render_levels"):
                    m.levels = m.render_levels
        self._visibility_scene()

    def _visibility_scene(self):
        V = self.V = bpy.data.scenes.new("framethrift visibility")
        V.render.engine = "CYCLES"
        c = V.cycles
        c.device = self.S.cycles.device
        c.samples, c.use_denoising, c.use_adaptive_sampling = 1, False, False
        c.max_bounces = 0
        c.pixel_filter_type, c.filter_width = "BOX", .01      # exactly the pixel centre
        c.sample_clamp_direct = c.sample_clamp_indirect = 0
        V.view_settings.view_transform = "Raw"
        V.render.resolution_x, V.render.resolution_y, V.render.film_transparent = self.W, self.H, True
        V.render.pixel_aspect_x, V.render.pixel_aspect_y = self.S.render.pixel_aspect_x, self.S.render.pixel_aspect_y
        m = self.vmat = bpy.data.materials.new("framethrift id")
        m.use_nodes = True
        N, L = m.node_tree.nodes, m.node_tree.links
        N.clear()
        a, e, o = N.new("ShaderNodeAttribute"), N.new("ShaderNodeEmission"), N.new("ShaderNodeOutputMaterial")
        a.attribute_name = "ft"
        L.new(a.outputs["Vector"], e.inputs["Color"])
        L.new(e.outputs[0], o.inputs["Surface"])

    def seek(self, f):
        self.S.frame_set(f)
        bpy.context.view_layer.update()

    def camera(self):
        """World to clip matrix of the current frame."""
        cam = self.S.camera
        dg = bpy.context.evaluated_depsgraph_get()
        r = self.S.render
        p = cam.evaluated_get(dg).calc_matrix_camera(dg, x=self.W, y=self.H, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y)
        return np.array(p @ cam.evaluated_get(dg).matrix_world.inverted())

    def _run(self, scene, colorspace=None, depth="16"):
        path = os.path.join(self.tmp, "r.exr")
        s = scene.render.image_settings
        s.file_format, s.color_mode, s.color_depth = "OPEN_EXR", "RGBA", depth
        s.exr_codec = "NONE"
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=scene.name)
        im = bpy.data.images.load(path)
        if colorspace:
            im.colorspace_settings.name = colorspace
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
        bpy.data.images.remove(im)
        os.remove(path)
        return px.reshape(h, w, 4)[::-1].copy()          # top row first

    def visibility(self, geo):
        """(triangle index or -1, barycentrics) per pixel."""
        n = len(geo.tri)
        me = bpy.data.meshes.new("ft")
        me.vertices.add(n * 3)
        me.vertices.foreach_set("co", geo.tri.ravel())
        me.loops.add(n * 3)
        me.loops.foreach_set("vertex_index", np.arange(n * 3, dtype=np.int32))
        me.polygons.add(n)
        me.polygons.foreach_set("loop_start", np.arange(0, n * 3, 3, dtype=np.int32))
        me.update(calc_edges=True)
        d = np.zeros((n, 3, 3), np.float32)
        d[..., 0] = np.arange(1, n + 1)[:, None]
        d[:, 0, 1] = d[:, 1, 2] = 1
        me.attributes.new("ft", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", d.ravel())
        me.materials.append(self.vmat)
        ob = bpy.data.objects.new("ft", me)
        cam = self.S.camera
        cd = cam.data.copy()
        cd.dof.use_dof = False
        co = bpy.data.objects.new("ftc", cd)
        co.matrix_world = cam.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.copy()
        for x in (ob, co):
            self.V.collection.objects.link(x)
        self.V.camera = co
        px = self._run(self.V, "Non-Color", "32")
        bpy.data.objects.remove(ob)
        bpy.data.objects.remove(co)
        bpy.data.meshes.remove(me)
        bpy.data.cameras.remove(cd)
        return np.rint(px[..., 0]).astype(np.int64) - 1, px[..., 1], px[..., 2]

    def full(self):
        return self._run(self.S)

    def region(self, x0, y0, x1, y1):
        r = self.S.render
        r.use_border = True
        r.border_min_x, r.border_max_x = x0 / self.W, x1 / self.W
        r.border_min_y, r.border_max_y = 1 - y1 / self.H, 1 - y0 / self.H
        px = self._run(self.S)
        r.use_border = False
        return px

    def small(self, div):
        r = self.S.render
        r.resolution_x, r.resolution_y = self.W // div, self.H // div
        px = self._run(self.S)
        r.resolution_x, r.resolution_y = self.W, self.H
        return px

    def save(self, img, path):
        im = bpy.data.images.new("ft out", self.W, self.H, alpha=True, float_buffer=True)
        im.pixels.foreach_set(img[::-1].astype(np.float32).ravel())
        s = self.S.render.image_settings
        s.file_format, s.color_mode, s.color_depth = "PNG", "RGBA" if self.S.render.film_transparent else "RGB", "8"
        im.save_render(path + ".part.png", scene=self.S)
        os.replace(path + ".part.png", path)             # an interrupted run never leaves half a frame behind
        bpy.data.images.remove(im)


# ---------------------------------------------------------------- reuse

class Frame:
    """What is known about one frame before any shading."""

    def __init__(self, R, f):
        R.seek(f)
        self.f, self.geo, self.M = f, Geometry(), R.camera()
        self.id, self.u, self.v = R.visibility(self.geo)
        self.hit = self.id >= 0
        i = self.id[self.hit]
        self.bary = np.stack([self.u[self.hit], self.v[self.hit], 1 - self.u[self.hit] - self.v[self.hit]], 1)
        self.obj = np.full(self.id.shape, -1, np.int32)
        self.obj[self.hit] = self.geo.owner()[i]
        p = np.einsum("nk,nkc->nc", self.bary, self.geo.tri[i])
        self.w = np.full(self.id.shape, np.inf, np.float32)
        self.w[self.hit] = p @ self.M[3, :3] + self.M[3, 3]
        self.keys = list(self.geo.table)
        self.img = None


def pull(T, K):
    """Colour of frame T fetched from key frame K. Returns image and mask of trustworthy pixels."""
    H, W = T.id.shape
    idx = T.id[T.hit]
    j = T.geo.remap(K.geo)[idx]
    known = j >= 0
    X = np.einsum("nk,nkc->nc", T.bary, K.geo.tri[np.maximum(j, 0)])
    x, y, w = (np.zeros((H, W), np.float32) for _ in range(3))
    h = X @ K.M[:3, :3].T + K.M[:3, 3]
    hw = X @ K.M[3, :3] + K.M[3, 3]
    safe = np.where(np.abs(hw) < 1e-6, 1e-6, hw)
    x[T.hit], y[T.hit], w[T.hit] = h[:, 0] / safe, h[:, 1] / safe, hw
    if not T.hit.all():                                  # background is infinitely far: only rotation matters
        yy, xx = np.nonzero(~T.hit)
        ndc = np.stack([(xx + .5) / W * 2 - 1, 1 - (yy + .5) / H * 2], 1)
        inv = np.linalg.inv(T.M)
        a, b = [(lambda q: q[:, :3] / q[:, 3:])(np.c_[ndc, np.full(len(ndc), z), np.ones(len(ndc))] @ inv.T) for z in (-1, .5)]
        d = b - a
        dw = d @ K.M[3, :3]
        dw = np.where(np.abs(dw) < 1e-9, 1e-9, dw)
        x[~T.hit], y[~T.hit], w[~T.hit] = d @ K.M[0, :3] / dw, d @ K.M[1, :3] / dw, dw
    x, y = (x * .5 + .5) * W - .5, (.5 - y * .5) * H - .5
    ok = (w > 0) & (x > -.5) & (x < W - .5) & (y > -.5) & (y < H - .5)
    x, y = np.clip(np.nan_to_num(x), -1, W), np.clip(np.nan_to_num(y), -1, H)
    # the same object must be what the key frame saw there, at the same distance
    to_key = np.array([K.keys.index(k) if k in K.geo.table else -2 for k in T.keys] + [-1])
    # (any of the four surrounding pixels will do: silhouettes are one pixel wide in either frame)
    want, near = to_key[T.obj], np.zeros((H, W), bool)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    for dy in (0, 1):
        for dx in (0, 1):
            q = np.clip(y0 + dy, 0, H - 1), np.clip(x0 + dx, 0, W - 1)
            near |= (K.obj[q] == want) & (~T.hit | (np.abs(K.w[q] - np.where(T.hit, w, 0)) < .015 * np.abs(w)))
    ok &= near
    ok[T.hit] &= known
    return sample(K.img, x.ravel(), y.ravel()).reshape(H, W, -1), ok


def combine(T, A, B, limit):
    t = (T.f - A.f) / (B.f - A.f)
    (ca, oa), (cb, ob) = pull(T, A), pull(T, B)
    wa, wb = oa * (1 - t), ob * t
    s = wa + wb
    img = (ca * wa[..., None] + cb * wb[..., None]) / np.maximum(s, 1e-6)[..., None]
    hole = s <= 0
    img[hole] = (ca * (1 - t) + cb * t)[hole]
    both = oa & ob
    # where only one key frame saw the surface, its lighting is that key's, not this frame's:
    # borrow the brightness change measured on neighbouring pixels that both saw
    for one, c in ((oa & ~ob, ca), (ob & ~oa, cb)):
        if one.any() and both.any():
            gain = np.ones(c.shape[:2] + (3,), np.float32)
            for r in (64, 16):
                m = box_blur(both.astype(np.float32), r)
                near = m > .02
                q = box_blur(img[..., :3] * both[..., None], r) / np.maximum(box_blur(c[..., :3] * both[..., None], r), 1e-6)
                gain[near] = q[near]
            img[one, :3] = c[one, :3] * np.clip(gain[one], .25, 4)
    d = (tone(ca) - tone(cb)) * both[..., None]
    # smooth brightness changes interpolate well and are checked by the audit; detail that moved does not
    d = d - box_blur(d, 12) / np.maximum(box_blur(both.astype(np.float32), 12), 1e-3)[..., None] * both[..., None]
    moved = box_blur(np.abs(d).max(2), 1) > limit
    return img, hole, moved


def shrink(x, div):
    H, W = x.shape[0] // div * div, x.shape[1] // div * div
    return x[:H, :W].reshape(H // div, div, W // div, div, -1).mean((1, 3))


def blocks(mask, share):
    H, W = mask.shape
    h, w = math.ceil(H / BLOCK), math.ceil(W / BLOCK)
    m = np.zeros((h * BLOCK, w * BLOCK), np.float32)
    m[:H, :W] = mask
    return m.reshape(h, BLOCK, w, BLOCK).mean((1, 3)) > share


def rectangles(bad, W, H, overhead):
    """Cover bad blocks with few rectangles by recursive cuts. overhead: cost of one extra render call, in pixels."""
    def fit(x0, y0, x1, y1):
        """Tight block bounds of the bad blocks inside, their padded pixel rectangle and its cost."""
        q = bad[y0:y1, x0:x1]
        ys, xs = np.flatnonzero(q.any(1)), np.flatnonzero(q.any(0))
        if not len(ys):
            return None, None, 0
        b = x0 + xs[0], y0 + ys[0], x0 + xs[-1] + 1, y0 + ys[-1] + 1
        r = (max(0, b[0] * BLOCK - PAD), max(0, b[1] * BLOCK - PAD), min(W, b[2] * BLOCK + PAD), min(H, b[3] * BLOCK + PAD))
        return b, tuple(int(v) for v in r), (r[2] - r[0]) * (r[3] - r[1]) + overhead

    def cut(b, r, cost):
        best = None
        for x in range(b[0] + 1, b[2]):
            c = fit(b[0], b[1], x, b[3]), fit(x, b[1], b[2], b[3])
            if best is None or c[0][2] + c[1][2] < best[0]:
                best = c[0][2] + c[1][2], c
        for y in range(b[1] + 1, b[3]):
            c = fit(b[0], b[1], b[2], y), fit(b[0], y, b[2], b[3])
            if best is None or c[0][2] + c[1][2] < best[0]:
                best = c[0][2] + c[1][2], c
        if best is None or best[0] >= cost:
            return [r], cost
        parts = [cut(*c) for c in best[1] if c[0]]
        return sum((p[0] for p in parts), []), sum(p[1] for p in parts)

    if not bad.any():
        return [], 0
    return cut(*fit(0, 0, bad.shape[1], bad.shape[0]))


def ramp(n, a, b, size):
    """Weight that fades in from an edge, except where the edge is the image border."""
    i = np.arange(a, b)
    up = np.ones(b - a) if a == 0 else np.clip((i - a - 1) / FEATHER, 0, 1)
    dn = np.ones(b - a) if b == size else np.clip((b - i - 2) / FEATHER, 0, 1)
    return np.minimum(up, dn).astype(np.float32)


# ---------------------------------------------------------------- driver

class Plain:
    """A finished frame that nothing else depends on."""


class Job:
    def __init__(self, args):
        S = bpy.context.scene
        if S.render.engine != "CYCLES":
            sys.exit("framethrift: only Cycles is supported (EEVEE frames are usually too cheap to be worth it)")
        if S.render.use_motion_blur:
            sys.exit("framethrift: motion blur is not supported. Turn it off, or add it afterwards.")
        if S.render.use_border:
            print("framethrift: the render region is ignored, whole frames are rendered")
        if S.render.use_compositing and getattr(S, "compositing_node_group", None):
            sys.exit("framethrift: compositor nodes are not supported. Turn off Compositing in the output settings.")
        if S.camera is None:
            sys.exit("framethrift: the scene has no camera")
        self.a, self.R = args, Renderer(S, args)
        self.start = args.start if args.start is not None else S.frame_start
        self.end = args.end if args.end is not None else S.frame_end
        self.log, self.shaded = [], 0.
        self.full_times, self.rejected, self.rest = [], 0, 0
        os.makedirs(args.out, exist_ok=True)
        self.check_settings()

    def check_settings(self):
        """--resume must not mix frames made with different settings."""
        S, a = self.R.S, self.a
        now = dict(file=os.path.basename(bpy.data.filepath), size=[self.R.W, self.R.H], samples=S.cycles.samples, seed=S.cycles.seed,
                   start=self.start, stride=a.stride, threshold=a.threshold, audit=a.audit, split=a.split)
        path = os.path.join(a.out, "settings.json")
        if a.resume and os.path.exists(path):
            with open(path) as h:
                old = json.load(h)
            if old != now:
                sys.exit("framethrift: cannot resume, these settings changed: " + ", ".join(k for k in now if old.get(k) != now[k]))
        elif a.resume and any(self.exists(f) for f in range(self.start, self.end + 1)):
            sys.exit("framethrift: cannot resume, the folder has frames but no settings.json")
        with open(path, "w") as h:
            json.dump(now, h, indent=1)

    def path(self, f):
        return os.path.join(self.a.out, f"{f:04d}.png")

    def exists(self, f):
        return os.path.exists(self.path(f))

    def timed(self, kind, fn, *q):
        t = time.time()
        r = fn(*q)
        self.R.spent[kind] += time.time() - t
        return r

    def out(self, F, how, share):
        self.R.save(F.img, self.path(F.f))
        self.log.append(dict(frame=F.f, how=how, shaded=round(share, 4)))
        self.shaded += share
        print(f"framethrift: frame {F.f} {how}, {100 * share:.1f}% path traced", flush=True)

    def frame(self, f):
        return self.timed("visibility", Frame, self.R, f)

    def key(self, f, F=None, kind="key"):
        F = F or self.frame(f)
        self.R.seek(f)
        t = time.time()
        F.img = self.timed(kind, self.R.full)
        self.full_times.append(time.time() - t)
        self.t_full = min(self.full_times)
        self.out(F, "full", 1.)
        return F

    def plain(self, f):
        """A full frame that will not serve as a key frame: no visibility buffer, no audit."""
        F = Plain()
        F.f = f
        self.R.seek(f)
        t = time.time()
        F.img = self.timed("full", self.R.full)
        self.full_times.append(time.time() - t)
        self.out(F, "full", 1.)

    def reject(self):
        """Reuse keeps failing: stop trying for a while, twice as long each time."""
        self.rejected += 1
        if self.rejected >= 2:
            self.rest = min(2 ** self.rejected, 32)

    def measure_overhead(self, F):
        """A render call costs something even for a few pixels; express that in pixels."""
        self.R.seek(F.f)
        t = time.time()
        self.timed("repair", self.R.region, 0, 0, BLOCK, BLOCK)
        dt = time.time() - t
        n = self.R.W * self.R.H
        self.overhead = n * min(.9, dt / self.t_full)

    def attempt(self, F, A, B):
        """Reuse what can be reused. Returns list of rectangles to path trace and their cost (1 = a full frame)."""
        a, R = self.a, self.R
        F.img, hole, moved = self.timed("visibility", combine, F, A, B, a.threshold)
        bad = blocks(hole, .01) | blocks(moved, .02)
        if a.audit:
            R.seek(F.f)
            truth = self.timed("audit", R.small, a.audit)
            mine = shrink(F.img, a.audit)
            h, w = min(truth.shape[0], mine.shape[0]), min(truth.shape[1], mine.shape[1])
            e = np.abs(box_blur(tone(truth[:h, :w]) - tone(mine[:h, :w]), 1)).max(2) > a.threshold * .6
            up = np.zeros(hole.shape, bool)
            big = np.kron(e, np.ones((a.audit, a.audit), bool))
            up[:big.shape[0], :big.shape[1]] = big
            bad |= blocks(up, .10)
        rects, cost = rectangles(bad, R.W, R.H, self.overhead)
        return rects, cost / (R.W * R.H)

    def finish(self, F, rects):
        R = self.R
        R.seek(F.f)
        done = np.zeros((R.H, R.W), bool)
        for x0, y0, x1, y1 in rects:
            new = self.timed("repair", R.region, x0, y0, x1, y1)
            m = (ramp(None, y0, y1, R.H)[:, None] * ramp(None, x0, x1, R.W)[None])[..., None]
            F.img[y0:y1, x0:x1] = F.img[y0:y1, x0:x1] * (1 - m) + new[y0:y1, x0:x1] * m
            done[y0:y1, x0:x1] = True
        self.out(F, "reused", float(done.mean()))

    def segment(self, A, B):
        """Fill the frames between two key frames, splitting where reuse does not pay."""
        if B.f - A.f < 2:
            return
        if self.rest > 0:
            for f in range(A.f + 1, B.f):
                self.plain(f)
            self.rest -= B.f - A.f - 1
            return
        mid = (A.f + B.f) // 2
        F = self.frame(mid)
        rects, cost = self.attempt(F, A, B)
        if cost > self.a.split:
            self.reject()
            self.key(mid, F, "full")
            self.segment(A, F)
            self.segment(F, B)
            return
        self.rejected = 0
        self.finish(F, rects)
        for f in range(A.f + 1, B.f):
            if f != mid:
                F = self.frame(f)
                rects, cost = self.attempt(F, A, B)
                if cost > .8:
                    self.key(f, F, "full")
                else:
                    self.finish(F, rects)

    def run(self):
        t0 = time.time()
        A = None
        a = self.start
        while True:
            b = min(a + self.a.stride, self.end)
            if self.a.resume and all(self.exists(f) for f in range(a, b + 1)):
                A = None
            else:
                A = A or self.key(a)
                if not hasattr(self, "overhead"):
                    self.measure_overhead(A)
                if b > a:
                    B = self.key(b)
                    self.segment(A, B)
                    A = B
            a = b
            if a >= self.end:
                break
        n = self.end - self.start + 1
        sp = self.R.spent
        sp["total"] = time.time() - t0
        shutil.rmtree(self.R.tmp, ignore_errors=True)
        if not self.log:
            print("framethrift: nothing to do, every frame is already there", flush=True)
            return
        made = len({q["frame"] for q in self.log})
        typical = float(np.median(self.full_times))
        speedup = made * typical / sp["total"]
        rep = dict(frames=n, kept=n - made, seconds={k: round(v, 2) for k, v in sp.items()}, full_frame_seconds=round(typical, 3),
                   estimated_speedup=round(speedup, 2), path_traced_share=round(self.shaded / made, 4),
                   log=sorted(self.log, key=lambda q: q["frame"]))
        with open(os.path.join(self.a.out, "report.json"), "w") as h:
            json.dump(rep, h, indent=1)
        print(f"framethrift: {made} frames in {sp['total']:.0f}s, {100 * self.shaded / made:.0f}% of pixels path traced, "
              f"about {speedup:.1f}x the speed of full renders (estimated from {len(self.full_times)} full frames)", flush=True)


def main():
    p = argparse.ArgumentParser(prog="framethrift", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output folder (PNG frames and report.json)")
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--stride", type=int, default=12, help="longest distance between key frames (default 12)")
    p.add_argument("--threshold", type=float, default=.05, help="error that triggers a repair; lower is stricter (default 0.05)")
    p.add_argument("--audit", type=int, default=4, help="audit render is 1/N of the resolution; 0 turns it off (default 4)")
    p.add_argument("--split", type=float, default=.6, help="render the middle frame in full when repairing costs more than this share of a full frame (default 0.6)")
    p.add_argument("--resume", action="store_true", help="continue an interrupted render in the same output folder")
    p.add_argument("--cycles-device", help="handled by Blender itself, e.g. OPTIX, CUDA, HIP, METAL, CPU")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = p.parse_args(argv)
    if a.stride < 1 or a.audit < 0:
        p.error("--stride must be at least 1 and --audit at least 0")
    a.out = os.path.abspath(a.out)
    Job(a).run()


if __name__ == "__main__":
    main()
