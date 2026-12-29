# SPDX-License-Identifier: GPL-2.0-or-later
"""framethrift V2 prototype: blender -b scene.blend -P v2/render.py -- --out frames/ [--video out.mp4]
Cycles path traces a few sharp views, engine.py makes every output frame out of them on the GPU. Experimental:
hair, volumes, displacement, transparency, reflections that move and motion blur are not handled. See v2/README.md."""
import argparse, json, os, queue, shutil, subprocess, sys, tempfile, threading, time
T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("FT2_PACKAGES"):
    sys.path.insert(0, os.environ["FT2_PACKAGES"])
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import bpy
import numpy as np
import framethrift as ft
import engine


class Clock(dict):
    def __call__(self, name, fn, *a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        self[name] = self.get(name, 0.) + time.perf_counter() - t
        return r


class Film:
    """Everything Blender knows about the shot, read in one pass over the frames."""

    def __init__(self, S, frames):
        self.S, self.frames, self.changed, self.lit = S, frames, set(), set()
        self.ids = {}
        dg = bpy.context.evaluated_depsgraph_get()

        def note(scene, dg=None):
            for u in (dg.updates if dg else ()):
                i = u.id
                if isinstance(i, bpy.types.Object) and (u.is_updated_transform or u.is_updated_geometry) and i.type in ft.GEOMETRY | {"EMPTY", "ARMATURE"}:
                    self.changed.add(i.original.name_full)
                elif isinstance(i, bpy.types.Light) or isinstance(i, bpy.types.Object) and i.type == "LIGHT" or isinstance(i, (bpy.types.Material, bpy.types.World)):
                    self.lit.add(i.original.name_full)
        S.frame_set(frames[0])
        first = ft.Geometry()
        bpy.app.handlers.frame_change_post.append(note)
        self.cams = {}
        for f in frames:                                       # what moves has to be known before anything is stored
            S.frame_set(f)
            self.cams[f] = self.camera()
        bpy.app.handlers.frame_change_post.remove(note)
        S.frame_set(frames[-1])
        for ob in bpy.data.objects:                            # instances and children follow what changed
            if ob.parent and ob.parent.name_full in self.changed or ob.instance_collection and any(q.name_full in self.changed for q in ob.instance_collection.all_objects):
                self.changed.add(ob.name_full)
        moves = lambda key: key[0] in self.changed or key[1] in self.changed
        self.table = {k: v for k, v in first.table.items() if moves(k)}
        still = {k: v for k, v in first.table.items() if not moves(k)}
        self.still = self.gather(first, still)
        self.poses = {}
        if self.table:
            for f in frames:
                S.frame_set(f)
                g = ft.Geometry()
                if any(g.table.get(k, (0, 0))[1] != n for k, (_, n) in self.table.items()):
                    sys.exit("framethrift V2: an object appears, disappears or changes its number of faces; not supported yet")
                self.poses[f] = self.gather(g, {k: g.table[k] for k in self.table})
        self.tris = len(first.tri)

    def gather(self, g, table):
        if not table:
            return np.zeros((0, 3, 3), np.float32), np.zeros(0, np.int32)
        return (np.concatenate([g.tri[s:s + n] for s, n in table.values()]),
                np.concatenate([np.full(n, self.ids.setdefault(k, len(self.ids)), np.int32) for k, (_, n) in table.items()]))

    def camera(self):
        S, dg = self.S, bpy.context.evaluated_depsgraph_get()
        r, cam = S.render, S.camera.evaluated_get(dg)
        k = r.resolution_percentage / 100
        P = np.array(cam.calc_matrix_camera(dg, x=int(r.resolution_x * k), y=int(r.resolution_y * k), scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y))
        M = np.array(cam.matrix_world.normalized())
        d = cam.data.dof
        focus = d.focus_distance
        if d.focus_object:
            focus = abs((cam.matrix_world.normalized().inverted() @ d.focus_object.evaluated_get(dg).matrix_world.translation).z)
        return dict(eye=M[:3, 3], right=M[:3, 0] / P[0, 0], up=M[:3, 1] / P[1, 1], forward=-M[:3, 2], shift=(P[0, 2], P[1, 2]),
                    lens=cam.data.lens * 1e-3 / (2 * d.aperture_fstop) if d.use_dof else 0., focus=max(focus, 1e-3))


def choose(E, film, a):
    """Which frames to path trace: greedy, whichever adds most surface no other view has seen, at a small size.
    Where things move or lights change, light has to be refreshed too, so there the distance is limited."""
    F = film.frames
    n = len(F)
    size = max(E.W // 5, 64), max(E.H // 5, 36)
    cand = sorted({F[round(i)] for i in np.linspace(0, n - 1, min(n, a.candidates))})
    alive = bool(film.table) or bool(film.lit)
    V = E.allot(1, len(film.table) and len(film.poses[F[0]][0]) * 3, size)
    test = cand
    seen = {}
    for c in cand:
        if film.table:
            E.pose(film.poses[c][0])
        E.record(V, 0, film.cams[c])
        for t in test:
            if film.table:
                E.pose(film.poses[t][0])
            seen[c, t] = np.packbits(E.covered(V, 0, film.cams[t], False))
    bits = lambda x: np.unpackbits(x).mean()
    pick, done = [], {t: np.zeros_like(seen[cand[0], cand[0]]) for t in test}
    while len(pick) < len(cand):
        gain = {c: np.mean([bits(seen[c, t] & ~done[t]) for t in test]) for c in cand if c not in pick}
        c = max(gain, key=gain.get)
        if pick and gain[c] < a.gain:
            break
        pick.append(c)
        done = {t: done[t] | seen[c, t] for t in test}
    left = 1 - np.mean([bits(q) for q in done.values()])
    if len(F) > 1:
        pick = sorted(set(pick) | {F[0], F[-1]})
    if alive:
        i = 0
        while i < len(pick) - 1:
            if pick[i + 1] - pick[i] > a.gap:
                k = -(-(pick[i + 1] - pick[i]) // a.gap)
                pick[i + 1:i + 1] = [round(pick[i] + (pick[i + 1] - pick[i]) * j / k) for j in range(1, k)]
            i += 1
    return sorted(pick), float(left)


class Cycles:
    def __init__(self, S, size, samples):
        self.S, self.tmp = S, tempfile.mkdtemp(prefix="ft2-")
        r = S.render
        r.use_persistent_data, r.use_motion_blur, r.use_border = True, False, False
        r.resolution_x, r.resolution_y, r.resolution_percentage = *size, 100
        S.camera.data.dof.use_dof = False
        # a view is filtered again when frames are made from it, and its edges must not bleed into the surfaces
        S.cycles.filter_width = min(S.cycles.filter_width, 1.)
        if samples:
            S.cycles.samples = samples
        ft.denoise_on_gpu(S)

    def table(self, n=48, lo=2. ** -10, hi=64.):
        """The view transform as a table, by sending a chart through Blender once."""
        x = 2 ** (np.linspace(0, 1, n) * (np.log2(hi + lo) - np.log2(lo)) + np.log2(lo)) - lo
        r, g, b = np.meshgrid(x, x, x, indexing="ij")
        im = bpy.data.images.new("chart", n * n, n, float_buffer=True, alpha=True)
        im.pixels.foreach_set(np.stack([r, g, b, np.ones_like(r)], -1).reshape(n, n * n, 4).astype(np.float32).ravel())
        s = self.S.render.image_settings
        s.file_format, s.color_mode, s.color_depth = "PNG", "RGB", "16"
        p = os.path.join(self.tmp, "chart.png")
        im.save_render(p, scene=self.S)
        q = bpy.data.images.load(p)
        q.colorspace_settings.name = "Non-Color"
        px = np.empty(n ** 3 * 4, np.float32)
        q.pixels.foreach_get(px)
        bpy.data.images.remove(im)
        bpy.data.images.remove(q)
        return px.reshape(n, n, n, 4)[..., :3].copy(), lo, hi

    def path_trace(self, clock):
        p = os.path.join(self.tmp, "v.exr")
        s = self.S.render.image_settings
        s.file_format, s.color_mode, s.color_depth, s.exr_codec = "OPEN_EXR", "RGBA", "16", "NONE"
        self.S.render.filepath = p
        clock("cycles", bpy.ops.render.render, write_still=True, scene=self.S.name)
        return clock("read EXR", self.read, p)

    def read(self, p):
        im = bpy.data.images.load(p)
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
        bpy.data.images.remove(im)
        return px.reshape(h, w, 4)[::-1].copy()


class Writer:
    """Encodes beside the graphics card. Frames come in as bytes."""

    def __init__(self, a, W, H, fps):
        self.a, self.q, self.busy = a, queue.Queue(8), 0.
        self.pipe = None
        if a.video:
            exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
            if not exe:
                import imageio_ffmpeg
                exe = imageio_ffmpeg.get_ffmpeg_exe()
            code = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "16"] if a.nvenc else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "12"]
            self.pipe = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", *code, "-pix_fmt", "yuv420p", a.video], stdin=subprocess.PIPE)
        self.error = None
        self.t = threading.Thread(target=self.run)
        self.t.start()

    def run(self):
        while (j := self.q.get()) is not None:
            t = time.perf_counter()
            try:
                f, x = j
                if self.pipe:
                    self.pipe.stdin.write(x.tobytes())
                if self.a.out:
                    np.save(os.path.join(self.a.out, f"{f:04d}.npy"), x)
            except Exception as e:                             # keep emptying the queue, report at the end
                self.error = e
            self.busy += time.perf_counter() - t

    def close(self):
        self.q.put(None)
        self.t.join()
        if self.pipe:
            self.pipe.stdin.close()
            if self.pipe.wait() and not self.error:
                self.error = RuntimeError("ffmpeg failed")
        if self.error:
            raise self.error


def main():
    p = argparse.ArgumentParser(prog="framethrift V2")
    p.add_argument("--out", help="folder for raw frames (.npy, 8 bit), for measuring")
    p.add_argument("--video"); p.add_argument("--nvenc", action="store_true")
    p.add_argument("--start", type=int); p.add_argument("--end", type=int)
    p.add_argument("--samples", type=int, help="samples of the path traced views, default as in the file")
    p.add_argument("--scale", type=float, default=1., help="size of the views relative to the output; the samples are lowered to match")
    p.add_argument("--gap", type=int, default=12, help="longest distance between views where something moves")
    p.add_argument("--differ", type=float, default=.002, help="disagreement of neighbouring views above which another is made between them")
    p.add_argument("--gain", type=float, default=.001, help="a view has to add this share of the picture")
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--first", type=int, default=8); p.add_argument("--most", type=int, default=32)
    p.add_argument("--limit", type=float, default=.004, help="noise of a pixel above which it gets all lens rays")
    p.add_argument("--views", help="folder that keeps the path traced views, to try other settings without Cycles")
    p.add_argument("--report", default="report.json")
    p.add_argument("--cycles-device")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    S = bpy.context.scene
    r = S.render
    if S.render.engine != "CYCLES" or S.camera.data.type != "PERSP" or r.use_motion_blur:
        sys.exit("framethrift V2: needs Cycles, a perspective camera and no motion blur")
    W, H = r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100
    F = list(range(S.frame_start if a.start is None else a.start, (S.frame_end if a.end is None else a.end) + 1))
    clock = Clock()
    R = ft.Renderer(S, None)                                   # makes the scene Python reads agree with the one Cycles renders
    shutil.rmtree(R.tmp, ignore_errors=True)
    film = clock("read scene", Film, S, F)
    E = clock("start engine", engine.Engine, W, H, S.cycles.filter_width)
    clock("BVH", E.still, *film.still)
    if film.table:
        clock("BVH", E.moving, *film.poses[F[0]])
    pick, left = clock("choose views", choose, E, film, a)
    print(f"framethrift V2: {len(F)} frames, {film.tris} triangles, {len(film.ids)} objects, {len(film.table)} moving, lights or materials that change: {sorted(film.lit) or 'none'}; "
          f"path tracing {len(pick)} views {pick}, {100 * left:.2f}% of the picture seen by none", flush=True)
    big = round(W * a.scale), round(H * a.scale)
    C = Cycles(S, big, round((a.samples or S.cycles.samples) / a.scale ** 2))      # sharper views for the same number of rays
    E.table_from(*clock("view transform", C.table))
    points = len(film.poses[F[0]][0]) * 3 if film.table else 0
    V = E.allot(min(len(pick) * 3 + 2, len(F)), points, big)
    each, slot = [], {}

    def view(f):
        k = slot[f] = len(slot)
        clock("frame_set", S.frame_set, f)
        t = time.perf_counter()
        kept = a.views and os.path.join(a.views, f"{f:04d}.npy")
        if kept and os.path.exists(kept):
            rgb = np.load(kept)
        else:
            rgb = C.path_trace(clock)
            if kept:
                os.makedirs(a.views, exist_ok=True)
                np.save(kept, rgb.astype(np.float16))
        each.append(round(time.perf_counter() - t, 3))
        if film.table:
            E.pose(film.poses[f][0])
        clock("store view", E.record, V, k, film.cams[f], rgb)

    for f in pick:
        view(f)
    todo, gain = list(zip(pick, pick[1:])), 2. ** S.view_settings.exposure
    checks = []
    while todo and len(slot) < V.obj.shape[0]:                 # two neighbours that disagree about the light get one in between
        worst = []
        for p_, q_ in todo:
            if q_ - p_ > 1:
                m = (p_ + q_) // 2
                if film.table:
                    E.pose(film.poses[m][0])
                worst.append((clock("compare views", E.differ, V, film.cams[m], slot[p_], slot[q_], gain), p_, m, q_))
        checks += [(p_, q_, round(e, 5)) for e, p_, _, q_ in worst]
        todo = []
        for e, p_, m, q_ in sorted(worst, reverse=True):
            if e > a.differ and len(slot) < V.obj.shape[0]:
                view(m)
                todo += [(p_, m), (m, q_)]
    pick = sorted(slot)
    engine.wp.synchronize()
    prepared = time.time() - T0
    out = Writer(a, W, H, r.fps)
    rays, t_frames = [], []
    for f in F:
        t = time.perf_counter()
        if film.table:
            clock("refit", E.pose, film.poses[f][0])
        after = next((i for i, q in enumerate(pick) if q >= f), len(pick) - 1)
        before = after if pick[after] <= f else max(after - 1, 0)
        near = [slot[pick[i]] for i in ([before] + ([after] if after != before else []))]
        rest = [slot[q] for q in sorted(pick, key=lambda q: abs(q - f)) if slot[q] not in near]
        blend = (f - pick[before]) / (pick[after] - pick[before]) if after != before and pick[before] <= f else 0.
        rays.append(clock("frame", E.frame, V, film.cams[f], near + rest, blend, a.first, a.most, a.limit))
        x = clock("view transform and copy", lambda: E.shown().copy())
        t_frames.append(time.perf_counter() - t)
        clock("wait for the encoder", out.q.put, (f, x))
    clock("wait for the encoder", out.close)
    shutil.rmtree(C.tmp, ignore_errors=True)
    total = time.time() - T0
    px = W * H
    rep = dict(frames=len(F), size=[W, H], samples=S.cycles.samples, device=str(E.d), views=pick, checks=checks, unseen=left, view_seconds=each, seconds={k: round(v, 3) for k, v in clock.items()},
               prepared=round(prepared, 3), frame_ms=dict(median=round(1e3 * float(np.median(t_frames)), 2), worst=round(1e3 * max(t_frames), 2)), encoder_busy=round(out.busy, 3), total=round(total, 3),
               per_frame_ms=round(1e3 * total / len(F), 1), hard=round(float(np.mean([q[0] for q in rays])) / px, 4), harder=round(float(np.mean([q[1] for q in rays])) / px, 4),
               rays_per_pixel=round(1 + float(np.mean([q[0] * a.first + q[1] * (a.most - a.first) for q in rays])) / px, 2), moving=len(film.table), lit=sorted(film.lit), triangles=film.tris)
    if E.d.is_cuda:
        rep["vram_used_mb"] = round((E.d.total_memory - E.d.free_memory) / 2 ** 20)
    with open(a.report, "w") as h:
        json.dump(rep, h, indent=1)
    print("framethrift V2:", json.dumps(rep), flush=True)


main()
