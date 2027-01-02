# SPDX-License-Identifier: GPL-2.0-or-later
"""framethrift V2 prototype: blender -b scene.blend -P v2/render.py -- --out frames/ [--video out.mp4]
Cycles path traces a few sharp views, engine.py makes every output frame out of them on the GPU. Experimental:
volumes and displacement are not handled, see-through things only roughly. See v2/README.md."""
import argparse, hashlib, json, os, queue, shutil, subprocess, sys, tempfile, threading, time, weakref
T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("FT2_PACKAGES"):
    sys.path.insert(0, os.environ["FT2_PACKAGES"])
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import bpy
import numpy as np
import framethrift as ft
import engine
import exr
import share


def fingerprint(S, film, f, g, box):
    """Everything a stored view depends on, as posed now. A view made from anything else is never used again."""
    h = hashlib.sha256()
    put = lambda *q: h.update(repr(q).encode())
    seen = set()

    def props(o, depth=0):
        for p in o.bl_rna.properties:
            if p.identifier in ("rna_type", "name", "select", "session_uid", "users", "is_evaluated", "is_updated", "is_updated_data", "location", "location_absolute", "dimensions", "width", "height", "filepath", "frame_current", "frame_current_final", "frame_float", "frame_subframe", "frame_start", "frame_end") and not isinstance(o, bpy.types.Object):
                continue
            if p.type in ("POINTER", "COLLECTION"):
                q = getattr(o, p.identifier, None)
                if depth < 2 and p.type == "POINTER" and isinstance(q, (bpy.types.ColorRamp, bpy.types.CurveMapping)):
                    props(q, depth + 1)
                elif p.type == "COLLECTION" and isinstance(o, (bpy.types.ColorRamp, bpy.types.CurveMapping, bpy.types.CurveMap)):
                    for e in q:
                        props(e, depth + 1)
                continue
            v = getattr(o, p.identifier, None)
            put(p.identifier, tuple(v) if getattr(p, "is_array", False) else v)

    def tree(t):
        if not t or t.as_pointer() in seen:
            return
        seen.add(t.as_pointer())
        for n in t.nodes:
            put(n.name, n.bl_idname)
            props(n)
            for i in n.inputs:
                v = getattr(i, "default_value", None)
                put(tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v if isinstance(v, (int, float, str, bool)) else None)
            im = getattr(n, "image", None)
            if im:
                k = im.as_pointer()
                if k not in PICTURES:
                    px = np.empty(len(im.pixels), np.float32)
                    im.pixels.foreach_get(px)
                    PICTURES[k] = hashlib.sha256(px.tobytes()).hexdigest()
                put(PICTURES[k], im.colorspace_settings.name)
            tree(getattr(n, "node_tree", None))
        for l in t.links:
            put(l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier)
    with open(os.path.join(HERE, "engine.py"), "rb") as x, open(os.path.join(HERE, "render.py"), "rb") as y:
        h.update(x.read() + y.read())
    put(bpy.app.version, g, box, sorted((k, np.asarray(v).tolist()) for k, v in film.cams[f].items()))
    if not hasattr(film, "still_hash"):
        film.still_hash = hashlib.sha256(film.still[0].tobytes()).hexdigest()
    put(film.still_hash)
    if film.table:
        h.update(film.poses[f][0].tobytes())
    r = S.render
    put(r.resolution_x, r.resolution_y, r.resolution_percentage, r.film_transparent)
    props(S.cycles)
    for m in sorted(bpy.data.materials, key=lambda q: q.name_full):
        put(m.name_full, m.use_nodes if bpy.app.version < (5, 0) else True)
        tree(m.node_tree)
    for o in sorted(S.objects, key=lambda q: q.name_full):
        put(o.name_full, o.hide_render, o.visible_camera, o.visible_shadow, o.visible_diffuse, o.visible_glossy, [q.material.name_full if q.material else None for q in o.material_slots])
        if o.type == "LIGHT":
            put([list(q) for q in o.matrix_world])
            props(o.data)
            tree(o.data.node_tree)
        elif not o.visible_camera or o.type == "VOLUME":       # not among the triangles, but it throws shadows
            put([list(q) for q in o.matrix_world], o.data and o.data.name_full)
    if S.world:
        props(S.world)
        tree(S.world.node_tree)
    return h.hexdigest()[:20]


PICTURES = {}


class Clock(dict):
    def __call__(self, name, fn, *a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        self[name] = self.get(name, 0.) + time.perf_counter() - t
        return r


HAIR = 1 << 20               # objects numbered from here on are made of strands


def ribbons(ob, m, eye, most=30000, points=24, short=.01):
    """The strands of a hair object as ribbons that face the camera: (n, 3, 3), or None for fluff too short to be worth it, which
    stays in the picture as if painted on the skin. Of very many strands some are left out and the rest made wider."""
    d = ob.data
    n = len(d.points)
    if not n:
        return None
    first = np.empty(len(d.curves) + 1, np.int32)
    d.curve_offset_data.foreach_get("value", first)
    p, w = np.empty(n * 3, np.float32), np.full(n, .01, np.float32)
    d.position_data.foreach_get("vector", p)
    if "radius" in d.attributes:
        d.attributes["radius"].data.foreach_get("value", w)
    p, own = p.reshape(-1, 3), m
    place = lambda q: q @ own[:3, :3].T + own[:3, 3]
    a, size = first[:-1], np.diff(first)
    few = slice(None, None, max(1, len(a) // 500))
    root = place(p[a[few]])
    if np.median(np.linalg.norm(place(p[(a + size - 1)[few]]) - root, axis=1) / np.linalg.norm(root - eye, axis=1)) < short:
        return None
    step = -(-len(a) // most)
    a, size = a[::step], size[::step]
    # where the points of a ribbon go: close together where strands bend, on the smooth curve Cycles draws through the points of the file
    m = int(size.max())
    if m > 2:
        t = np.linspace(0, 1, m)
        x = place(p[a[few][:, None] + np.rint(t[None] * (size[few][:, None] - 1)).astype(np.int32)])
        bend = np.sqrt(np.linalg.norm(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2], axis=2).mean(0) + 1e-9)
        bend = np.concatenate([[bend[0]], (bend[1:] + bend[:-1]) / 2, [bend[-1]]])
        far = np.concatenate([[0], np.cumsum(bend / bend.sum() + .2 / (m - 1))])
        t = np.interp(np.linspace(0, far[-1], points), far, t)
    else:
        t = np.array([0., 1.])
    return engine.ribbon(p, w, first, step, t, own, abs(np.linalg.det(own[:3, :3])) ** (1 / 3) * step, eye)


class Bound:
    """A mesh whose modifiers (a bevel by angle, say) make another number of faces in every frame. The faces of the first frame are
    tied to the mesh underneath, which keeps its own, and follow that."""

    def __init__(self, base, corners, tri):
        from mathutils.bvhtree import BVHTree
        self.corners = corners.reshape(-1, 3)
        p, self.back = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
        tree = BVHTree.FromPolygons(base.tolist(), self.corners.tolist())
        self.face = np.array([tree.find_nearest(q)[2] for q in p.tolist()])
        self.back = self.back.ravel()
        self.one = np.empty(len(p), np.int64)                  # one corner of every vertex
        self.one[self.back] = np.arange(len(self.back))
        self.at = self.place(base, tri)

    def place(self, base, tri):
        """Where the vertices are, seen from the faces they are tied to."""
        a, M = self.frames(base)
        return np.linalg.solve(M, (tri.reshape(-1, 3)[self.one] - a)[..., None])

    def frames(self, base):
        a, b, c = (base[self.corners[self.face, k]].astype(np.float64) for k in range(3))
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20) ** .5
        return a, np.stack([b - a, c - a, n], -1) + np.eye(3) * 1e-12

    def posed(self, base, at=None):
        a, b, c = (base[self.corners[self.face, k]] for k in range(3))
        b, c, at = b - a, c - a, (self.at if at is None else at).astype(np.float32)
        n = np.stack([b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1], b[:, 2] * c[:, 0] - b[:, 0] * c[:, 2], b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]], 1)
        n /= np.maximum(np.einsum("ij,ij->i", n, n), 1e-20)[:, None] ** .25
        return (a + b * at[:, 0] + c * at[:, 1] + n * at[:, 2])[self.back].astype(np.float32).reshape(-1, 3, 3)


class Between:
    """A mesh that a script bends and modifiers subdivide, for the frames between two that were read: the mesh underneath is read,
    the fine one follows it, and what is left over changes evenly from one read frame to the next. Asking Blender for it means
    subdividing it again."""

    def __init__(self, base, corners, tri, bases, tris):
        self.tie, self.at = Bound(base, corners, tri), {}
        for f in tris:
            self.at[f] = self.tie.place(bases[f], tris[f]).astype(np.float32)
        self.bases, self.read = bases, sorted(self.at)

    def posed(self, base, f):
        """None outside the frames that were read."""
        i = int(np.searchsorted(self.read, f))
        if not 0 < i < len(self.read):
            return None
        p, q = self.read[i - 1], self.read[i]
        w = (f - p) / (q - p)
        return self.tie.posed(base, self.at[p] * (1 - w) + self.at[q] * w)

    def error(self, tris, eye):
        """Largest distance from the truth over distance from the camera, each read frame made out of its two neighbours."""
        worst = 0.
        for p, f, q in list(zip(self.read, self.read[1:], self.read[2:]))[::3]:
            w = (f - p) / (q - p)
            got = self.tie.posed(self.bases[f], self.at[p] * (1 - w) + self.at[q] * w)
            worst = max(worst, float(np.percentile(np.linalg.norm(got - tris[f], axis=2) / np.linalg.norm(tris[f] - eye[f], axis=2), 99.9)))
        return worst


class Kept:
    """The moving triangles of one frame on disk: those of a long shot with fine characters do not fit into 16 GB beside Blender."""

    def __init__(self, path, there, wide):
        self.path, self.at, self.width, start = path, {}, {}, 0
        with open(path, "wb") as h:
            for k, q in there.items():
                self.at[k] = None
                if q is not None:
                    self.at[k], self.width[k] = (start, len(q)), wide(q)
                    h.write(np.ascontiguousarray(q, np.float32).tobytes())
                    start += len(q)

    def __iter__(self):
        return iter(self.at)

    def __contains__(self, k):
        return k in self.at

    def __getitem__(self, k):
        return None if self.at[k] is None else np.fromfile(self.path, np.float32, self.at[k][1] * 9, offset=self.at[k][0] * 36).reshape(-1, 3, 3)

    def get(self, k):
        return self[k] if k in self.at else None


class Poses:
    """All moving triangles of a frame in one piece, put together when asked for."""

    def __init__(self, there, put, ids):
        self.there, self.put, self.ids, self.last = there, put, ids, (None, None)

    def __getitem__(self, f):
        if self.last[0] != f:
            self.last = f, self.put(self.there[f])
        return self.last[1], self.ids


class Film:
    """Everything Blender knows about the shot. A third of the frames is read first, enough to choose the method; more() reads the rest."""

    def __init__(self, S, frames, hook=None):
        self.S, self.all, self.frames, self.hook, self.changed, self.heard_lit = S, frames, [], hook, set(), set()
        self.ids, self.lamps = {}, {o.name_full: o.data.name_full for o in S.objects if o.type == "LIGHT"}
        dg = bpy.context.evaluated_depsgraph_get()

        def note(scene, dg=None):
            for u in (dg.updates if dg else ()):
                i = u.id
                if isinstance(i, bpy.types.Object) and (u.is_updated_transform or u.is_updated_geometry) and i.type in ft.GEOMETRY | {"EMPTY", "ARMATURE", "CURVES"}:
                    self.changed.add(i.original.name_full)
                elif isinstance(i, bpy.types.Light) or isinstance(i, bpy.types.Object) and i.type == "LIGHT" or isinstance(i, (bpy.types.Material, bpy.types.World)):
                    self.heard_lit.add(i.original.name_full)
        self.seek(frames[0])
        self.first = first = ft.Geometry()
        self.bound, self.under, self.begin, self.visible, self.bent, self.formula, self.folder = {}, {}, {}, set(), {}, {}, None
        for ob in S.objects:
            if ob.type == "MESH" and any(q.type in ("BEVEL", "BOOLEAN", "DECIMATE", "WELD", "MASK", "REMESH", "NODES") for q in ob.modifiers) and len(ob.data.polygons):
                self.under[ob.name_full] = self.base(ob, np.array(ob.evaluated_get(dg).matrix_world, np.float32))
        self.glow = {o.name_full for o in S.objects if o.material_slots and all(self.glows(q.material) for q in o.material_slots)}
        for k in [k for k in first.table if k[0] in self.glow]:
            del first.table[k]
        self.corners, self.follow, self.known, self.extra, self.hair, self.bare = {}, set(), -1, set(), set(), set()
        self.expo, self.cams, self.there, self.shut, self.state, self.note, self.steady = {}, {}, {}, {}, {}, note, set()
        self.blur, self.dof = S.render.use_motion_blur, S.camera.data.dof.use_dof       # as the file has it: Cycles() switches the lens off for the views, and frames are still read after that
        self.look_at(frames if len(frames) < 24 else sorted({*frames[::3], frames[-1]}))

    def more(self):
        """Reads the frames left out so far. True if there were any."""
        left = [f for f in self.all if f not in self.cams]
        if left:
            self.follow_formula()
            self.look_at(left)
        return bool(left)

    @staticmethod
    def width(t):
        return float(np.ptp(t.reshape(-1, 3)[::len(t) // 5000 + 1], axis=0).sum())

    def keep(self, f, there):
        if self.folder is None and sum(q.nbytes for q in there.values() if q is not None) * len(self.all) > 5e8:
            self.folder = tempfile.mkdtemp(prefix="ft2-poses-")
            weakref.finalize(self, shutil.rmtree, self.folder, True)
        return Kept(os.path.join(self.folder, f"{f}.bin"), there, self.width) if self.folder else there

    def follow_formula(self):
        """Objects whose frames in between can be worked out instead of read."""
        eye = {f: c["eye"] for f, c in self.cams.items()}
        pixel = max(float(np.linalg.norm(c["right"])) for c in self.cams.values()) * 2 / self.S.render.resolution_x
        for key, bases in self.bent.items():
            tris = {f: q for f, q in ((f, self.there[f].get(key)) for f in bases) if q is not None}
            if self.blur or len(tris) < 4 or len({len(b) for b in bases.values()}) > 1:
                continue
            f = min(tris)
            ob = self.S.objects[key[0]]
            ob.data.calc_loop_triangles()
            ix = np.empty(len(ob.data.loop_triangles) * 3, np.int32)
            ob.data.loop_triangles.foreach_get("vertices", ix)
            b = Between(bases[f], ix, tris[f], bases, tris)
            e = b.error(tris, eye) / pixel / 4                 # checked over twice the distance: a quarter is left at the real one
            print(f"framethrift V2: {key[0]} between two frames read is off by {e:.3f} pixels", flush=True)
            if e < .25:
                self.formula[key] = b

    def look_at(self, frames):
        S, r, first, there, shut, state = self.S, self.S.render, self.first, self.there, self.shut, self.state
        was, r.use_motion_blur = r.use_motion_blur, self.blur
        heard = bpy.app.handlers.depsgraph_update_post if self.hook else bpy.app.handlers.frame_change_post
        heard.append(self.note)
        half = r.motion_blur_shutter / 2 if r.use_motion_blur else 0
        mid = dict(CENTER=0, START=half, END=-half)[r.motion_blur_position]
        for f in frames:
            self.seek(f)
            self.cams[f] = self.camera()
            self.now = f
            there[f] = self.keep(f, self.away(self.cams[f]))
            for n in self.heard_lit:
                state.setdefault(n, {})[f] = self.look(n)
            self.expo[f] = S.view_settings.exposure
            if half:
                shut[f] = []
                for t in (f + mid - half, f + mid, f + mid + half):
                    self.seek(t)
                    shut[f].append((self.camera(), self.away()))
                self.leave_out([q for _, q in shut[f]], shut[f][1][0], 1.)
        heard.remove(self.note)
        r.use_motion_blur = was
        frames = self.frames = sorted(self.cams)
        self.lit = {n for n in self.heard_lit - self.steady if len(state.get(n, {})) < 2 or len(set(state[n].values())) > 1}
        self.levels = []                                       # frames x numbers, of everything but where a lamp is
        flat = lambda v: [y for x in v for y in flat(x)] if isinstance(v, tuple) else [float(v)] if isinstance(v, (int, float)) else []
        for n in self.lit:
            v = [flat(state.get(n, {}).get(f, ())[4 if n in S.objects else 0:]) for f in frames]
            if len({len(x) for x in v}) == 1 and v[0]:
                x = np.array(v)
                x = x[:, np.ptp(x, axis=0) > 1e-9]
                if x.shape[1]:
                    self.levels.append(x / np.abs(x).max(0))
        moves = set().union(*there.values(), *(q[1] for v in shut.values() for q in v))
        cams = list(self.cams.values()) + [q[0] for v in shut.values() for q in v]
        for k, (s, n) in first.table.items():                  # what no frame ever shows needs no ray
            if k not in self.visible and any(self.inside(b, c) for b in [self.box(first.tri[s:s + n])] for c in cams):
                self.visible.add(k)
        self.table = {k: v for k, v in first.table.items() if k in moves and k in self.visible}
        base = {k: first.tri[s:s + n] for k, (s, n) in self.table.items()}
        self.move_ids = np.concatenate([np.full(n, self.number(k), np.int32) for k, (_, n) in self.table.items()]) if self.table else np.zeros(0, np.int32)
        put = lambda q: np.concatenate([base[k] if k not in q else self.gone(base[k]) if q[k] is None else q[k] for k in base])
        self.poses = Poses(there, put, self.move_ids) if self.table else {}
        # the search tree is built once and then only stretched: build it with every object unfolded, not shrunk to a point
        width = lambda q, k: q.width.get(k, 0.) if isinstance(q, Kept) else 0. if q[k] is None else self.width(q[k])
        best = dict(base)
        for k in base:
            some = [(width(q, k), n) for n, q in enumerate(there.values()) if k in q]
            if k in self.extra or any(w == 0 for w, _ in some):
                w, n = max(some, default=(0., 0))
                if w > self.width(base[k]):
                    best[k] = list(there.values())[n][k]
        self.spread = (np.concatenate(list(best.values())), self.move_ids) if self.table else None
        self.open = {f: ([c for c, _ in v], [put(q) for _, q in v] if self.table else None) for f, v in shut.items()}
        self.still = self.gather(first, {k: v for k, v in first.table.items() if k not in moves and k in self.visible})
        self.tris = len(self.move_ids) + len(self.still[1])

    @staticmethod
    def glows(m):
        """Steam, light beams: clear except for the light they give. They stay on what is behind them, as painted, out of focus like that."""
        t = [n.type for n in m.node_tree.nodes if n.type.startswith("BSDF") or n.type == "EMISSION"] if m and m.node_tree else []
        return set(t) == {"BSDF_TRANSPARENT", "EMISSION"}

    @staticmethod
    def base(ob, m):
        co = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", co)
        return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]

    def tied(self, key, ob, m, tri):
        """The faces of the first frame where they are now, or None if the mesh underneath does not lead there."""
        if key not in self.first.table or self.first.table[key][1] == len(tri) or ob.name_full not in self.under or key[1]:
            return None
        ob, was = ob.original, self.under[ob.name_full]
        if key not in self.bound:
            ob.data.calc_loop_triangles()
            ix = np.empty(len(ob.data.loop_triangles) * 3, np.int32)
            ob.data.loop_triangles.foreach_get("vertices", ix)
            s, n = self.first.table[key]
            self.bound[key] = Bound(was, ix, self.first.tri[s:s + n])
        now = self.base(ob, m)
        if len(now) != len(was):
            return None
        got = self.bound[key].posed(now)
        box = lambda t: np.array([t.min((0, 1)), t.max((0, 1))])
        a, b = box(got), box(tri)
        return got if np.abs(a - b).max() < .02 * (b[1] - b[0]).max() else None

    @staticmethod
    def box(p):
        p = p.reshape(-1, 3)
        return np.stack([p.min(0), p.max(0)])

    @staticmethod
    def inside(box, c, more=0.):
        """Whether this box may be in the picture, blur included."""
        a, b = box
        q = np.array([[(a, b)[i >> k & 1][k] for k in range(3)] for i in range(8)], float) - c["eye"]
        z = q @ c["forward"]
        if (z <= 1e-4).any():
            return bool((z > 1e-4).any())
        for v, shift in ((c["right"], c["shift"][0]), (c["up"], c["shift"][1])):
            size = np.linalg.norm(v)
            x, rim = q @ v / (size * size * z) - shift, 1.05 + more + c["lens"] * abs(1 / z.min() - 1 / c["focus"]) / size + c["lens"] / z.min() / size
            if x.min() > rim or x.max() < -rim:
                return False
        return True

    def leave_out(self, moments, cam, more=0.):
        """Forgets where the objects are that this frame does not show. A moment of an open shutter counts only with the others."""
        for k in set().union(*moments):
            if any(k in q and self.inside(self.box(q[k]), cam, more) for q in moments):
                self.visible.add(k)
            else:
                for q in moments:
                    q[k] = None

    def number(self, key):
        return self.ids.setdefault(key, len(self.ids) + (HAIR if key in self.hair else 0))

    def look(self, name):
        """What a lamp, material or world is set to now. A script may set the same thing in every frame."""
        num = lambda v: tuple(round(x, 6) if isinstance(x, float) else x for x in (tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else (v,)))
        out = []
        o = self.S.objects.get(name)
        if o:
            out += [num(q) for q in o.matrix_world]
        for d in (bpy.data.lights.get(name), o and o.data, bpy.data.materials.get(name), bpy.data.worlds.get(name)):
            if d:
                out += [num(getattr(d, k)) for k in ("energy", "color", "size", "spot_size", "angle", "shadow_soft_size", "exposure") if hasattr(d, k)]
                if getattr(d, "node_tree", None):
                    out += [num(i.default_value) for n in d.node_tree.nodes for q in (n.inputs, n.outputs) for i in q if isinstance(getattr(i, "default_value", None), (int, float, bool)) or hasattr(getattr(i, "default_value", None), "__len__")]
        return tuple(out)

    def flashes(self, p, q, limit=.1):
        """Frames between views p and q where the setting of a lamp, material or world is furthest from the straight line between them:
        mixing the two views in time would miss a flash there. The frame, or None."""
        F, worst = self.frames, (limit, None)
        i, j = F.index(p), F.index(q)
        if j - i < 2:
            return None
        w = np.arange(1, j - i)[:, None] / (j - i)
        for x in self.levels:
            off = np.abs(x[i + 1:j] - x[i] * (1 - w) - x[j] * w).max(1)
            worst = max(worst, (float(off.max()), F[i + 1 + int(off.argmax())]), key=lambda v: v[0])
        return worst[1]

    def rim(self, W, scale):
        """Pixels of a view beyond the frame: what is just outside is blurred into it by the lens."""
        blur = max(c["lens"] / c["focus"] / float(np.linalg.norm(c["right"])) * W / 2 for c in self.cams.values())
        return int(np.ceil(min(blur, .05 * W) * scale)) if blur >= 1 else 0

    def wide(self, f, size, rim):
        """The camera of a view with a rim; size without it."""
        c, x, y = self.cams[f], 1 + 2 * rim / size[0], 1 + 2 * rim / size[1]
        return dict(c, right=c["right"] * x, up=c["up"] * y, shift=(c["shift"][0] / x, c["shift"][1] / y))

    def seek(self, t):
        if self.hook:
            self.hook(t)
            bpy.context.view_layer.update()
        else:
            self.S.frame_set(int(t // 1), subframe=t % 1)

    def away(self, cam=None):
        """Triangles of every object that is not where it was in the first frame. Objects nobody touched are not read.
        cam: only what this camera shows; None for the others."""
        if len(self.changed) != self.known:                    # instances and children follow what changed
            self.known, self.follow, grew = len(self.changed), set(self.changed), True
            while grew:
                more = {ob.name_full for ob in bpy.data.objects if ob.name_full not in self.follow and (ob.parent and ob.parent.name_full in self.follow
                        or ob.instance_collection and any(q.name_full in self.follow for q in ob.instance_collection.all_objects))}
                self.follow |= more
                grew = bool(more)
        out, here, first, eye = {}, set(), self.first, np.array(self.S.camera.matrix_world.translation, np.float32)
        for inst in bpy.context.evaluated_depsgraph_get().object_instances:
            ob = inst.object
            if ob.type not in ft.GEOMETRY | {"CURVES"} or not ob.visible_camera or ob.hide_render or ob.name_full in self.glow:
                continue
            up = inst.parent.name_full if inst.is_instance and inst.parent else ""
            if up == ob.name_full and inst.parent.type in ("CURVE", "SURFACE", "FONT"):
                continue                                       # the surface of a curve comes along twice, once as an instance of itself
            key = (ob.name_full, up, tuple(inst.persistent_id) if inst.is_instance else ())
            if key in first.table and key not in self.extra and key[0] not in self.follow and up not in self.follow:
                here.add(key)
                continue
            if cam and ob.type != "CURVES":                    # asking for the box is cheap, asking for the mesh subdivides it
                m = np.array(inst.matrix_world, np.float32)
                box = self.box(np.array(ob.bound_box, np.float32) @ m[:3, :3].T + m[:3, 3])
                was = self.begin.setdefault(key, box)
                if not self.inside(box, cam) and (key not in first.table or np.abs(box - was).max() > 1e-6):
                    if key in first.table:
                        out[key] = None
                        here.add(key)
                    continue
            if ob.type == "CURVES":
                tri = None if key in self.bare else ribbons(ob, np.array(inst.matrix_world, np.float32), eye)
                if tri is None:
                    self.bare.add(key)
                    continue
                self.hair.add(key)
                if cam and not self.inside(self.box(tri[::15]), cam):   # the box Blender keeps for hair may be an old one
                    if key in first.table:
                        out[key] = None
                        here.add(key)
                    continue
                self.place(key, tri, out, here)
                continue
            bends = cam and ob.type == "MESH" and ob.modifiers and not inst.is_instance and ob.name_full in self.S.objects
            if bends and key in self.formula:
                got = self.formula[key].posed(self.base(ob.original, m), self.now)
                if got is not None:
                    self.place(key, got, out, here)
                    continue
            me = ob.data if ob.type == "MESH" else ob.to_mesh()
            if me is None or not len(me.polygons):
                if ob.type != "MESH":
                    ob.to_mesh_clear()
                continue
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            shape = key, len(me.vertices), len(me.polygons)
            ix = self.corners.get(shape)
            if ix is None:
                me.calc_loop_triangles()
                q = np.empty(len(me.loop_triangles) * 3, np.int32)
                me.loop_triangles.foreach_get("vertices", q)
                ix = self.corners[shape] = q
            if ob.type != "MESH":
                ob.to_mesh_clear()
            m = np.array(inst.matrix_world, np.float32)
            co = (co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]).astype(np.float32)
            tri = co[ix].reshape(-1, 3, 3)
            got = self.tied(key, ob, m, tri)
            if bends and len(tri) > 5000 and key[0] in self.follow:
                self.bent.setdefault(key, {})[self.now] = self.base(ob.original, m)
            self.place(key, tri if got is None else got, out, here)
        for key in first.table.keys() - here - self.extra:
            s, n = first.table[key]
            out[key] = self.gone(first.tri[s:s + n])
        if cam:
            self.visible.update(k for k in out if out[k] is not None)
        return out

    def place(self, key, tri, out, here):
        first, n = self.first, len(tri)
        if key in first.table and first.table[key][1] != n:         # another number of faces: an object of its own
            if key in self.hair:
                self.hair.add(key + (n,))
            key += (n,)
        if key not in first.table:                                  # not there in the first frame
            first.table[key] = len(first.tri), n
            first.tri = np.concatenate([first.tri, self.gone(tri)])
            self.extra.add(key)
        here.add(key)
        s, n = first.table[key]
        if np.abs(tri - first.tri[s:s + n]).max() > 1e-6:
            out[key] = tri

    @staticmethod
    def gone(tri):
        """Triangles of an object that is not in the picture: all shrunk to one point, which no ray hits."""
        return np.broadcast_to(tri.mean((0, 1)), tri.shape).astype(np.float32)

    def lamp_data(self, names):
        """The light of a lamp has a name of its own, and animated lamps report it."""
        return {self.lamps[n] for n in names if n in self.lamps}

    def gather(self, g, table):
        if not table:
            return np.zeros((0, 3, 3), np.float32), np.zeros(0, np.int32)
        return (np.concatenate([g.tri[s:s + n] for s, n in table.values()]),
                np.concatenate([np.full(n, self.number(k), np.int32) for k, (_, n) in table.items()]))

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
                    lens=cam.data.lens * 1e-3 / (2 * d.aperture_fstop) if self.dof else 0., focus=max(focus, 1e-3))


def choose(E, film, a):
    """Which frames to path trace whole: greedy, whichever adds most surface no other view has seen, at a small size.
    Views between them are up to between(). Returns the share of the picture that none of the chosen views saw."""
    F = film.frames
    n = len(F)
    size = max(E.W // 5, 64), max(E.H // 5, 36)
    cand = sorted({F[round(i)] for i in np.linspace(0, n - 1, min(n, a.candidates))})
    V = E.allot(1, len(film.table) and len(film.poses[F[0]][0]) * 3, size)
    seen = {}
    for c in cand:
        if film.table:
            E.pose(film.poses[c][0])
        E.record(V, 0, film.cams[c])
        for t in cand:
            if film.table:
                E.pose(film.poses[t][0])
            seen[c, t] = np.packbits(E.covered(V, 0, film.cams[t], False))
    bits = lambda x: np.unpackbits(x).mean()
    pick = sorted({F[0], F[-1]})                               # every frame has a view on either side
    done = {t: np.bitwise_or.reduce([seen[c, t] for c in pick]) for t in cand}
    while len(pick) < len(cand):
        gain = {c: np.mean([bits(seen[c, t] & ~done[t]) for t in cand]) for c in cand if c not in pick}
        c = max(gain, key=gain.get)
        if gain[c] < a.gain:
            break
        pick.append(c)
        done = {t: done[t] | seen[c, t] for t in cand}
    left = 1 - np.mean([bits(q) for q in done.values()])       # after the ends were added
    if not a.partial and (film.table or film.lit):
        pick, i = sorted(pick), 0
        while i < len(pick) - 1:
            if pick[i + 1] - pick[i] > a.gap:
                k = -(-(pick[i + 1] - pick[i]) // a.gap)
                pick[i + 1:i + 1] = [round(pick[i] + (pick[i + 1] - pick[i]) * j / k) for j in range(1, k)]
            i += 1
    return sorted({min(F, key=lambda f: abs(f - p)) for p in pick}), float(left)


def rectangles(need, size, a):
    """Boxes around the tiles that need light, merged while one box is cheaper than two. Sizes in pixels of a view."""
    lab, n = np.zeros(need.shape, int), 0
    for y, x in np.argwhere(need):
        if not lab[y, x]:
            n += 1
            todo = [(y, x)]
            lab[y, x] = n
            while todo:
                p, q = todo.pop()
                for i in range(max(p - 1, 0), min(p + 2, need.shape[0])):
                    for j in range(max(q - 1, 0), min(q + 2, need.shape[1])):
                        if need[i, j] and not lab[i, j]:
                            lab[i, j] = n
                            todo.append((i, j))
    box = [[*np.argwhere(lab == k + 1).min(0), *(np.argwhere(lab == k + 1).max(0) + 1)] for k in range(n)]
    cost = lambda b: a.call + (b[2] - b[0]) * (b[3] - b[1]) / need.size          # in full views
    join = lambda b, c: [min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3])]
    while len(box) > 1:
        win, i, j = max((cost(box[i]) + cost(box[j]) - cost(join(box[i], box[j])), i, j) for i in range(len(box)) for j in range(i))
        if win < 0:
            break
        box = [b for k, b in enumerate(box) if k not in (i, j)] + [join(box[i], box[j])]
    W, H = size
    th, tw, pad = H / need.shape[0], W / need.shape[1], 20     # the rim of a rendered box is thrown away
    out = []
    for b in box:
        x0, y0, x1, y1 = max(int(b[1] * tw) - pad, 0), max(int(b[0] * th) - pad, 0), min(int(np.ceil(b[3] * tw)) + pad, W), min(int(np.ceil(b[2] * th)) + pad, H)
        out.append((x0, y0, x1, y1))
    return out, sum(a.call + (x1 - x0) * (y1 - y0) / (W * H) for x0, y0, x1, y1 in out)


def plan(E, C, clock, film, a, pick, big, gain):
    """Which part of which frame has to be path traced, found with small renders of whole frames before anything big is made.
    A frame half way is put together from the small renders of its two neighbours, like the big ones will be, and compared with
    a small render of its own. Small against small: the denoiser softens both alike. Two views can agree and both be wrong
    (a lamp that swings out and back, a shadow that passes between them), so the views alone cannot tell."""
    size = max(big[0] // a.probe, 64), max(big[1] // a.probe, 36)
    points = len(film.poses[film.frames[0]][0]) * 3 if film.table else 0
    n = min(len(film.frames), 60)
    V, G = E.allot(n, points, size), E.allot(n, points, (E.W, E.H))       # small light; geometry at full size, to see what is hidden
    slot, out, log, seconds = {}, {}, [], []
    grid = -(-(E.W // 4) // 8), -(-(E.H // 4) // 8)
    cell = lambda x: np.sqrt(np.clip(x[..., :3] * gain, 0, 1))

    def look(f):
        clock("frame_set", film.seek, f)
        if film.table:
            E.pose(film.poses[f][0])
        t = time.perf_counter()
        x = C.probe(clock, size)
        seconds.append(round(time.perf_counter() - t, 3))
        return x

    def keep(f, x, boxes=None):
        k = slot[f] = len(slot)
        if film.table:
            E.pose(film.poses[f][0])
        if boxes is None:
            E.record(V, k, film.cams[f], x)
        else:                                                  # the big view will know these parts only, so the small one may not know more
            z = size[0] / big[0], size[1] / big[1]
            cut = [(int(b[0] * z[0]), int(b[1] * z[1]), int(np.ceil(b[2] * z[0])), int(np.ceil(b[3] * z[1]))) for b in boxes]
            E.patch(V, k, film.cams[f], [(b[0], b[1], x[b[1]:b[3], b[0]:b[2]]) for b in cut], soft=3)
        E.record(G, k, film.cams[f])

    for f in pick:
        keep(f, look(f))
        out[f] = None                                          # the whole picture
    todo = [(p, q, p, q) for p, q in zip(pick, pick[1:])]
    limit = a.gap if film.table or film.lit else len(film.frames)
    while todo and len(slot) < n:
        p, q, lo, hi = todo.pop(0)
        if hi - lo < 2:
            continue
        m = (lo + hi) // 2
        real = look(m)
        near = [slot[p], slot[q]]
        guess = E.guess(V, film.cams[m], list(slot), m).numpy()
        known = np.where(guess[..., 3:] > 0, guess[..., :3], real[..., :3])
        off = np.abs(cell(tile_mean(known, grid)) - cell(tile_mean(real[..., :3], grid))).max(-1)
        hidden = tile_mean(E.need(G, film.cams[m], *near, gain)[..., 2:3], grid)[..., 0]
        need = (off > a.wrong) | (hidden > .06)
        boxes, _ = rectangles(need, big, a)
        weight = np.where(need, np.maximum(off / a.wrong, 2. * (hidden > .06)) ** 2, 0) / need.size * (hi - lo) / 2        # squared error, times the frames it lasts
        inside = lambda b: weight[b[1] * grid[1] // big[1]:-(-b[3] * grid[1] // big[1]), b[0] * grid[0] // big[0]:-(-b[2] * grid[0] // big[0])].sum()
        boxes = [b for b in boxes if inside(b) > a.worth * price({0: [b]}, big, a)]
        cost = price({0: boxes}, big, a)
        log.append((p, m, q, dict(off=round(float(off.mean()), 4), hidden=round(float(hidden.mean()), 4), tiles=round(float(need.mean()), 3), boxes=len(boxes), price=round(cost, 2))))
        print(f"framethrift V2: plan {log[-1]}", flush=True)
        if boxes:
            out[m] = None if cost > a.whole else boxes
            keep(m, real, out[m])
            todo += [(p, m, lo, m), (m, q, m, hi)]
        elif hi - lo > limit:                                  # fine here; look on both sides of it
            todo += [(p, q, lo, m), (p, q, m, hi)]
    return out, log, seconds


def plan_whole(E, C, clock, film, a, pick, big, gain, lamps):
    """Which frames to path trace whole, found with small renders: two neighbours that disagree about the light get one between.
    An estimate, to choose the method: small pictures disagree a little more (.002 to .0035 where big ones say .0004 to .0007)."""
    size = max(big[0] // a.probe, 64), max(big[1] // a.probe, 36)
    n = min(len(film.frames), len(pick) * 3 + 2)
    V = E.allot(n, len(film.poses[film.frames[0]][0]) * 3 if film.table else 0, size)
    slot, log, seconds = {}, [], []

    def keep(f):
        clock("frame_set", film.seek, f)
        t = time.perf_counter()
        x = C.probe(clock, size)
        seconds.append(round(time.perf_counter() - t, 3))
        if film.table:
            E.pose(film.poses[f][0])
        E.record(V, slot.setdefault(f, len(slot)), film.cams[f], x)
        return x

    for f in pick:
        keep(f)
    # flashes: render the frame small and see whether the views would have got it right
    grid, forced = (-(-(E.W // 4) // 8), -(-(E.H // 4) // 8)), []
    cell = lambda x: np.sqrt(np.clip(x[..., :3] * gain, 0, 1))
    todo, tries = list(zip(pick, pick[1:])), 0
    while todo and len(slot) < n and tries < 16:
        p, q = todo.pop(0)
        m = film.flashes(p, q)
        if m is None:
            continue
        tries += 1
        if film.table:
            E.pose(film.poses[m][0])
        guess = E.guess(V, film.cams[m], list(slot), m).numpy()
        x = keep(m)
        known = np.where(guess[..., 3:] > 0, guess[..., :3], x[..., :3])
        off = float(np.abs(cell(tile_mean(known, grid)) - cell(tile_mean(x[..., :3], grid))).max(-1).mean())
        log.append((p, m, q, dict(flash=round(off, 4))))
        print(f"framethrift V2: plan {log[-1]}", flush=True)
        if off > a.flash:
            forced.append(m)
            todo += [(p, m), (m, q)]
        else:
            del slot[m]                                        # the last one written: its place is free again
    pick = sorted(slot)
    todo = list(zip(pick, pick[1:]))
    while todo and len(slot) < n:
        found = []
        for p, q in todo:
            if q - p > 1:
                m = min((f for f in film.frames if p < f < q), key=lambda f: abs(2 * f - p - q), default=None)
                if m is None:
                    continue
                if film.table:
                    E.pose(film.poses[m][0])
                x = E.need(V, film.cams[m], slot[p], slot[q], gain)
                whole = dict(differ=round(float(x[..., 0].sum() / max(x[..., 1].sum(), 1)), 5), both=round(float(x[..., 1].mean()), 4), none=round(float(x[..., 2].mean()), 4))
                log.append((p, m, q, whole))
                found.append((whole["differ"], p, m, q))
                print(f"framethrift V2: plan {log[-1]}", flush=True)
        todo = []
        for e, p, m, q in sorted(found, reverse=True):
            if e > 2 * a.differ and len(slot) < n:
                keep(m)
                todo += [(p, m), (m, q)]
    # how long the lens rays take at full size: they do not depend on how fine the views are
    lens, order = [], list(slot)
    for f in [film.frames[len(film.frames) // 2]] + film.frames[1::max(len(film.frames) // 4, 1)][:3]:
        if film.table:
            E.pose(film.poses[f][0])
        engine.wp.synchronize()
        t = time.perf_counter()
        E.frame(V, film.cams[f], order, f, a.first, a.most, a.limit, shutter=film.open.get(f), many=a.many)
        E.shown().copy()
        lens.append(time.perf_counter() - t)
    a.lens = float(np.mean(lens[1:]))                          # the first one may compile or upload
    return {f: None for f in sorted(slot)}, log, seconds, forced


def samples_for(work, big, a, C, clock, F, film):
    """Samples a frame of plain Cycles that take as long as V2 will, from this shot's own timings on this machine."""
    if not hasattr(C, "timing"):                               # once per film
        t = []
        clock("frame_set", film.seek, F[len(F) // 2])
        for n in (1, 1, 9):
            q = time.perf_counter(); C.plain(clock, n); t.append(time.perf_counter() - q)
        each = max((t[2] - t[1]) / 8, 1e-6)
        C.timing = max(t[1] - each, 0), each
    fixed, each = C.timing
    view = fixed * a.scale ** 2 + (a.samples or a.full_samples) * each       # a view has as many rays as a frame with full_samples
    rim = film.rim(big[0], 1.)
    view *= (big[0] + 2 * rim) * (big[1] + 2 * rim) / (big[0] * big[1])
    return (price(work, big, a) * view / len(F) + a.lens - fixed) / each


def tile_mean(x, grid):
    """Mean over grid = columns, rows; cells of unequal size are fine."""
    h, w, n = x.shape
    ys, xs = np.arange(grid[1] + 1) * h // grid[1], np.arange(grid[0] + 1) * w // grid[0]
    t = np.zeros((h + 1, w + 1, n))
    t[1:, 1:] = x.astype(np.float64).cumsum(0).cumsum(1)
    q = t[ys][:, xs]
    return (q[1:, 1:] - q[:-1, 1:] - q[1:, :-1] + q[:-1, :-1]) / (np.diff(ys)[:, None, None] * np.diff(xs)[None, :, None])


def price(work, big, a):
    """Of a plan, in whole views."""
    return sum(1 + a.call if b is None else sum(a.call + (x1 - x0) * (y1 - y0) / (big[0] * big[1]) for x0, y0, x1, y1 in b) for b in work.values())


class Cycles:
    def __init__(self, S, size, samples):
        self.S, self.tmp, self.kept, self.raw, self.noisy = S, tempfile.mkdtemp(prefix="ft2-"), [], None, False
        r = S.render
        self.own = [(o, k, getattr(o, k)) for o, k in ((r, "use_motion_blur"), (r, "resolution_x"), (r, "resolution_y"), (r, "resolution_percentage"), (S.camera.data.dof, "use_dof"), (S.cycles, "filter_width"), (S.cycles, "samples"))]
        self.lens = S.camera.data.dof.use_dof
        r.use_persistent_data, r.use_motion_blur, r.use_border = True, False, False
        r.resolution_x, r.resolution_y, r.resolution_percentage = *size, 100
        S.camera.data.dof.use_dof = False
        # a view is filtered again when frames are made from it, and its edges must not bleed into the surfaces
        S.cycles.filter_width = min(S.cycles.filter_width, 1.)
        if samples:
            S.cycles.samples = samples
        ft.denoise_on_gpu(S)

    def table(self, n=96, lo=2. ** -10, hi=64.):
        """The view transform as a table, by sending a chart through Blender once."""
        self.expo = self.S.view_settings.exposure              # frames with another exposure are scaled to this one first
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

    def sharp(self):
        """Back from the settings of the file to those of the views."""
        for o, k, v in self.kept:
            setattr(o, k, v)
        self.kept = []

    def path_trace(self, clock, box=None, lens=False, plain=False, rim=0, raw=False):
        """box: x0, y0, x1, y1 in pixels from the top left; only that part is rendered. rim: that many pixels more on every side.
        raw: self.raw gets the picture before the denoiser, albedo and normal."""
        if not plain:
            self.sharp()
        r = self.S.render
        if rim:
            d, W, H = self.S.camera.data, r.resolution_x, r.resolution_y
            tall = d.sensor_fit == "VERTICAL" or d.sensor_fit == "AUTO" and H > W
            k, part = (H + 2 * rim) / H if tall else (W + 2 * rim) / W, "sensor_height" if d.sensor_fit == "VERTICAL" else "sensor_width"
            was = [(d, part, getattr(d, part)), (d, "shift_x", d.shift_x), (d, "shift_y", d.shift_y), (r, "resolution_x", W), (r, "resolution_y", H)]
            for (o, name, _), v in zip(was, (was[0][2] * k, d.shift_x / k, d.shift_y / k, W + 2 * rim, H + 2 * rim)):
                setattr(o, name, v)
            try:
                return self.path_trace(clock, box, lens, plain, raw=raw)
            finally:
                for o, name, v in was:
                    setattr(o, name, v)
        r.use_border = r.use_crop_to_border = box is not None
        if box:
            W, H = r.resolution_x, r.resolution_y
            r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = box[0] / W, box[2] / W, 1 - box[3] / H, 1 - box[1] / H
        p = os.path.join(self.tmp, "v.exr")
        s = self.S.render.image_settings
        if raw and hasattr(s, "media_type"):
            s.media_type = "MULTI_LAYER_IMAGE"
        s.file_format, s.color_mode, s.color_depth, s.exr_codec = "OPEN_EXR_MULTILAYER" if raw else "OPEN_EXR", "RGBA", "16", "NONE"
        self.S.render.filepath = p
        self.S.camera.data.dof.use_dof = lens
        layer = bpy.context.view_layer if bpy.context.scene == self.S else self.S.view_layers[0]
        stored = layer.cycles.denoising_store_passes
        if stored != raw:                                      # any change, and Cycles reads the scene again
            layer.cycles.denoising_store_passes = raw
        try:
            clock("cycles", bpy.ops.render.render, write_still=True, scene=self.S.name)
        finally:
            if stored != raw and not self.noisy:
                layer.cycles.denoising_store_passes = stored
            if raw and hasattr(s, "media_type"):
                s.media_type = "IMAGE"
        if raw:
            x, *self.raw = clock("read EXR", share.read, p, "Combined", "Noisy Image" if self.S.cycles.use_denoising else "Combined", "Denoising Albedo", "Denoising Normal")
            return x
        return clock("read EXR", self.read, p)

    def parted(self, clock, strands, part, clouds, rim, clean=True):
        """The scene without its strands ("bare"), the strands alone ("hair"), or only the glowing clouds in front of everything ("cloud").
        What is left out still casts its shadow and still blocks the view."""
        only = part != "bare"
        self.sharp()
        r, was = self.S.render, []

        def put(o, k, v):
            if getattr(o, k) != v:
                was.append((o, k, getattr(o, k)))
                setattr(o, k, v)
        for o in self.S.objects:
            if o.name_full in strands:
                put(o, "visible_camera", o.visible_camera and part == "hair")
            elif o.name_full in clouds:
                put(o, "visible_camera", o.visible_camera and part != "hair")
            elif only and o.type in ("MESH", "CURVE", "CURVES", "SURFACE", "FONT", "META", "VOLUME"):
                put(o, "is_holdout", True)
        if only:
            put(r, "film_transparent", True)
            put(self.S.cycles, "use_denoising", part == "hair" and clean and self.S.cycles.use_denoising)
            if part == "cloud":
                put(self.S.cycles, "samples", 4)
        try:
            return self.path_trace(clock, rim=rim)
        finally:
            for o, k, v in reversed(was):
                setattr(o, k, v)

    def plain(self, clock, samples, box=None):
        """The frame as the file asks for it, with fewer samples, or a box of it."""
        if not self.kept:                                      # stays that way until the next view: every change makes Cycles read the scene again
            self.kept = [(o, k, getattr(o, k)) for o, k, _ in self.own]
            for o, k, v in self.own:
                setattr(o, k, v)
        self.S.cycles.samples = samples
        return self.path_trace(clock, box, self.lens, plain=True)

    def few(self, clock, samples, seed):
        """The frame as the file asks for it, lens and all, but with few samples: the denoised picture, and before that, albedo and normal, half floats."""
        c = self.S.cycles
        if not self.noisy:                                     # once: these settings stay until the shot is done
            self.noisy, c.use_animated_seed = True, False
            for o, k, v in self.own:
                setattr(o, k, v)
            c.use_adaptive_sampling = False
        c.seed, c.samples = seed, samples
        return self.path_trace(clock, None, self.lens, plain=True, raw=True), self.raw

    def probe(self, clock, size):
        """The whole frame, small."""
        self.sharp()
        r = self.S.render
        was = r.resolution_x, r.resolution_y
        r.resolution_x, r.resolution_y = size
        x = self.path_trace(clock)
        r.resolution_x, r.resolution_y = was
        return x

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
                f, x, *more = j
                if more and more[0]:
                    exr.write(os.path.join(self.a.exr, f"{f:04d}.exr"), more[0])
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


def parts(F, plan):
    """Runs of frames that may share light: a cut, a material that changes or an object that appears ends one."""
    cuts = {q["ilk"] for q in plan.get("parcalar", ())} | {f for k in ("malzeme", "kopus") for v in plan.get(k, {}).values() for f in v}
    out = [[]]
    for f in F:
        if f in cuts and out[-1]:
            out.append([])
        out[-1].append(f)
    return out


class Lamps:
    """Lamps that stay where they are and only change power or colour: L(t) = L_off + ratio(t) * (L_on - L_off), linear light."""

    def __init__(self, S, plan):
        self.groups = plan.get("isik_gruplari", [])
        self.first = plan.get("ilk", 0)
        self.steady = [n for g in self.groups for n in g["isiklar"]]
        self.data = []
        for g in self.groups:
            for n in g["isiklar"]:                             # rendering reads the keyframes again, so they have to go
                ob = S.objects[n]
                ob.data = ob.data.copy()
                ob.data.animation_data_clear()
                self.data.append((g, ob.data, g["ref"][n]))

    def set(self, on):
        for g, d, ref in self.data:
            p = max(ref)
            d.color, d.energy = [x / p for x in ref], p / 2 ** getattr(d, "exposure", 0.) if g is on else 0.

    def ratios(self, f):
        return [g["oran"][f - self.first] for g in self.groups]


def fill_holes(E, C, clock, film, a, f, tile=32):
    """Where whole patches of a frame are unknown, plain Cycles renders a box around them. Thin rims are left to the mended colour.
    Returns the share of the frame that was rendered."""
    x = E.out.numpy()
    hole = x[..., 3] <= 2e-6
    H, W = hole.shape
    grid = np.add.reduceat(np.add.reduceat(hole.astype(np.int32), np.arange(0, H, tile), 0), np.arange(0, W, tile), 1)
    if not (grid > 24).any():
        return 0.
    near = np.pad(grid > 24, 1)                                # a patch goes on into the tiles beside it
    near = np.logical_or.reduce([near[1 + j:near.shape[0] - 1 + j, 1 + i:near.shape[1] - 1 + i] for j in (-1, 0, 1) for i in (-1, 0, 1)]) & (grid > 0)
    boxes, _ = rectangles(near, (W, H), a)
    soft = hole.astype(np.float32)                             # fades out over a few pixels
    for ax in (0, 1):
        soft = np.maximum.reduce([np.roll(soft, k, ax) * (1 - abs(k) / 5) for k in range(-4, 5)])
    clock("frame_set", film.seek, f)
    x, area = x.copy(), 0
    for b in boxes:
        q = C.plain(clock, a.full_samples, b)
        part = np.s_[b[1]:b[1] + q.shape[0], b[0]:b[0] + q.shape[1]]
        w = soft[part][..., None]
        x[part][..., :3] = x[part][..., :3] * (1 - w) + q[..., :3] * w
        area += q.shape[0] * q.shape[1]
    E.show(x)
    return area / (W * H)


def passes(E, film, f):
    """The frame as Blender's multilayer files have it: linear light and, if the world has it, mist."""
    x, name = E.out.numpy(), film.S.view_layers[0].name + "."
    q = {name + "Combined." + k: x[..., i] for i, k in enumerate("RGB")} | {name + "Combined.A": np.ones(x.shape[:2], np.float32)}
    w = film.S.world
    if w and getattr(E, "P", None) is not None:
        m = w.mist_settings
        q[name + "Mist.Z"] = E.mist(film.cams[f], m.start, m.depth, m.falloff)
    return q


def walking(film):
    """Lamps that only move, as those that go with a character do: frame -> where they are on average. None if light changes in another way, too."""
    q = [film.state.get(n, {}) for n in film.lit]
    if not q or not all(n in film.S.objects for n in film.lit) or any(len(v) < len(film.all) or len({x[4:] for x in v.values()}) > 1 for v in q):
        return None
    return {f: np.mean([[row[3] for row in v[f][:3]] for v in q], 0) for f in film.all}


def restless(film, E, thin=None, lamps=None, pose=.05):
    """What changes in the picture: turns(p, q), for a thinned out grid of the pixels of frame p, says how far each one's surface has turned at frame q, in
    radians, and how many of the other pixels show what stands still. Only surfaces in the picture count, each by its size there. Two surfaces the lens
    mixes in a pixel count as turned when they have moved against each other, see k_gather."""
    thin = thin or max(1, E.W // 240)
    F, W, H, moves = film.all, E.W // thin, E.H // thin, bool(film.table)
    V, seen = E.allot(1, 0, size=(W, H)), []
    eyes = np.array([film.cams[f]["eye"] for f in F], float)
    walks = np.ptp(eyes, axis=0).max() > 1e-4 * E.size * 33
    for f in F:
        if moves:
            E.pose(film.poses[f][0])
        t, x = E.glimpse(V, 0, film.cams[f])
        other, mix = (q.numpy() for q in E.mixed(V, 0))
        x = np.where(t[..., None] < 0, film.cams[f]["eye"] + x * 1e6, x)
        mixed = mix[..., 0] > 0
        at = np.nonzero(mixed | (t % 2 == 1) | (walks & (t >= 0)))
        o = other[at]
        o = np.where(mixed[at][:, None], o, np.stack(at, 1))
        o = o[:, 0], o[:, 1]
        seen.append((t[at], x[at], t[o], x[o], mix[at][:, 1] * thin, W * H - len(at[0])))
    use, at = np.unique(np.concatenate([q[q % 2 == 1] // 2 for v in seen for q in (v[0], v[2])])), []
    for f in F if len(use) else ():
        t = film.poses[f][0][use]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        at.append(((n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)).astype(np.float32), t.mean(1), film.poses[f][0][::97, 0].copy()))

    def pixel(f, x):
        c = film.cams[f]
        x = x - np.asarray(c["eye"])
        z, r, u = np.maximum(x @ np.asarray(c["forward"]), 1e-5), np.asarray(c["right"]), np.asarray(c["up"])
        return np.stack([x @ r / (r @ r) / z * E.W / 2, -(x @ u) / (u @ u) / z * E.H / 2], 1)

    def ready(p):
        """What turns(p, q) needs of frame p whatever q is: worked out once."""
        t, x, t2, x2, blur, rest = seen[p]
        go, m = np.nonzero(t % 2 == 1)[0], np.nonzero(blur > 0)[0]
        k = np.searchsorted(use, t[go] // 2) if len(use) else go
        two = []
        for t, x in ((t[m], x[m]), (t2[m], x2[m])):
            g = np.nonzero(t % 2 == 1)[0]
            i = np.searchsorted(use, t[g] // 2) if len(use) else g
            two.append((x, g, i, at[p][1][i] if len(g) else None, pixel(F[p], x)))
        return len(seen[p][0]), seen[p][1] if walks else None, seen[p][0] >= 0, rest, go, k, at[p][0][k] if len(go) else None, m, two, .15 * blur[m] + .5
    known, moved = {}, {}

    def shift(p, q):                                           # as in gathered(); the same both ways
        if (p, q) not in moved:
            d = at[p][2] - at[q][2]
            moved[p, q] = moved[q, p] = min(float(np.median(np.linalg.norm(d - x, axis=1))) for x in ([0.] if not lamps else [0., lamps[F[p]] - lamps[F[q]]])) / (E.size * 33)
        return moved[p, q]

    def turns(p, q):
        if p not in known:
            known[p] = ready(p)
        n, x, there, rest, go, k, normal, m, two, wide = known[p]
        out = np.zeros(n)
        if len(use):
            out[go] = np.arccos(np.clip(np.abs((normal * at[q][0][k]).sum(1)), 0, 1)) + shift(p, q)
        if x is not None and p != q:
            y = x.copy()
            if len(go):
                y[go] += at[q][1][k] - at[p][1][k]
            u, v = x - eyes[p], y - eyes[q]
            out += there * np.arccos(np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-20), -1, 1))
        if len(m) and p != q:
            step = []
            for x, g, i, was, here in two:
                if len(g):
                    x = x.copy()
                    x[g] += at[q][1][i] - was
                step.append(pixel(F[q], x) - here)
            out[m] = np.hypot(out[m], np.linalg.norm(step[0] - step[1], axis=1) / wide * pose)
        return out, rest
    return turns


def drawn_frames(F, turns, a, target):
    """Which frames Cycles renders for gather(), and with how many samples: rarely where nobody moves, every one where somebody turns.
    turns: see restless(), None if nothing moves. target: samples every frame of the film should have, its own and those lent to it."""
    quick, dark = {}, {}                                       # what is asked again and again for the same two frames

    def fast(p, q):                                            # what nineteen of twenty pixels stay below
        if not turns:
            return 0.
        if (p, q) not in quick:
            t, rest = turns(p, q)
            quick[p, q] = float(np.percentile(np.concatenate([t, np.zeros(rest)]), 95))
        return quick[p, q]

    def need(p):                                               # the noise left is the mean over the pixels: one that gets no help needs all its samples itself
        near = [q for q in i if abs(p - q) <= a.reach]
        if not turns:
            return 1 / len(near)
        got, rest = 0., 0
        for q in near:
            t, rest = turns(p, q)
            got = got + 1 / (1 + (t / a.pose) ** 2 if a.pose > 0 else np.ones_like(t))
        return float((np.sum(1 / got) if len(t) else 0) + rest / len(near)) / (len(t) + rest)

    def lost(p, i):                                            # share of the picture nobody can lend samples to: a blink is small, but looked at
        bits = None
        for q in i:
            if abs(p - q) <= a.reach:
                if (p, q) not in dark:
                    t, rest = turns(p, q)
                    dark[p, q] = np.packbits(t > a.blink), len(t) + rest      # a bit per pixel: q cannot help it
                now, size = dark[p, q]
                bits = now if bits is None else bits & now
        return float(np.unpackbits(bits).sum()) / size

    def walk(every):
        i = [0]
        while i[-1] < len(F) - 1:
            j = i[-1] + 1
            while j < len(F) - 1 and j - i[-1] < every and fast(i[-1], j + 1) <= a.pose / 2:
                j += 1
            i.append(j)
        if turns and a.blink > 0:
            i = sorted({*i, *(q for p in range(len(F)) if p not in i and lost(p, i) >= 2e-4 for q in (p - 1, p, p + 1) if 0 <= q < len(F))})      # with the frames around it: half a pupil must not lend to a whole one
        return i

    i, every = walk(a.every), a.every
    while every > 2 and len(i) > 1.5 * len(F) / a.every:       # long steps leave more places nobody can help, and those cost more frames than were saved
        every = every // 2
        i = min(i, walk(every), key=len)
    return {F[p]: int(np.clip(np.ceil(target * need(p)), 2, target)) for p in i}


def gather(a, clock, film, E, C, out):
    """No views: Cycles renders some frames as the file asks for them, lens and all, with few samples and no denoiser. Every frame of the film is then put
    together from the raw samples of the rendered frames up to a.reach away, found by triangle and place on it, and denoised once.
    For shots where a frame costs much before its first sample. The light has to stay the same: a frame does not ask others across a change."""
    S, F = film.S, film.all
    clock("read scene", film.more)
    clock("BVH", E.still, *film.still)
    clock("BVH", E.moving, *(film.spread if film.table else film.gather(None, None)))
    lamps = walking(film)
    lit, target = [] if lamps else sorted(film.lit), a.samples or a.full_samples
    count = {} if lit else clock("motion", lambda: drawn_frames(F, restless(film, E, lamps=lamps, pose=a.pose or .05) if film.table or C.lens else None, a, target))
    busy = len(count) > .67 * len(F)                           # too much moves to leave frames out. On open water lending was 3.4 dB worse than plain Cycles in the same time
    alone = bool(lit) or busy
    if alone:
        count = dict.fromkeys(F, a.full_samples)
    drawn, reach = sorted(count), 0 if alone else a.reach
    places = max(sum(f - reach <= g <= f + reach for g in drawn) for f in F) + 1
    V = E.allot(1 if alone else places + 1, len(film.poses[F[0]][0]) * 3 if film.table else 0)
    clean = clock("share: start denoiser", share.Denoiser, E.d.is_cuda)
    print(f"framethrift V2: gather, {len(drawn)} of {len(F)} frames rendered, {sum(count.values()) / len(F):.1f} samples per frame of the film, gathered to about {target} ({clean.kind}): {count}" + (f"; no gathering, {'too much moves' if busy else f'these change: {lit}'}" if alone else ""), flush=True)
    held, raw, t_frames, each, helped, todo = {}, {}, [], [], [], list(drawn)
    for f in F:
        t = time.perf_counter()
        if alone:                                              # the frame as the file asks for it, nothing else
            todo = []
            clock("frame_set", film.seek, f)
            q = time.perf_counter()
            E.show(C.plain(clock, count[f]))
            each.append(round(time.perf_counter() - q, 3))
            helped.append(count[f])
            if a.exr and film.table:
                clock("refit", E.pose, film.poses[f][0])
        while todo and todo[0] <= f + reach:
            g = todo.pop(0)
            clock("frame_set", film.seek, g)
            q = time.perf_counter()
            light, x = C.few(clock, count[g], g * 7919 % 2 ** 31)
            each.append(round(time.perf_counter() - q, 3))
            k = drawn.index(g) % places
            held = {h: j for h, j in held.items() if j != k} | {g: k}
            raw[k] = [clock("upload", E.upload, q) for q in (x[0], np.clip(x[1], 0, 1), x[2])]
            if film.table:
                clock("refit", E.pose, film.poses[g][0])
            clock("store view", E.record, V, k, film.cams[g], light)
            raw[k].append(clock("gather", E.mixed, V, k)[1])
        if not alone:
            if film.table:
                clock("refit", E.pose, film.poses[f][0])
            E.record(V, places, film.cams[f])
            p, q = max(g for g in drawn if g <= f), min(g for g in drawn if g >= f)
            expect = [(held[f], 1.)] if p == q else [(held[p], q - f), (held[q], f - p)]
            x, many = clock("gather", E.gathered, V, places, {k: count[g] for g, k in sorted(held.items()) if abs(g - f) <= reach}, raw, a.pose, a.trust, expect, {k: lamps[f] - lamps[g] for g, k in held.items()} if lamps else {})
            helped.append(round(many, 2))
            E.show(clock("denoise", clean, *x))
        E.doubt = 0
        if a.exr:
            E.depths(V, film.cams[f])
        y = clock("view transform and copy", lambda: E.shown(2. ** (film.expo[f] - C.expo)).copy())
        t_frames.append(time.perf_counter() - t)
        clock("wait for the encoder", out.q.put, (f, y, clock("linear passes", passes, E, film, f) if a.exr else None))
    clean.close()
    C.noisy = False
    return dict(range=[F[0], F[-1]], method="gather", same=None, views=drawn, rim=0, checks=[], probes=[], unseen=0., share={}, doubt=[0.] * len(F), view_seconds=each, moving=len(film.table), lit=lit, rays=[(0, 0)] * len(F),
                t=t_frames, moments=[1] * len(F), helped=helped)


def shot(a, clock, film, E, C, big, out, lamps):
    S, F = film.S, film.all
    if a.method == "gather":
        return gather(a, clock, film, E, C, out)
    film.steady = {S.objects[n].data.name_full for n in lamps.steady} | set(lamps.steady) | film.lamp_data(lamps.steady)
    film.lit -= film.steady

    def trees():
        clock("BVH", E.still, *film.still)
        clock("BVH", E.moving, *(film.spread if film.table else film.gather(None, None)))
    if lamps.groups or a.partial:
        clock("read scene", film.more)
    trees()
    pick, left = clock("choose views", choose, E, film, a)
    print(f"framethrift V2: frames {F[0]} to {F[-1]}, {film.tris} triangles, {len(film.ids)} objects, {len(film.table)} moving, lights or materials that change: {sorted(film.lit) or 'none'}, "
          f"lamp groups {len(lamps.groups)}; starting with views {pick}, {100 * left:.2f}% of the picture seen by none", flush=True)
    planned, gain, log, probes = not lamps.groups, 2. ** max(film.expo.values()), [], []
    if planned:
        work, log, probes, *forced = clock("plan", *((plan, E, C, clock, film, a, pick, big, gain) if a.partial else (plan_whole, E, C, clock, film, a, pick, big, gain, lamps)))
        pick = sorted(set(pick).union(*forced))
        # what V2 is going to cost, as samples per frame of a plain render that takes as long
        same = price(work, big, a) * (a.samples or a.full_samples) / len(F) if a.partial else samples_for(work, big, a, C, clock, F, film)
        print(f"framethrift V2: {len(work)} views for {len(F)} frames, the price of {price(work, big, a):.1f} whole ones or of {same:.0f} samples in every frame", flush=True)
        if a.method == "cycles" or a.method == "auto" and same > a.turn:
            n = max(1, round(same * 1.25))                     # measured on nine shots: what V2 really took was about a quarter more
            print(f"framethrift V2: plain Cycles is the better use of that time, {n} samples a frame", flush=True)
            t_frames = []
            for f in F:
                t = time.perf_counter()
                clock("frame_set", film.seek, f)
                E.show(clock("plain", C.plain, clock, n))
                out.q.put((f, clock("view transform and copy", lambda: E.shown(2. ** (S.view_settings.exposure - C.expo)).copy())))
                t_frames.append(time.perf_counter() - t)
            return dict(range=[F[0], F[-1]], method="cycles", same=round(same, 1), views=[], rim=0, share={}, checks=log, probes=probes, unseen=left, doubt=[0], view_seconds=[], moving=len(film.table), lit=sorted(film.lit), rays=[(0, 0)] * len(F), t=t_frames, moments=[1])
    if clock("read scene", film.more):
        trees()
        for p, q in zip(pick, pick[1:]):                       # a flash in a frame that had not been read
            f = film.flashes(p, q, .3)
            if f is not None and len(pick) < 60:
                pick = sorted({*pick, f})
    rim = 0 if a.partial else film.rim(E.W, a.scale)
    strands = {k[0] for k in film.hair if film.first.table.get(k)}
    apart = a.apart and bool(strands) and not lamps.groups and not a.partial
    V = E.allot(len(work) if a.partial and planned else min(len(pick) * 3 + 4, len(F)), len(film.poses[F[0]][0]) * 3 if film.table else 0, (big[0] + 2 * rim, big[1] + 2 * rim), len(lamps.groups), apart)
    each, slot, share_of, raws = [], {}, {}, {}
    together = a.share and not (lamps.groups or apart or a.partial)

    def light(f, g, box=None):
        """g: -1 with the changing lamps off, otherwise that group alone added."""
        lamps.set(lamps.groups[g] if not isinstance(g, str) and g >= 0 else None)
        kept = a.views and os.path.join(a.views, f"{f:04d}-{clock('fingerprint', fingerprint, S, film, f, g, box)}.npy")
        if kept and os.path.exists(kept) and (not together or os.path.exists(kept[:-4] + "-raw.npy")):
            each.append(0.)
            clock["views reused"] = clock.get("views reused", 0) + 1
            if together:
                raws[f] = list(np.load(kept[:-4] + "-raw.npy"))
            return np.load(kept)
        t = time.perf_counter()
        rgb = C.parted(clock, strands, g, film.glow, rim) if g in ("bare", "hair", "cloud") else C.path_trace(clock, box, rim=rim, raw=together)
        each.append(round(time.perf_counter() - t, 3))
        if together:
            raws[f] = C.raw
        if kept:
            os.makedirs(a.views, exist_ok=True)
            np.save(kept, rgb.astype(np.float16))
            if together:
                np.save(kept[:-4] + "-raw.npy", np.stack(raws[f]))
        return rgb

    def view(f, boxes=None):
        k = slot[f] = len(slot)
        clock("frame_set", film.seek, f)                       # sets the camera anew, so the rim has to come after it
        if together:                                           # with the same noise in every view there would be nothing to gain
            S.cycles.use_animated_seed, S.cycles.seed = False, f * 7919 % 2 ** 31
        if boxes is None:
            base = light(f, "bare" if apart else -1)
            hair = light(f, "hair") if apart else None
            if apart and film.glow:                            # steam in front of the strands
                x = light(f, "cloud")
                hair = np.concatenate([hair[..., :3] * (1 - x[..., 3:]) + x[..., :3] * hair[..., 3:], hair[..., 3:]], -1)
        else:
            pieces = [(b[0], b[1], light(f, -1, b)) for b in boxes]
        if film.table:
            E.pose(film.poses[f][0])
        if boxes is None:
            share_of[f] = 1.
            clock("store view", E.record, V, k, film.wide(f, big, rim), base, [light(f, g).astype(np.float32) - base for g in range(len(lamps.groups))], hair)
        else:
            share_of[f] = round(sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes) / (big[0] * big[1]), 3)
            clock("store view", E.patch, V, k, film.cams[f], pieces)

    checks = list(log) if a.partial else []
    if planned and a.partial:
        for m, boxes in work.items():
            view(m, boxes)
    else:
        for f in pick:
            view(f)
        todo = list(zip(pick, pick[1:]))
        differ = a.differ * (2 if together else 1)             # each view has noise of its own then, part of which passes for a change of light
        while todo and len(slot) < V.obj.shape[0]:             # two neighbours that disagree about the light get one in between
            found = []
            for p_, q_ in todo:
                if q_ - p_ > 1:
                    m = (p_ + q_) // 2
                    if film.table:
                        E.pose(film.poses[m][0])
                    E.lamps(V, lamps.ratios(m), [slot[p_], slot[q_]])
                    q = clock("compare views", E.need, V, film.cams[m], slot[p_], slot[q_], gain)
                    whole = dict(differ=round(float(q[..., 0].sum() / max(q[..., 1].sum(), 1)), 5), both=round(float(q[..., 1].mean()), 4), none=round(float(q[..., 2].mean()), 4))
                    checks.append((p_, m, q_, whole))
                    found.append((whole["differ"], p_, m, q_))
            todo = []
            for e, p_, m, q_ in sorted(found, reverse=True):
                if e > differ and len(slot) < V.obj.shape[0]:
                    view(m)
                    todo += [(p_, m), (m, q_)]
    pick = sorted(slot)
    if together and len(pick) > 1:
        try:
            clean = clock("share: start denoiser", share.Denoiser, E.d.is_cuda)
        except OSError as e:
            print(f"framethrift V2: views do not share, {e}", flush=True)
            clean = None
        if clean:
            order, new, had = list(slot), {}, []
            for f in pick:
                if film.table:
                    clock("refit", E.pose, film.poses[f][0])
                i = pick.index(f)
                near = [slot[g] for g in pick[max(i - E.sides, 0):i] + pick[i + 1:i + 1 + E.sides]]
                x, n = clock("share: gather", E.shared, V, slot[f], near, [raws[g] for g in order])
                had.append(round(n, 2))
                new[f] = clock("share: denoise", clean, *x)
            for f in pick:                                     # only now: until here every view was compared with what it knew alone
                engine.wp.copy(V.rgb[slot[f]], engine.wp.array(new[f], dtype=engine.wp.vec3, device=E.d))
            clean.close()
            print(f"framethrift V2: {len(pick)} views share their samples, each now has {np.mean(had):.2f} times its own ({clean.kind})", flush=True)
        raws.clear()
    engine.wp.synchronize()
    rays, t_frames, moments, doubt, filled = [], [], [], [], []
    for f in F:
        t = time.perf_counter()
        if film.table:
            clock("refit", E.pose, film.poses[f][0])
        draw = lambda: (clock("lamps", E.lamps, V, lamps.ratios(f), range(len(slot))), clock("frame", E.frame, V, film.cams[f], list(slot), f, a.first, a.most, a.limit, shutter=film.open.get(f), many=a.many))[1]
        rays.append(draw())
        if E.doubt > a.hole * E.W * E.H and f not in slot:     # no view saw this: never leave a hole
            print(f"framethrift V2: {100 * E.doubt / (E.W * E.H):.1f}% of frame {f} seen by no view, one more view", flush=True)
            if len(slot) < V.obj.shape[0]:
                view(f)
                rays[-1] = draw()
            else:
                clock("frame_set", film.seek, f)
                E.show(clock("plain", C.plain, clock, a.full_samples))
                E.doubt = 0
        if E.doubt > 30 and not film.open:
            filled.append(clock("fill holes", fill_holes, E, C, clock, film, a, f))
        doubt.append(round(E.doubt / (E.W * E.H), 6))
        moments.append(E.moments if film.open else 1)
        x = clock("view transform and copy", lambda: E.shown(2. ** (film.expo[f] - C.expo)).copy())
        t_frames.append(time.perf_counter() - t)
        clock("wait for the encoder", out.q.put, (f, x, clock("linear passes", passes, E, film, f) if a.exr else None))
    pick = sorted(slot)
    if filled:
        print(f"framethrift V2: holes in {sum(q > 0 for q in filled)} frames filled by plain Cycles, {100 * sum(filled) / len(F):.2f}% of all pixels", flush=True)
    return dict(range=[F[0], F[-1]], method="v2", same=round(same, 1) if planned else None, views=pick, rim=rim, checks=checks, probes=probes, unseen=left, share={f: share_of[f] for f in pick}, doubt=doubt, view_seconds=each, moving=len(film.table), lit=sorted(film.lit), rays=rays, t=t_frames, moments=moments)


def main(argv=None, seek=None):
    """seek(frame): sets the scene up for a frame, for animation driven by a script instead of keyframes"""
    p = argparse.ArgumentParser(prog="framethrift V2")
    p.add_argument("--out", help="folder for raw frames (.npy, 8 bit), for measuring")
    p.add_argument("--exr", help="folder for linear frames with a mist pass, OpenEXR as Blender names it")
    p.add_argument("--video"); p.add_argument("--nvenc", action="store_true")
    p.add_argument("--start", type=int); p.add_argument("--end", type=int)
    p.add_argument("--samples", type=int, help="samples of the path traced views, default as in the file")
    p.add_argument("--scale", type=float, default=1.5, help="size of the views relative to the output; the samples are lowered to match")
    p.add_argument("--gap", type=int, default=12, help="longest distance between views where something moves; with --partial only what moves is rendered again")
    p.add_argument("--partial", action=argparse.BooleanOptionalAction, default=False, help="experiment, no gain so far: views between the first ones render only what changed")
    p.add_argument("--wrong", type=float, default=.02, help="partial views: distance from the check render above which a tile is rendered again; about .01 is noise")
    p.add_argument("--method", choices=("auto", "v2", "cycles", "gather"), default="auto", help="auto: per shot, plain Cycles where V2 would have to path trace too much; gather: no views, see gather()")
    p.add_argument("--every", type=int, default=4, help="gather: at least one frame in so many is rendered. --samples is then what a frame has in the end, most of it lent by others")
    p.add_argument("--reach", type=int, default=8, help="gather: how many frames before and after a frame lend it their samples")
    p.add_argument("--pose", type=float, default=.05, help="gather: radians by which a surface may have turned until its samples count half; 0: no limit")
    p.add_argument("--blink", type=float, default=.3, help="gather: a frame is rendered when some small part of it has turned by more than this, in radians, since every frame that lends; 0: off")
    p.add_argument("--trust", type=float, default=.5, help="gather: difference of the light above which samples count less than half; 0: no limit")
    p.add_argument("--turn", type=float, default=10., help="auto: price of V2, in samples per frame, above which plain Cycles wins")
    p.add_argument("--worth", type=float, default=1., help="partial views: how much error a box has to take away for its price; lower is better and slower")
    p.add_argument("--flash", type=float, default=.01, help="a frame whose light jumps gets a view when the picture would be this wrong without")
    p.add_argument("--hole", type=float, default=.003, help="share of a frame seen by no view that makes that frame a view")
    p.add_argument("--probe", type=int, default=6, help="partial views: how much smaller than a view the check render is")
    p.add_argument("--call", type=float, default=.08, help="partial views: fixed price of one more call of Cycles, in full views")
    p.add_argument("--whole", type=float, default=.7, help="partial views: price above which the whole view is rendered")
    p.add_argument("--differ", type=float, default=.002, help="disagreement of neighbouring views above which another is made between them")
    p.add_argument("--gain", type=float, default=.001, help="a view has to add this share of the picture")
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--apart", action=argparse.BooleanOptionalAction, default=False, help="experiment, about .2 dB for a third more path tracing: hair gets a picture of its own in every view, so that it does not mix with what is behind it")
    p.add_argument("--share", action=argparse.BooleanOptionalAction, default=False, help="views average their raw samples where they see the same surface, before the denoiser: for fewer --samples")
    p.add_argument("--first", type=int, default=16); p.add_argument("--most", type=int, default=32)
    p.add_argument("--many", type=int, default=64, help="lens samples a pixel looked up in the frame's own sharp picture; only where that has no answer --first rays go through the scene. 0: all of them do")
    p.add_argument("--limit", type=float, default=.002, help="noise of a pixel above which it gets all lens rays")
    p.add_argument("--views", help="folder that keeps the path traced views, to try other settings without Cycles")
    p.add_argument("--plan", help="what yonlendir.py says about the scene (JSON): lamps that only change power, cuts, changing materials")
    p.add_argument("--report", default="report.json")
    p.add_argument("--cycles-device")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if argv is None else argv)
    if a.exr:
        os.makedirs(a.exr, exist_ok=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    S = bpy.context.scene
    r = S.render
    a.full_samples = S.cycles.samples
    if S.render.engine != "CYCLES" or S.camera.data.type != "PERSP":
        sys.exit("framethrift V2: needs Cycles and a perspective camera")
    W, H = r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100
    F = list(range(S.frame_start if a.start is None else a.start, (S.frame_end if a.end is None else a.end) + 1))
    clock = Clock()
    R = ft.Renderer(S, None)                                   # makes the scene Python reads agree with the one Cycles renders
    shutil.rmtree(R.tmp, ignore_errors=True)
    plan = {}
    if a.plan:
        with open(a.plan, encoding="utf-8") as h:
            plan = json.load(h)
        if any(plan["katman"].values()):
            print("framethrift V2: these need a layer of their own, V2 does not draw them right:", plan["katman"], flush=True)
    E = clock("start engine", engine.Engine, W, H, S.cycles.filter_width)
    blur = r.use_motion_blur
    films = [clock("read scene", Film, S, q, seek) for q in parts(F, plan)]
    r.use_motion_blur = blur
    big = round(W * a.scale), round(H * a.scale)
    C = Cycles(S, big, round((a.samples or S.cycles.samples) / a.scale ** 2))      # sharper views for the same number of rays
    E.table_from(*clock("view transform", C.table))
    out = Writer(a, W, H, r.fps)
    lamps = Lamps(S, plan)
    logs = [shot(a, clock, film, E, C, big, out, lamps) for film in films]
    clock("wait for the encoder", out.close)
    shutil.rmtree(C.tmp, ignore_errors=True)
    total = time.time() - T0
    px = W * H
    t, rays, moments = ([x for q in logs for x in q[k]] for k in ("t", "rays", "moments"))
    rep = dict(frames=len(F), size=[W, H], samples=S.cycles.samples, view_scale=a.scale, device=str(E.d), shots=[{k: q[k] for k in ("range", "method", *(["helped"] if "helped" in q else []), "same", "views", "share", "checks", "probes", "unseen", "rim", "doubt", "view_seconds", "moving", "lit")} for q in logs],
               renders=sum(len(q["view_seconds"]) for q in logs), lamp_groups=len(lamps.groups), seconds={k: round(v, 3) for k, v in clock.items()},
               frame_ms=dict(median=round(1e3 * float(np.median(t)), 2), worst=round(1e3 * max(t), 2)), encoder_busy=round(out.busy, 3), total=round(total, 3),
               per_frame_ms=round(1e3 * total / len(F), 1), hard=round(float(np.mean([q[0] for q in rays])) / px, 4), harder=round(float(np.mean([q[1] for q in rays])) / px, 4),
               rays_per_pixel=round(1 + float(np.mean([q[1] if a.many and not any(q_.open for q_ in films) else q[0] * a.first + q[1] * (a.most - a.first) for q in rays])) / px, 2), moments=[min(moments), max(moments)], triangles=max(q.tris for q in films))
    if E.d.is_cuda:
        rep["vram_used_mb"] = round((E.d.total_memory - E.d.free_memory) / 2 ** 20)
    with open(a.report, "w") as h:
        json.dump(rep, h, indent=1)
    print("framethrift V2:", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
