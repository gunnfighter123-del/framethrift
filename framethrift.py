# SPDX-License-Identifier: GPL-2.0-or-later
"""framethrift: render a Blender/Cycles animation by path tracing only what cannot be reused.

    blender -b scene.blend -P framethrift.py -- --out frames/

For every frame it
  1. finds out which surface point every pixel shows, and where that point was in the neighbouring key frames,
  2. pulls the colour from the two key frames,
  3. checks itself: occlusion test, disagreement between the two key frames, and a small
     low-resolution render of the real frame (the audit) that catches moving shadows, reflections and flashes,
  4. path traces only the cells that failed, through holes in a mask in front of the camera. If too much
     failed, the frame is rendered in full and becomes a new key frame.
Needs nothing but Blender (numpy is bundled).
"""
import argparse, copy, ctypes, importlib.util, json, math, os, platform, shutil, struct, sys, tempfile, time, types, zlib
from concurrent.futures import ThreadPoolExecutor
import bpy
import numpy as np
from mathutils import Vector

VERSION = "1.4.0"
CELL = 8            # what is judged as a whole, pixels
FINE = 4            # granularity of the mask, pixels
PAD = 4                         # extra border path traced around a repair: hides the seam and feeds the denoiser
BLUR = 2            # how far depth of field may smear the edge of the camera mask, pixels
GEOMETRY = {"MESH", "CURVE", "SURFACE", "FONT", "META"}


# ---------------------------------------------------------------- small image helpers

def library(name):
    """A compiled library from native/, or None."""
    if os.environ.get("FRAMETHRIFT_NATIVE") == "0":
        return None
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    cpu = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    try:
        return ctypes.CDLL(os.path.join(here, f"{name}-{system}-{cpu}" + {"windows": ".dll", "macos": ".dylib"}.get(system, ".so")))
    except OSError:
        return None


def load_native():
    """The compiled loops, or None: numpy and Cycles then do the same work, only slower."""
    lib = library("core")
    if lib:
        p, i, n = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        lib.sample.argtypes = [p, i, i, i, p, p, n, p]
        lib.blur.argtypes = [p, i, i, i, i, p]
        try:
            lib.pull.argtypes = [p] * 13 + [i, i, i, i, i, p, p]
            lib.spots.argtypes = [p, n, p, i, i, i, i, p, p, i, p, p, p, p]
            lib.rim.argtypes = [p, n, i] + [p] * 15 + [i, i, i, p, p]
            lib.part.argtypes = [p, n, n, p, i, i, p, p, p, p]
            lib.join.argtypes = [n, n] + [p] * 8
            lib.soup.argtypes = [p, p, n, n, p, p]
            lib.locate.argtypes = [p] * 6 + [i, i, i, p, p, p]
            lib.tone.argtypes = [p, n, i, ctypes.c_float, ctypes.c_float, p]
            lib.outline.argtypes = [p, p, p, i, i, i, i, p]
        except AttributeError:
            return None
        lib.part.restype = lib.join.restype = lib.soup.restype = lib.locate.restype = lib.outline.restype = lib.tone.restype = None
        lib.sample.restype = lib.blur.restype = lib.pull.restype = lib.rim.restype = lib.spots.restype = None
    return lib


NATIVE = load_native()
POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 1))       # the compiled loops and most of numpy run in parallel


def bands(H):
    """The rows of an image in slices, a few for every thread."""
    n = max(1, min(4 * POOL._max_workers, H // 32))
    return [slice(H * k // n, H * (k + 1) // n) for k in range(n)]


VIEW = [1., 1.]      # exposure gain, and the brightest value the view transform still tells apart


def each(fn, H):
    list(POOL.map(fn, bands(H)))


def untone(t):
    """The way back from tone()."""
    return np.where(t > 1, np.exp(2 * np.minimum(t, 9) - 2), np.maximum(t, 0) ** 2).astype(np.float32) / VIEW[0]


def tone(c):
    """Perceptual-ish space in which errors are measured: a square root that turns into a logarithm above white."""
    if NATIVE:
        c = np.ascontiguousarray(c, np.float32)
        out = np.empty((*c.shape[:-1], 3), np.float32)
        NATIVE.tone(c.ctypes.data, out.size // 3, c.shape[-1], VIEW[0], VIEW[1], out.ctypes.data)
        return out
    x = np.clip(c[..., :3] * VIEW[0], 0, VIEW[1])
    return np.where(x > 1, 1 + .5 * np.log(np.maximum(x, 1)), np.sqrt(x)).astype(np.float32)


def peak(x):
    """The brightest of three channels."""
    return np.maximum(np.maximum(x[..., 0], x[..., 1]), x[..., 2])


def distance(M):
    """Row that gives the distance to the camera, times a homogeneous point."""
    if np.abs(M[3, :3]).max() > 1e-9:
        return M[3]
    return (M[2] + np.array([0, 0, 0, 1], M.dtype)) / np.linalg.norm(M[2, :3])       # orthographic: from the near plane


def box_blur(x, r):
    """Separable box blur with edge clamping. x: (H, W) or (H, W, C)."""
    if NATIVE:
        x = np.ascontiguousarray(x, np.float32)
        out = np.empty_like(x)
        NATIVE.blur(x.ctypes.data, x.shape[1], x.shape[0], x.shape[2] if x.ndim > 2 else 1, r, out.ctypes.data)
        return out
    for axis in (0, 1):
        n = x.shape[axis]
        c = np.cumsum(np.concatenate([np.zeros_like(x.take([0], axis)), x], axis), axis, dtype=np.float64)
        hi, lo = np.minimum(np.arange(n) + r + 1, n), np.maximum(np.arange(n) - r, 0)
        shape = [1] * x.ndim
        shape[axis] = n
        x = ((c.take(hi, axis) - c.take(lo, axis)) / (hi - lo).reshape(shape)).astype(np.float32)
    return x


def blurs(jobs, group):
    """Several box blurs at once, as lists of so many results."""
    done = list(POOL.map(lambda q: box_blur(*q), jobs))
    return [done[k:k + group] for k in range(0, len(done), group)]


def sample(img, x, y):
    """Catmull-Rom lookup at pixel coordinates, clamped to the local range so edges do not ring."""
    H, W = img.shape[:2]
    if NATIVE:
        img, x, y = (np.ascontiguousarray(q, np.float32) for q in (img, x, y))
        out = np.empty((len(x), img.shape[2]), np.float32)
        NATIVE.sample(img.ctypes.data, W, H, img.shape[2], x.ctypes.data, y.ctypes.data, len(x), out.ctypes.data)
        return out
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

def smoky(owner):
    """Does this material or world have a volume with structure in it? Even fog has no detail that could be lost."""
    if owner is None or not getattr(owner, "node_tree", None):
        return False
    todo, seen = [k.from_node for n in owner.node_tree.nodes if n.type in ("OUTPUT_MATERIAL", "OUTPUT_WORLD") for k in n.inputs["Volume"].links], set()
    while todo:
        n = todo.pop()
        if n.name in seen:
            continue
        seen.add(n.name)
        if not any(q.type == "SHADER" for q in n.outputs) or n.type == "GROUP":
            return True
        todo += [k.from_node for q in n.inputs for k in q.links]
    return False


def clear(material):
    """Can one look through this material, as through a window? Cards with a drawn outline (hair, lashes, leaves) are
    not meant: what one sees of them moves with the card."""
    def drawn(socket):
        todo, seen = [q.from_node for q in socket.links], set()
        while todo:
            n = todo.pop()
            if n.type.startswith("TEX_") and n.type != "TEX_COORD" or n.type in ("GROUP", "GROUP_INPUT", "ATTRIBUTE", "VERTEX_COLOR"):
                return True
            if n.name not in seen:
                seen.add(n.name)
                todo += [q.from_node for s in n.inputs for q in s.links]
        return False
    nodes = material.node_tree.nodes if material and material.node_tree else ()
    for n in nodes:
        if n.type in ("BSDF_GLASS", "BSDF_REFRACTION"):
            return True
        if n.type == "BSDF_TRANSPARENT" and not any(q.type == "MIX_SHADER" and drawn(q.inputs[0]) for q in nodes):
            return True
        if n.type == "BSDF_PRINCIPLED":
            t, a = n.inputs.get("Transmission Weight") or n.inputs.get("Transmission"), n.inputs["Alpha"]
            if drawn(a) if a.is_linked else a.default_value < 1:
                return not a.is_linked
            if a.is_linked or t and (t.is_linked or t.default_value > 0):
                return True
    return False


class Geometry:
    """World-space triangles of one frame, grouped by object instance."""

    def __init__(self):
        dg = bpy.context.evaluated_depsgraph_get()
        cache, parts, self.table, start = {}, [], {}, 0
        thick, self.smoke = {}, []             # corners of the boxes around smoke
        self.clear = []                        # triangles one may look through, as (start, count)
        for inst in dg.object_instances:
            ob = inst.object
            if ob.name_full not in thick:
                thick[ob.name_full] = ob.type == "VOLUME" or any(m.type == "FLUID" and m.fluid_type == "DOMAIN" and m.domain_settings.domain_type == "GAS" for m in ob.modifiers) \
                    or any(smoky(q.material) for q in ob.material_slots)
            if thick[ob.name_full] and ob.visible_camera and not ob.hide_render:
                self.smoke.append(np.c_[np.array(ob.bound_box), np.ones(8)] @ np.array(inst.matrix_world).T)
            if ob.type not in GEOMETRY or not ob.visible_camera or ob.hide_render:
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
                    cache[src] = co, ix
                ob.to_mesh_clear()
            if cache[src] is None:
                continue
            n = len(cache[src][1]) // 3
            parts.append((*cache[src], np.array(inst.matrix_world, np.float32, order="C"), start, n))      # Blender keeps columns together
            self.table[key] = (start, n)
            if any(clear(q.material) for q in ob.material_slots):
                self.clear.append((start, n))
            start += n
        self.tri = np.empty((start, 3, 3), np.float32)

        def place(job):
            co, ix, m, s, n, a, b = job
            out = self.tri[s:s + n]
            if NATIVE:
                NATIVE.soup(co.ctypes.data, ix.ctypes.data, a, b, m.ctypes.data, out.ctypes.data)
            else:
                out[a:b] = (co.reshape(-1, 3)[ix[a * 3:b * 3]] @ m[:3, :3].T + m[:3, 3]).reshape(-1, 3, 3)
        list(POOL.map(place, [(*q, a, min(a + 200000, q[4])) for q in parts for a in range(0, q[4], 200000)]))

    def remap(self, other):
        """Per triangle of self: index of the same triangle in other, or -1."""
        out = np.full(len(self.tri), -1, np.int64)
        for key, (s, n) in self.table.items():
            o = other.table.get(key)
            if o and o[1] == n:
                out[s:s + n] = np.arange(o[0], o[0] + n)
        return out

    def owner(self):
        if getattr(self, "own", None) is None:
            self.own = np.zeros(len(self.tri), np.int32)
            for i, (s, n) in enumerate(self.table.values()):
                self.own[s:s + n] = i
        return self.own


def specks(R, frames):
    """Objects that are many, small and on the move, such as dust, sparks or snow. Too small for the geometry to help,
    but cheap to render on their own. Returns the objects, none if this scene is not suited to it."""
    size, real, last, moves = {}, {}, {}, {}
    bad = lambda m: smoky(m) or m and m.node_tree and any(q.type in ("BSDF_GLASS", "BSDF_REFRACTION") or q.type == "BSDF_PRINCIPLED" and (q.inputs["Transmission Weight"].is_linked or q.inputs["Transmission Weight"].default_value > 0) for q in m.node_tree.nodes)
    w = R.S.world
    if w and w.node_tree and any(q.type == "OUTPUT_WORLD" and q.inputs["Volume"].is_linked for q in w.node_tree.nodes):
        return []
    for f in frames:
        R.seek(f)
        M, there = R.camera(), {}
        dg, unit = bpy.context.evaluated_depsgraph_get(), np.linalg.norm(M[:2, :3], axis=1) * [R.W / 2, R.H / 2]
        for inst in dg.object_instances:
            ob = inst.object
            if ob.type == "VOLUME" or ob.type in GEOMETRY and ob.is_shadow_catcher:
                return []
            if ob.type not in GEOMETRY or not ob.visible_camera or ob.hide_render or inst.is_instance and not inst.show_self:
                continue
            m, box = np.array(inst.matrix_world), np.array(ob.bound_box)
            mid = m @ [*box.mean(0), 1]
            x, y, _, z = M @ mid
            key = ob.name_full, inst.parent.name_full if inst.is_instance and inst.parent else "", tuple(inst.persistent_id) if inst.is_instance else ()
            there[key] = mid
            real[ob.original] = max(real.get(ob.original, 0), long := np.linalg.norm((box[6] - box[0]) @ m[:3, :3].T))
            if z > 0 and max(abs(x), abs(y)) < 1.1 * z:
                size.setdefault(ob.original, []).append(long * unit.max() / z)
            if key in last:
                moves.setdefault(ob.original, []).append(np.abs(last[key] - mid).max() > 1e-6)
        last = there
    out = [ob for ob, d in size.items() if np.median(d) < .03 * max(R.W, R.H) and np.mean(moves.get(ob, [0])) > .5 and not any(bad(q.material) for q in ob.material_slots)]
    if sum(len(size[ob]) for ob in out) < 20 * len(frames):
        return []
    # those that were outside the picture in all of these frames
    return out + [ob for ob, d in real.items() if ob not in size and d <= max(real[o] for o in out) and np.mean(moves.get(ob, [0])) > .5 and not any(bad(q.material) for q in ob.material_slots)]


def sheet(co, k):
    """Mesh of separate polygons with k corners each."""
    n = co.size // 3
    me = bpy.data.meshes.new("ft")
    me.vertices.add(n)
    me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    me.loops.add(n)
    me.loops.foreach_set("vertex_index", np.arange(n, dtype=np.int32))
    me.polygons.add(n // k)
    me.polygons.foreach_set("loop_start", np.arange(0, n, k, dtype=np.int32))
    me.update(calc_edges=True)
    return me


def strips(on):
    """Cover the set cells with few rectangles: runs in a row, joined with equal runs in the rows below.
    Returns left, top, right and bottom."""
    d = np.diff(np.pad(on, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    (y, x), x2 = np.nonzero(d > 0), np.nonzero(d < 0)[1]
    o = np.lexsort((y, x2, x))
    x, x2, y = x[o], x2[o], y[o]
    new = np.ones(len(x), bool)
    new[1:] = (x[1:] != x[:-1]) | (x2[1:] != x2[:-1]) | (y[1:] != y[:-1] + 1)
    first = np.flatnonzero(new)
    last = np.append(first[1:], len(x)) - 1 if len(x) else first
    return x[first], y[first], x2[first], y[last] + 1


def raster(tri, M, W, H, runs=None, under=None):
    """Triangle and place in it behind every pixel, and the depth. Only the triangles of runs (start, count), if given,
    on top of an earlier result."""
    tri, M = np.ascontiguousarray(tri, np.float32), np.ascontiguousarray(M, np.float32)
    runs = [(0, len(tri))] if runs is None else runs
    step = max(20000, sum(n for _, n in runs) // (4 * POOL._max_workers) + 1)
    jobs = [(a, min(a + step, s + n)) for s, n in runs for a in range(s, s + n, step)]

    def blank():
        return np.full((H, W), np.inf, np.float32), np.full((H, W), -1, np.int64), np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    at = lambda q: [x.ctypes.data for x in q]
    done = tuple(x.copy() for x in under) if under else blank()
    free, mine = [done], [done]

    def work(job):
        try:
            q = free.pop()
        except IndexError:
            q = blank()
            mine.append(q)
        NATIVE.part(tri.ctypes.data, *job, M.ctypes.data, W, H, *at(q))
        free.append(q)
    list(POOL.map(work, jobs))
    for q in mine[1:]:
        each(lambda y: NATIVE.join(y.start * W, y.stop * W, *at(q), *at(done)), H)
    return done


def denoise_on_gpu(S):
    """The same denoiser, but on the CPU it can take longer than all the light transport of a 1080p frame.
    Cycles denoises on the device from the preferences, not on the one from --cycles-device, so that has to be set
    as well. Only for this process: a Blender without a window does not save its preferences."""
    c = S.cycles
    if c.device != "GPU" or not c.use_denoising or c.denoiser != "OPENIMAGEDENOISE" or not hasattr(c, "denoising_use_gpu"):
        return
    c.denoising_use_gpu = True
    if not bpy.app.background:
        return
    kind = next((b for a, b in zip(sys.argv, sys.argv[1:]) if a == "--cycles-device"), "").split("+")[0]
    try:
        p = bpy.context.preferences.addons["cycles"].preferences
        if kind and p.compute_device_type != kind:
            p.compute_device_type = kind
        kind = p.compute_device_type
        p.refresh_devices()
        mine = [d for d in p.devices if d.type == kind]
        if mine and not any(d.use for d in mine):
            for d in mine:
                d.use = True
        print("framethrift: denoising on", ", ".join(d.name for d in mine if d.use) or "the CPU, no GPU is set in the preferences", flush=True)
    except (KeyError, TypeError, AttributeError) as e:
        print("framethrift: could not move denoising to the GPU:", e, flush=True)


def file_format(settings, name):
    if hasattr(settings, "media_type"):                  # Blender 5.0
        settings.media_type = "MULTI_LAYER_IMAGE" if name == "OPEN_EXR_MULTILAYER" else "IMAGE"
    settings.file_format = name


EXR_TYPES = np.dtype("<u4"), np.dtype("<f2"), np.dtype("<f4")


def read_exr(path):
    """{channel: (H, W)} of an uncompressed scan line file as Blender writes it. Blender shows Python only the colour
    of a file with several passes."""
    with open(path, "rb") as f:
        raw = f.read()
    at, head = 8, {}
    if struct.unpack_from("<iI", raw) not in ((20000630, 2), (20000630, 0x402)):
        raise ValueError("not a plain scan line EXR")

    def word(at):
        end = raw.index(b"\0", at)
        return raw[at:end].decode(), end + 1
    while raw[at]:
        name, at = word(at)
        _, at = word(at)
        n, = struct.unpack_from("<i", raw, at)
        head[name] = at + 4
        at += 4 + n
    if raw[head["compression"]] != 0:
        raise ValueError("compressed EXR")
    x0, y0, x1, y1 = struct.unpack_from("<4i", raw, head["dataWindow"])
    W, H, c, line = x1 - x0 + 1, y1 - y0 + 1, head["channels"], []
    while raw[c]:
        name, c = word(c)
        line.append((name, EXR_TYPES[struct.unpack_from("<i", raw, c)[0]], (W,)))
        c += 16
    line = np.dtype([("", "<i4", (2,)), *line])
    rows = np.frombuffer(raw, line, H, struct.unpack_from("<Q", raw, at + 1)[0])
    return {n: rows[n].astype(np.float32) for n in line.names[1:]}


def write_exr(path, planes):
    """{channel: (H, W)} to a half float file with ZIP compression."""
    names = sorted(planes)
    H, W = planes[names[0]].shape
    lines = np.stack([np.clip(planes[n], -65504, 65504).astype("<f2") for n in names], 1)
    box = struct.pack("<4i", 0, 0, W - 1, H - 1)
    chans = b"".join(n.encode() + b"\0" + struct.pack("<4i", 1, 0, 1, 1) for n in names) + b"\0"
    head = struct.pack("<iI", 20000630, 2 | 0x400 * (max(map(len, names)) > 31))
    for name, kind, v in (("channels", "chlist", chans), ("compression", "compression", b"\3"), ("dataWindow", "box2i", box),
                          ("displayWindow", "box2i", box), ("lineOrder", "lineOrder", b"\0"), ("pixelAspectRatio", "float", struct.pack("<f", 1)),
                          ("screenWindowCenter", "v2f", bytes(8)), ("screenWindowWidth", "float", struct.pack("<f", 1)),
                          *[("BlenderMultiChannel", "string", b"Blender V2.55.1 and newer")] * ("R" not in planes)):
        head += name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(v)) + v
    head += b"\0"

    def pack(y):
        raw = np.frombuffer(lines[y:y + 16].tobytes(), np.uint8)
        t = np.concatenate([raw[0::2], raw[1::2]])
        t[1:] = t[1:] - t[:-1] + np.uint8(128)
        z = zlib.compress(t.tobytes(), 4)
        z = z if len(z) < len(raw) else raw.tobytes()
        return struct.pack("<2i", y, len(z)) + z
    parts = list(POOL.map(pack, range(0, H, 16)))
    start = np.cumsum([len(head) + 8 * len(parts), *map(len, parts)])[:-1]
    with open(path, "wb") as f:
        f.write(head + start.astype("<u8").tobytes() + b"".join(parts))


class Renderer:
    def __init__(self, scene, args, seek=None):
        """seek(frame): sets the scene up for a frame, for animation driven by a script instead of keyframes"""
        self.S, self.args, self.hook = scene, args, seek
        self.now, self.seeking = None, 0.
        self.tmp = tempfile.mkdtemp(prefix="framethrift-")
        self.spent = dict(key=0., full=0., repair=0., visibility=0., audit=0., specks=0., total=0.)
        r = scene.render
        r.use_persistent_data = True
        r.use_file_extension = True
        r.use_border = r.use_crop_to_border = False
        self.view = r.image_settings.file_format, r.image_settings.color_depth
        self.exr = getattr(args, "exr", False)
        self.mist = self.exr and bpy.context.view_layer.use_pass_mist        # travels as a fifth channel
        denoise_on_gpu(scene)
        self.W = r.resolution_x * r.resolution_percentage // 100
        self.H = r.resolution_y * r.resolution_percentage // 100
        r.resolution_x, r.resolution_y, r.resolution_percentage = self.W, self.H, 100
        # the viewport depsgraph is what Python can read: make it agree with the render
        for c in bpy.data.collections:
            c.hide_viewport = c.hide_render
        todo = [bpy.context.view_layer.layer_collection]
        while todo:
            c = todo.pop()
            c.hide_viewport = False
            todo += c.children
        for ob in scene.objects:
            if not ob.hide_render:
                ob.hide_viewport = False
                if ob.name in bpy.context.view_layer.objects:
                    ob.hide_set(False)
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
        b = self.black = bpy.data.materials.new("framethrift black")
        b.use_nodes = True
        N = b.node_tree.nodes
        N.clear()
        e, o = N.new("ShaderNodeEmission"), N.new("ShaderNodeOutputMaterial")
        e.inputs["Strength"].default_value = 0
        b.node_tree.links.new(e.outputs[0], o.inputs["Surface"])
        m = self.vmat = bpy.data.materials.new("framethrift id")
        m.use_nodes = True
        N, L = m.node_tree.nodes, m.node_tree.links
        N.clear()
        a, e, o = N.new("ShaderNodeAttribute"), N.new("ShaderNodeEmission"), N.new("ShaderNodeOutputMaterial")
        a.attribute_name = "ft"
        L.new(a.outputs["Vector"], e.inputs["Color"])
        L.new(e.outputs[0], o.inputs["Surface"])

    def seek(self, f):
        if f == self.now:
            return
        t, self.now = time.time(), f
        self.go(f)
        bpy.context.view_layer.update()
        self.exposure()
        self.seeking += time.time() - t

    def exposure(self):
        """Errors count as bright as they will look."""
        v = self.S.view_settings
        VIEW[:] = 2. ** v.exposure, 1. if v.view_transform in ("Standard", "Raw") else 16.

    def go(self, f):
        self.hook(f) if self.hook else self.S.frame_set(f)

    def lens(self):
        """Camera to clip matrix and camera to world matrix (Cycles ignores the scale of a camera) of the current frame."""
        dg = bpy.context.evaluated_depsgraph_get()
        r, cam = self.S.render, self.S.camera.evaluated_get(dg)
        p = cam.calc_matrix_camera(dg, x=self.W, y=self.H, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y)
        return p, cam.matrix_world.normalized()

    def camera(self):
        """World to clip matrix of the current frame."""
        p, c = self.lens()
        return np.array(p @ c.inverted())

    def _run(self, scene, colorspace=None, depth="16"):
        path = os.path.join(self.tmp, "r.exr")
        s = scene.render.image_settings
        if self.mist and scene is self.S:
            file_format(s, "OPEN_EXR_MULTILAYER")
            s.color_mode, s.color_depth, s.exr_codec = "RGBA", depth, "NONE"
            if hasattr(s, "use_exr_interleave"):
                s.use_exr_interleave = True
            scene.render.filepath = path
            bpy.ops.render.render(write_still=True, scene=scene.name)
            planes = read_exr(path)
            os.remove(path)
            layer = bpy.context.view_layer.name + "."
            at = {q: next(v for n, v in planes.items() if n.startswith(layer) and n.endswith(q))
                  for q in (".Combined.R", ".Combined.G", ".Combined.B", ".Combined.A")}
            return np.stack([*at.values(), next(v for n, v in planes.items() if n.startswith(layer + "Mist."))], 2)
        file_format(s, "OPEN_EXR")
        s.color_mode, s.color_depth = "RGBA", depth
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
        if NATIVE:
            return raster(geo.tri, self.camera(), self.W, self.H)[1:]
        n = len(geo.tri)
        me = sheet(geo.tri, 3)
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

    def mask_depth(self):
        """Distance at which a mask blocks camera rays pixel by pixel: as near as depth of field allows."""
        cam = self.S.camera.evaluated_get(bpy.context.evaluated_depsgraph_get())
        cd, near = cam.data, cam.data.clip_start * 1.01
        dof = cd.dof
        if not dof.use_dof:
            return near
        focus = dof.focus_distance
        if dof.focus_object:
            focus = abs((cam.matrix_world.normalized().inverted() @ dof.focus_object.matrix_world.translation).z)
        focus = max(focus, near)
        fov = max(self.W, self.H)
        if cd.type == "ORTHO":
            return max(near, focus * (1 - BLUR * cd.ortho_scale * 2 * dof.aperture_fstop / fov))
        lens = cd.lens * 1e-3 / (2 * dof.aperture_fstop)
        return max(near, 1 / (1 / focus + BLUR / (max(lens, 1e-9) * cd.lens / min(cd.sensor_width, cd.sensor_height) * fov)))

    def defocus(self, w):
        """Radius of the blur by depth of field in pixels, for things at distance w."""
        cam = self.S.camera.evaluated_get(bpy.context.evaluated_depsgraph_get())
        cd = cam.data
        if not cd.dof.use_dof:
            return np.zeros_like(w)
        focus = cd.dof.focus_distance
        if cd.dof.focus_object:
            focus = abs((cam.matrix_world.normalized().inverted() @ cd.dof.focus_object.matrix_world.translation).z)
        big, focus = max(self.W, self.H), max(focus, 1e-6)
        if cd.type == "ORTHO":
            return np.full_like(w, np.inf)
        return cd.lens * 1e-3 / (2 * cd.dof.aperture_fstop) * np.abs(1 / focus - 1 / np.maximum(w, 1e-6)) * cd.lens / min(cd.sensor_width, cd.sensor_height) * big

    layer, specks, others = "all", (), ()

    def show(self, layer):
        """Which part the next renders contain: "all", "ground" (the specks only light and shade it) or "specks" (cut
        out by everything in front of them, transparent elsewhere)."""
        if layer == self.layer:
            return
        S, c = self.S, self.S.cycles
        if not self.others:
            self.others = [ob for ob in bpy.data.objects if ob not in self.specks and not ob.is_holdout]
            self.usual = S.render.film_transparent, c.use_denoising, c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples, c.samples
        self.layer, only = layer, layer == "specks"
        for ob in self.specks:
            ob.visible_camera = layer != "ground"
        for ob in self.others:
            ob.is_holdout = only
        # Empty pixels end early, so that the specks can have more samples in place of denoising, which smears them.
        n = self.usual[-1]
        S.render.film_transparent, c.use_denoising, c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples, c.samples = \
            (True, False, True, .01, 8, max(n, min(4 * n, 1024))) if only else self.usual
        self.now = None

    def place(self, co):
        """World coordinates of the mask to coordinates in its object."""
        return co

    def hang(self, ob):
        """Attach the mask to something."""

    def masked(self, cells):
        """Path trace only the given cells: everything else is covered by a black sheet right in front of the lens,
        which ends a camera ray at its first hit. The sheet is invisible to all other rays. One render call, however
        scattered the cells are."""
        M = self.camera().astype(np.float64)
        cam = self.S.camera.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.normalized()
        z = M @ np.array([*(cam @ Vector((0, 0, -self.mask_depth()))), 1])
        x, y, x2, y2 = strips(~cells)
        x, y = (np.stack(q, 1).ravel() * FINE for q in ((x, x2, x2, x), (y, y, y2, y2)))
        co = np.stack([x / self.W * 2 - 1, 1 - y / self.H * 2, np.full(len(x), z[2] / z[3]), np.ones(len(x))], 1) @ np.linalg.inv(M).T
        me = sheet(self.place(co[:, :3] / co[:, 3:]), 4)
        me.materials.append(self.black)
        ob = bpy.data.objects.new("ftm", me)
        self.hang(ob)
        for k in ("diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
            setattr(ob, "visible_" + k, False)
        self.S.collection.objects.link(ob)
        r = self.S.render
        ys, xs = np.flatnonzero(cells.any(1)), np.flatnonzero(cells.any(0))
        if len(ys):
            r.use_border = True
            r.border_min_x, r.border_max_x = xs[0] * FINE / self.W, min(1, (xs[-1] + 1) * FINE / self.W)
            r.border_min_y, r.border_max_y = max(0, 1 - (ys[-1] + 1) * FINE / self.H), 1 - ys[0] * FINE / self.H
        c = self.S.cycles
        old = c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples
        # Cycles does not start to look before this many samples, so with few samples adaptive sampling never happens
        first = c.adaptive_min_samples or math.ceil(16 / max(c.adaptive_threshold, 1e-4) ** .3)
        if not c.use_adaptive_sampling or first >= c.samples or c.device == "GPU" and cells.mean() < .2:
            # adaptive sampling drops the black pixels after a sample or two; with this threshold the others get all of theirs
            c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples = True, 1e-5, 1
        px = self._run(self.S)
        c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples = old
        r.use_border = False
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
        return px

    def small(self, div):
        r = self.S.render
        r.resolution_x, r.resolution_y = self.W // div, self.H // div
        px = self._run(self.S)
        r.resolution_x, r.resolution_y = self.W, self.H
        return px

    def slope(self, x):
        """How much the colour must change for one step of an 8-bit file, by way of the view transform of the scene."""
        v, z = self.S.view_settings, self.S.display_settings
        now = v.view_transform, v.look, v.exposure, v.gamma, z.display_device, v.use_curve_mapping
        if getattr(self, "curve", (None,))[0] != now:
            path, n = os.path.join(self.tmp, "ramp.png"), 2048
            ramp = np.linspace(-16, 8, n).astype(np.float32)
            im = bpy.data.images.new("ft ramp", n, 1, alpha=True, float_buffer=True)
            px = np.ones((n, 4), np.float32)
            px[:, :3] = 2. ** ramp[:, None]
            im.pixels.foreach_set(px.ravel())
            s = self.S.render.image_settings
            file_format(s, "PNG")
            s.color_mode, s.color_depth = "RGB", "16"
            im.save_render(path, scene=self.S)
            bpy.data.images.remove(im)
            im = bpy.data.images.load(path)
            im.colorspace_settings.name = "Non-Color"
            im.pixels.foreach_get(px := np.empty(n * 4, np.float32))
            bpy.data.images.remove(im)
            os.remove(path)
            rise = np.gradient(box_blur(px.reshape(1, n, 4)[..., 1].copy(), 8)[0], 2. ** ramp)
            self.curve = now, np.where(rise > 1e-4, 1 / 255 / np.maximum(rise, 1e-4), 0).astype(np.float32)
        at = np.log2(np.maximum(x, 2. ** -16)) * (2047 / 24) + 16 * 2047 / 24
        return self.curve[1][np.clip(at, 0, 2047).astype(np.int32)]

    def dither(self, img):
        """Noise of one step, always the same, so that dark gradients do not turn into bands. Blender does this for
        its own renders, but not for pictures saved from Python."""
        k = self.S.render.dither_intensity
        if not k:
            return img
        if not hasattr(self, "noise"):
            self.noise = np.random.default_rng(1).random((self.H, self.W, 3), np.float32) - .5
        img = img.copy()

        def some(y):
            img[y, :, :3] += self.slope(img[y, :, :3]) * self.noise[y] * k * img[y, :, 3:]
        self.slope(img[:1, :1, :3])
        each(some, self.H)
        return img

    def save(self, img, path):
        if self.exr:
            layer = bpy.context.view_layer.name + "."
            planes = {self.mist * (layer + "Combined.") + c: img[..., k] for k, c in enumerate("RGBA")}
            if self.mist:
                planes[layer + "Mist.Z"] = img[..., 4]
            write_exr(path + ".part", planes)
            return os.replace(path + ".part", path)
        img = self.dither(img)
        im = bpy.data.images.new("ft out", self.W, self.H, alpha=True, float_buffer=True)
        im.pixels.foreach_set(img[::-1].astype(np.float32).ravel())
        s = self.S.render.image_settings
        file_format(s, "PNG")
        s.color_mode, s.color_depth = "RGBA" if (self.usual[0] if self.others else self.S.render.film_transparent) else "RGB", "8"
        im.save_render(path + ".part.png", scene=self.S)
        os.replace(path + ".part.png", path)             # an interrupted run never leaves half a frame behind
        bpy.data.images.remove(im)


# ---------------------------------------------------------------- reuse

class Frame:
    """What is known about one frame before any shading."""

    def __init__(self, R, f):
        R.seek(f)
        R.exposure()                           # again, for scripts that bring their own seek
        self.f, self.geo, self.M = f, Geometry(), R.camera()
        self.through = None                    # the same frame without the things one can look through
        if NATIVE:
            solid, s = [], 0
            for a, n in [*self.geo.clear, (len(self.geo.tri), 0)]:
                solid.append((s, a - s))
                s = a + n
            back = raster(self.geo.tri, self.M, R.W, R.H, solid)
            _, self.id, self.u, self.v = raster(self.geo.tri, self.M, R.W, R.H, self.geo.clear, back) if self.geo.clear else back
            self.locate()
            if self.geo.clear:
                behind = back[1] != self.id
                if behind.any():
                    t = self.through = copy.copy(self)
                    _, t.id, t.u, t.v = back
                    t.locate()
                    t.behind = behind
        else:
            self.id, self.u, self.v = R.visibility(self.geo)
            self.locate()
        self.img = self.look = None      # look: the image with the doubt of the audit as an extra channel

    @property
    def bary(self):
        u, v = self.u[self.hit], self.v[self.hit]
        return np.stack([u, v, 1 - u - v], 1)

    def locate(self):
        """Object and distance behind every pixel."""
        self.hit, self.keys = self.id >= 0, list(self.geo.table)
        if NATIVE:
            H, W = self.id.shape
            own, tri, row = self.geo.owner(), np.ascontiguousarray(self.geo.tri, np.float32), np.ascontiguousarray(distance(self.M), np.float32)
            self.obj, self.w, self.nor = np.empty((H, W), np.int32), np.empty((H, W), np.float32), np.empty((H, W, 3), np.float32)
            self.mix = np.empty((H, W), bool)
            each(lambda y: NATIVE.locate(*(q.ctypes.data for q in (self.id, self.u, self.v, own, tri, row)), W, y.start, y.stop,
                                         self.obj.ctypes.data, self.w.ctypes.data, self.nor.ctypes.data), H)
            each(lambda y: NATIVE.outline(self.obj.ctypes.data, self.w.ctypes.data, self.nor.ctypes.data, W, H, y.start, y.stop, self.mix.ctypes.data), H)
            return
        i = self.id[self.hit]
        self.obj = np.full(self.id.shape, -1, np.int32)
        self.obj[self.hit] = self.geo.owner()[i]
        p = np.einsum("nk,nkc->nc", self.bary, self.geo.tri[i])
        self.w = np.full(self.id.shape, np.inf, np.float32)
        row = distance(self.M)
        self.w[self.hit] = p @ row[:3] + row[3]
        # pixels on an outline: two objects mix there, or two layers or sides of one object
        tri = self.geo.tri[i]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.nor = np.zeros((*self.id.shape, 3), np.float32)
        self.nor[self.hit] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-30)
        self.mix = np.zeros(self.id.shape, bool)
        for a, b in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
            with np.errstate(invalid="ignore"):
                edge = (self.obj[a] != self.obj[b]) | (np.abs(self.w[a] - self.w[b]) > .05 * np.abs(self.w[a])) | ((self.nor[a] * self.nor[b]).sum(-1) < .8) & self.hit[a]
            self.mix[a] |= edge
            self.mix[b] |= edge


def links(T, K, M):
    """What the C loops need to find the points of frame T, seen through matrix M, in key frame K."""
    known = [k in K.geo.table and K.geo.table[k][1] == n for k, (_, n) in T.geo.table.items()]
    place = {k: i for i, k in enumerate(K.keys)}
    want = np.array([place[k] if q else -2 for k, q in zip(T.geo.table, known)] + [0], np.int32)
    shift = np.array([K.geo.table[k][0] - s if q else 0 for (k, (s, _)), q in zip(T.geo.table.items(), known)] + [0], np.int64)
    # direction behind a pixel of the background: between two points on its ray, a and b, linear in the pixel position
    inv, ray = np.linalg.inv(M.astype(np.float64)), np.zeros((3, 4))
    if np.abs(M[3, :3]).max() > 1e-9:
        eye = inv @ [0, 0, 1, 0]
        ray[:, :3] = inv[:3][:, [0, 1, 3]] + np.outer(-eye[:3] / eye[3], inv[3, [0, 1, 3]])
    else:
        ray[:, 2] = inv[:3, 2]
    return [np.ascontiguousarray(q, t) for q, t in ((shift, np.int64), (want, np.int32), (K.geo.tri, np.float32), (K.M, np.float64),
                                                    (distance(K.M), np.float64), (ray, np.float64), (K.obj, np.int32), (K.w, np.float32))]


def pull_native(T, K):
    H, W = T.id.shape
    img = np.ascontiguousarray(K.img if K.look is None else K.look, np.float32)
    out, ok = np.empty((H, W, img.shape[2]), np.float32), np.empty((H, W), np.uint8)
    ptr = [np.ascontiguousarray(q, t) for q, t in ((T.id, np.int64), (T.u, np.float32), (T.v, np.float32), (T.obj, np.int32))] + links(T, K, T.M) + [img]
    each(lambda y: NATIVE.pull(*(q.ctypes.data for q in ptr), W, H, img.shape[2], y.start, y.stop, out.ctypes.data, ok.ctypes.data), H)
    return out, ok.astype(bool)


def pull(T, K):
    """Colour of frame T fetched from key frame K. Returns image and mask of trustworthy pixels."""
    H, W = T.id.shape
    if NATIVE:
        return pull_native(T, K)
    idx = T.id[T.hit]
    j = T.geo.remap(K.geo)[idx]
    known = j >= 0
    X = np.einsum("nk,nkc->nc", T.bary, K.geo.tri[np.maximum(j, 0)])
    x, y, w = (np.zeros((H, W), np.float32) for _ in range(3))
    h = X @ K.M[:3, :3].T + K.M[:3, 3]
    hw = X @ K.M[3, :3] + K.M[3, 3]
    safe = np.where(np.abs(hw) < 1e-6, 1e-6, hw)
    row = distance(K.M)
    x[T.hit], y[T.hit], w[T.hit] = h[:, 0] / safe, h[:, 1] / safe, X @ row[:3] + row[3]
    if not T.hit.all():                                  # background is infinitely far: only rotation matters
        yy, xx = np.nonzero(~T.hit)
        ndc = np.stack([(xx + .5) / W * 2 - 1, 1 - (yy + .5) / H * 2], 1)
        inv = np.linalg.inv(T.M)
        a, b = [(lambda q: q[:, :3] / q[:, 3:])(np.c_[ndc, np.full(len(ndc), z), np.ones(len(ndc))] @ inv.T) for z in (-1, .5)]
        d = b - a
        dw = d @ K.M[3, :3]
        dw = np.where(np.abs(dw) < 1e-9, 1e-9, dw)
        x[~T.hit], y[~T.hit], w[~T.hit] = d @ K.M[0, :3] / dw, d @ K.M[1, :3] / dw, dw
        if np.abs(K.M[3, :3]).max() < 1e-9:              # without perspective the sky is one colour
            x[~T.hit], y[~T.hit], w[~T.hit] = ndc[:, 0], ndc[:, 1], 1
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
    return sample(K.img if K.look is None else K.look, x.ravel(), y.ravel()).reshape(H, W, -1), ok


def mend(img, hole, obj):
    """Fill hole pixels from neighbours that show the same object. Changes img and hole."""
    H, W = hole.shape
    y, x = np.nonzero(hole)
    s, n = np.zeros((len(y), img.shape[2]), np.float32), np.zeros(len(y), np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            q = np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)
            ok = ~hole[q] & (obj[q] == obj[y, x])
            s += img[q] * ok[:, None]
            n += ok
    ok = n > 0
    img[y[ok], x[ok]] = s[ok] / n[ok, None]
    hole[y[ok], x[ok]] = False


def spots(kind, width):
    """Places inside a pixel, spread like the pixel filter of Cycles, so that all of them count the same."""
    n, q = 32, np.linspace(-.5, .5, 1001)
    if kind == "BOX":
        g, width = np.ones_like(q), 1.
    elif kind == "GAUSSIAN":
        g, width = np.exp(-18 * q * q), width * 3
    else:
        width *= 2
        a = 2 * np.pi * (q + .5)
        g = .35875 - .48829 * np.cos(a) + .14128 * np.cos(2 * a) - .01168 * np.cos(3 * a)
    c = np.cumsum(g)
    c = (c - c[0]) / (c[-1] - c[0])
    k = np.arange(n)
    return np.stack([np.interp((k + .5) / n, c, q), np.interp((k * .6180339887 + .5) % 1, c, q)], 1) * width


def surfaces(T, keys, px, places):
    """Colour of the pixels px of frame T from the surfaces behind several spots of each, and how many spots were found."""
    H, W = T.id.shape
    C = keys[0][0].layers.shape[2]
    owner, n = np.append(T.geo.owner(), 0).astype(np.int32), len(places)
    rank = np.full(H * W, -1, np.int32)
    rank[px] = np.arange(len(px))
    tri, M, at = (np.ascontiguousarray(x, np.float32) for x in (T.geo.tri, T.M, places))
    z, i, u, v = np.full((len(px), n), np.inf, np.float32), np.full((len(px), n), -1, np.int64), *(np.zeros((len(px), n), np.float32) for _ in range(2))
    each(lambda y: NATIVE.spots(tri.ctypes.data, len(tri), M.ctypes.data, W, H, y.start, y.stop, rank.ctypes.data, at.ctypes.data, n, *(x.ctypes.data for x in (z, i, u, v))), H)

    def spot(k):
        M = T.M.astype(np.float64)
        M[0] -= 2 * places[k][0] / W * M[3]
        M[1] += 2 * places[k][1] / H * M[3]
        color, weight = 0, 0
        for K, w in keys:
            rest = [owner] + links(T, K, M) + [K.nor, np.ascontiguousarray(K.mix, np.uint8), K.layers]
            out, ok = np.empty((len(px), C), np.float32), np.empty(len(px), np.uint8)
            NATIVE.rim(px.ctypes.data, len(px), n, i.ctypes.data + 8 * k, u.ctypes.data + 4 * k, v.ctypes.data + 4 * k, *(x.ctypes.data for x in rest), W, H, C, out.ctypes.data, ok.ctypes.data)
            w = (ok * (w + 1e-6)).astype(np.float32)[:, None]
            color, weight = color + out * w, weight + w
        return color / np.maximum(weight, 1e-9), (weight[:, 0] > 0).astype(np.float32)
    color, found = 0, 0
    for c, some in POOL.map(spot, range(n)):
        color, found = color + c, found + some
    return color / np.maximum(found, 1)[:, None], found / n


def outlines(img, T, A, B, limit, places):
    """Smooth the outlines of objects anew. A pixel on an outline mixes two surfaces, and the mix of a key frame is not
    the mix of this frame. So see which surfaces are behind several spots of the pixel, and average their colours.
    The key frames show where that works: there the right answer is known."""
    C, near = img.shape[2], lambda F: np.flatnonzero(box_blur(F.mix.astype(np.float32), 1) > 0)      # the filter reaches one pixel further
    edge = near(T)
    if T.soft.ravel()[edge].mean() > .5 if len(edge) else True:
        return                                     # mostly out of focus: nothing to gain, and it takes time
    for K in (A, B):
        if getattr(K, "layers", None) is None or K.layers.shape[2] != C + 1:
            look = K.img if K.look is None else K.look
            K.layers = np.ascontiguousarray(np.dstack([look, np.zeros(K.mix.shape)]), np.float32)
            px = near(K)
            off = np.zeros(K.mix.shape, np.float32)
            off.ravel()[px] = 1                    # out of focus: not worth looking at
            px = px[~K.soft.ravel()[px]]
            if len(px):
                c, n = surfaces(K, [(K, 1)], px, places)
                off.ravel()[px] = np.where(n > .7, np.abs(tone(c[:, None, :3]) - tone(look.reshape(-1, C)[px][:, None, :3])).max((1, 2)), 1)
            K.layers[..., C] = spread(off, 2)
    px = edge[~T.soft.ravel()[edge]]
    if len(px):
        t = (T.f - A.f) / (B.f - A.f)
        c, n = surfaces(T, [(A, 1 - t), (B, t)], px, places)
        good = (n > .7) & (c[:, C] < limit * .7)
        img.reshape(-1, C)[px[good]] = c[good, :C]


def lowest(x, r):
    """Smallest value within r pixels, in a square."""
    for axis in (0, 1):
        q, k, n = np.moveaxis(x, axis, 0), 1, 2 * r + 1
        q = np.pad(q, ((r, r), (0, 0)), constant_values=np.inf)
        while 2 * k <= n:
            q, k = np.minimum(q[:-k], q[k:]), 2 * k
        if k < n:
            q = np.minimum(q[:len(q) - n + k], q[n - k:])
        x = np.moveaxis(q, 0, axis)
    return x


def fringe(F, extra, limit=None):
    """Pixels in which two things run into each other: near an outline, as far as the nearer one is out of focus.
    With a limit only where their colours differ by more."""
    w = np.minimum(F.w, 1e9).astype(np.float32)
    reach, wide = getattr(F, "coc", 0) + np.full(w.shape, extra, np.float32), np.zeros(w.shape, np.float32)
    for a, b in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
        edge = (F.obj[a] != F.obj[b]) | (np.abs(w[a] - w[b]) > .05 * np.minimum(w[a], w[b]))
        r = np.where(w[a] < w[b], reach[a], reach[b]) * edge
        for q in (a, b):
            wide[q] = np.maximum(wide[q], r)
    jobs, last = [], 0
    for r in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48):
        some = (wide > last) & ((wide <= r) | (r == 48))
        last = r
        if some.any():
            jobs.append((some, r))
    look = None if limit is None else peak(tone(F.img))

    def grow(q):
        some, r = q
        if look is None:
            return lowest(1 - some.astype(np.float32), r) < .5
        gap = -lowest(-look, r) - lowest(look, r)
        # out of focus a thing is only faint at the far end of its reach, so more contrast is needed there
        return ((lowest(1 - (some & (gap > limit)).astype(np.float32), max(min(2, r), math.ceil(r / 2))) < .5) |
                (lowest(1 - (some & (gap > 2 * limit)).astype(np.float32), r) < .5))
    out = np.zeros(w.shape, bool)
    for z in POOL.map(grow, jobs):
        out |= z
    return out


def unstained(T, K, ok, limit):
    """Without the pixels whose colour in the key frame holds some of a thing that is no longer next to them. The
    blurred edge of a thing would otherwise travel with the wall behind it, as a ghost. Also returns which are stained."""
    if getattr(K, "stain", None) is None:
        K.stain = fringe(K, 2, limit)[..., None].astype(np.float32)
    if getattr(T, "edge", None) is None:
        T.edge = fringe(T, 3)
    img, look = K.img, K.look
    K.img, K.look = K.stain, None
    stain, _ = pull(T, K)
    K.img, K.look = img, look
    stain = stain[..., 0] > .05
    return ok & (T.edge | ~stain), stain


def combine(T, A, B, limit, places=None):
    H, W = T.id.shape
    t = (T.f - A.f) / (B.f - A.f)
    (ca, oa), (cb, ob) = pull(T, A), pull(T, B)
    ra, rb, (oa, sa), (ob, sb) = oa, ob, unstained(T, A, oa, limit), unstained(T, B, ob, limit)
    dirty = (ra | rb) & ~(oa | ob)                 # nothing better there: to be path traced, unless it is only a pixel or two
    oa, ob = oa | ra & dirty, ob | rb & dirty
    lost = None
    if T.through and A.through and B.through:
        # What a window shows moves with the things behind it, what it mirrors does not, and lenses bend everything.
        # Go by the key frames: where they agree better about the things behind, take those.
        for K in (A, B):
            K.through.img, K.through.look = K.img, K.look
        (ca2, oa2), (cb2, ob2) = pull(T.through, A.through), pull(T.through, B.through)
        (oa2, _), (ob2, _) = unstained(T.through, A.through, oa2, limit), unstained(T.through, B.through, ob2, limit)
        apart = lambda a, b: box_blur(peak(np.abs(tone(a) - tone(b))), 2)
        other = T.through.behind & oa2 & ob2 & (~(oa & ob) | (apart(ca2, cb2) < apart(ca, cb)))
        # A highlight on the glass itself looks like disagreement too. Where one would be lost, look again.
        high = lambda x: spread(peak(tone(x)), 3)
        lost = other & (np.maximum(high(ca) - high(ca2), high(cb) - high(cb2)) > limit * 2.4)
        ca, cb = (np.where(other[..., None], x2, x) for x, x2 in ((ca, ca2), (cb, cb2)))
        oa, ob, dirty = oa | other, ob | other, dirty & ~other
    img, hole, both = np.empty_like(ca), ~(oa | ob), oa & ob
    fresh = ~(oa & sa | ob & sb)

    def blend(y):
        a, b = ca[y], cb[y]
        wa = np.where(ob[y], np.where(oa[y], 1 - t, 0), np.where(oa[y], 1, 1 - t)).astype(np.float32)[..., None]
        img[y] = a * wa + b * (1 - wa)
    each(blend, H)
    seen = both.astype(np.float32)
    T.lone = oa ^ ob                                # its lighting is that of one key frame, see settle()
    a, b, d = (np.empty((H, W, 3), np.float32) for _ in range(3))

    def tones(y):
        a[y], b[y] = tone(ca[y]), tone(cb[y])
        d[y] = (a[y] - b[y]) * seen[y][..., None]
    each(tones, H)
    # smooth brightness changes interpolate well and are checked by the audit; detail that moved does not
    (low, share), = blurs([(d, 12), (seen, 12)], 2)
    far = np.empty((H, W), np.float32)

    def differ(y):
        z = slice(max(0, y.start - 1), min(H, y.stop + 1))
        p, q = a[z] - low[z] / np.maximum(share[z], 1e-3)[..., None], b[z]
        far[y] = (np.maximum(beyond(p, q), beyond(q, p)) * seen[z])[y.start - z.start:y.stop - z.start]
    each(differ, H)
    moved = box_blur(far, 1) > limit * .6
    if lost is not None:
        moved |= lost
    # holes too small to be worth a repair take the colour of the same object next to them
    todo = hole.copy()
    for _ in range(2):
        mend(img, todo, T.obj)
    # the other way round: a pixel that something burnt out covers only partly is already white, not the wall's colour
    look = peak(tone(img))
    bright = -lowest(-look, 1)
    dirty |= fresh & T.edge & (bright > .99) & (bright - look > .25)
    # and the wall next to something out of focus holds some of it
    T.img = img
    dirty |= fresh & fringe(T, -.5, limit * 1.5)
    T.img = None
    if NATIVE and places is not None:
        outlines(img, T, A, B, limit, places)
    return img, hole | dirty, moved


def shrink(x, div):
    H, W = x.shape[0] // div * div, x.shape[1] // div * div
    return x[:H, :W].reshape(H // div, div, W // div, div, -1).mean((1, 3))


def size(d):
    return peak(np.abs(d))


def spread(x, r):
    """Largest value within r pixels."""
    for axis in (0, 1):
        q, x = np.moveaxis(x, axis, 0), x.copy()
        out = np.moveaxis(x, axis, 0)
        for k in range(1, min(r, len(q) - 1) + 1):
            np.maximum(out[k:], q[:-k], out=out[k:])
            np.maximum(out[:-k], q[k:], out=out[:-k])
    return x


def beyond(a, b):
    """How far a leaves the range that b covers in the 3x3 pixels around: subpixel shifts of an edge do not count."""
    over = [np.maximum(a[..., c] - spread(b[..., c], 1), -spread(-b[..., c], 1) - a[..., c]) for c in range(3)]
    return np.maximum(np.maximum(over[0], over[1]), np.maximum(over[2], 0))


def cells(mask, share):
    H, W = mask.shape
    h, w = math.ceil(H / CELL), math.ceil(W / CELL)
    m = np.zeros((h * CELL, w * CELL), np.float32)
    m[:H, :W] = mask
    return m.reshape(h, CELL, w, CELL).mean((1, 3)) > share


def clouds(F, W, H):
    """Cells with smoke in front of them. What a pixel shows there is no point on a surface, so nothing can be reused."""
    out = np.zeros((math.ceil(H / CELL), math.ceil(W / CELL)), bool)
    if smoky(bpy.context.scene.world):
        return ~out
    for box in F.geo.smoke:
        q = box @ F.M.T
        if (q[:, 3] < 1e-4).any():
            if (q[:, 3] >= 1e-4).any():        # around the camera or next to it
                out[:] = True
            continue
        x, y = (q[:, 0] / q[:, 3] + 1) * W / 2 / CELL, (1 - q[:, 1] / q[:, 3]) * H / 2 / CELL
        x0, x1, y0, y1 = (int(np.clip(k, 0, 1 << 20)) for k in (x.min() - 1, x.max() + 2, y.min() - 1, y.max() + 2))
        out[y0:y1, x0:x1] = True
    return out


def settle(img, d, obj, lone, k, limit):
    """Where only one key frame saw a surface, its light is that key's, not this frame's. The small render knows this
    frame's light but is noisy, so take the mean of its difference d, in tones, over the same object nearby.
    Changes img and returns the difference that is left."""
    W, (h, w), rad = lone.shape[1], d.shape[:2], max(2, 64 // k)
    at = np.ix_(np.minimum(np.arange(h) * k + k // 2, lone.shape[0] - 1), np.minimum(np.arange(w) * k + k // 2, W - 1))
    o, l, d = obj[at], lone[at], d.copy()
    fine = peak(np.abs(d)) < limit * 2.4                      # an outline or a stray bright sample says nothing about light
    flat = img.reshape(-1, img.shape[2])
    names, count = np.unique(o[l], return_counts=True)
    for name in names[count >= 1024 // k ** 2]:
        own = o == name
        y, x = np.nonzero(own & l)
        z = np.s_[max(0, y.min() - rad):y.max() + rad + 1, max(0, x.min() - rad):x.max() + rad + 1]
        good = (own & l & fine)[z].astype(np.float32)
        n = box_blur(good, rad)
        low = box_blur(d[z] * good[..., None], rad) / np.maximum(n, 1e-6)[..., None]
        # detail that moved, as in a mirror, scatters around its mean, light does not
        power = box_blur((d[z] ** 2).sum(2) * good, rad) / np.maximum(n, 1e-6)
        mean = (low ** 2).sum(2)
        sure = mean / np.maximum(mean + .3 * np.maximum(power - mean, 0), 1e-12)
        low = np.clip(low, -limit * .6, limit * .6) * (np.minimum(n * 4, 1) * sure)[..., None]
        y0, x0 = z[0].start, z[1].start
        big = np.s_[y0 * k:(y0 + len(n)) * k + k, x0 * k:(x0 + n.shape[1]) * k + k]
        py, px = np.nonzero(lone[big] & (obj[big] == name))
        g = sample(low, (px + .5) / k - .5, (py + .5) / k - .5)
        spot = (py + y0 * k) * W + px + x0 * k
        t = tone(flat[spot, :3])
        flat[spot, :3] += untone(t + g) - untone(t)             # tone() clips, the picture must not
        d[z] -= low * (own & l)[z][..., None]
    return d


def judge(d, doubt, limit, enlarge):
    """Cells that the audit finds wrong. d: difference between the small render and the reused image."""
    wide = cells(enlarge(size(box_blur(d, 4))) > limit, .2)     # noise averages out over an area, wrong lighting does not
    # follow a wrong shadow or reflection to where it ends, so that no repair stops halfway through it
    weak = cells(enlarge(size(box_blur(d, 2))) > limit * .6 + doubt * .5, .5)
    for _ in range(8):
        wide |= weak & (spread(wide.astype(np.float32), 1) > 0)
    sharp = enlarge(size(box_blur(d, 1)))
    return wide | cells(sharp > limit + doubt, .2) | cells(sharp > 2 * limit + doubt, .05)        # small but glaring counts too


def opened(bad):
    """Squares of the mask to path trace: the bad cells and their padding."""
    k = CELL // FINE
    return spread(np.kron(bad, np.ones((k, k), np.float32)), math.ceil(PAD / FINE)) > 0


def weight(bad, H, W):
    """1 on bad cells, fading out before the edge of the padding, where the mask may have bled in."""
    m = np.kron(bad, np.ones((CELL, CELL), np.float32))[:H, :W].astype(np.float32)
    r = max(1, PAD // 4)
    return box_blur(spread(m, PAD - BLUR - r - 1 + (PAD < 8)), r)


# ---------------------------------------------------------------- driver

class Plain:
    """A finished frame that nothing else depends on."""


def compositor(S):
    if hasattr(S, "compositor_effects"):                 # Blender 5.3
        return any(e.node_group and getattr(e, "enable_for_render", True) for e in S.compositor_effects)
    if hasattr(S, "compositing_node_group"):             # Blender 5.0
        return S.compositing_node_group
    return S.use_nodes and S.node_tree


def unbaked(S):
    """Objects with a simulation that only gives the right result when it is played from the start."""
    out = []
    if S.rigidbody_world and S.rigidbody_world.enabled and not S.rigidbody_world.point_cache.is_baked:
        out.append("rigid bodies")
    for ob in S.objects:
        if ob.hide_render:
            continue
        for m in ob.modifiers:
            if m.type in ("CLOTH", "SOFT_BODY") and m.show_render and not m.point_cache.is_baked:
                out.append(ob.name)
            if m.type == "FLUID" and m.fluid_type == "DOMAIN" and not (m.domain_settings.cache_type != "REPLAY" and m.domain_settings.has_cache_baked_data):
                out.append(ob.name)
            if m.type == "DYNAMIC_PAINT" and m.canvas_settings and any(
                    q.is_active and q.surface_format == "VERTEX" and not q.point_cache.is_baked for q in m.canvas_settings.canvas_surfaces):
                out.append(ob.name)
        for p in ob.particle_systems:
            if (p.settings.type != "HAIR" or p.use_hair_dynamics) and p.settings.physics_type != "NO" and not p.point_cache.is_baked:
                out.append(ob.name)
    return out


def simulates(S):
    """Does the scene hold a simulation zone of geometry nodes?"""
    seen, todo = set(), [m.node_group for ob in S.objects for m in ob.modifiers if m.type == "NODES" and m.show_render and m.node_group]
    while todo:
        g = todo.pop()
        if g.name_full in seen:
            continue
        seen.add(g.name_full)
        for n in g.nodes:
            if n.bl_idname == "GeometryNodeSimulationOutput":
                return True
            if getattr(n, "node_tree", None):
                todo.append(n.node_tree)
    return False


class Job:
    motion_blur, renderer = False, Renderer
    waiting, t_specks = (), 0.                 # frames without their specks yet, seconds that adding them takes

    def __init__(self, args, seek=None):
        S = bpy.context.scene
        if S.render.engine != "CYCLES":
            sys.exit("framethrift: only Cycles is supported (EEVEE frames are usually too cheap to be worth it)")
        if S.render.use_motion_blur and not self.motion_blur:
            sys.exit("framethrift: motion blur needs motionblur.py next to framethrift.py, and an animation without a seek function")
        if S.render.use_border:
            print("framethrift: the render region is ignored, whole frames are rendered")
        if S.render.use_compositing and compositor(S):
            sys.exit("framethrift: compositor nodes are not supported. Turn off Compositing in the output settings.")
        if S.render.use_sequencer and S.sequence_editor and len(getattr(S.sequence_editor, "strips", None) or getattr(S.sequence_editor, "sequences", ())):
            sys.exit("framethrift: the video sequencer is not supported. Turn off Sequencer in the output settings.")
        if S.render.use_multiview:
            sys.exit("framethrift: stereoscopy is not supported")
        if S.render.use_stamp:
            sys.exit("framethrift: burning metadata into the image is not supported")
        loose = unbaked(S)
        if loose:
            sys.exit("framethrift: bake the simulation first, frames are not rendered in order: " + ", ".join(loose[:5]))
        if S.camera is None:
            sys.exit("framethrift: the scene has no camera")
        if S.camera.type != "CAMERA" or S.camera.data.type not in ("PERSP", "ORTHO"):
            sys.exit("framethrift: only perspective and orthographic cameras are supported")
        self.a, self.R = args, self.renderer(S, args, seek)
        self.start = args.start if args.start is not None else S.frame_start
        self.end = args.end if args.end is not None else S.frame_end
        self.log, self.shaded = [], 0.
        self.full_times, self.rejected, self.rest = [], 0, 0
        os.makedirs(args.out, exist_ok=True)
        self.check_settings()

    def check_settings(self):
        """--resume must not mix frames made with different settings."""
        S, a = self.R.S, self.a
        now = dict(version=VERSION, motion_blur=S.render.use_motion_blur and [S.render.motion_blur_shutter, S.render.motion_blur_position], file=os.path.basename(bpy.data.filepath), size=[self.R.W, self.R.H], samples=S.cycles.samples, seed=S.cycles.seed,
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
        return os.path.join(self.a.out, f"{f:04d}.exr" if self.R.exr else f"{f:04d}.png")

    def exists(self, f):
        return os.path.exists(self.path(f))

    def timed(self, kind, fn, *q):
        t = time.time()
        r = fn(*q)
        self.R.spent[kind] += time.time() - t
        return r

    def out(self, F, how, share):
        if self.R.layer == "ground":
            self.waiting = [*self.waiting, (F.f, F.img, how, share)]
        else:
            self.write(F.f, F.img, how, share)

    def sort_out(self):
        """Look for specks before the first frame."""
        ends = sorted({self.start, (self.start + self.end) // 2, self.end - 1} & set(range(self.start, self.end)))
        self.R.specks = specks(self.R, [q for f in ends for q in (f, f + 1)]) if NATIVE and not self.R.mist else []
        if self.R.specks:
            print("framethrift: rendered on their own because they are many and small:", ", ".join(ob.name for ob in self.R.specks[:3]), "..." * (len(self.R.specks) > 3), flush=True)
            self.R.show("ground")

    def sprinkle(self):
        """Render the specks of the finished frames and lay them over."""
        if not self.waiting:
            return
        self.R.show("specks")
        for f, img, how, share in sorted(self.waiting, key=lambda q: q[0]):
            self.go(f)
            t = time.time()
            top = self.timed("specks", self.R.full)
            took = time.time() - t
            self.t_specks = min(self.t_specks or took, took)
            a = np.clip(top[..., 3:], 0, 1)
            self.write(f, np.maximum(top, 0) + img * (1 - a), how, share)
        self.waiting = ()
        self.R.show("ground")

    def go(self, f):
        self.R.seek(f)

    def write(self, f, img, how, share):
        self.R.save(img, self.path(f))
        self.log.append(dict(frame=f, how=how, shaded=round(share, 4)))
        self.shaded += share
        print(f"framethrift: frame {f} {how}, {100 * share:.1f}% path traced", flush=True)

    def frame(self, f):
        def look():
            F = Frame(self.R, f)
            self.focus(F)
            return F
        return self.timed("visibility", look)

    def focus(self, K):
        """How far every pixel is out of focus."""
        if getattr(K, "soft", None) is None:
            self.R.seek(K.f)
            K.coc = self.R.defocus(K.w).astype(np.float32)
            K.soft = box_blur((K.coc > .5).astype(np.float32), 1) > 0
            if K.through:
                K.through.coc = self.R.defocus(K.through.w).astype(np.float32)

    def key(self, f, F=None, kind="key"):
        F = F or self.frame(f)
        self.R.seek(f)
        t = time.time()
        F.img = self.timed(kind, self.R.full)
        self.full_times.append(time.time() - t)
        self.t_full = min(self.full_times)
        if self.a.audit and self.rest <= 0:
            self.doubt(F)                      # now, while the scene stands at this frame: on a graphics card setting it up again costs more
        self.out(F, "full", 1.)
        return F

    def plain(self, f):
        """A full frame that will not serve as a key frame: no visibility buffer, no audit."""
        F = Plain()
        F.f = f
        now = self.R.layer
        if now != "all":
            self.sprinkle()
            self.R.show("all")
        self.go(f)
        t = time.time()
        F.img = self.timed("full", self.R.full)
        self.full_times.append(time.time() - t)
        self.out(F, "full", 1.)
        self.R.show(now)

    def reject(self):
        """Reuse keeps failing: stop trying for a while, twice as long each time."""
        self.rejected += 1
        if self.rejected >= 2:
            self.rest = min(2 ** self.rejected, 32)

    def measure_overhead(self, F):
        """What a repair costs before the first useful pixel, relative to a full frame."""
        self.R.seek(F.f)
        t = time.time()
        self.timed("repair", self.R.masked, opened(np.zeros((math.ceil(self.R.H / CELL), math.ceil(self.R.W / CELL)), bool)))
        self.overhead = min(.9, (time.time() - t) / self.t_full)

    def combine(self, F, A, B):
        c = self.R.S.cycles
        for K in (A, B, F):
            self.focus(K)
        self.R.seek(F.f)
        return combine(F, A, B, self.a.threshold, spots(c.pixel_filter_type, c.filter_width))

    def attempt(self, F, A, B):
        """Reuse what can be reused. Returns the bad cells and the share of the frame to path trace."""
        a, R = self.a, self.R
        if a.audit:
            self.doubt(A)
            self.doubt(B)
        img, hole, moved = self.timed("visibility", self.combine, F, A, B)
        F.img = img[..., :-1] if a.audit else img
        bad = cells(hole, .04) | cells(moved, .08) | clouds(F, R.W, R.H)
        weak = cells(hole, .01) | cells(moved, .02)
        if a.audit:
            d = self.compare(F)
            if getattr(F, "lone", None) is not None:
                d = self.timed("audit", settle, F.img, d, F.obj, F.lone, a.audit, a.threshold)
            bad |= judge(d, img[..., -1], a.threshold * .6, self.enlarge)
            weak |= judge(d, img[..., -1], a.threshold * .3, self.enlarge)
            weak |= cells(self.enlarge(size(d)) > a.threshold, .1)      # a speck, too small for judge() to tell from noise
        bad |= weak & (spread(bad.astype(np.float32), 1) > 0)          # what is wrong here is often a little wrong next door
        return bad, float(opened(bad).mean())

    def compare(self, F):
        """The reused or key image against a small render of the same frame, both small."""
        self.R.seek(F.f)
        truth = self.timed("audit", self.R.small, self.a.audit)
        mine = shrink(F.img, self.a.audit)
        h, w = min(truth.shape[0], mine.shape[0]), min(truth.shape[1], mine.shape[1])
        return tone(truth[:h, :w]) - tone(mine[:h, :w])

    def enlarge(self, x):
        k, out = self.a.audit, np.zeros((self.R.H, self.R.W), np.float32)
        big = np.kron(x, np.ones((k, k), np.float32))[:self.R.H, :self.R.W]
        out[:big.shape[0], :big.shape[1]] = big
        return out

    def doubt(self, K):
        """How far the audit is off where the answer is known: on a key frame. Noise and denoising make a small
        render differ from a large one, and that is not an error of the reuse. The doubt travels with the pixels."""
        if K.look is None:
            d = np.minimum(spread(size(box_blur(self.compare(K), 1)), 2), self.a.threshold)
            K.look = np.concatenate([K.img, self.enlarge(d)[..., None]], 2)

    def finish(self, F, bad):
        R, share = self.R, 0.
        if bad.any():
            R.seek(F.f)
            todo = opened(bad)
            t = time.time()
            new = self.timed("repair", R.masked, todo)
            # the first repair of a run is slow (shaders, caches), so keep the best estimate seen
            self.overhead = min(self.overhead, max(.02, (time.time() - t) / self.t_full - float(todo.mean())))
            m = weight(bad, R.H, R.W)[..., None]
            F.img = F.img * (1 - m) + new * m
            share = float(todo.mean())
        self.out(F, "reused", share)

    def segment(self, A, B):
        """Fill the frames between two key frames, splitting where reuse does not pay."""
        if B.f - A.f < 2:
            return
        if self.rest > 0:
            for f in range(A.f + 1, B.f):
                self.plain(f)
            self.rest -= B.f - A.f - 1
            return
        if self.a.audit:
            self.doubt(A)
            self.doubt(B)
        mid = (A.f + B.f) // 2
        F, bad, share, pays = self.tried(mid, A, B)
        if share > self.a.split or not pays:
            self.reject()
            self.key(mid, F, "full")
            self.segment(A, F)
            self.segment(F, B)
            return
        self.rejected = 0
        self.finish(F, bad)
        for f in range(A.f + 1, B.f):
            if f != mid:
                F, bad, share, _ = self.tried(f, A, B)
                if share + self.overhead > .9:           # the checking is already paid for, only the repair counts
                    self.key(f, F, "full")
                else:
                    self.finish(F, bad)

    def tried(self, f, A, B):
        """Frame f from the key frames A and B: the frame, its bad cells, their share, and whether all of it is
        cheaper than a full render."""
        t, self.R.seeking = time.time(), 0.
        F = self.frame(f)
        bad, share = self.attempt(F, A, B)
        checking = time.time() - t - self.R.seeking      # a full render has to set the scene up as well
        return F, bad, share, checking + self.t_specks + (share + self.overhead * (share > 0)) * self.t_full < self.t_full

    def loop(self):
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
                self.sprinkle()
            a = b
            if a >= self.end:
                break

    def run(self):
        t0 = time.time()
        if self.R.hook is None and simulates(self.R.S):
            # Blender remembers the frames it has played, after that they can be visited in any order
            print("framethrift: playing the simulation nodes once from the start", flush=True)
            for f in range(min(self.R.S.frame_start, self.start), self.end + 1 + self.motion_blur):
                self.R.S.frame_set(f)
        self.sort_out()
        self.loop()
        self.sprinkle()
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


def main(argv=None, seek=None):
    p = argparse.ArgumentParser(prog="framethrift", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output folder (frames and report.json)")
    p.add_argument("--exr", action="store_true", help="write linear half float EXR instead of PNG, with the mist pass if the view layer has it")
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--stride", type=int, default=12, help="longest distance between key frames (default 12)")
    p.add_argument("--threshold", type=float, default=.05, help="error that triggers a repair; lower is stricter (default 0.05)")
    p.add_argument("--audit", type=int, default=4, help="audit render is 1/N of the resolution; 0 turns it off (default 4)")
    p.add_argument("--split", type=float, default=.5, help="render the middle frame in full when more than this share of it needs path tracing (default 0.5)")
    p.add_argument("--resume", action="store_true", help="continue an interrupted render in the same output folder")
    p.add_argument("--cycles-device", help="handled by Blender itself, e.g. OPTIX, CUDA, HIP, METAL, CPU")
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = p.parse_args(argv)
    if a.stride < 1 or a.audit < 0:
        p.error("--stride must be at least 1 and --audit at least 0")
    a.out = os.path.abspath(a.out)
    job = Job
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "motionblur.py")
    if bpy.context.scene.render.use_motion_blur and not seek and os.path.exists(path):
        spec = importlib.util.spec_from_file_location("framethrift_motionblur", path)
        blur = importlib.util.module_from_spec(spec)
        blur.ft = types.SimpleNamespace(**globals())
        spec.loader.exec_module(blur)
        job = blur.BlurJob
    job(a, seek).run()


if __name__ == "__main__":
    main()
