# SPDX-License-Identifier: GPL-2.0-or-later
"""framethrift V2, the part that runs on the graphics card (NVIDIA Warp: CUDA, or the CPU for development). No Blender here.

Light and visibility are sampled apart. Light comes from a handful of path traced, sharp "views" that stay in GPU memory.
Every output frame only shoots cheap visibility rays: through the lens, over the pixel, and asks for each hit which view
saw that very surface point. Nothing is shaded twice, so depth of field and edges can take many samples.
"""
import os
import numpy as np
import warp as wp

wp.config.quiet = True
wp.config.enable_backward = False              # no gradients: half the code to compile
FAR = 1e7
HAIR = 1 << 20           # objects numbered from here on are made of strands


@wp.struct
class Cam:
    eye: wp.vec3
    right: wp.vec3          # already scaled: direction = forward + sx * right + sy * up, sx and sy in -1..1
    up: wp.vec3
    forward: wp.vec3
    shift: wp.vec2
    lens: wp.float32        # radius of the aperture, scene units
    focus: wp.float32
    coc: wp.float32         # pixels of blur radius for a point at infinity


@wp.struct
class Views:
    rgb: wp.array(dtype=wp.vec3, ndim=3)
    obj: wp.array(dtype=wp.int32, ndim=3)
    z: wp.array(dtype=wp.float32, ndim=3)
    base: wp.array(dtype=wp.vec3, ndim=3)      # light without the lamps that change
    lamp: wp.array(dtype=wp.vec3, ndim=4)      # what each group of them adds: view, group
    fresh: wp.array(dtype=wp.float32, ndim=3)  # 1 path traced for this view, 0 not at all, between them at the rim of a part
    ok: wp.array(dtype=wp.uint8, ndim=3)       # 0 nothing known, 1 next to an edge, 2 clean
    cam: wp.array(dtype=Cam)
    moving: wp.array(dtype=wp.vec3, ndim=2)    # corner points of the moving triangles when the view was made
    hair: wp.array(dtype=wp.vec4, ndim=3)      # strands alone: light times how much of the pixel they cover, and that share
    apart: wp.int32                            # 1: strands are in there, and everything above was made without them


@wp.struct
class Scene:
    still: wp.uint64
    move: wp.uint64
    has_move: wp.int32
    still_obj: wp.array(dtype=wp.int32)
    move_obj: wp.array(dtype=wp.int32)
    move_pts: wp.array(dtype=wp.vec3)


@wp.struct
class Near:
    """The views a frame may ask: those before it, nearest first, then those after it, nearest first."""
    view: wp.array(dtype=wp.int32)
    time: wp.array(dtype=wp.float32)
    n: wp.int32
    before: wp.int32
    now: wp.float32
    pose: wp.float32       # 0: mixed by time; else by how little the surface has turned since, this many radians being as good as none
    away: wp.array(dtype=wp.float32)       # how far people as a whole have moved since each of these views, in radians


@wp.struct
class Hit:
    obj: wp.int32
    tri: wp.int32
    moves: wp.int32
    u: wp.float32
    v: wp.float32
    p: wp.vec3
    n: wp.vec3
    d: wp.vec3


@wp.func
def direction(c: Cam, sx: wp.float32, sy: wp.float32) -> wp.vec3:
    return c.forward + c.right * (sx + c.shift[0]) + c.up * (sy + c.shift[1])


@wp.func
def trace(s: Scene, o: wp.vec3, d: wp.vec3) -> Hit:
    h = Hit()
    h.obj = -1
    h.d = d
    far = FAR
    q = wp.mesh_query_ray(s.still, o, d, far)
    if q.result:
        far = q.t
        h.obj = s.still_obj[q.face]
        h.tri = q.face
        h.u = q.u
        h.v = q.v
        h.n = q.normal
        h.p = o + d * q.t
    if s.has_move == 1:
        m = wp.mesh_query_ray(s.move, o, d, far)
        if m.result:
            h.obj = s.move_obj[m.face]
            h.tri = m.face
            h.moves = 1
            h.u = m.u
            h.v = m.v
            h.n = m.normal
            h.p = o + d * m.t
    return h


@wp.func
def trace_bare(s: Scene, o: wp.vec3, d: wp.vec3) -> Hit:
    """As if there were no strands."""
    h = trace(s, o, d)
    a = o
    for i in range(200):
        if h.obj < HAIR:
            break
        a = h.p + wp.normalize(d) * (1e-5 + 1e-5 * wp.length(h.p - o))
        h = trace(s, a, d)
    return h


@wp.func
def screen(c: Cam, p: wp.vec3) -> wp.vec3:
    """sx, sy, depth of a point (depth: distance along the viewing direction)."""
    q = p - c.eye
    z = wp.dot(q, c.forward)
    if z < 1e-5:
        return wp.vec3(9.0, 9.0, -1.0)
    return wp.vec3(wp.dot(q, c.right) / (wp.dot(c.right, c.right) * z) - c.shift[0], wp.dot(q, c.up) / (wp.dot(c.up, c.up) * z) - c.shift[1], z)


@wp.func
def lookup(V: Views, k: wp.int32, h: Hit, sharp: wp.int32) -> wp.vec4:
    """Radiance of the surface point h in view k; the fourth number is the trust in it."""
    if V.apart == 1 and h.obj >= HAIR:
        return strand(V, k, h)
    c = V.cam[k]
    H = V.rgb.shape[1]
    W = V.rgb.shape[2]
    p = h.p
    n = h.n
    if h.obj < 0:
        p = c.eye + h.d * FAR                                      # the background is infinitely far away
    elif h.moves == 1:                                             # the same spot of the same triangle, back then
        a = V.moving[k, h.tri * 3]
        b = V.moving[k, h.tri * 3 + 1]
        e = V.moving[k, h.tri * 3 + 2]
        p = a * h.u + b * h.v + e * (1.0 - h.u - h.v)
        n = wp.normalize(wp.cross(b - a, e - a))
    s = screen(c, p)
    x = (s[0] * 0.5 + 0.5) * float(W) - 0.5
    y = (0.5 - s[1] * 0.5) * float(H) - 0.5
    if s[2] <= 0.0 or x < -0.5 or y < -0.5 or x > float(W) - 0.5 or y > float(H) - 0.5:
        return wp.vec4(0.0)
    if h.obj >= 0 and wp.dot(n, p - c.eye) * wp.dot(n, n) == 0.0:
        return wp.vec4(0.0)
    x0 = int(wp.floor(x))
    y0 = int(wp.floor(y))
    fresh = V.fresh[k, wp.clamp(int(y + 0.5), 0, H - 1), wp.clamp(int(x + 0.5), 0, W - 1)]
    if fresh <= 0.0:
        return wp.vec4(0.0)
    fx = x - float(x0)
    fy = y - float(y0)
    total = wp.vec3(0.0)
    weight = float(0.0)
    clean = int(0)
    slack = 0.004 * s[2] + 1e-4
    if h.obj >= HAIR:                                              # strands lie loosely over each other
        slack = 0.03 * s[2]
    lo = wp.vec3(1e9)
    hi = wp.vec3(-1e9)
    for j in range(2):
        for i in range(2):
            xi = wp.clamp(x0 + i, 0, W - 1)
            yi = wp.clamp(y0 + j, 0, H - 1)
            if V.ok[k, yi, xi] == wp.uint8(0) or V.fresh[k, yi, xi] <= 0.0 or V.obj[k, yi, xi] != h.obj:
                continue
            if h.obj >= 0:                                         # distance of the seen point from the plane of the surface
                q = c.eye + direction(c, (float(xi) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(yi) + 0.5) / float(H) * 2.0) * V.z[k, yi, xi]
                if wp.abs(wp.dot(q - p, n)) > slack:
                    continue
                if h.obj < HAIR:                                   # what stands in front, on the line of sight, can lie in that plane too
                    lean = wp.max(wp.abs(wp.dot(wp.normalize(n), wp.normalize(p - c.eye))), 0.2)
                    if wp.length(q - p) > 3.0 * s[2] * 2.0 * wp.length(c.right) / (float(W) * lean):
                        continue
            w = (wp.abs(1.0 - float(i) - fx) + 1e-4) * (wp.abs(1.0 - float(j) - fy) + 1e-4)
            if V.ok[k, yi, xi] == wp.uint8(2):
                clean += 1
            g = V.rgb[k, yi, xi]
            total += g * w
            weight += w
            lo = wp.min(lo, g)
            hi = wp.max(hi, g)
    if weight <= 0.0:
        return wp.vec4(0.0)
    r = total / weight
    if sharp == 1 and clean == 4:                                  # Catmull-Rom, kept inside the range of the four neighbours
        wx = wp.vec4(((-0.5 * fx + 1.0) * fx - 0.5) * fx, (1.5 * fx - 2.5) * fx * fx + 1.0, ((-1.5 * fx + 2.0) * fx + 0.5) * fx, (0.5 * fx - 0.5) * fx * fx)
        wy = wp.vec4(((-0.5 * fy + 1.0) * fy - 0.5) * fy, (1.5 * fy - 2.5) * fy * fy + 1.0, ((-1.5 * fy + 2.0) * fy + 0.5) * fy, (0.5 * fy - 0.5) * fy * fy)
        t = wp.vec3(0.0)
        good = int(1)
        for j in range(4):
            for i in range(4):
                xi = wp.clamp(x0 + i - 1, 0, W - 1)
                yi = wp.clamp(y0 + j - 1, 0, H - 1)
                if V.obj[k, yi, xi] != h.obj or V.ok[k, yi, xi] == wp.uint8(0) or V.fresh[k, yi, xi] <= 0.0:
                    good = 0
                t += V.rgb[k, yi, xi] * (wx[i] * wy[j])
        if good == 1:
            r = wp.min(wp.max(t, lo), hi)
    trust = 1.0
    if clean == 0:
        trust = 0.02
    return wp.vec4(r[0], r[1], r[2], trust * fresh)


@wp.func
def strand(V: Views, k: wp.int32, h: Hit) -> wp.vec4:
    """Light of the strands around a point on one, without what shines through between them."""
    c = V.cam[k]
    H = V.hair.shape[1]
    W = V.hair.shape[2]
    p = h.p
    if h.moves == 1:
        p = V.moving[k, h.tri * 3] * h.u + V.moving[k, h.tri * 3 + 1] * h.v + V.moving[k, h.tri * 3 + 2] * (1.0 - h.u - h.v)
    s = screen(c, p)
    x = (s[0] * 0.5 + 0.5) * float(W) - 0.5
    y = (0.5 - s[1] * 0.5) * float(H) - 0.5
    if s[2] <= 0.0 or x < -0.5 or y < -0.5 or x > float(W) - 0.5 or y > float(H) - 0.5:
        return wp.vec4(0.0)
    x0 = int(wp.floor(x))
    y0 = int(wp.floor(y))
    fx = x - float(x0)
    fy = y - float(y0)
    t = wp.vec4(0.0)
    for j in range(2):
        for i in range(2):
            t += V.hair[k, wp.clamp(y0 + j, 0, H - 1), wp.clamp(x0 + i, 0, W - 1)] * ((wp.abs(1.0 - float(i) - fx) + 1e-3) * (wp.abs(1.0 - float(j) - fy) + 1e-3))
    if t[3] < 0.1:                                                 # hardly a strand there: ask further around
        for j in range(-2, 4):
            for i in range(-2, 4):
                t += V.hair[k, wp.clamp(y0 + j, 0, H - 1), wp.clamp(x0 + i, 0, W - 1)] * (0.02 / (1.0 + float((i * 2 - 1) * (i * 2 - 1) + (j * 2 - 1) * (j * 2 - 1))))
    if t[3] < 1e-5:
        return wp.vec4(0.0)
    return wp.vec4(t[0] / t[3], t[1] / t[3], t[2] / t[3], 1.0)


@wp.func
def near(V: Views, k: wp.int32, h: Hit) -> wp.vec4:
    """The closest point of the same object in view k, for a spot it did not quite see: rims of round things, mostly."""
    c = V.cam[k]
    H = V.rgb.shape[1]
    W = V.rgb.shape[2]
    if h.obj < 0 or (V.apart == 1 and h.obj >= HAIR):
        return wp.vec4(0.0)
    p = h.p
    if h.moves == 1:
        p = V.moving[k, h.tri * 3] * h.u + V.moving[k, h.tri * 3 + 1] * h.v + V.moving[k, h.tri * 3 + 2] * (1.0 - h.u - h.v)
    s = screen(c, p)
    if s[2] <= 0.0:
        return wp.vec4(0.0)
    x = int(wp.floor((s[0] * 0.5 + 0.5) * float(W)))
    y = int(wp.floor((0.5 - s[1] * 0.5) * float(H)))
    total = wp.vec4(0.0)
    for j in range(-2, 3):
        for i in range(-2, 3):
            a = y + j
            b = x + i
            if a < 0 or b < 0 or a >= H or b >= W:
                continue
            if V.obj[k, a, b] != h.obj or V.ok[k, a, b] == wp.uint8(0) or V.fresh[k, a, b] <= 0.0 or wp.abs(V.z[k, a, b] - s[2]) > 0.05 * s[2]:
                continue
            q = c.eye + direction(c, (float(b) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(a) + 0.5) / float(H) * 2.0) * V.z[k, a, b]
            if wp.length(q - p) > 12.0 * s[2] * 2.0 * wp.length(c.right) / float(W):       # not the lips for the inside of a mouth
                continue
            w = 1.0 / (1.0 + float(i * i + j * j) * float(i * i + j * j))
            g = V.rgb[k, a, b]
            total += wp.vec4(g[0], g[1], g[2], 1.0) * w
    if total[3] <= 0.0:
        return wp.vec4(0.0)
    return wp.vec4(total[0] / total[3], total[1] / total[3], total[2] / total[3], 1.0)


@wp.struct
class Part:
    rgb: wp.vec3
    w: wp.float32          # how much was found, 0..1
    time: wp.float32


@wp.func
def side(V: Views, o: Near, first: wp.int32, last: wp.int32, h: Hit, sharp: wp.int32) -> Part:
    """Of the views on one side in time the nearest that really rendered this spot; where its part fades out, or it only knows
    the spot from the edge of something, the next one shares."""
    g = wp.vec3(0.0)
    t = float(0.0)
    left = float(1.0)
    edge = int(0)
    close = float(0.0)
    for i in range(first, last):
        q = lookup(V, o.view[i], h, sharp)
        if q[3] > 0.0 and q[3] < 0.1:                              # only known from an edge, as strands always are: of those near in time are the best
            z = wp.abs(o.time[i] - o.now)
            if edge == 0:
                edge = 1
                close = z
            z = (z - close) / 6.0
            q = wp.vec4(q[0], q[1], q[2], q[3] / (1.0 + z * z * z * z))
        if q[3] > 0.0:
            w = left * q[3]
            g += wp.vec3(q[0], q[1], q[2]) * w
            t += o.time[i] * w
            left = left - w
            if left < 0.05:
                break
    r = Part()
    r.w = 1.0 - left
    if r.w > 0.0:
        r.rgb = g / r.w
        r.time = t / r.w
    return r


@wp.func
def alike(V: Views, o: Near, h: Hit, sharp: wp.int32) -> wp.vec4:
    """The light a spot had in all views near this frame, those first in which its surface faced the same way. People move, stop and turn
    back: of two views as far away in time one can be the pose of now and the other nothing like it."""
    g = wp.vec3(0.0)
    s = float(0.0)
    for i in range(o.n):
        k = o.view[i]
        q = lookup(V, k, h, sharp)
        if q[3] <= 0.0:
            continue
        turn = 0.0
        if h.moves == 1:
            a = V.moving[k, h.tri * 3]
            b = V.moving[k, h.tri * 3 + 1]
            e = V.moving[k, h.tri * 3 + 2]
            turn = wp.acos(wp.clamp(wp.abs(wp.dot(wp.normalize(wp.cross(b - a, e - a)), h.n)), 0.0, 1.0)) + o.away[i]
        w = q[3] / ((o.pose + turn) * (o.pose + turn) * wp.sqrt(wp.max(wp.abs(o.time[i] - o.now), 1.0)))
        g += wp.vec3(q[0], q[1], q[2]) * w
        s += w
    if s <= 0.0:
        return wp.vec4(0.0)
    return wp.vec4(g[0] / s, g[1] / s, g[2] / s, 1.0)


@wp.func
def light(V: Views, o: Near, h: Hit, sharp: wp.int32) -> wp.vec4:
    """The light a spot had before and after this frame, mixed by how far away in time each was rendered."""
    if o.pose > 0.0 and h.moves == 1:                              # what stands still keeps its place in time: its light may change
        z = alike(V, o, h, sharp)
        if z[3] > 0.0:
            return z
    a = side(V, o, 0, o.before, h, sharp)
    if a.w > 0.9 and a.time >= o.now - 0.001:                      # this very frame was rendered
        return wp.vec4(a.rgb[0], a.rgb[1], a.rgb[2], 1.0)
    b = side(V, o, o.before, o.n, h, sharp)
    wa = a.w
    wb = b.w
    if a.w > 0.0 and b.w > 0.0:
        x = wp.clamp((o.now - a.time) / wp.max(b.time - a.time, 1e-3), 0.0, 1.0)
        wa = a.w * (1.0 - x)
        wb = b.w * x
    if wa + wb > 0.0:
        c = (a.rgb * wa + b.rgb * wb) / (wa + wb)
        return wp.vec4(c[0], c[1], c[2], 1.0)
    for i in range(o.n):                                           # a ray without an answer would hand its share of the pixel to the other side of the edge
        q = near(V, o.view[i], h)
        if q[3] > 0.0:
            return q
    return wp.vec4(0.0)


@wp.func
def disk(a: wp.float32, b: wp.float32) -> wp.vec2:
    r = wp.sqrt(a)
    return wp.vec2(r * wp.cos(6.2831853 * b), r * wp.sin(6.2831853 * b))


@wp.func
def frac(x: wp.float32) -> wp.float32:
    return x - wp.floor(x)


@wp.func
def tone(c: wp.vec3) -> wp.float32:
    x = wp.max(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2], 0.0)
    return x / (1.0 + x)


@wp.kernel
def k_view(s: Scene, c: Cam, bare: wp.int32, W: wp.int32, H: wp.int32, obj: wp.array(dtype=wp.int32, ndim=2), z: wp.array(dtype=wp.float32, ndim=2)):
    y, x = wp.tid()
    d = direction(c, (float(x) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5) / float(H) * 2.0)
    h = Hit()
    if bare == 1:
        h = trace_bare(s, c.eye, d)
    else:
        h = trace(s, c.eye, d)
    obj[y, x] = h.obj
    z[y, x] = FAR
    if h.obj >= 0:
        z[y, x] = wp.dot(h.p - c.eye, c.forward)


@wp.kernel
def k_clean(obj: wp.array(dtype=wp.int32, ndim=2), z: wp.array(dtype=wp.float32, ndim=2), ok: wp.array(dtype=wp.uint8, ndim=2)):
    y, x = wp.tid()
    H = obj.shape[0]
    W = obj.shape[1]
    r = 2
    for j in range(-1, 2):
        for i in range(-1, 2):
            a = wp.clamp(y + j, 0, H - 1)
            b = wp.clamp(x + i, 0, W - 1)
            if obj[a, b] != obj[y, x]:
                r = 1
    # a step in depth: the second difference is large against the distance (planes have none in 1/z)
    if x > 0 and y > 0 and x < W - 1 and y < H - 1 and r == 2:
        q = 1.0 / z[y, x]
        if wp.abs(1.0 / z[y, x - 1] + 1.0 / z[y, x + 1] - 2.0 * q) > 0.03 * q or wp.abs(1.0 / z[y - 1, x] + 1.0 / z[y + 1, x] - 2.0 * q) > 0.03 * q:
            r = 1
    ok[y, x] = wp.uint8(r)


@wp.func
def strand_point(p: wp.array(dtype=wp.vec3), a: wp.int32, n: wp.int32, t: wp.float32, m: wp.mat44) -> wp.vec3:
    """The place t (0 to 1) on a strand of n points, on the smooth curve through them."""
    at = t * float(n - 1)
    i = wp.min(int(at), wp.max(n - 2, 0))
    u = at - float(i)
    q0 = p[a + wp.clamp(i - 1, 0, n - 1)]
    q1 = p[a + wp.clamp(i, 0, n - 1)]
    q2 = p[a + wp.clamp(i + 1, 0, n - 1)]
    q3 = p[a + wp.clamp(i + 2, 0, n - 1)]
    x = (q1 * 2.0 + (q2 - q0) * u + (q0 * 2.0 - q1 * 5.0 + q2 * 4.0 - q3) * (u * u) + (q1 * 3.0 - q0 - q2 * 3.0 + q3) * (u * u * u)) * 0.5
    return wp.transform_point(m, x)


@wp.kernel
def k_ribbon(p: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.float32), first: wp.array(dtype=wp.int32), step: wp.int32, t: wp.array(dtype=wp.float32), m: wp.mat44, wide: wp.float32, eye: wp.vec3, side: wp.array(dtype=wp.vec3, ndim=3)):
    """The two edges of a ribbon along a strand, facing the camera."""
    c, j = wp.tid()
    a = first[c * step]
    n = first[c * step + 1] - a
    x = strand_point(p, a, n, t[j], m)
    along = strand_point(p, a, n, t[wp.min(j + 1, t.shape[0] - 1)], m) - strand_point(p, a, n, t[wp.max(j - 1, 0)], m)
    at = t[j] * float(n - 1)
    i = wp.min(int(at), wp.max(n - 2, 0))
    u = at - float(i)
    r = (w[a + i] * (1.0 - u) + w[a + wp.min(i + 1, n - 1)] * u) * wide
    s = wp.cross(along, x - eye)
    s = s * (r / wp.max(wp.length(s), 1e-12))
    side[c, j, 0] = x - s
    side[c, j, 1] = x + s


def ribbon(p, w, first, step, t, m, wide, eye):
    """p, w: points and radii of all strands; first: where each strand begins, one more at the end. Every step-th strand, (n, 3, 3)."""
    d, up = wp.get_device(), lambda x, q: wp.array(np.ascontiguousarray(x), dtype=q)
    side = wp.empty((-(-(len(first) - 1) // step), len(t), 2), dtype=wp.vec3, device=d)
    wp.launch(k_ribbon, side.shape[:2], [up(p, wp.vec3), up(w, wp.float32), up(first, wp.int32), step, up(np.float32(t), wp.float32), wp.mat44(*np.float32(m).ravel()), float(wide), wp.vec3(*map(float, eye)), side], device=d)
    e = side.numpy()
    out = np.empty((e.shape[0], e.shape[1] - 1, 6, 3), np.float32)
    for k, (j, q) in enumerate(((0, 0), (0, 1), (1, 1), (0, 0), (1, 1), (1, 0))):
        out[:, :, k] = e[:, j:e.shape[1] - 1 + j, q]
    return out.reshape(-1, 3, 3)


@wp.kernel
def k_spot(s: Scene, V: Views, i: wp.int32, W: wp.int32, H: wp.int32, tri: wp.array(dtype=wp.int32, ndim=2), uv: wp.array(dtype=wp.vec2, ndim=2), nrm: wp.array(dtype=wp.vec3, ndim=2), away: wp.array(dtype=wp.vec3, ndim=2)):
    """What a pixel of a view looks at: twice the triangle, plus one if it moves."""
    y, x = wp.tid()
    c = V.cam[i]
    h = trace(s, c.eye, direction(c, (float(x) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5) / float(H) * 2.0))
    tri[y, x] = h.tri * 2 + h.moves
    uv[y, x] = wp.vec2(h.u, h.v)
    nrm[y, x] = h.n
    away[y, x] = h.d
    if h.obj >= 0:
        away[y, x] = h.p


@wp.kernel
def k_glimpse(s: Scene, c: Cam, W: wp.int32, H: wp.int32, obj: wp.array(dtype=wp.int32, ndim=2), z: wp.array(dtype=wp.float32, ndim=2), tri: wp.array(dtype=wp.int32, ndim=2), away: wp.array(dtype=wp.vec3, ndim=2)):
    """k_view and k_spot with one ray for both."""
    y, x = wp.tid()
    h = trace(s, c.eye, direction(c, (float(x) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5) / float(H) * 2.0))
    obj[y, x] = h.obj
    z[y, x] = FAR
    tri[y, x] = -2
    away[y, x] = h.d
    if h.obj >= 0:
        z[y, x] = wp.dot(h.p - c.eye, c.forward)
        tri[y, x] = h.tri * 2 + h.moves
        away[y, x] = h.p


@wp.func
def half(a: wp.vec3h) -> wp.vec3:
    return wp.vec3(float(a[0]), float(a[1]), float(a[2]))


@wp.kernel
def k_share(V: Views, i: wp.int32, k: wp.int32, still: wp.float32, tri: wp.array(dtype=wp.int32, ndim=2), uv: wp.array(dtype=wp.vec2, ndim=2), nrm: wp.array(dtype=wp.vec3, ndim=2), away: wp.array(dtype=wp.vec3, ndim=2),
            albedo: wp.array(dtype=wp.vec3h, ndim=2), raw2: wp.array(dtype=wp.vec3h, ndim=2), albedo2: wp.array(dtype=wp.vec3h, ndim=2), normal2: wp.array(dtype=wp.vec3h, ndim=2),
            rgb: wp.array(dtype=wp.vec4, ndim=2), alb: wp.array(dtype=wp.vec4, ndim=2), nor: wp.array(dtype=wp.vec4, ndim=2)):
    """Adds to the pixels of view i the raw samples view k has of the same surface points. V.rgb still holds what the denoiser made of each view alone."""
    y, x = wp.tid()
    c = V.cam[k]
    H = V.rgb.shape[1]
    W = V.rgb.shape[2]
    obj = V.obj[i, y, x]
    p = away[y, x]
    n = nrm[y, x]
    turn = float(0.0)
    if obj < 0:
        p = c.eye + p * FAR
    elif tri[y, x] % 2 == 1:
        t = tri[y, x] / 2 * 3
        a = V.moving[k, t]
        b = V.moving[k, t + 1]
        e = V.moving[k, t + 2]
        at = uv[y, x]
        p = a * at[0] + b * at[1] + e * (1.0 - at[0] - at[1])
        m = wp.normalize(wp.cross(b - a, e - a))
        turn = wp.acos(wp.clamp(wp.abs(wp.dot(m, wp.normalize(n))), 0.0, 1.0)) + still
        n = m
    s = screen(c, p)
    if s[2] <= 0.0:
        return
    fx = (s[0] * 0.5 + 0.5) * float(W)
    fy = (0.5 - s[1] * 0.5) * float(H)
    xi = int(wp.floor(fx))
    yi = int(wp.floor(fy))
    if xi < 0 or yi < 0 or xi >= W or yi >= H:
        return
    if V.obj[k, yi, xi] != obj:
        return
    w = float(1.0)
    if V.ok[i, y, x] != wp.uint8(2) or V.ok[k, yi, xi] != wp.uint8(2):     # an edge or strands: only a pixel that falls on the same place
        dx = fx - float(xi) - 0.5
        dy = fy - float(yi) - 0.5
        w = 1.0 - wp.sqrt(dx * dx + dy * dy)
        if w <= 0.0:
            return
    if obj >= 0:                                               # as in lookup()
        slack = 0.004 * s[2] + 1e-4
        if obj >= HAIR:
            slack = 0.03 * s[2]
        q = c.eye + direction(c, (float(xi) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(yi) + 0.5) / float(H) * 2.0) * V.z[k, yi, xi]
        if wp.abs(wp.dot(q - p, n)) > slack:
            return
        if obj < HAIR:
            lean = wp.max(wp.abs(wp.dot(wp.normalize(n), wp.normalize(p - c.eye))), 0.2)
            if wp.length(q - p) > 3.0 * s[2] * 2.0 * wp.length(c.right) / (float(W) * lean):
                return
    a2 = half(albedo2[yi, xi])
    alb[y, x] += wp.vec4(a2[0], a2[1], a2[2], 1.0) * w
    if turn < 0.05:
        n2 = half(normal2[yi, xi])
        nor[y, x] += wp.vec4(n2[0], n2[1], n2[2], 1.0) * w
    a1 = half(albedo[y, x])
    r = wp.vec3((a1[0] + 0.02) / (a2[0] + 0.02), (a1[1] + 0.02) / (a2[1] + 0.02), (a1[2] + 0.02) / (a2[2] + 0.02))
    mean = (r[0] + r[1] + r[2]) / 3.0
    if mean > 1.6 or mean < 0.625:                             # another colour: not the same spot after all
        return
    t1 = V.rgb[i, y, x]
    t2 = wp.cw_mul(V.rgb[k, yi, xi], r)
    l1 = t1[0] * 0.3 + t1[1] * 0.6 + t1[2] * 0.1 + 0.002
    l2 = t2[0] * 0.3 + t2[1] * 0.6 + t2[2] * 0.1 + 0.002
    d = 2.0 * wp.abs(l1 - l2) / (l1 + l2) / 0.3                # the light has changed, or it is a reflection
    w = w / (1.0 + d * d * d * d) / (1.0 + (turn / 0.05) * (turn / 0.05))
    g = wp.cw_mul(half(raw2[yi, xi]), r)
    rgb[y, x] += wp.vec4(g[0], g[1], g[2], 1.0) * w


@wp.func
def same(V: Views, k: wp.int32, c: Cam, y: wp.int32, x: wp.int32, obj: wp.int32, p: wp.vec3, far: wp.float32) -> wp.int32:
    """Whether pixel x, y of picture k looks at that object, and not too far from that point."""
    if V.obj[k, y, x] != obj:
        return 0
    if obj < 0:
        return 1
    q = c.eye + direction(c, (float(x) + 0.5) / float(V.obj.shape[2]) * 2.0 - 1.0, 1.0 - (float(y) + 0.5) / float(V.obj.shape[1]) * 2.0) * V.z[k, y, x]
    if wp.length(q - p) > far:
        return 0
    return 1


@wp.func
def carried(V: Views, k: wp.int32, obj: wp.int32, tri: wp.int32, at: wp.vec2, nrm: wp.vec3, p: wp.vec3) -> wp.vec4:
    """Where in space a surface point was in picture k, and by how much its surface has turned since."""
    if obj < 0:
        q = V.cam[k].eye + p * FAR
        return wp.vec4(q[0], q[1], q[2], 0.0)
    if tri % 2 == 0:
        return wp.vec4(p[0], p[1], p[2], 0.0)
    t = tri / 2 * 3
    a = V.moving[k, t]
    b = V.moving[k, t + 1]
    e = V.moving[k, t + 2]
    q = a * at[0] + b * at[1] + e * (1.0 - at[0] - at[1])
    return wp.vec4(q[0], q[1], q[2], wp.acos(wp.clamp(wp.abs(wp.dot(wp.normalize(wp.cross(b - a, e - a)), wp.normalize(nrm))), 0.0, 1.0)))


@wp.func
def lum(c: wp.vec3) -> wp.float32:
    return c[0] * 0.3 + c[1] * 0.6 + c[2] * 0.1 + 0.002


@wp.func
def pixel(c: Cam, p: wp.vec3, W: wp.int32, H: wp.int32) -> wp.vec2:
    s = screen(c, p)
    return wp.vec2((s[0] * 0.5 + 0.5) * float(W), (0.5 - s[1] * 0.5) * float(H))


@wp.kernel
def k_mix(V: Views, i: wp.int32, coc: wp.float32, least: wp.float32, reach: wp.float32, taps: wp.int32, other: wp.array(dtype=wp.vec2i, ndim=2), mix: wp.array(dtype=wp.vec2, ndim=2)):
    """Where the lens mixes two surfaces into a pixel, one before the other: a pixel that shows the other one, how much of it there is (1: all over, 0: just
    touches), and the blur radius of the one in front. coc: that of a point at infinity, in pixels of this picture;
    least: how far the pixel filter alone reaches."""
    y, x = wp.tid()
    H = V.obj.shape[1]
    W = V.obj.shape[2]
    z = V.z[i, y, x]
    if V.obj[i, y, x] < 0:
        z = FAR
    focus = V.cam[i].focus
    best = float(0.0)
    start = least * 0.67
    rings = 1 + int(wp.ceil(wp.log(wp.max(reach / start, 1.0)) / 0.2))
    for k in range(rings * taps):                              # rings, each a fifth wider: the distance to the other surface is right to a tenth, near and far
        if k % taps == 0 and best > 0.0 and best >= 1.0 - start * wp.exp(0.2 * float(k / taps)) / reach:
            break                                              # farther out there is nothing that could be more of it
        d = wp.min(start * wp.exp(0.2 * float(k / taps)), reach)
        a = (float(k) + 0.5 * float(k / taps)) * 6.283185 / float(taps)
        b1 = x + int(wp.round(wp.cos(a) * d))
        a1 = y + int(wp.round(wp.sin(a) * d))
        if a1 < 0 or b1 < 0 or a1 >= H or b1 >= W:
            continue
        z2 = V.z[i, a1, b1]
        if V.obj[i, a1, b1] < 0:
            z2 = FAR
        near = wp.min(z, z2)
        if near > 0.95 * wp.max(z, z2):
            continue
        blur = wp.max(coc * wp.abs(1.0 - focus / wp.max(near, 1e-4)), least)
        m = 1.0 - d / blur
        if m > best:
            best = m
            other[y, x] = wp.vec2i(a1, b1)
            mix[y, x] = wp.vec2(m, blur)


@wp.func
def front(V: Views, i: wp.int32, k: wp.int32, y: wp.int32, x: wp.int32, u: wp.vec2i, mix: wp.vec2, tri: wp.array(dtype=wp.int32, ndim=2), uv: wp.array(dtype=wp.vec2, ndim=2), nrm: wp.array(dtype=wp.vec3, ndim=2), away: wp.array(dtype=wp.vec3, ndim=2)) -> wp.vec4:
    """Beside something blurred in front its blur covers what is behind, and goes where that thing goes. Where in picture k pixel x, y is if it goes along
    with that, how much of the pixel does (0: nothing there), and how far the thing in front has turned."""
    o = V.obj[i, u[0], u[1]]
    if mix[0] <= 0.0 or mix[1] < 2.0 or o < 0:
        return wp.vec4(0.0, 0.0, 0.0, 0.0)
    if V.obj[i, y, x] >= 0 and V.z[i, y, x] <= V.z[i, u[0], u[1]]:
        return wp.vec4(0.0, 0.0, 0.0, 0.0)
    e = carried(V, k, o, tri[u[0], u[1]], uv[u[0], u[1]], nrm[u[0], u[1]], away[u[0], u[1]])
    p = wp.vec3(e[0], e[1], e[2])
    if screen(V.cam[k], p)[2] <= 0.0:
        return wp.vec4(0.0, 0.0, 0.0, 0.0)
    q = pixel(V.cam[k], p, V.obj.shape[2], V.obj.shape[1]) - wp.vec2(float(u[1] - x), float(u[0] - y))
    if q[0] < 0.0 or q[1] < 0.0 or q[0] >= float(V.obj.shape[2]) or q[1] >= float(V.obj.shape[1]):
        return wp.vec4(0.0, 0.0, 0.0, 0.0)
    return wp.vec4(q[0], q[1], wp.min(1.0, mix[0] * 3.0), e[3])


@wp.kernel
def k_expect(V: Views, i: wp.int32, k: wp.int32, w: wp.float32, tri: wp.array(dtype=wp.int32, ndim=2), uv: wp.array(dtype=wp.vec2, ndim=2), nrm: wp.array(dtype=wp.vec3, ndim=2), away: wp.array(dtype=wp.vec3, ndim=2),
             other: wp.array(dtype=wp.vec2i, ndim=2), mix: wp.array(dtype=wp.vec2, ndim=2), ref: wp.array(dtype=wp.vec2, ndim=2)):
    """The light a frame that was not rendered should have, from the denoised picture of a neighbour."""
    y, x = wp.tid()
    c = V.cam[k]
    H = V.obj.shape[1]
    W = V.obj.shape[2]
    b = front(V, i, k, y, x, other[y, x], mix[y, x], tri, uv, nrm, away)
    v = w * b[2]
    if v > 0.0:
        ref[y, x] += wp.vec2(lum(V.rgb[k, int(b[1]), int(b[0])]), 1.0) * v
    obj = V.obj[i, y, x]
    m = carried(V, k, obj, tri[y, x], uv[y, x], nrm[y, x], away[y, x])
    p = wp.vec3(m[0], m[1], m[2])
    s = screen(c, p)
    xi = int(wp.floor((s[0] * 0.5 + 0.5) * float(W)))
    yi = int(wp.floor((0.5 - s[1] * 0.5) * float(H)))
    if s[2] <= 0.0 or xi < 0 or yi < 0 or xi >= W or yi >= H:
        return
    far = 24.0 * s[2] * wp.length(c.right) / float(W)
    if obj >= HAIR:
        far = far * 4.0
    if same(V, k, c, yi, xi, obj, p, far) == 1:
        ref[y, x] += wp.vec2(lum(V.rgb[k, yi, xi]), 1.0) * (w - v)


@wp.kernel
def k_gather(V: Views, i: wp.int32, k: wp.int32, many: wp.float32, still: wp.float32, pose: wp.float32, trust: wp.float32, own: wp.int32, ref: wp.array(dtype=wp.vec2, ndim=2), tri: wp.array(dtype=wp.int32, ndim=2), uv: wp.array(dtype=wp.vec2, ndim=2), nrm: wp.array(dtype=wp.vec3, ndim=2), away: wp.array(dtype=wp.vec3, ndim=2),
             raw: wp.array(dtype=wp.vec3h, ndim=2), albedo: wp.array(dtype=wp.vec3h, ndim=2), normal: wp.array(dtype=wp.vec3h, ndim=2),
             other: wp.array(dtype=wp.vec2i, ndim=2), mix: wp.array(dtype=wp.vec2, ndim=2), mix2: wp.array(dtype=wp.vec2, ndim=2),
             rgb: wp.array(dtype=wp.vec4, ndim=2), alb: wp.array(dtype=wp.vec4, ndim=2), nor: wp.array(dtype=wp.vec4, ndim=2),
             rgb2: wp.array(dtype=wp.vec4, ndim=2), alb2: wp.array(dtype=wp.vec4, ndim=2), nor2: wp.array(dtype=wp.vec4, ndim=2)):
    """Adds to frame i the samples rendered frame k has where the same surface point was then. What the lens blurs is found by the point in the middle:
    both frames are blurred alike. rgb2, alb2, nor2 are for pixels nobody else can help."""
    y, x = wp.tid()
    c = V.cam[k]
    H = V.obj.shape[1]
    W = V.obj.shape[2]
    obj = V.obj[i, y, x]
    m = carried(V, k, obj, tri[y, x], uv[y, x], nrm[y, x], away[y, x])
    p = wp.vec3(m[0], m[1], m[2])
    turn = m[3]
    if obj >= 0 and tri[y, x] % 2 == 1:
        turn += still
    if obj >= 0:                                               # a highlight wanders when the eye moves, as it does when the surface turns
        turn += wp.acos(wp.clamp(wp.dot(wp.normalize(p - c.eye), wp.normalize(away[y, x] - V.cam[i].eye)), -1.0, 1.0))
    s = screen(c, p)
    if s[2] <= 0.0:
        return
    fx = int(wp.floor((s[0] * 0.5 + 0.5) * float(W)))
    fy = int(wp.floor((0.5 - s[1] * 0.5) * float(H)))
    xi = wp.clamp(fx, 0, W - 1)
    yi = wp.clamp(fy, 0, H - 1)
    far = 24.0 * s[2] * wp.length(c.right) / float(W)
    if obj >= HAIR:
        far = far * 4.0
    w = many
    if pose > 0.0:
        w = many / (1.0 + (turn / pose) * (turn / pose))
    clean = 1
    if many > 0.0:                                             # at edges and out of focus two surfaces share a pixel: they must not have moved against each other
        if mix[y, x][0] > 0.0:
            u = other[y, x]
            e = carried(V, k, V.obj[i, u[0], u[1]], tri[u[0], u[1]], uv[u[0], u[1]], nrm[u[0], u[1]], away[u[0], u[1]])
            t = pixel(c, wp.vec3(e[0], e[1], e[2]), W, H) - pixel(c, p, W, H) - wp.vec2(float(u[1] - x), float(u[0] - y))
            j2 = wp.length(t) / (0.15 * mix[y, x][1] + 0.5)
            w = wp.max(w / (1.0 + j2 * j2), many * 0.001)
            b = front(V, i, k, y, x, u, mix[y, x], tri, uv, nrm, away)
            if b[2] > 0.0:
                a1 = int(b[1])
                b1 = int(b[0])
                v = many * b[2]
                if pose > 0.0:
                    v = v / (1.0 + ((b[3] + still) / pose) * ((b[3] + still) / pose))
                j2 = wp.length(t) / (mix[y, x][1] + 0.5)       # what is behind is off by that much: it is covered, and matters less
                v = v / (1.0 + j2 * j2)
                j2 = (mix2[a1, b1][0] - mix[y, x][0]) * 4.0
                v = wp.max(v / (1.0 + j2 * j2 * j2 * j2), many * b[2] * 0.001)
                r = ref[y, x]
                l = float(1.0)
                if trust > 0.0 and r[1] > 0.0:
                    a2 = r[0] / r[1]
                    b2 = lum(V.rgb[k, a1, b1])
                    d = 2.0 * wp.abs(a2 - b2) / (a2 + b2) / trust
                    l = 1.0 / (1.0 + d * d * d * d)
                g = half(raw[a1, b1])
                h = half(albedo[a1, b1])
                n = half(normal[a1, b1])
                rgb[y, x] += wp.vec4(g[0], g[1], g[2], 1.0) * (v * l)
                alb[y, x] += wp.vec4(h[0], h[1], h[2], 1.0) * (v * l)
                nor[y, x] += wp.vec4(n[0], n[1], n[2], 1.0) * (v * l)
                w = w * (1.0 - b[2])
                if w <= 0.0:
                    return
        if mix2[yi, xi][0] > mix[y, x][0] + 0.25:              # something in front reaches into that pixel, but not into this one
            clean = 0
    if fx == xi and fy == yi and clean == 1:
        if same(V, k, c, yi, xi, obj, p, far) == 1:
            g = half(raw[yi, xi])
            h = half(albedo[yi, xi])
            n = half(normal[yi, xi])
            l = float(1.0)
            r = ref[y, x]
            if trust > 0.0 and r[1] > 0.0:                     # its light was another one: a shadow went by, a highlight wandered
                a2 = r[0] / r[1]
                b2 = lum(V.rgb[k, yi, xi])
                d = 2.0 * wp.abs(a2 - b2) / (a2 + b2) / trust
                l = 1.0 / (1.0 + d * d * d * d)
            if own == 1:                                       # the frame has samples itself, so its light is known: who fails that test may show another surface
                w = w * l
                l = 1.0
            rgb[y, x] += wp.vec4(g[0], g[1], g[2], 1.0) * (w * l)
            alb[y, x] += wp.vec4(h[0], h[1], h[2], 1.0) * w
            nor[y, x] += wp.vec4(n[0], n[1], n[2], 1.0) * w
            return
    for j in range(-2, 3):
        for q in range(-2, 3):
            a1 = wp.clamp(yi + j, 0, H - 1)
            b1 = wp.clamp(xi + q, 0, W - 1)
            w2 = 0.0
            if j == 0 and q == 0:                              # whatever is there is still better than nothing
                w2 = 0.001
            if same(V, k, c, a1, b1, obj, p, far) == 1:
                w2 = w / (1.0 + float(j * j + q * q))
                if mix2[a1, b1][0] > mix[y, x][0] + 0.25:
                    w2 = w2 * 0.01
            if w2 > 0.0:
                g = half(raw[a1, b1])
                h = half(albedo[a1, b1])
                n = half(normal[a1, b1])
                rgb2[y, x] += wp.vec4(g[0], g[1], g[2], 1.0) * w2
                alb2[y, x] += wp.vec4(h[0], h[1], h[2], 1.0) * w2
                nor2[y, x] += wp.vec4(n[0], n[1], n[2], 1.0) * w2


@wp.kernel
def k_gathered(a: wp.array(dtype=wp.vec4, ndim=2), b: wp.array(dtype=wp.vec4, ndim=2), out: wp.array(dtype=wp.vec3, ndim=2)):
    y, x = wp.tid()
    q = a[y, x]
    if q[3] <= 1e-6:
        q = b[y, x]
    out[y, x] = wp.vec3(q[0], q[1], q[2]) / wp.max(q[3], 1e-9)


@wp.kernel
def k_crisp(a: wp.array(dtype=wp.vec3, ndim=2), out: wp.array(dtype=wp.vec3, ndim=2)):
    """Takes back the blur of having looked up the nearest pixel: half a pixel off at most, a variance of a twelfth."""
    y, x = wp.tid()
    H = a.shape[0]
    W = a.shape[1]
    s = a[wp.max(y - 1, 0), x] + a[wp.min(y + 1, H - 1), x] + a[y, wp.max(x - 1, 0)] + a[y, wp.min(x + 1, W - 1)] - a[y, x] * 4.0
    out[y, x] = wp.max(a[y, x] - s / 24.0, wp.vec3(0.0))


@wp.kernel
def k_first(s: Scene, c: Cam, V: Views, o: Near, W: wp.int32, H: wp.int32,
            out: wp.array(dtype=wp.vec4, ndim=2), obj: wp.array(dtype=wp.int32, ndim=2), inv: wp.array(dtype=wp.float32, ndim=2), nrm: wp.array(dtype=wp.vec3, ndim=2), tiles: wp.array(dtype=wp.float32, ndim=2)):
    y, x = wp.tid()
    h = trace(s, c.eye, direction(c, (float(x) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5) / float(H) * 2.0))
    out[y, x] = light(V, o, h, 1)
    obj[y, x] = h.obj
    nrm[y, x] = h.n
    q = 0.0
    if h.obj >= 0:
        q = 1.0 / wp.dot(h.p - c.eye, c.forward)
    inv[y, x] = q
    wp.atomic_max(tiles, y / 16, x / 16, c.coc * wp.abs(1.0 - c.focus * q))


@wp.kernel
def k_travel(s: Scene, c: Cam, a: Cam, b: Cam, pa: wp.array(dtype=wp.vec3), pb: wp.array(dtype=wp.vec3), W: wp.int32, H: wp.int32, tiles: wp.array(dtype=wp.float32, ndim=2)):
    """Pixels a surface moves while the shutter is open, at every fourth pixel."""
    y, x = wp.tid()
    X = x * 4 + 2
    Y = y * 4 + 2
    h = trace(s, c.eye, direction(c, (float(X) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(Y) + 0.5) / float(H) * 2.0))
    p = h.p
    q = h.p
    if h.obj < 0:
        p = c.eye + h.d * FAR
        q = p
    elif h.moves == 1:
        w = 1.0 - h.u - h.v
        p = pa[h.tri * 3] * h.u + pa[h.tri * 3 + 1] * h.v + pa[h.tri * 3 + 2] * w
        q = pb[h.tri * 3] * h.u + pb[h.tri * 3 + 1] * h.v + pb[h.tri * 3 + 2] * w
    u = screen(a, p)
    v = screen(b, q)
    if u[2] > 0.0 and v[2] > 0.0:
        dx = (u[0] - v[0]) * 0.5 * float(W)
        dy = (u[1] - v[1]) * 0.5 * float(H)
        wp.atomic_max(tiles, Y / 16, X / 16, wp.min(wp.sqrt(dx * dx + dy * dy), 200.0))


@wp.kernel
def k_between(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), s: wp.float32, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = a[i] * (1.0 - s) + b[i] * s


@wp.kernel
def k_hard(obj: wp.array(dtype=wp.int32, ndim=2), inv: wp.array(dtype=wp.float32, ndim=2), tiles: wp.array(dtype=wp.float32, ndim=2), limit: wp.float32,
           count: wp.array(dtype=wp.int32), todo: wp.array(dtype=wp.vec2i)):
    y, x = wp.tid()
    H = obj.shape[0]
    W = obj.shape[1]
    hard = 0
    q = inv[y, x]
    for k in range(4):
        a = y
        b = x
        if k == 0:
            a = wp.max(y - 1, 0)
        elif k == 1:
            a = wp.min(y + 1, H - 1)
        elif k == 2:
            a = y
            b = wp.max(x - 1, 0)
        else:
            a = y
            b = wp.min(x + 1, W - 1)
        if obj[a, b] != obj[y, x]:
            hard = 1
    if hard == 0:                                                  # a strand is thinner than a pixel: the first rays only meet it here and there
        for j in range(-3, 4):
            for i in range(-3, 4):
                if obj[wp.clamp(y + j, 0, H - 1), wp.clamp(x + i, 0, W - 1)] >= HAIR:
                    hard = 1
    if x > 0 and x < W - 1 and wp.abs(inv[y, x - 1] + inv[y, x + 1] - 2.0 * q) > 0.01 * q:
        hard = 1
    if y > 0 and y < H - 1 and wp.abs(inv[y - 1, x] + inv[y + 1, x] - 2.0 * q) > 0.01 * q:
        hard = 1
    if hard == 0:
        for j in range(-2, 3):
            for i in range(-2, 3):
                a = y / 16 + j
                b = x / 16 + i
                if a >= 0 and b >= 0 and a < tiles.shape[0] and b < tiles.shape[1]:
                    gap = float(wp.max(wp.max(wp.abs(i), wp.abs(j)) - 1, 0)) * 16.0
                    if tiles[a, b] > limit + gap:
                        hard = 1
    if hard == 1:
        todo[wp.atomic_add(count, 0, 1)] = wp.vec2i(x, y)


@wp.kernel
def k_lens(s: Scene, c: Cam, V: Views, o: Near, W: wp.int32, H: wp.int32,
           todo: wp.array(dtype=wp.vec2i), first: wp.int32, many: wp.int32, table: wp.array(dtype=wp.float32),
           acc: wp.array(dtype=wp.vec4, ndim=2), var: wp.array(dtype=wp.vec3, ndim=2), soft: wp.array(dtype=wp.float32, ndim=2)):
    t = todo[wp.tid()]
    x = t[0]
    y = t[1]
    r = wp.rand_init(9781, y * W + x)                              # the same pattern in every frame: no flicker of its own
    e4 = wp.vec4(wp.randf(r), wp.randf(r), wp.randf(r), wp.randf(r))
    a = acc[y, x]
    m = var[y, x]
    b = soft[y, x]                                                 # blur, in pixels, of the sharpest thing this pixel sees
    if first == 0:
        b = 1e6
        a = wp.vec4(0.0)
        m = wp.vec3(0.0)
    for i in range(first, first + many):
        q = float(i) + 0.5                                         # additive recurrence in four dimensions
        px = table[int(frac(e4[0] + q * 0.8566748838545029) * 255.99)]
        py = table[int(frac(e4[1] + q * 0.7338918566271260) * 255.99)]
        l = disk(frac(e4[2] + q * 0.6287067210378087), frac(e4[3] + q * 0.5385972572236101)) * c.lens
        d = direction(c, (float(x) + 0.5 + px) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5 + py) / float(H) * 2.0)
        off = wp.normalize(c.right) * l[0] + wp.normalize(c.up) * l[1]
        h = trace(s, c.eye + off, d - off / c.focus)
        g = light(V, o, h, 0)
        a += g
        k = c.coc
        if h.obj >= 0:
            k = c.coc * wp.abs(1.0 - c.focus / wp.max(wp.dot(h.p - c.eye, c.forward), 1e-4))
        b = wp.min(b, k)
        e = tone(wp.vec3(g[0], g[1], g[2]))
        m += wp.vec3(e * g[3], e * e * g[3], 1.0)
    acc[y, x] = a
    var[y, x] = m
    soft[y, x] = b


@wp.func
def reach(soft: wp.float32) -> wp.float32:
    """How far a pixel may share its lens rays with its neighbours: a small part of the blur it has anyway."""
    return wp.min(soft * 0.25, 5.0)


@wp.kernel
def k_more(todo: wp.array(dtype=wp.vec2i), var: wp.array(dtype=wp.vec3, ndim=2), soft: wp.array(dtype=wp.float32, ndim=2), limit: wp.float32, count: wp.array(dtype=wp.int32), more: wp.array(dtype=wp.vec2i)):
    t = todo[wp.tid()]
    m = var[t[1], t[0]]
    mean = m[0] / m[2]
    v = wp.max(m[1] / m[2] - mean * mean, 0.0) / m[2]
    if wp.sqrt(v) > limit * wp.max(1.7 * reach(soft[t[1], t[0]]), 1.0):       # k_put is going to average that many
        more[wp.atomic_add(count, 0, 1)] = t


@wp.kernel
def k_put(todo: wp.array(dtype=wp.vec2i), acc: wp.array(dtype=wp.vec4, ndim=2), var: wp.array(dtype=wp.vec3, ndim=2), soft: wp.array(dtype=wp.float32, ndim=2), out: wp.array(dtype=wp.vec4, ndim=2)):
    """The mean of the lens rays. Where everything a pixel sees is far out of focus, its neighbours look at nearly the same through
    other points of the lens: theirs count too."""
    t = todo[wp.tid()]
    x = t[0]
    y = t[1]
    a = acc[y, x] / var[y, x][2]
    r = reach(soft[y, x])
    n = int(r)
    w = float(1.0)
    for j in range(-n, n + 1):
        for i in range(-n, n + 1):
            p = y + j
            q = x + i
            d = wp.sqrt(float(i * i + j * j))
            if (i == 0 and j == 0) or p < 0 or q < 0 or p >= acc.shape[0] or q >= acc.shape[1] or d > r:
                continue
            if reach(soft[p, q]) >= d:                             # it would ask this one as well
                a += acc[p, q] / var[p, q][2]
                w += 1.0
    if a[3] > 0.0:
        out[y, x] = wp.vec4(a[0] / a[3], a[1] / a[3], a[2] / a[3], a[3] / w)
    else:
        out[y, x] = wp.vec4(0.0)


# ---- lens rays looked up in the frame's own sharp picture -------------------------------------------------------------------------
# Seen from the middle of the lens every pixel has one surface at depth z. In the space (x, y, 1/z) of that picture a ray through any other
# point of the lens is a straight line too: x = p + s * (focus / z - 1). And in front of the surface of every pixel the space is known to be
# empty, because the first ray went through it. So a lens ray that stays in front until it meets the surface has found the very thing the
# search tree would have found, for a few reads. Only where it slips behind something is there no answer; those rays go to the scene.

@wp.struct
class Picture:
    """What k_first saw, `rim` pixels wider than the frame on every side."""
    rgb: wp.array(dtype=wp.vec4, ndim=2)
    obj: wp.array(dtype=wp.int32, ndim=2)
    inv: wp.array(dtype=wp.float32, ndim=2)
    nrm: wp.array(dtype=wp.vec3, ndim=2)
    top: wp.array(dtype=wp.float32, ndim=2)    # 1/z of the nearest thing a lens ray of this 8x8 tile can meet
    rim: wp.int32


@wp.struct
class Found:
    ok: wp.int32
    inv: wp.float32
    rgb: wp.vec4


@wp.kernel
def k_wide(s: Scene, c: Cam, V: Views, o: Near, W: wp.int32, H: wp.int32, P: Picture, tiles: wp.array(dtype=wp.float32, ndim=2)):
    """k_first for a picture with a rim."""
    j, i = wp.tid()
    y = j - P.rim
    x = i - P.rim
    h = trace(s, c.eye, direction(c, (float(x) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5) / float(H) * 2.0))
    P.rgb[j, i] = light(V, o, h, 1)
    P.obj[j, i] = h.obj
    P.nrm[j, i] = h.n
    q = 0.0
    if h.obj >= 0:
        q = 1.0 / wp.dot(h.p - c.eye, c.forward)
    P.inv[j, i] = q
    if x >= 0 and y >= 0 and x < W and y < H:
        wp.atomic_max(tiles, y / 16, x / 16, c.coc * wp.abs(1.0 - c.focus * q))


@wp.kernel
def k_top(inv: wp.array(dtype=wp.float32, ndim=2), t: wp.array(dtype=wp.float32, ndim=2)):
    j, i = wp.tid()
    wp.atomic_max(t, j / 8, i / 8, inv[j, i])


@wp.kernel
def k_reach(t: wp.array(dtype=wp.float32, ndim=2), coc: wp.float32, focus: wp.float32, out: wp.array(dtype=wp.float32, ndim=2)):
    """The nearest surface a ray that starts in this tile can meet. Something at 1/z = q reaches |focus * q - 1| * coc pixels far."""
    y, x = wp.tid()
    m = float(0.0)
    for j in range(-8, 9):
        for i in range(-8, 9):
            a = y + j
            b = x + i
            if a >= 0 and b >= 0 and a < t.shape[0] and b < t.shape[1]:
                gap = float(wp.max(wp.max(wp.abs(i), wp.abs(j)) - 1, 0)) * 8.0
                if gap <= coc * wp.max(wp.abs(focus * t[a, b] - 1.0), 1.0):
                    m = wp.max(m, t[a, b])
    out[y, x] = m


@wp.func
def read(P: Picture, x: wp.float32, y: wp.float32, obj: wp.int32, q: wp.float32, whole: wp.int32) -> wp.vec4:
    """The light of a surface between the pixels that show it. whole: nothing if not all four do."""
    x0 = int(wp.floor(x - 0.5))
    y0 = int(wp.floor(y - 0.5))
    fx = x - 0.5 - float(x0)
    fy = y - 0.5 - float(y0)
    g = wp.vec4(0.0)
    w = float(0.0)
    for j in range(2):
        for i in range(2):
            a = wp.clamp(y0 + j, 0, P.obj.shape[0] - 1)
            b = wp.clamp(x0 + i, 0, P.obj.shape[1] - 1)
            if P.obj[a, b] != obj or wp.abs(P.inv[a, b] - q) > 0.03 * q:
                if whole == 1:
                    return wp.vec4(0.0, 0.0, 0.0, -1.0)
                continue
            if P.rgb[a, b][3] <= 0.0:
                continue
            k = (wp.abs(1.0 - float(i) - fx) + 1e-4) * (wp.abs(1.0 - float(j) - fy) + 1e-4)
            g += wp.vec4(P.rgb[a, b][0], P.rgb[a, b][1], P.rgb[a, b][2], 1.0) * k
            w += k
    if w <= 0.0:
        return wp.vec4(0.0)
    return g / w


@wp.func
def look(P: Picture, c: Cam, x: wp.float32, y: wp.float32, sx: wp.float32, sy: wp.float32, top: wp.float32, sharp: wp.float32) -> Found:
    """Follows one lens ray from near to far through the picture. x, y: where it would be if everything were in focus; sx, sy: pixels it is
    off at infinity. sharp: below that many pixels of blur an edge is too fine for the picture, which has one ray per pixel."""
    r = Found()
    H = P.obj.shape[0]
    W = P.obj.shape[1]
    q0 = top * 1.0005 + 1e-6
    n = int(wp.ceil(wp.sqrt(sx * sx + sy * sy) * c.focus * q0)) + 1      # steps of a pixel at most
    step = q0 / float(n)
    for k in range(1, n + 1):
        q = wp.max(q0 - step, 0.0)
        if k == n:
            q = 0.0
        i = int(wp.floor(x + sx * (c.focus * q - 1.0)))
        j = int(wp.floor(y + sy * (c.focus * q - 1.0)))
        if i < 0 or j < 0 or i >= W or j >= H:
            return r
        s = P.inv[j, i]
        if s >= q:
            if s > q0 + 0.03 * s:                                  # it went behind something here
                return r
            for m in range(4):                                     # settle where line and surface agree
                X = x + sx * (c.focus * s - 1.0)
                Y = y + sy * (c.focus * s - 1.0)
                i = int(wp.floor(X))
                j = int(wp.floor(Y))
                if i < 0 or j < 0 or i >= W or j >= H:
                    return r
                t = P.inv[j, i]
                if wp.abs(t - s) <= 0.004 * s:
                    whole = 0
                    if c.coc * wp.abs(1.0 - c.focus * t) < sharp:
                        whole = 1
                    r.rgb = read(P, X, Y, P.obj[j, i], t, whole)
                    if r.rgb[3] >= 0.0:
                        r.ok = 1
                        r.inv = t
                    return r
                if wp.abs(t - s) > 0.05 * s:
                    return r
                s = t
            return r
        q0 = q
    return r


@wp.func
def lens_sample(e4: wp.vec4, i: wp.int32, table: wp.array(dtype=wp.float32)) -> wp.vec4:
    """Offset in the pixel, point of the lens (unit disk): an additive recurrence in four dimensions."""
    q = float(i) + 0.5
    l = disk(frac(e4[2] + q * 0.6287067210378087), frac(e4[3] + q * 0.5385972572236101))
    return wp.vec4(table[int(frac(e4[0] + q * 0.8566748838545029) * 255.99)], table[int(frac(e4[1] + q * 0.7338918566271260) * 255.99)], l[0], l[1])


@wp.kernel
def k_look(c: Cam, W: wp.int32, P: Picture, todo: wp.array(dtype=wp.vec2i), start: wp.int32, many: wp.int32, rays: wp.int32, sharp: wp.float32, table: wp.array(dtype=wp.float32),
           acc: wp.array(dtype=wp.vec4, ndim=2), var: wp.array(dtype=wp.vec3, ndim=2), soft: wp.array(dtype=wp.float32, ndim=2), count: wp.array(dtype=wp.int32), lost: wp.array(dtype=wp.vec2i)):
    """`many` lens samples of a pixel, all of them only looked up. Of the first `rays` those without an answer are written down for k_lost."""
    tid = start + wp.tid()
    t = todo[tid]
    x = t[0]
    y = t[1]
    r = wp.rand_init(9781, y * W + x)
    e4 = wp.vec4(wp.randf(r), wp.randf(r), wp.randf(r), wp.randf(r))
    top = P.top[(y + P.rim) / 8, (x + P.rim) / 8]
    a = wp.vec4(0.0)
    m = wp.vec3(0.0)
    b = float(1e6)
    for i in range(many):
        q = lens_sample(e4, i, table)
        h = look(P, c, float(x + P.rim) + 0.5 + q[0], float(y + P.rim) + 0.5 + q[1], q[2] * c.coc, -q[3] * c.coc, top, sharp)
        if h.ok == 1:
            a += h.rgb
            e = tone(wp.vec3(h.rgb[0], h.rgb[1], h.rgb[2]))
            m += wp.vec3(e * h.rgb[3], e * e * h.rgb[3], 1.0)
            b = wp.min(b, c.coc * wp.abs(1.0 - c.focus * h.inv))
        elif i < rays:
            lost[wp.atomic_add(count, 0, 1)] = wp.vec2i(tid, i)
    acc[y, x] = a
    var[y, x] = m
    soft[y, x] = b


@wp.kernel
def k_lost(s: Scene, c: Cam, V: Views, o: Near, W: wp.int32, H: wp.int32, todo: wp.array(dtype=wp.vec2i), lost: wp.array(dtype=wp.vec2i), table: wp.array(dtype=wp.float32),
           acc: wp.array(dtype=wp.vec4, ndim=2), var: wp.array(dtype=wp.vec3, ndim=2), soft: wp.array(dtype=wp.float32, ndim=2)):
    """The lens samples the picture has no answer for: a ray through the scene, as in k_lens."""
    z = lost[wp.tid()]
    t = todo[z[0]]
    x = t[0]
    y = t[1]
    r = wp.rand_init(9781, y * W + x)
    e4 = wp.vec4(wp.randf(r), wp.randf(r), wp.randf(r), wp.randf(r))
    q = lens_sample(e4, z[1], table)
    d = direction(c, (float(x) + 0.5 + q[0]) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5 + q[1]) / float(H) * 2.0)
    off = wp.normalize(c.right) * (q[2] * c.lens) + wp.normalize(c.up) * (q[3] * c.lens)
    h = trace(s, c.eye + off, d - off / c.focus)
    g = light(V, o, h, 0)
    k = c.coc
    if h.obj >= 0:
        k = c.coc * wp.abs(1.0 - c.focus / wp.max(wp.dot(h.p - c.eye, c.forward), 1e-4))
    e = tone(wp.vec3(g[0], g[1], g[2]))
    wp.atomic_add(acc, y, x, g)
    wp.atomic_add(var, y, x, wp.vec3(e * g[3], e * e * g[3], 1.0))
    wp.atomic_min(soft, y, x, k)


@wp.kernel
def k_join(todo: wp.array(dtype=wp.vec2i), many: wp.int32, acc: wp.array(dtype=wp.vec4, ndim=2), var: wp.array(dtype=wp.vec3, ndim=2), acc1: wp.array(dtype=wp.vec4, ndim=2), var1: wp.array(dtype=wp.vec3, ndim=2)):
    """Two means, one of what the picture knew and one of what the scene had to be asked for, each with the share it has of the pixel."""
    t = todo[wp.tid()]
    x = t[0]
    y = t[1]
    n0 = var[y, x][2]
    n1 = var1[y, x][2]
    if n1 > 0.0:
        lost = float(many) - n0
        if n0 > 0.0:
            acc[y, x] = (acc[y, x] + acc1[y, x] * (lost / n1)) / float(many)
        else:
            acc[y, x] = acc1[y, x] / n1
    elif n0 > 0.0:
        acc[y, x] = acc[y, x] / n0
    var[y, x] = wp.vec3(0.0, 0.0, 1.0)


@wp.kernel
def k_mist(c: Cam, W: wp.int32, H: wp.int32, P: Picture, many: wp.int32, start: wp.float32, depth: wp.float32, power: wp.float32, table: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32, ndim=2)):
    """Blender's mist pass, 0 near to 1 far, seen through the lens like the light."""
    y, x = wp.tid()
    r = wp.rand_init(9781, y * W + x)
    e4 = wp.vec4(wp.randf(r), wp.randf(r), wp.randf(r), wp.randf(r))
    top = P.top[(y + P.rim) / 8, (x + P.rim) / 8]
    t = float(0.0)
    n = float(0.0)
    d = wp.length(direction(c, (float(x) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5) / float(H) * 2.0))
    for i in range(many + 1):
        q = P.inv[y + P.rim, x + P.rim]
        if i > 0:
            e = lens_sample(e4, i - 1, table)
            h = look(P, c, float(x + P.rim) + 0.5 + e[0], float(y + P.rim) + 0.5 + e[1], e[2] * c.coc, -e[3] * c.coc, top, 0.0)
            if h.ok == 0:
                continue
            q = h.inv
        elif many > 0:
            continue
        m = 1.0
        if q > 0.0:
            m = wp.pow(wp.clamp((d / q - start) / depth, 0.0, 1.0), power)
        t += m
        n += 1.0
    if n > 0.0:
        out[y, x] = t / n
    else:
        q = P.inv[y + P.rim, x + P.rim]
        out[y, x] = 1.0
        if q > 0.0:
            out[y, x] = wp.pow(wp.clamp((d / q - start) / depth, 0.0, 1.0), power)


@wp.kernel
def k_mend(a: wp.array(dtype=wp.vec4, ndim=2), obj: wp.array(dtype=wp.int32, ndim=2), inv: wp.array(dtype=wp.float32, ndim=2), nrm: wp.array(dtype=wp.vec3, ndim=2),
           last: wp.int32, b: wp.array(dtype=wp.vec4, ndim=2)):
    """Pixels no view knows take the colour of the same surface beside them: same object, close in depth, facing alike.
    Only the last pass takes anything, rather than leave a hole. All of them stay marked: trust 1e-6, or 1e-7 for a guess."""
    y, x = wp.tid()
    b[y, x] = a[y, x]
    if a[y, x][3] > 0.0:
        return
    same = wp.vec4(0.0)
    any_ = wp.vec4(0.0)
    for j in range(-2, 3):
        for i in range(-2, 3):
            p = wp.clamp(y + j, 0, a.shape[0] - 1)
            q = wp.clamp(x + i, 0, a.shape[1] - 1)
            if a[p, q][3] > 0.0:
                g = wp.vec4(a[p, q][0], a[p, q][1], a[p, q][2], 1.0)
                any_ += g
                if obj[p, q] == obj[y, x] and wp.abs(inv[p, q] - inv[y, x]) <= 0.05 * inv[y, x]:
                    same += g * wp.max(wp.dot(nrm[p, q], nrm[y, x]), 0.02)
    if same[3] > 0.0:
        b[y, x] = wp.vec4(same[0] / same[3], same[1] / same[3], same[2] / same[3], 1e-6)
    elif last == 1 and any_[3] > 0.0:
        b[y, x] = wp.vec4(any_[0] / any_[3], any_[1] / any_[3], any_[2] / any_[3], 1e-7)


@wp.kernel
def k_doubt(a: wp.array(dtype=wp.vec4, ndim=2), n: wp.array(dtype=wp.int32)):
    y, x = wp.tid()
    if a[y, x][3] <= 0.0:
        wp.atomic_add(n, 0, 1)


@wp.kernel
def k_show(a: wp.array(dtype=wp.vec4, ndim=2), lut: wp.array(dtype=wp.vec3, ndim=3), lo: wp.float32, hi: wp.float32, gain: wp.float32, out: wp.array(dtype=wp.uint8, ndim=3)):
    """The view transform of Blender, baked into a table with logarithmic axes."""
    y, x = wp.tid()
    n = lut.shape[0]
    p = a[y, x]
    t = wp.vec3(0.0)
    for c in range(3):
        t[c] = wp.clamp((wp.log2(wp.max(p[c], 0.0) * gain + lo) - wp.log2(lo)) / (wp.log2(hi + lo) - wp.log2(lo)), 0.0, 1.0) * float(n - 1)
    r = wp.min(int(t[0]), n - 2)
    g = wp.min(int(t[1]), n - 2)
    b = wp.min(int(t[2]), n - 2)
    s = wp.vec3(0.0)
    for k in range(8):
        i = k & 1
        j = (k >> 1) & 1
        l = k >> 2
        w = wp.abs(1.0 - float(i) - (t[0] - float(r))) * wp.abs(1.0 - float(j) - (t[1] - float(g))) * wp.abs(1.0 - float(l) - (t[2] - float(b)))
        s += lut[r + i, g + j, b + l] * w
    for c in range(3):                                         # as Blender writes its files; a dither here cost .1 to .3 dB at 43 dB
        out[y, x, c] = wp.uint8(wp.clamp(s[c] * 255.0 + 0.5, 0.0, 255.0))


@wp.kernel
def k_cover(s: Scene, c: Cam, V: Views, k: wp.int32, W: wp.int32, H: wp.int32, still_only: wp.int32, seen: wp.array(dtype=wp.uint8, ndim=2)):
    y, x = wp.tid()
    h = trace(s, c.eye, direction(c, (float(x) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5) / float(H) * 2.0))
    r = lookup(V, k, h, 0)
    seen[y, x] = wp.uint8(0)
    if r[3] > 0.0 or (still_only == 1 and h.moves == 1):
        seen[y, x] = wp.uint8(1)


@wp.kernel
def k_need(s: Scene, c: Cam, V: Views, i: wp.int32, j: wp.int32, W: wp.int32, H: wp.int32, gain: wp.float32, out: wp.array(dtype=wp.vec4, ndim=2)):
    """What a frame between two views is short of, at every fourth pixel: how far the views disagree about the light, whether
    both could be asked, whether neither saw it, whether it is on something that moves."""
    y, x = wp.tid()
    h = trace(s, c.eye, direction(c, (float(x) * 4.0 + 2.5) / float(W) * 2.0 - 1.0, 1.0 - (float(y) * 4.0 + 2.5) / float(H) * 2.0))
    a = lookup(V, i, h, 0)
    b = lookup(V, j, h, 0)
    r = wp.vec4(0.0, 0.0, 0.0, float(h.moves))
    if h.obj >= HAIR:                                              # another strand each time: they always disagree
        r[2] = 0.0
    elif a[3] > 0.5 and b[3] > 0.5:
        m = 0.0
        for k in range(3):
            m = wp.max(m, wp.abs(wp.sqrt(wp.clamp(a[k] * gain, 0.0, 1.0)) - wp.sqrt(wp.clamp(b[k] * gain, 0.0, 1.0))))
        r[0] = wp.max(m - 0.04, 0.0)
        r[1] = 1.0
    elif a[3] <= 0.0 and b[3] <= 0.0:
        r[2] = 1.0
    out[y, x] = r


@wp.kernel
def k_fill(s: Scene, c: Cam, V: Views, o: Near, W: wp.int32, H: wp.int32, out: wp.array(dtype=wp.vec4, ndim=2)):
    """A view put together from others."""
    y, x = wp.tid()
    h = trace(s, c.eye, direction(c, (float(x) + 0.5) / float(W) * 2.0 - 1.0, 1.0 - (float(y) + 0.5) / float(H) * 2.0))
    out[y, x] = light(V, o, h, 1)


@wp.kernel
def k_paste(rgb: wp.array(dtype=wp.vec3, ndim=2), fresh: wp.array(dtype=wp.float32, ndim=2), part: wp.array(dtype=wp.vec3, ndim=2), x0: wp.int32, y0: wp.int32, soft: wp.int32):
    """A rendered rectangle; its rim counts less and less (not at the edge of the picture)."""
    y, x = wp.tid()
    h = part.shape[0]
    w = part.shape[1]
    d = 1e6
    if x0 > 0:
        d = wp.min(d, float(x))
    if y0 > 0:
        d = wp.min(d, float(y))
    if x0 + w < rgb.shape[1]:
        d = wp.min(d, float(w - 1 - x))
    if y0 + h < rgb.shape[0]:
        d = wp.min(d, float(h - 1 - y))
    t = wp.clamp((d - 4.0) / float(soft), 0.0, 1.0)               # the outermost pixels were denoised without neighbours
    if t > fresh[y0 + y, x0 + x]:
        fresh[y0 + y, x0 + x] = t
        rgb[y0 + y, x0 + x] = part[y, x]


@wp.kernel
def k_lamps(base: wp.array(dtype=wp.vec3, ndim=2), lamp: wp.array(dtype=wp.vec3, ndim=3), ratio: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3, ndim=2)):
    y, x = wp.tid()
    c = base[y, x]
    for g in range(ratio.shape[0]):
        c += wp.cw_mul(lamp[g, y, x], ratio[g])
    out[y, x] = wp.max(c, wp.vec3(0.0))


def blackman_harris(width):
    """Offsets of the pixel filter of Cycles, as an inverse distribution."""
    x = np.linspace(-.5, .5, 2001)
    f = .35875 - .48829 * np.cos(2 * np.pi * (x + .5)) + .14128 * np.cos(4 * np.pi * (x + .5)) - .01168 * np.cos(6 * np.pi * (x + .5))
    c = np.cumsum(f)
    return (np.interp((np.arange(256) + .5) / 256, c / c[-1], x) * width).astype(np.float32)


class Engine:
    # Warp builds trees on the card unless told otherwise: fast to build, slow to trace, and here one tree serves the whole shot
    tree = dict(bvh_constructor=os.environ.get("FT2_TREE") or "sah")
    sides = 5              # views asked before and after a frame
    alike = float(os.environ.get("FT2_ALIKE", .02))      # .02: mix the views by pose instead of time, see alike()
    size = .03             # people moved by this much (scene units) count like a surface turned by one radian

    def __init__(self, W, H, filter_width=1.5, device=None):
        self.d = wp.get_device(device) if device else (wp.get_device("cuda:0") if wp.is_cuda_available() else wp.get_device("cpu"))
        self.W, self.H = W, H
        self.S, self.V, self.list = Scene(), None, []
        self.table = wp.array(blackman_harris(filter_width), dtype=wp.float32, device=self.d)
        z = lambda t, *s: wp.zeros(s or (H, W), dtype=t, device=self.d)
        self.out, self.tmp, self.acc, self.var = z(wp.vec4), z(wp.vec4), z(wp.vec4), z(wp.vec3)
        self.obj, self.inv, self.tiles = z(wp.int32), z(wp.float32), z(wp.float32, (H + 15) // 16, (W + 15) // 16)
        self.nrm, self.soft = z(wp.vec3), z(wp.float32)
        self.todo, self.more, self.count = z(wp.vec2i, H * W), z(wp.vec2i, H * W), z(wp.int32, 1)
        self.byte = z(wp.uint8, H, W, 3)

    def still(self, tri, obj):
        """Triangles that never move: (n, 3, 3) and the number of the object of each."""
        if not len(tri):
            tri, obj = np.full((1, 3, 3), 1e8, np.float32), np.zeros(1, np.int32)
        self.m0 = wp.Mesh(wp.array(tri.reshape(-1, 3), dtype=wp.vec3, device=self.d), wp.array(np.arange(len(tri) * 3, dtype=np.int32), device=self.d), **self.tree)
        self.S.still, self.S.still_obj = self.m0.id, wp.array(obj, dtype=wp.int32, device=self.d)

    def moving(self, tri, obj):
        self.S.has_move = int(len(tri) > 0)
        if len(tri):
            p = wp.array(tri.reshape(-1, 3), dtype=wp.vec3, device=self.d)
            self.S.move_obj, self.S.move_pts = wp.array(obj, dtype=wp.int32, device=self.d), p
            self.m1 = wp.Mesh(wp.clone(p), wp.array(np.arange(len(tri) * 3, dtype=np.int32), device=self.d), **self.tree)
            self.S.move = self.m1.id

    def pose(self, tri):
        """New positions of the same moving triangles."""
        if self.S.has_move:
            wp.copy(self.m1.points, wp.array(tri.reshape(-1, 3), dtype=wp.vec3, device=self.d))
            self.m1.refit()

    def cam(self, q):
        c = Cam()
        c.eye, c.right, c.up, c.forward = (wp.vec3(*map(float, q[k])) for k in ("eye", "right", "up", "forward"))
        c.shift = wp.vec2(*map(float, q["shift"]))
        c.lens, c.focus = float(q["lens"]), float(q["focus"])
        c.coc = c.lens / c.focus / float(np.linalg.norm(q["right"])) * self.W / 2 if q["lens"] else 0.
        return c

    def allot(self, n, moving_points, size=None, lamps=0, apart=False):
        W, H = size or (self.W, self.H)
        z = lambda t, *s: wp.zeros(s, dtype=t, device=self.d)
        V = Views()
        V.rgb, V.obj, V.z, V.ok, V.fresh = z(wp.vec3, n, H, W), z(wp.int32, n, H, W), z(wp.float32, n, H, W), z(wp.uint8, n, H, W), z(wp.float32, n, H, W)
        if lamps:
            V.base, V.lamp = z(wp.vec3, n, H, W), z(wp.vec3, n, lamps, H, W)
        V.apart, V.hair = int(apart), z(wp.vec4, n, H, W) if apart else z(wp.vec4, 1, 1, 1)
        V.cam, V.moving = z(Cam, n), z(wp.vec3, n, max(moving_points, 1))
        return V

    def record(self, V, k, cam, rgb=None, lamps=(), hair=None):
        """Fills view k with the scene as it is posed now."""
        H, W = V.obj.shape[1:]
        c = self.cam(cam)
        wp.launch(k_view, (H, W), [self.S, c, V.apart, W, H, V.obj[k], V.z[k]], device=self.d)
        wp.launch(k_clean, (H, W), [V.obj[k], V.z[k], V.ok[k]], device=self.d)
        V.fresh[k].fill_(1.)
        wp.copy(V.cam, wp.array([c], dtype=Cam, device=self.d), k, 0, 1)
        if self.S.has_move:
            wp.copy(V.moving[k], self.m1.points)
        if hair is not None:
            wp.copy(V.hair[k], wp.array(np.ascontiguousarray(hair, np.float32), dtype=wp.vec4, device=self.d))
        if rgb is not None:
            up = lambda x: wp.array(np.ascontiguousarray(x[..., :3], np.float32), dtype=wp.vec3, device=self.d)
            wp.copy(V.base[k] if lamps else V.rgb[k], up(rgb))
            for g, x in enumerate(lamps):
                wp.copy(V.lamp[k][g], up(x))

    def shared(self, V, i, others, raw):
        """View i, posed now, averaged with what the views `others` saw of the same surface points. raw: per view its picture before the denoiser,
        albedo and normal, half floats. Returns the three for the denoiser and how many views a pixel now has on average."""
        H, W = V.obj.shape[1:]
        z = lambda t: wp.zeros((H, W), dtype=t, device=self.d)
        up = lambda x: wp.array(np.ascontiguousarray(x, np.float16), dtype=wp.vec3h, device=self.d)
        tri, uv, nrm, away = z(wp.int32), z(wp.vec2), z(wp.vec3), z(wp.vec3)
        wp.launch(k_spot, (H, W), [self.S, V, i, W, H, tri, uv, nrm, away], device=self.d)
        own = [np.nan_to_num(x.astype(np.float32)) for x in raw[i]]
        sums = [wp.array(np.dstack([x, np.ones((H, W), np.float32)]), dtype=wp.vec4, device=self.d) for x in own]
        albedo = up(np.clip(raw[i][1], 0, 1))
        for k in others:
            far = 0.
            if self.S.has_move:
                far = float(np.median(np.linalg.norm(wp.clone(V.moving[k][::97]).numpy() - wp.clone(V.moving[i][::97]).numpy(), axis=1))) / (self.size * 33)
            wp.launch(k_share, (H, W), [V, i, k, far, tri, uv, nrm, away, albedo, up(raw[k][0]), up(np.clip(raw[k][1], 0, 1)), up(raw[k][2]), *sums], device=self.d)
        sums = [x.numpy() for x in sums]
        return [x[..., :3] / x[..., 3:] for x in sums], float(sums[0][..., 3].mean())

    def depths(self, V, cam):
        """Fills the picture mist() reads, for a frame that was not made by frame()."""
        P = self.picture(self.cam(cam))
        wp.launch(k_wide, P.obj.shape, [self.S, self.cam(cam), V, self.near([0.], 0.), self.W, self.H, P, self.tiles], device=self.d)

    def mixed(self, V, i, taps=16):
        """See k_mix. For recorded picture i of any size."""
        H, W = V.obj.shape[1:]
        other, mix = wp.zeros((H, W), dtype=wp.vec2i, device=self.d), wp.zeros((H, W), dtype=wp.vec2, device=self.d)
        c = V.cam[i:i + 1].numpy()[0]
        coc, z, least = float(c["coc"]) * W / self.W, V.z[i].numpy(), 1.5 * W / self.W
        z, reach = z[V.obj[i].numpy() >= 0], least
        if coc > 0 and len(z):
            reach = max(least, min(coc * max(abs(1 - float(c["focus"]) / max(float(q), 1e-4)) for q in (np.percentile(z, .1), z.max())), W / 12))
        if reach >= 1:                                         # else a small picture that cannot show it
            wp.launch(k_mix, (H, W), [V, i, coc, least, reach, taps, other, mix], device=self.d)
        return other, mix

    def upload(self, x):
        return wp.array(np.ascontiguousarray(np.nan_to_num(x), np.float16), dtype=wp.vec3h, device=self.d)

    def spots(self, V, i):
        """The triangle every pixel of recorded picture i shows, two times its number and one more if it moves, below 0 for none, and where."""
        H, W = V.obj.shape[1:]
        z = lambda t: wp.zeros((H, W), dtype=t, device=self.d)
        tri, at = z(wp.int32), z(wp.vec3)
        tri.fill_(-2)
        wp.launch(k_spot, (H, W), [self.S, V, i, W, H, tri, z(wp.vec2), z(wp.vec3), at], device=self.d)
        tri = tri.numpy()
        return np.where(V.obj[i].numpy() < 0, -2, tri), at.numpy()

    def glimpse(self, V, i, cam):
        """record() and spots() in one, for a picture nobody will take light from: its corner points, edges and freshness are not kept."""
        H, W = V.obj.shape[1:]
        c = self.cam(cam)
        tri, at = wp.zeros((H, W), dtype=wp.int32, device=self.d), wp.zeros((H, W), dtype=wp.vec3, device=self.d)
        wp.launch(k_glimpse, (H, W), [self.S, c, W, H, V.obj[i], V.z[i], tri, at], device=self.d)
        wp.copy(V.cam, wp.array([c], dtype=Cam, device=self.d), i, 0, 1)
        return tri.numpy(), at.numpy()

    def gathered(self, V, i, frames, raw, pose=.05, trust=.5, expect=(), lamps={}):
        """The frame posed now, put together from the raw samples of `frames`: number of a recorded picture -> its samples. raw: number -> its picture, albedo
        and normal, uploaded. i is the place in V this frame may use. expect: (number, weight) of the pictures whose denoised light in V.rgb says what this
        frame should look like. lamps: number -> how far the lamps have moved since. Returns the three for the denoiser and how many samples a pixel has on average."""
        H, W = V.obj.shape[1:]
        z = lambda t: wp.zeros((H, W), dtype=t, device=self.d)
        tri, uv, nrm, away = z(wp.int32), z(wp.vec2), z(wp.vec3), z(wp.vec3)
        wp.launch(k_spot, (H, W), [self.S, V, i, W, H, tri, uv, nrm, away], device=self.d)
        sums, ref = [z(wp.vec4) for _ in range(6)], z(wp.vec2)
        other, mix = self.mixed(V, i)
        for k, w in expect:
            wp.launch(k_expect, (H, W), [V, i, k, float(w), tri, uv, nrm, away, other, mix, ref], device=self.d)
        for k, many in frames.items():
            far = 0.
            if self.S.has_move:
                far = wp.clone(V.moving[i][::97]).numpy() - wp.clone(V.moving[k][::97]).numpy()
                far = min(float(np.median(np.linalg.norm(far - x, axis=1))) for x in (0., lamps.get(k, 0.))) / (self.size * 33)
            wp.launch(k_gather, (H, W), [V, i, k, float(many), far, pose, trust, int(len(expect) == 1), ref, tri, uv, nrm, away, *raw[k][:3], other, mix, raw[k][3], *sums], device=self.d)
        out = [z(wp.vec3) for _ in range(3)]
        for q in range(3):
            wp.launch(k_gathered, (H, W), [sums[q], sums[q + 3], out[q]], device=self.d)
        crisp = z(wp.vec3)
        wp.launch(k_crisp, (H, W), [out[1], crisp], device=self.d)
        return [out[0].numpy(), crisp.numpy(), out[2].numpy()], float(sums[0].numpy()[..., 3].mean())

    def lamps(self, V, ratios, views):
        """Puts the changing lamps of these views at the power they have now."""
        if ratios:
            q = wp.array(np.asarray(ratios, np.float32), dtype=wp.vec3, device=self.d)
            for k in views:
                wp.launch(k_lamps, V.rgb.shape[1:], [V.base[k], V.lamp[k], q, V.rgb[k]], device=self.d)

    def covered(self, V, k, cam, still_only):
        H, W = V.obj.shape[1:]
        seen = wp.zeros((H, W), dtype=wp.uint8, device=self.d)
        wp.launch(k_cover, (H, W), [self.S, self.cam(cam), V, k, W, H, int(still_only), seen], device=self.d)
        return seen.numpy().astype(bool)

    def need(self, V, cam, i, j, gain):
        """See k_need; at a quarter of the output size."""
        q = wp.zeros((self.H // 4, self.W // 4), dtype=wp.vec4, device=self.d)
        wp.launch(k_need, q.shape, [self.S, self.cam(cam), V, i, j, self.W, self.H, gain, q], device=self.d)
        return q.numpy()

    def near(self, times, now, V=None):
        """times: the frame each view was made for, in the order they are stored."""
        i = np.arange(len(times))
        t = np.asarray(times, float)
        a, b = i[t <= now], i[t > now]
        a, b = a[np.argsort(-t[a], kind="stable")][:self.sides], b[np.argsort(t[b], kind="stable")][:self.sides]      # asking dozens of views costs more than the light is worth
        v = np.concatenate([a, b]).astype(np.int32)
        o = Near()
        o.view, o.time = wp.array(v, dtype=wp.int32, device=self.d), wp.array(t[v].astype(np.float32), dtype=wp.float32, device=self.d)
        o.n, o.before, o.now, o.pose = len(v), len(a), float(now), self.alike
        far = np.zeros(max(len(v), 1), np.float32)
        if self.alike and V is not None and self.S.has_move:
            p = wp.clone(self.m1.points[::97]).numpy()
            far[:len(v)] = [np.median(np.linalg.norm(wp.clone(V.moving[int(k)][::97]).numpy() - p, axis=1)) / self.size for k in v]
        o.away = wp.array(far, dtype=wp.float32, device=self.d)
        return o

    def guess(self, V, cam, times, now):
        """The view other views would give at this camera, without storing it."""
        H, W = V.obj.shape[1:]
        q = wp.zeros((H, W), dtype=wp.vec4, device=self.d)
        wp.launch(k_fill, (H, W), [self.S, self.cam(cam), V, self.near(times, now, V), W, H, q], device=self.d)
        return q

    def patch(self, V, k, cam, pieces, soft=16):
        """View k with only these parts rendered: (x, y, picture)."""
        self.record(V, k, cam)
        V.fresh[k].zero_()
        for x, y, rgb in pieces:
            part = wp.array(np.ascontiguousarray(rgb[..., :3], np.float32), dtype=wp.vec3, device=self.d)
            wp.launch(k_paste, part.shape, [V.rgb[k], V.fresh[k], part, x, y, soft], device=self.d)

    def lens_rays(self, V, a, cam, todo, n, first, many, shutter):
        """Rays first..first+many for n pixels, spread over the moments the shutter is open."""
        if not shutter:
            wp.launch(k_lens, n, a + [todo, first, many, self.table, self.acc, self.var, self.soft], device=self.d)
            return
        cams, points, moments = shutter
        k = -(-many // moments)
        for m in range(moments):
            t = (m + .5) / moments * 2                         # 0 opens, 1 middle, 2 closes
            i = min(int(t), 1)
            c = self.cam({q: np.asarray(cams[i][q]) * (1 - t + i) + np.asarray(cams[i + 1][q]) * (t - i) for q in cams[0]})
            if points:
                wp.launch(k_between, len(points[0]), [points[i], points[i + 1], t - i, self.m1.points], device=self.d)
                self.m1.refit()
            wp.launch(k_lens, n, a[:1] + [c] + a[2:] + [todo, first + m * k, k, self.table, self.acc, self.var, self.soft], device=self.d)

    def picture(self, c):
        """Memory for the frame's own sharp picture, wide enough for the blur of things at infinity."""
        rim = min(int(np.ceil(c.coc)) + 2, 64)
        if getattr(self, "P", None) is None or not rim <= self.P.rim <= rim + 12:
            rim += 4                                           # the focus may move a little without new memory
            w, h = self.W + 2 * rim, self.H + 2 * rim
            z = lambda t, *s: wp.zeros(s or (h, w), dtype=t, device=self.d)
            P = self.P = Picture()
            P.rgb, P.obj, P.inv, P.nrm, P.rim = z(wp.vec4), z(wp.int32), z(wp.float32), z(wp.vec3), rim
            P.top, self.tops = z(wp.float32, (h + 7) // 8, (w + 7) // 8), z(wp.float32, (h + 7) // 8, (w + 7) // 8)
            self.acc1, self.var1 = z(wp.vec4, self.H, self.W), z(wp.vec3, self.H, self.W)
        return self.P

    def looked(self, V, a, c, n, many, rays, sharp):
        """The lens, mostly out of the picture. Returns how many rays the scene had to answer."""
        P, W, H, d = self.P, self.W, self.H, self.d
        self.tops.zero_()
        wp.launch(k_top, P.inv.shape, [P.inv, self.tops], device=d)
        wp.launch(k_reach, self.tops.shape, [self.tops, c.coc, c.focus, P.top], device=d)
        self.acc1.zero_()
        self.var1.zero_()
        part, total = -(-n // 4), 0                            # in parts: the list of lost rays has room for all of them
        if getattr(self, "lost", None) is None or len(self.lost) < part * rays:
            self.lost = wp.zeros(part * rays, dtype=wp.vec2i, device=d)
        for start in range(0, n, part):
            self.count.zero_()
            wp.launch(k_look, min(part, n - start), [c, W, P, self.todo, start, many, rays, sharp, self.table, self.acc, self.var, self.soft, self.count, self.lost], device=d)
            k = int(self.count.numpy()[0])
            if k:
                wp.launch(k_lost, k, a + [self.todo, self.lost, self.table, self.acc1, self.var1, self.soft], device=d)
            total += k
        wp.launch(k_join, n, [self.todo, many, self.acc, self.var, self.acc1, self.var1], device=d)
        return total

    def frame(self, V, cam, times, now, first=8, most=32, limit=.004, blur=.35, shutter=None, many=0, sharp=1.):
        """One output frame, linear light, left in GPU memory. Returns how many pixels needed how many lens rays.
        shutter: cameras and corner points of the moving triangles when it opens, half way, and when it closes.
        many: that many lens samples a pixel are looked up in the frame's own sharp picture first, and the scene is only asked for those of the
        first `first` that find nothing there. 0, or a shutter: every one is a ray through the scene."""
        W, H, d = self.W, self.H, self.d
        c = self.cam(cam)
        a = [self.S, c, V, self.near(times, now, V), W, H]
        self.tiles.zero_()
        many = 0 if shutter else many
        if many:
            P = self.picture(c)
            r = P.rim
            wp.launch(k_wide, P.obj.shape, a + [P, self.tiles], device=d)
            for p, q in ((P.rgb, self.out), (P.obj, self.obj), (P.inv, self.inv), (P.nrm, self.nrm)):
                wp.copy(q, p[r:r + H, r:r + W])
        else:
            wp.launch(k_first, (H, W), a + [self.out, self.obj, self.inv, self.nrm, self.tiles], device=d)
        if shutter:
            cams, tri = shutter
            points = [wp.array(q.reshape(-1, 3), dtype=wp.vec3, device=d) for q in tri] if self.S.has_move else None
            e = points or [wp.zeros(1, dtype=wp.vec3, device=d)] * 3
            far = wp.zeros_like(self.tiles)
            wp.launch(k_travel, (H // 4, W // 4), [self.S, c, self.cam(cams[0]), self.cam(cams[2]), e[0], e[2], W, H, far], device=d)
            v = far.numpy()
            wp.copy(self.tiles, wp.array(np.maximum(self.tiles.numpy(), v), dtype=wp.float32, device=d))
            self.moments = int(np.clip(np.ceil(v.max()), 1, 32))
            shutter = (cams, points, self.moments)
        self.count.zero_()
        wp.launch(k_hard, (H, W), [self.obj, self.inv, self.tiles, blur, self.count, self.todo], device=d)
        n = int(self.count.numpy()[0])
        m = 0
        if n and many:
            m = self.asked = self.looked(V, a, c, n, many, first, sharp)      # rays through the scene, besides the one per pixel
            wp.launch(k_put, n, [self.todo, self.acc, self.var, self.soft, self.out], device=d)
        elif n:
            self.soft.zero_()
            self.lens_rays(V, a, cam, self.todo, n, 0, first, shutter)
            self.count.zero_()
            wp.launch(k_more, n, [self.todo, self.var, self.soft, limit, self.count, self.more], device=d)
            m = int(self.count.numpy()[0])
            if m:
                self.lens_rays(V, a, cam, self.more, m, first if not shutter else -(-first // self.moments) * self.moments, most - first, shutter)
            wp.launch(k_put, n, [self.todo, self.acc, self.var, self.soft, self.out], device=d)
        self.count.zero_()
        wp.launch(k_doubt, (H, W), [self.out, self.count], device=d)
        self.doubt = int(self.count.numpy()[0])                # pixels nobody could answer
        for i in range(3 if self.doubt else 0):
            wp.launch(k_mend, (H, W), [self.out, self.obj, self.inv, self.nrm, int(i == 2), self.tmp], device=d)
            self.out, self.tmp = self.tmp, self.out
        return n, m

    def table_from(self, lut, lo, hi):
        self.lut, self.lo, self.hi = wp.array(lut, dtype=wp.vec3, device=self.d), lo, hi

    def show(self, rgb):
        """Takes a finished frame, linear light."""
        x = np.ones((self.H, self.W, 4), np.float32)
        x[..., :3] = rgb[..., :3]
        wp.copy(self.out, wp.array(x, dtype=wp.vec4, device=self.d))

    def mist(self, cam, start, depth, falloff, many=32):
        """The mist pass of the frame drawn last (needs the picture of `many` lens samples)."""
        q = wp.zeros((self.H, self.W), dtype=wp.float32, device=self.d)
        power = dict(QUADRATIC=2., LINEAR=1., INVERSE_QUADRATIC=.5)[falloff]
        c = self.cam(cam)
        wp.launch(k_mist, (self.H, self.W), [c, self.W, self.H, self.P, many if c.coc else 0, start, max(depth, 1e-6), power, self.table, q], device=self.d)
        return q.numpy()

    def shown(self, gain=1.):
        """The frame as bytes, through the view transform."""
        wp.launch(k_show, (self.H, self.W), [self.out, self.lut, self.lo, self.hi, gain, self.byte], device=self.d)
        return self.byte.numpy()
