# SPDX-License-Identifier: GPL-2.0-or-later
"""Experiment 1, what a frame costs before the first useful sample. blender -b scene.blend -P v2/bench/cost.py -- OUT.json [--frames 5] --cycles-device OPTIX
Every variant renders the same moving frames, --repeat times over; medians and spread are reported, in seconds."""
import argparse, json, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import bpy
import numpy as np
import framethrift as ft
p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--frames", type=int, default=5); p.add_argument("--repeat", type=int, default=3)
a, _ = p.parse_known_args(sys.argv[sys.argv.index("--") + 1:])
S = bpy.context.scene; r, c = S.render, S.cycles
R = ft.Renderer(S, None); W, H = R.W, R.H; N = c.samples; T = {}
F = range(S.frame_start + 1, S.frame_start + 1 + a.frames)
exr, png = os.path.join(R.tmp, "c.exr"), os.path.join(R.tmp, "c.png")


def timed(name, fn, *q, **k):
    t = time.perf_counter(); x = fn(*q, **k); T.setdefault(name, []).append(time.perf_counter() - t); return x


def draw(name, spp, denoise, write=False, size=(W, H)):
    c.samples, c.use_denoising, r.resolution_x, r.resolution_y, r.filepath = spp, denoise, *size, exr
    s = r.image_settings; s.file_format, s.color_mode, s.color_depth, s.exr_codec = "OPEN_EXR", "RGBA", "16", "NONE"
    timed(name, bpy.ops.render.render, write_still=write)


def read():
    im = bpy.data.images.load(exr); x = np.empty(W * H * 4, np.float32); im.pixels.foreach_get(x); bpy.data.images.remove(im); return x.reshape(H, W, 4)[::-1].copy()


plan = [("tiny 64x36, 1 sample: start, sync, BVH", 1, False, False, (64, 36)), ("1 sample, no denoising, not written", 1, False, False, (W, H)), ("1 sample, denoised, not written", 1, True, False, (W, H)),
        ("1 sample, denoised, EXR written", 1, True, True, (W, H)), ("32 samples, denoised, not written", 32, True, False, (W, H))]
S.frame_set(S.frame_start); draw("warm up", 1, True, True); draw("warm up", 1, True, True)
closed = np.zeros((-(-H // ft.CELL), -(-W // ft.CELL)), bool)
for _ in range(a.repeat):
    for q in plan:                                             # one variant at a time: switching costs extra
        S.frame_set(F[0] - 1); draw("switch", *q[1:])
        for f in F:
            timed("frame_set", S.frame_set, f); draw(*q)
            if q[3]:
                img = timed("EXR read into numpy", read); timed("PNG encoded and written", R.save, img, png)
    c.samples, c.use_denoising, r.resolution_x, r.resolution_y = N, True, W, H
    for f in F:
        R.now = None; R.seek(f); g = timed("framethrift: read geometry", ft.Geometry); timed("framethrift: rasterise", R.visibility, g); timed("framethrift: audit render", R.small, 4)
    for f in F:
        R.now = None; R.seek(f); timed("framethrift: masked repair with nothing to repair", R.masked, closed)
q = {k: dict(median=round(float(np.median(v)), 4), low=round(min(v), 4), high=round(max(v), 4), n=len(v)) for k, v in T.items()}
json.dump(dict(blender=bpy.app.version_string, size=[W, H], samples=N, denoiser=c.denoiser, parts=q), open(a.out, "w"), indent=1)
print("COST", json.dumps(q), flush=True)
