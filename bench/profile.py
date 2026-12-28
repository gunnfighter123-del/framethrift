# SPDX-License-Identifier: GPL-2.0-or-later
"""Where the time of one frame goes: blender -b scene.blend -P bench/profile.py -- [--cycles-device OPTIX] [--first 5] [--size 1920]
Every line is the median of three runs, in seconds."""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy
import numpy as np
import framethrift as ft
p = argparse.ArgumentParser(); p.add_argument("--first", type=int, default=5); p.add_argument("--size", type=int); p.add_argument("--samples", type=int)
a, _ = p.parse_known_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
S = bpy.context.scene
if a.size: S.render.resolution_x, S.render.resolution_y = a.size, a.size * 9 // 16 // 2 * 2
if a.samples: S.cycles.samples = a.samples
R = ft.Renderer(S, None); c = S.cycles; f = a.first
print("PROFILE", bpy.app.version_string, S.cycles.device, R.W, R.H, c.samples, "samples, denoiser", c.denoiser, "on GPU", getattr(c, "denoising_use_gpu", None), "native", bool(ft.NATIVE), flush=True)
out = os.path.join(R.tmp, "x.png"); closed = np.zeros((-(-R.H // ft.CELL), -(-R.W // ft.CELL)), bool); some = closed.copy(); some[::4, ::4] = True


def line(name, fn, before=None, n=3):
    t = []
    for _ in range(n):
        if before: before()
        q = time.time(); r = fn(); t.append(time.time() - q)
    print(f"PROFILE {name:44} {np.median(t):.3f}   {[round(x, 3) for x in t]}", flush=True); return r


def step():
    global f
    f += 1; R.seek(f)


def bare(write):
    S.render.filepath = os.path.join(R.tmp, "y.exr"); bpy.ops.render.render(write_still=write, scene=S.name)


R.seek(f); R.full()
line("move the scene one frame", step)
img = line("full frame, same scene state", R.full)
line("full frame, after moving", R.full, step)
line("  same without writing the EXR", lambda: bare(False))
line("  same with writing, without reading", lambda: bare(True))
n = c.samples; c.samples = 1; line("  1 sample", R.full); c.samples = n
d = c.use_denoising; c.use_denoising = False; line("  no denoising", R.full); c.samples = 1; line("  1 sample, no denoising", R.full); c.samples, c.use_denoising = n, d
line("quarter size, repeated", lambda: R.small(4)); line("quarter size, right after a full one", lambda: R.small(4), R.full); line("full size, right after a quarter one", R.full, lambda: R.small(4))
line("mask, everything closed", lambda: R.masked(closed)); line("mask, 1 cell of 16 open", lambda: R.masked(some)); line("mask closed, after moving", lambda: R.masked(closed), step)
n = c.samples; c.samples = 1; line("  closed, 1 sample", lambda: R.masked(closed)); c.samples = n
d = c.use_denoising; c.use_denoising = False; line("  closed, no denoising", lambda: R.masked(closed)); c.use_denoising = d
print("PROFILE adaptive sampling as the file has it:", c.use_adaptive_sampling, round(c.adaptive_threshold, 6), c.adaptive_min_samples, flush=True)
q = c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples
for on, th, lo in ((False, .01, 0), (True, 1e-5, 1), (True, q[1], 1)):
    c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples = on, th, lo
    line(f"  closed, adaptive {on} {th:g} from {lo}", lambda: R.masked(closed))
c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples = q
one = closed.copy(); one[0, 0] = True; line("  1 cell open in a corner, so 8x8 pixels rendered", lambda: R.masked(one))
line("full after a mask", R.full, lambda: R.masked(closed))
line("write PNG", lambda: R.save(img, out)); line("read geometry", ft.Geometry)
A, B = ft.Frame(R, a.first), ft.Frame(R, a.first + 4); R.seek(a.first); A.img = R.full(); R.seek(a.first + 4); B.img = R.full()
line("rasterise", lambda: R.visibility(A.geo)); T = ft.Frame(R, a.first + 2); line("combine", lambda: ft.combine(T, A, B, .05))
