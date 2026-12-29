# SPDX-License-Identifier: GPL-2.0-or-later
"""Renders every frame in full: blender -b scene.blend -P reference.py -- OUT_DIR SEED [STEP]"""
import bpy, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import framethrift as ft
a = sys.argv[sys.argv.index("--") + 1:]; out, seed, step = os.path.abspath(a[0]), int(a[1]), int(a[2]) if len(a) > 2 else 1; os.makedirs(out, exist_ok=True)
S = bpy.context.scene; own = getattr(S.cycles, "denoising_use_gpu", None); R = ft.Renderer(S, None)
if own is not None: S.cycles.denoising_use_gpu = own          # full renders keep the setting of the file
S.cycles.seed = seed; T = []; t0 = time.time()
for f in range(S.frame_start, S.frame_end + 1, step): t = time.time(); R.seek(f); R.save(R.full(), f"{out}/{f:04d}.png"); T.append(time.time() - t)
json.dump(dict(total=time.time() - t0, frames=T), open(out + "/time.json", "w")); print("REF", out, sum(T))
