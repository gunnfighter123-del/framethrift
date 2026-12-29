# SPDX-License-Identifier: GPL-2.0-or-later
"""What does denoising cost on this machine? blender -b scene.blend -P bench/denoise.py -- --cycles-device OPTIX"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy
import numpy as np
S = bpy.context.scene; c = S.cycles; p = bpy.context.preferences.addons["cycles"].preferences
print("DENOISE", bpy.app.version_string, S.render.resolution_x, S.render.resolution_y, c.samples, c.device, "| preferences:", p.compute_device_type, [(d.name, d.type, d.use) for d in p.devices], flush=True)
import framethrift as ft
R = ft.Renderer(S, None); R.seek(S.frame_start)
print("DENOISE after framethrift:", p.compute_device_type, [(d.name, d.type, d.use) for d in p.devices], flush=True)
closed = np.zeros((-(-R.H // ft.CELL), -(-R.W // ft.CELL)), bool); keep = {}


def line(name, on, kind="OPENIMAGEDENOISE", gpu=True):
    try: c.use_denoising, c.denoiser = on, kind; c.denoising_use_gpu = gpu
    except TypeError as e: print("DENOISE", name, "not available", e); return
    R.full(); t = time.time(); keep[name] = R.full(); a = time.time() - t; t = time.time(); R.masked(closed); b = time.time() - t; t = time.time(); R.small(4)
    print(f"DENOISE {name:22} full {a:.2f} s, mask closed {b:.2f} s, quarter {time.time() - t:.2f} s", flush=True)


line("off", False); line("OIDN on the CPU", True, gpu=False); line("OIDN on the GPU", True); line("OptiX", True, "OPTIX")
for k in keep: print(f"DENOISE {k:22} against OIDN on the CPU: {10 * np.log10(1 / max(1e-9, np.mean((ft.tone(keep[k]) - ft.tone(keep['OIDN on the CPU'])) ** 2))):.1f} dB")
