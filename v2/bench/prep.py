# SPDX-License-Identifier: GPL-2.0-or-later
"""blender -b -P prep.py -- IN.blend OUT.blend WIDTH SAMPLES FSTOP(0: no depth of field) START END: a benchmark scene with depth of field, on the GPU"""
import bpy, sys
src, dst, w, spp, dof, a, b = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.open_mainfile(filepath=src); S = bpy.context.scene
S.render.resolution_x, S.render.resolution_y = int(w), int(w) * 9 // 16 // 2 * 2
S.cycles.samples = int(spp); S.cycles.device = 'GPU'; S.cycles.denoising_use_gpu = True; S.frame_start, S.frame_end = int(a), int(b)
d = S.camera.data.dof; d.use_dof = float(dof) > 0
if d.use_dof: d.aperture_fstop = float(dof); d.focus_distance = 3.6
bpy.ops.wm.save_as_mainfile(filepath=dst, copy=True)
