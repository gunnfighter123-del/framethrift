# SPDX-License-Identifier: GPL-2.0-or-later
"""A realistic scene with a slow camera move. The scene is "Italian Flat" by Flavio Della Tommasa, CC-BY, from Blender's own demo files:
    https://download.blender.org/demo/cycles/flat-archiviz.blend
    blender -b flat-archiviz.blend -P bench/flat.py -- shot.blend [--size 1920] [--samples 128] [--frames 96]
Changed from the original: the camera moves, the picture is a little brighter, the compositor is off."""
import argparse, sys
import bpy
from mathutils import Vector, Matrix
p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("--size", type=int, default=1920); p.add_argument("--samples", type=int, default=128); p.add_argument("--frames", type=int, default=96)
p.add_argument("--device", default="GPU", choices=("GPU", "CPU"))
a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
S = bpy.context.scene; r = S.render
r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = a.size, a.size * 9 // 16, 100, 24
r.use_compositing = r.use_sequencer = r.use_border = r.use_motion_blur = False; r.use_persistent_data = True
r.image_settings.file_format = "PNG"
c = S.cycles; c.samples, c.device, c.use_denoising, c.denoiser = a.samples, a.device, True, "OPENIMAGEDENOISE"
if a.device == "GPU": c.denoising_use_gpu = True
S.view_settings.exposure += .8
S.frame_start, S.frame_end = 1, a.frames
cam = next(o for o in S.objects if o.name.strip() == "Cam Sofa Back"); S.camera = cam
cam.animation_data_clear()
world = cam.matrix_world.copy(); cam.parent = None; cam.constraints.clear(); cam.matrix_world = world
axis = world.to_3x3().normalized()
turn = Matrix.Rotation(.045, 3, "Z") @ axis                         # a little to the left, away from the edge of a wall
cam.rotation_mode = "QUATERNION"; cam.rotation_quaternion = turn.to_quaternion()
cut = cam.data.clip_start + .3                                       # the original looks through a wall by clipping it: keep the cut in place
for f, side, ahead in ((1, .25, .3), (a.frames, .45, 1.3)):          # sideways and forward
    cam.location = world.translation + axis @ Vector((side, .03, -ahead)); cam.data.clip_start = cut - ahead
    cam.keyframe_insert("location", frame=f); cam.data.keyframe_insert("clip_start", frame=f)
for owner in (cam, cam.data):
    act = owner.animation_data.action
    for q in act.fcurves if hasattr(act, "fcurves") else [q for l in act.layers for s in l.strips for b in s.channelbags for q in b.fcurves]:
        for k in q.keyframe_points: k.interpolation = "LINEAR"
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(a.out) if a.out.startswith("//") else __import__("os").path.abspath(a.out), copy=True)
print("SHOT saved", a.out, tuple(round(x, 2) for x in cam.location), cam.data.dof.use_dof, cam.data.dof.focus_distance, flush=True)
