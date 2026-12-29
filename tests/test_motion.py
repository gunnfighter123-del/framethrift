# SPDX-License-Identifier: GPL-2.0-or-later
"""python -m unittest discover tests     (needs the bpy module, or run inside Blender)"""
import math, os, sys, tempfile, unittest
import bpy
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import framethrift as ft
import motionblur as mb


def scene(blur=True, **settings):
    """A bright square that crosses a grey wall, 96x64, cheap to render."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene
    r = S.render
    r.engine, r.resolution_x, r.resolution_y = "CYCLES", 96, 64
    S.cycles.samples, S.cycles.use_adaptive_sampling, S.cycles.use_denoising, S.cycles.max_bounces = 256, False, False, 0
    S.view_settings.view_transform = "Raw"
    S.frame_start, S.frame_end = 1, 9
    r.use_motion_blur = blur
    for k, v in settings.items():
        setattr(r, k, v)

    def plate(name, size, z, colour):
        bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
        ob, m = bpy.context.object, bpy.data.materials.new(name)
        m.use_nodes = True
        N = m.node_tree.nodes
        N.clear()
        e, o = N.new("ShaderNodeEmission"), N.new("ShaderNodeOutputMaterial")
        e.inputs["Color"].default_value = (*colour, 1)
        m.node_tree.links.new(e.outputs[0], o.inputs["Surface"])
        ob.data.materials.append(m)
        ob.name = name
        return ob
    plate("wall", 40, 0, (.2, .2, .2))
    ob = plate("square", 1.5, 1, (.9, .5, .1))
    for f, x in ((1, -2.), (9, 2.)):
        ob.location.x = x
        ob.keyframe_insert("location", frame=f)
    bpy.ops.object.camera_add(location=(0, 0, 10))
    S.camera = bpy.context.object
    bpy.context.view_layer.update()
    return S, ob


def job(**k):
    a = type("A", (), dict(out=tempfile.mkdtemp(), start=None, end=None, stride=8, threshold=.05, audit=0, split=.5, resume=False) | k)()
    J = mb.BlurJob(a)
    J.done, J.overhead, J.t_full = set(), 0, 1
    return J


@unittest.skipUnless(mb.LIB, "no compiled library for this system")
class Exposure(unittest.TestCase):
    def test_equals_cycles_for_every_shutter(self):
        for lens, settings in (("PERSP", dict(motion_blur_shutter=.5)), ("ORTHO", {}),
                               *(("PERSP", q) for q in (dict(motion_blur_shutter=1.), dict(motion_blur_position="START"), dict(motion_blur_position="END")))):
            with self.subTest(lens, **settings):
                scene(**settings)[0].camera.data.type = lens
                J = job()
                A, B, T = J.key(1), J.key(9), J.frame(5)
                got = J.combine(T, A, B)[0]
                J.R.seek(5)
                want = J.R.full()
                self.assertGreater(T.moments, 3)
                # along the motion; across it an edge is only known to a pixel, as in the frames without blur
                d = np.abs(got - want)[24:40, :, :3]
                self.assertLess(d.max(), .12)          # five times the noise of 256 samples
                self.assertLess(d.mean(), .008)

    def test_sharp_where_nothing_moves(self):
        S, ob = scene()
        ob.animation_data_clear()
        J = job()
        A, B, T = J.key(1), J.key(9), J.frame(5)
        got, hole, moved = J.combine(T, A, B)
        self.assertEqual(T.moments, 1)
        self.assertFalse(hole.any() or moved.any())
        np.testing.assert_allclose(got, A.img, atol=2e-3)

    def test_object_with_blur_switched_off_stays_sharp(self):
        S, ob = scene()
        ob.cycles.use_motion_blur = False
        J = job()
        self.assertEqual((J.combine(T := J.frame(5), J.key(1), J.key(9)), T.moments)[1], 1)

    def test_outlines_are_smooth_in_slow_motion(self):
        """An edge that moves by a fraction of a pixel must not turn into a staircase."""
        S, ob = scene(motion_blur_shutter=1.)
        ob.rotation_euler.z = .1
        for f, x in ((1, -.1), (9, .1)):
            ob.location.x = x
            ob.keyframe_insert("location", frame=f)
        J = job()
        A, B = J.key(1), J.key(9)
        got = J.combine(J.frame(9), A, B)[0]             # between key frames an outline is as good as without motion blur
        J.R.seek(9)
        self.assertLess(np.abs(got - J.R.full())[..., :3].max(), .2)

    def test_unseen_background_is_reported(self):
        S, ob = scene()
        ob.animation_data_clear()
        ob.location.x = 0
        J = job()
        A, B = J.key(1), J.key(9)
        ob.location.x = 3
        J.R.now = None
        hole = J.combine(J.frame(5), A, B)[1]
        self.assertGreater(hole[32, 48], .99)

    def test_mask_follows_a_moving_camera(self):
        """Repaired cells must equal the full render while the camera turns quickly, also when it is scaled."""
        S, ob = scene(motion_blur_shutter=1.)
        c = S.camera
        c.scale = 2, 2, 2
        for f, a in ((1, -.4), (9, .4)):
            c.rotation_euler = 0, a, a
            c.keyframe_insert("rotation_euler", frame=f)
        J = job()
        J.R.seek(5)
        want = J.R.full()
        bad = np.zeros((8, 12), bool)
        bad[2:5, 3:8] = True
        new = J.R.masked(ft.opened(bad))
        m = ft.weight(bad, 64, 96) > 0
        self.assertLess(np.abs(ft.box_blur(new - want, 1))[m][:, :3].max(), .06)

    def test_a_cut_between_cameras(self):
        for where in ("START", "CENTER", "END"):
            with self.subTest(where):
                S, ob = scene(motion_blur_position=where, motion_blur_shutter=1.)
                first = S.camera
                bpy.ops.object.camera_add(location=(1, 1, 14))
                for f, c in ((1, first), (5, bpy.context.object)):
                    S.timeline_markers.new("cut", frame=f).camera = c
                J = job()
                for f in (4, 5):
                    got = J.combine(J.frame(f), J.key(1), J.key(9))[0]
                    J.R.seek(f)
                    self.assertLess(np.abs(got - J.R.full())[..., :3].mean(), .012)

    def test_without_library_frames_are_rendered_in_full(self):
        S, ob = scene()
        lib, mb.LIB = mb.LIB, None
        try:
            J = job()
            J.run()
        finally:
            mb.LIB = lib
        self.assertEqual([(q["frame"], q["how"]) for q in J.log], [(f, "full") for f in range(1, 10)])

    def test_every_frame_is_written(self):
        scene()
        J = job(audit=4, stride=4)
        J.run()
        self.assertEqual(sorted(os.listdir(J.a.out)), [f"{f:04d}.png" for f in range(1, 10)] + ["report.json", "settings.json"])
        self.assertTrue(all(q["shaded"] >= 0 for q in J.log))


if __name__ == "__main__":
    unittest.main()
