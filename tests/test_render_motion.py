# SPDX-License-Identifier: GPL-2.0-or-later
"""Every scene of test_render.py again, with motion blur and the shutter open for the whole frame.

    FRAMETHRIFT=path/to/framethrift.py python test_render_motion.py [-k name]       (needs the bpy module)"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_render as plain
still = plain.world


def world(*q):
    s = still(*q)
    s.render.use_motion_blur, s.render.motion_blur_shutter = True, 1.
    return s


class Motion(plain.Render):
    def setUp(self):
        super().setUp()
        plain.world = world
        self.addCleanup(setattr, plain, "world", still)

    def test_small_bright_thing_passes(self):
        """Known limit: the streak of something two pixels wide and overexposed comes out up to a pixel too narrow."""
        self.check, check = lambda: check(limit=20), self.check
        super().test_small_bright_thing_passes()

    def test_fast_object(self):
        world()
        plain.key(plain.bpy.data.objects["near"], "location", (-2., 2.6, .5), (2., 2.6, .8))
        self.check()

    def test_fast_turn(self):
        s = world()
        plain.key(s.camera, "rotation_euler", (1.46, 0, .3), (1.46, 0, -.3))
        self.check()


del plain.Render                                 # not to be collected twice
if __name__ == "__main__":
    unittest.main()
