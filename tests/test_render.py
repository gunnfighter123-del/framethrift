# SPDX-License-Identifier: GPL-2.0-or-later
"""End-to-end tests: small animations rendered twice, by framethrift and in full, and compared.

    FRAMETHRIFT=path/to/framethrift.py python test_render.py [-k name]       (needs the bpy module)

Both use the same samples and seed, so what remains is the error of the reuse. A test fails when any 8x8 block of any
frame is off by more than LIMIT of 255 levels on average. The tool itself repairs from about 8 levels on (--threshold .05)."""
import contextlib, importlib.util, io, json, math, os, shutil, sys, tempfile, re, types, unittest
import bpy
import numpy as np

LIMIT, W, H, LAST, SPP = 14, 160, 96, 9, 24
PATH = os.environ.get("FRAMETHRIFT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "framethrift.py")
spec = importlib.util.spec_from_file_location("framethrift", PATH)
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)


# ---------------------------------------------------------------- scenes

def material(name, a, b=None, scale=3., rough=.7, metal=0., glass=0., emit=0.):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    p = n["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*a, 1)
    p.inputs["Roughness"].default_value, p.inputs["Metallic"].default_value = rough, metal
    p.inputs["Transmission Weight"].default_value = glass
    if emit:
        p.inputs["Emission Color"].default_value, p.inputs["Emission Strength"].default_value = (*a, 1), emit
    if b:
        c, t = n.new("ShaderNodeTexChecker"), n.new("ShaderNodeTexCoord")
        c.inputs["Scale"].default_value = scale
        c.inputs["Color1"].default_value, c.inputs["Color2"].default_value = (*a, 1), (*b, 1)
        l.new(t.outputs["Object"], c.inputs["Vector"])
        l.new(c.outputs[0], p.inputs["Base Color"])
    return m


def link(ob, coll=None):
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


def cube(name, loc, size, m, coll=None):
    v = [(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]
    me = bpy.data.meshes.new(name)
    me.from_pydata([[a * b for a, b in zip(p, size)] for p in v], [],
                   [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    o.location = loc
    return link(o, coll)


def plane(name, loc, size, m, cuts=1):
    n = cuts + 1
    v = [((i / cuts - .5) * size[0], 0, (j / cuts - .5) * size[1]) for j in range(n) for i in range(n)]
    f = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(cuts) for i in range(cuts)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    o.location = loc
    return link(o)


def key(o, path, first, last, end=LAST):
    for f, v in ((1, first), (end, last)):
        setattr(o, path, v)
        o.keyframe_insert(path, frame=f)


def world(offset=(0, 0, 0)):
    """Two textured walls, a floor, two boxes, one lamp and a camera that drifts sideways."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.render.resolution_x, s.render.resolution_y = W, H
    s.frame_start, s.frame_end = 1, LAST
    c = s.cycles
    c.samples, c.use_denoising, c.max_bounces, c.use_adaptive_sampling, c.seed = SPP, True, 3, False, 0
    s.view_settings.view_transform = "Standard"
    s.world = bpy.data.worlds.new("w")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs[0].default_value = (.35, .4, .5, 1)
    s.world.node_tree.nodes["Background"].inputs[1].default_value = .4
    at = lambda x, y, z: (x + offset[0], y + offset[1], z + offset[2])
    cube("floor", at(0, 3, -.05), (9, 9, .1), material("floor", (.45, .3, .2), (.2, .12, .08)))
    cube("back", at(0, 6, 1.5), (9, .1, 5), material("wall", (.3, .45, .4), (.5, .55, .5)))
    cube("near", at(-.7, 2.6, .5), (.6, .6, 1), material("red", (.6, .1, .08), (.35, .05, .05), 5))
    cube("far", at(.8, 4.2, .6), (.7, .7, 1.2), material("blue", (.1, .2, .6), (.05, .1, .3), 5))
    l = bpy.data.lights.new("lamp", "AREA")
    l.energy, l.size = 220, 1.2
    lamp = link(bpy.data.objects.new("lamp", l))
    lamp.location = at(-1.5, 1, 4)
    lamp.rotation_euler = (math.radians(35), 0, 0)
    cam = s.camera = link(bpy.data.objects.new("cam", bpy.data.cameras.new("cam")))
    cam.data.lens = 30
    cam.rotation_euler = (math.radians(84), 0, 0)
    key(cam, "location", at(-.25, -1.6, 1.3), at(.25, -1.6, 1.3))
    return s


# ---------------------------------------------------------------- measuring

def load(path):
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = "Non-Color"
    w, h = im.size
    px = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(px)
    bpy.data.images.remove(im)
    return px.reshape(h, w, 4)[::-1] * 255


def plain_exr(path):
    """Channels of a ZIP compressed EXR, read independently of how the tool writes it."""
    import struct, zlib
    with open(path, "rb") as h:
        raw, at, head = h.read(), 8, {}
    while raw[at]:
        name, kind, rest = raw[at:].split(b"\0", 2)
        at += len(name) + len(kind) + 2
        n, = struct.unpack_from("<i", raw, at)
        head[name.decode()] = raw[at + 4:at + 4 + n]
        at += 4 + n
    x0, y0, x1, y1 = struct.unpack("<4i", head["dataWindow"])
    W, H = x1 + 1, y1 + 1
    names = re.findall(r"[A-Za-z][\w .]*(?=\0)", head["channels"].decode("latin1"))
    out = []
    for q in struct.unpack_from(f"<{-(-H // 16)}Q", raw, at + 1):
        y, n = struct.unpack_from("<2i", raw, q)
        z, size = raw[q + 8:q + 8 + n], min(16, H - y) * W * len(names) * 2
        if n < size:
            t = np.frombuffer(zlib.decompress(z), np.uint8).astype(np.int64)
            t[1:] -= 128
            t = (np.cumsum(t) % 256).astype(np.uint8)
            half = np.empty(size, np.uint8)
            half[0::2], half[1::2] = t[:(size + 1) // 2], t[(size + 1) // 2:]
            z = half.tobytes()
        out.append(np.frombuffer(z, "<f2").reshape(-1, len(names), W))
    a = np.concatenate(out).astype(np.float32)
    return {n: a[:, k] for k, n in enumerate(names)}


def full(out, first=1, last=LAST, step=1):
    s = bpy.context.scene
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA" if s.render.film_transparent else "RGB"
    s.render.use_persistent_data = True
    for f in range(first, last + 1, step):
        s.frame_set(f)
        s.render.filepath = f"{out}/{f:04d}.png"
        bpy.ops.render.render(write_still=True)


def worst(a, b):
    """Largest mean error of an 8x8 block in levels, any channel, over all frames of folder b. Returns (levels, frame)."""
    top = (0., None)
    for n in sorted(os.listdir(b)):
        if n.endswith(".png"):
            x, y = load(f"{a}/{n}"), load(f"{b}/{n}")
            assert x.shape == y.shape, f"{n}: size {x.shape[1]}x{x.shape[0]} instead of {y.shape[1]}x{y.shape[0]}"
            for q in (x, y):                                # colour under zero alpha is not part of the picture
                q[..., :3] *= q[..., 3:] / 255
            d = x - y
            h, w = d.shape[0] // 8 * 8, d.shape[1] // 8 * 8
            e = float(np.abs(d[:h, :w].reshape(h // 8, 8, w // 8, 8, 4).mean((1, 3))).max())
            top = max(top, (e, n))
    return top


class Render(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="ft-test-")

    def tearDown(self):
        bpy.app.handlers.frame_change_pre.clear()
        keep = os.environ.get("KEEP")
        if keep:
            shutil.copytree(self.dir, os.path.join(keep, self._testMethodName), dirs_exist_ok=True)
        shutil.rmtree(self.dir, ignore_errors=True)

    def tool(self, *options):
        """Frames this small cost next to nothing, so the tool would rightly give up reusing them, and a test of
        the reuse would test nothing. Pretend that a repair call is free."""
        self.real, ft.Job.measure_overhead = ft.Job.measure_overhead, lambda job, F: setattr(job, "overhead", 0.)
        self.addCleanup(setattr, ft.Job, "measure_overhead", self.real)
        if hasattr(ft.Job, "tried"):
            tried = ft.Job.tried
            ft.Job.tried = lambda job, *q: (*tried(job, *q)[:3], True)
            self.addCleanup(setattr, ft.Job, "tried", tried)
        with contextlib.redirect_stdout(io.StringIO()):
            ft.main(["--out", self.dir + "/tool", "--split", "1", *options])     # reuse whatever it can, right or wrong

    def check(self, limit=LIMIT, reuse=True, options=()):
        """Renders the current scene both ways. The full render comes from a saved copy, untouched by the tool."""
        blend = self.dir + "/scene.blend"
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        os.makedirs(self.dir + "/full")
        before = open(blend, "rb").read()
        handlers = list(bpy.app.handlers.frame_change_pre)
        full(self.dir + "/full")
        bpy.ops.wm.open_mainfile(filepath=blend)
        for h in handlers:
            if h not in bpy.app.handlers.frame_change_pre:
                bpy.app.handlers.frame_change_pre.append(h)
        self.tool(*options)
        self.assertEqual(before, open(blend, "rb").read(), "the tool changed the user's file")
        self.assertEqual(sorted(n for n in os.listdir(self.dir + "/tool") if n.endswith(".png")), sorted(os.listdir(self.dir + "/full")))
        with open(self.dir + "/tool/report.json") as h:
            share = json.load(h)["path_traced_share"]
        e, name = worst(self.dir + "/tool", self.dir + "/full")
        print(f"\n    {self._testMethodName}: worst block {e:.1f} levels in {name}, {100 * share:.0f}% path traced", end=" ", flush=True)
        self.assertLess(e, limit, f"worst block is off by {e:.1f} levels in {name}")
        if reuse:
            self.assertLess(share, .95, "nothing was reused")

    # ---- cameras

    def test_plain_camera_move(self):
        world()
        self.check()

    def test_without_compiled_library(self):
        lib, ft.NATIVE = getattr(ft, "NATIVE", None), None
        try:
            world()
            self.check()
        finally:
            ft.NATIVE = lib

    def test_orthographic_camera(self):
        cam = world().camera
        cam.data.type, cam.data.ortho_scale = "ORTHO", 4
        # sideways moves shift every depth alike in this projection; a turn does not
        key(cam, "rotation_euler", (math.radians(84), 0, .08), (math.radians(84), 0, -.08))
        key(bpy.data.objects["near"], "location", (-.7, 2.6, .5), (.3, 2.6, .5))
        self.check()

    def test_shifted_lens(self):
        c = world().camera.data
        c.shift_x, c.shift_y = .25, -.15
        self.check()

    def test_wide_aperture_with_object_at_the_lens(self):
        s = world()
        cube("post", (.32, -1.2, 1.3), (.05, .05, 1), material("post", (.8, .7, .2)))
        d = s.camera.data.dof
        d.use_dof, d.focus_distance, d.aperture_fstop = True, 4.2, .4
        self.check()

    def test_panoramic_camera_is_right_or_refused(self):
        s = world()
        s.camera.data.type = "PANO"
        try:
            self.check(reuse=False)
        except SystemExit as e:
            self.assertTrue(str(e))

    def test_far_from_the_origin(self):
        world((4000, -3000, 0))
        self.check()

    def test_cut_between_two_cameras(self):
        s = world()
        o = link(bpy.data.objects.new("cam2", bpy.data.cameras.new("cam2")))
        o.location, o.rotation_euler = (2.5, 0, 2.2), (math.radians(70), 0, math.radians(35))
        for f, c in ((1, s.camera), (6, o)):
            s.timeline_markers.new(f"m{f}", frame=f).camera = c
        self.check(reuse=False)

    def test_odd_size_and_percentage(self):
        s = world()
        s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 347, 203, 50
        self.check()

    # ---- what is in the picture

    def test_transparent_film(self):
        s = world()
        s.render.film_transparent = True
        bpy.data.objects.remove(bpy.data.objects["back"])
        key(bpy.data.objects["far"], "location", (.8, 4.2, .6), (.2, 4.2, 1.1))
        self.check()

    def test_object_hidden_in_viewport_but_rendered(self):
        world()
        o = cube("ghost", (0, 2, 1.2), (.5, .5, .5), material("green", (.1, .6, .1)))
        key(o, "location", (-1, 2, 1.4), (1, 2, 1.4))
        o.hide_viewport = True
        self.check(reuse=False)

    def test_collection_hidden_in_render(self):
        s = world()
        c = bpy.data.collections.new("helpers")
        s.collection.children.link(c)
        cube("helper", (0, 1.6, 1.2), (1.2, .1, 1.2), material("helper", (1, 0, 1)), c)
        c.hide_render = True
        self.check()

    def test_viewport_modifier_differs_from_render(self):
        world()
        m = bpy.data.objects["near"].modifiers.new("a", "ARRAY")
        m.count, m.show_viewport = 3, False
        self.check()

    def test_geometry_nodes_instances(self):
        world()
        o = cube("scatter", (0, 3.2, .3), (2.6, .1, .8), material("yellow", (.7, .6, .1)))
        g = bpy.data.node_groups.new("scatter", "GeometryNodeTree")
        for d in ("INPUT", "OUTPUT"):
            g.interface.new_socket("Geometry", in_out=d, socket_type="NodeSocketGeometry")
        N, L = g.nodes, g.links
        a, z, p, i, c = (N.new(x) for x in ("NodeGroupInput", "NodeGroupOutput", "GeometryNodeDistributePointsOnFaces", "GeometryNodeInstanceOnPoints", "GeometryNodeMeshCube"))
        c.inputs["Size"].default_value = (.12, .12, .12)
        p.inputs["Density"].default_value = 12
        L.new(a.outputs[0], p.inputs[0]); L.new(p.outputs["Points"], i.inputs["Points"]); L.new(c.outputs[0], i.inputs["Instance"]); L.new(i.outputs[0], z.inputs[0])
        o.modifiers.new("n", "NODES").node_group = g
        self.check()

    # ---- many small moving things, rendered on their own

    def dust(self, n=40, glow=3.):
        rng = np.random.default_rng(3)
        mats = material("dust", (.8, .8, .8)), material("spark", (1, .4, .1), emit=glow)
        for i in range(n):
            x, y, z = rng.uniform((-1.5, 1.2, .1), (1.5, 5, 2.2))
            o = cube(f"dust{i}", (x, y, z), (.05, .05, .05), mats[i % 2])
            key(o, "location", (x, y, z), (x + rng.uniform(-.8, .8), y, z + rng.uniform(-.8, .8)))

    def sprinkled(self, **k):
        self.check(**k)
        with open(self.dir + "/tool/report.json") as h:
            self.assertGreater(json.load(h)["seconds"]["specks"], 0, "the dust was not rendered on its own")

    def test_dust(self):
        world()
        self.dust()
        self.sprinkled()

    def test_dust_with_transparent_film_and_depth_of_field(self):
        s = world()
        s.render.film_transparent = True
        bpy.data.objects.remove(bpy.data.objects["back"])
        d = s.camera.data.dof
        d.use_dof, d.focus_distance, d.aperture_fstop = True, 4., 1.
        self.dust()
        self.sprinkled(reuse=not s.render.use_motion_blur)     # with motion blur little is reused on transparent film, dust or not

    def test_dust_and_resume(self):
        world()
        self.dust()
        self.sprinkled()
        for f in (3, 4, 9):
            os.remove(f"{self.dir}/tool/{f:04d}.png")
        bpy.ops.wm.open_mainfile(filepath=self.dir + "/scene.blend")
        self.tool("--resume")
        self.assertLess(worst(self.dir + "/tool", self.dir + "/full")[0], LIMIT)

    def test_moving_instances_on_a_visible_object(self):
        world()
        o = cube("scatter", (0, 3.2, .3), (2.6, .1, .8), material("yellow", (.7, .6, .1)))
        g = bpy.data.node_groups.new("scatter", "GeometryNodeTree")
        for d in ("INPUT", "OUTPUT"):
            g.interface.new_socket("Geometry", in_out=d, socket_type="NodeSocketGeometry")
        N, L = g.nodes, g.links
        a, z, p, i, c, t, m, v, j = (N.new(x) for x in ("NodeGroupInput", "NodeGroupOutput", "GeometryNodeDistributePointsOnFaces", "GeometryNodeInstanceOnPoints", "GeometryNodeMeshCube",
                                                        "GeometryNodeInputSceneTime", "GeometryNodeTranslateInstances", "ShaderNodeCombineXYZ", "GeometryNodeJoinGeometry"))
        c.inputs["Size"].default_value = (.05, .05, .05)
        p.inputs["Density"].default_value = 12
        L.new(a.outputs[0], p.inputs[0]); L.new(p.outputs["Points"], i.inputs["Points"]); L.new(c.outputs[0], i.inputs["Instance"]); L.new(i.outputs[0], m.inputs[0])
        L.new(t.outputs["Seconds"], v.inputs["Z"]); L.new(v.outputs[0], m.inputs["Translation"])
        L.new(m.outputs[0], j.inputs[0]); L.new(a.outputs[0], j.inputs[0]); L.new(j.outputs[0], z.inputs[0])
        o.modifiers.new("n", "NODES").node_group = g
        self.sprinkled(reuse=False)

    def test_dark_gradient_has_no_bands(self):
        """The scene asks for dithering, so the picture must not consist of flat steps."""
        s = world()
        s.render.dither_intensity = 1
        path = self.dir + "/a.png"
        R = ft.Renderer(s, None)
        img = np.ones((R.H, R.W, 4), np.float32)
        img[..., :3] = np.linspace(.002, .004, R.W)[None, :, None]
        R.save(img, path)
        got, want = load(path)[..., 0], np.linspace(.002, .004, R.W) * 12.92 * 255
        self.assertLess(np.abs(got.mean(0) - want)[:int(R.W * .5)].max(), .25)
        self.assertGreater(got.std(0).mean(), .15)
        s.render.dither_intensity = 0
        R.save(img, path)
        self.assertEqual(load(path)[..., 0].std(0).max(), 0)

    def test_displaced_material(self):
        world()
        m = material("bumps", (.7, .65, .6))
        n, l = m.node_tree.nodes, m.node_tree.links
        w, d = n.new("ShaderNodeTexWave"), n.new("ShaderNodeDisplacement")
        w.inputs["Scale"].default_value = 1.2
        d.inputs["Scale"].default_value, d.inputs["Midlevel"].default_value = .7, 0
        l.new(w.outputs["Fac"], d.inputs["Height"]); l.new(d.outputs[0], n["Material Output"].inputs["Displacement"])
        m.displacement_method = "DISPLACEMENT"
        plane("curtain", (0, 3.4, 1.2), (3.2, 2.2), m, 80)
        self.check(reuse=False)

    def test_cutout_leaf_in_front(self):
        world()
        m = material("leaf", (.15, .5, .1))
        n, l = m.node_tree.nodes, m.node_tree.links
        c, t = n.new("ShaderNodeTexChecker"), n.new("ShaderNodeTexCoord")
        c.inputs["Scale"].default_value = 3
        l.new(t.outputs["Object"], c.inputs["Vector"]); l.new(c.outputs["Fac"], n["Principled BSDF"].inputs["Alpha"])
        plane("leaf", (0, .2, 1.3), (2, 1.6), m)
        self.check(reuse=False)

    def test_only_windows_count_as_glass(self):
        """1.1 and 1.2 took cards of hair for windows and cut notches into their edges."""
        def make(kind):
            m = bpy.data.materials.new(kind)
            m.use_nodes = True
            n, l = m.node_tree.nodes, m.node_tree.links
            p = n["Principled BSDF"]
            t, f, x, g = (n.new(k) for k in ("ShaderNodeTexImage", "ShaderNodeFresnel", "ShaderNodeMixShader", "ShaderNodeMath"))
            if kind == "alpha texture":
                l.new(t.outputs["Alpha"], g.inputs[0]); l.new(g.outputs[0], p.inputs["Alpha"])
            elif kind == "thin alpha":
                p.inputs["Alpha"].default_value = .2
            elif kind == "transmission":
                p.inputs["Transmission Weight"].default_value = 1
            elif kind in ("mixed by texture", "mixed by fresnel"):
                l.new((t if "texture" in kind else f).outputs[0], x.inputs[0])
                l.new(n.new("ShaderNodeBsdfTransparent").outputs[0], x.inputs[1]); l.new(p.outputs[0], x.inputs[2])
            return m
        for kind, window in (("alpha texture", False), ("mixed by texture", False), ("solid", False), ("thin alpha", True), ("transmission", True), ("mixed by fresnel", True)):
            self.assertEqual(ft.clear(make(kind)), window, kind)

    def test_hair_cards_move_with_the_card(self):
        """Dark strands on a card in front of a patterned wall, camera passing: as good as without looking through."""
        world()
        m = material("strands", (.03, .02, .02))
        n, l = m.node_tree.nodes, m.node_tree.links
        c, t, r = n.new("ShaderNodeTexWave"), n.new("ShaderNodeTexCoord"), n.new("ShaderNodeValToRGB")
        c.inputs["Scale"].default_value = 1.5
        r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = .45, .55
        l.new(t.outputs["Object"], c.inputs["Vector"]); l.new(c.outputs["Fac"], r.inputs[0]); l.new(r.outputs[0], n["Principled BSDF"].inputs["Alpha"])
        plane("strands", (0, 1.2, 1.3), (1.2, 1.2), m)
        self.check(limit=LIMIT if bpy.context.scene.render.use_motion_blur else 5, reuse=False)

    def test_thing_rising_in_front_leaves_no_ghost(self):
        """Its blurred edge used to travel with the wall behind it, as a thin frame."""
        s = world()
        s.render.resolution_x, s.render.resolution_y = 2 * W, 2 * H
        bpy.data.objects.remove(bpy.data.objects["near"])
        d = s.camera.data.dof
        d.use_dof, d.aperture_fstop = True, .6
        for f, far in ((1, 6.5), (LAST, 2.)):
            d.focus_distance = far
            d.keyframe_insert("focus_distance", frame=f)
        o = cube("phone", (0, .2, .2), (.45, .05, .7), material("phone", (.9, .9, .9), emit=.6))
        key(o, "location", (0, .2, .45), (0, .2, 1.3))
        blurred = s.render.use_motion_blur
        self.check()
        if not blurred:
            for f in (3, 4):                               # the wall above it, where it will be later
                x, y = (load(f"{self.dir}/{q}/{f:04d}.png")[8:65, 60:180, :3] for q in ("tool", "full"))
                self.assertLess(np.abs(x - y).max(), 14, f"a ghost in frame {f}")

    def test_exr_with_mist(self):
        """Colour and mist of the layered file equal those of Blender's own."""
        s = world()
        s.camera.data.dof.use_dof, s.camera.data.dof.focus_distance = True, 4.
        s.world.mist_settings.start, s.world.mist_settings.depth = 0, 10
        bpy.context.view_layer.use_pass_mist = True
        blend = self.dir + "/scene.blend"
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        self.tool("--exr", "--end", "5")
        bpy.ops.wm.open_mainfile(filepath=blend)
        s = bpy.context.scene
        R = ft.Renderer(s, types.SimpleNamespace(exr=True))
        for f in (1, 3, 4):
            R.seek(f)
            want = R.full()
            os.makedirs(self.dir + "/raw", exist_ok=True)
            R.save(want, self.dir + "/raw/full.exr")
            got = plain_exr(self.dir + f"/tool/{f:04d}.exr")
            self.assertEqual(sorted(got), sorted(plain_exr(self.dir + "/raw/full.exr")))
            x = np.stack([v for n, v in sorted(got.items())], 2)
            y = np.stack([v for n, v in sorted(plain_exr(self.dir + "/raw/full.exr").items())], 2)
            d = np.abs(ft.box_blur(x - y, 3))
            self.assertLess(d.max(), .06, f"frame {f}")
            self.assertGreater(y[..., -1].std(), .05)       # there is something in the mist pass

    def test_script_with_its_own_seek_still_sees_the_exposure(self):
        """The errors of a dark scene that is brightened afterwards count as bright as they look."""
        s = world()
        s.view_settings.exposure = 3
        seek, ft.Renderer.seek = ft.Renderer.seek, lambda R, f: s.frame_set(f)
        ft.VIEW[:] = 1., 1.
        try:
            ft.Frame(ft.Renderer(s, None), 2)
        finally:
            ft.Renderer.seek = seek
        self.assertAlmostEqual(ft.VIEW[0], 8, places=4)

    def test_glass_in_front(self):
        world()
        cube("glass", (.1, 1.2, 1.2), (.9, .5, 1.2), material("glass", (1, 1, 1), rough=0., glass=1.))
        self.check(reuse=False)

    def test_metaballs(self):
        world()
        b = bpy.data.metaballs.new("blob")
        b.resolution = b.render_resolution = .15
        for x in (-.4, .4):
            b.elements.new().co = (x, 0, 0)
        b.materials.append(material("slime", (.2, .7, .2)))
        o = link(bpy.data.objects.new("blob", b))
        o.scale = (.6, .6, .6)
        key(o, "location", (-.6, 2, 1.4), (.6, 2, 1.4))
        self.check(reuse=False)

    def test_inside_fog(self):
        world()
        m = bpy.data.materials.new("fog")
        m.use_nodes = True
        n = m.node_tree.nodes
        n.remove(n["Principled BSDF"])
        v = n.new("ShaderNodeVolumePrincipled")
        v.inputs["Density"].default_value = .12
        m.node_tree.links.new(v.outputs[0], n["Material Output"].inputs["Volume"])
        cube("fog", (0, 2, 2), (8.5, 8.5, 5), m)
        self.check(reuse=False)

    def smoke(self):
        world()
        m = bpy.data.materials.new("smoke")
        m.use_nodes = True
        n, l = m.node_tree.nodes, m.node_tree.links
        n.remove(n["Principled BSDF"])
        v, t, r = n.new("ShaderNodeVolumePrincipled"), n.new("ShaderNodeTexNoise"), n.new("ShaderNodeMapRange")
        t.noise_dimensions = "4D"
        t.inputs["Scale"].default_value = 3
        r.inputs["From Min"].default_value, r.inputs["From Max"].default_value, r.inputs["To Max"].default_value = .45, .6, 6
        l.new(t.outputs[0], r.inputs[0])
        l.new(r.outputs[0], v.inputs["Density"])
        l.new(v.outputs[0], n["Material Output"].inputs["Volume"])
        for f, x in ((1, 0.), (LAST, .6)):
            t.inputs["W"].default_value = x
            t.inputs["W"].keyframe_insert("default_value", frame=f)
        return cube("smoke", (.1, 1.2, 1.2), (.7, .7, 1.), m)

    def test_smoke_is_never_reused(self):
        self.smoke()
        s = bpy.context.scene
        for f in (1, 5, LAST):
            s.frame_set(f)
            F = ft.Frame(ft.Renderer(s, None), f)
            seen = np.kron(ft.clouds(F, W, H), np.ones((ft.CELL, ft.CELL), bool))[:H, :W]
            box = [k for k in F.geo.table if k[0] == "smoke"][0]
            self.assertTrue(seen[F.obj == list(F.geo.table).index(box)].all())
            self.assertLess(seen.mean(), .7)

    def test_smoke(self):
        self.smoke()
        self.check()

    def test_even_fog_is_not_smoke(self):
        world()
        o = self.smoke()
        for k in list(o.data.materials[0].node_tree.nodes["Principled Volume"].inputs["Density"].links):
            o.data.materials[0].node_tree.links.remove(k)
        bpy.context.view_layer.update()
        self.assertEqual(ft.Geometry().smoke, [])

    # ---- sizes and counts

    def size(self, w, h):
        s = world()
        s.render.resolution_x, s.render.resolution_y = w, h
        self.check(reuse=False, limit=25)                # at this size one block is a large part of the picture

    def test_tiny_frame(self):
        self.size(17, 11)

    def test_one_row(self):
        self.size(160, 8)

    def test_one_column(self):
        self.size(8, 96)

    def copies(self, n):
        """n linked copies of a small box on the floor, some of them moving."""
        world()
        first = cube("copy", (0, 0, -9), (.05, .05, .1), material("copy", (.8, .6, .2)))
        side = math.ceil(math.sqrt(n))
        for i in range(n):
            o = link(bpy.data.objects.new(f"copy{i}", first.data))
            o.location = (-2 + 4 * (i % side) / side, 1.2 + 3.5 * (i // side) / side, .05)
            if i % 50 == 0:
                key(o, "location", tuple(o.location), (o.location.x + .3, o.location.y, .5))

    def test_thousands_of_copies(self):
        self.copies(4000)
        self.check(reuse=False)

    def number_of_objects(self, *options):
        """Boxes appear and vanish between the key frames, others exist only in one of them."""
        world()
        m = material("pop", (.8, .7, .1))
        for i in range(8):
            o = cube(f"pop{i}", (-1.4 + .4 * i, 2.2, 1 + .15 * (i % 3)), (.25, .25, .25), m)
            for f, hidden in ((1, i % 3 == 0), (2 + i % 6, i % 3 != 0), (7, i % 2 == 0)):
                o.hide_render = o.hide_viewport = hidden
                o.keyframe_insert("hide_render", frame=f)
                if i % 2:
                    o.keyframe_insert("hide_viewport", frame=f)      # every other one only in the render
                else:
                    o.hide_viewport = False
        self.check(reuse=False, options=options)

    def test_number_of_objects_changes(self):
        self.number_of_objects("--threshold", ".025")

    @unittest.expectedFailure
    def test_known_limit_small_faint_shadow(self):
        """With the default threshold the soft shadow of a box that is there for a few frames only is missed (see README)."""
        self.number_of_objects()

    def test_mesh_whose_vertex_order_changes(self):
        """The same number of triangles, but in another order each frame, as remeshed or imported caches give."""
        world()
        o = plane("sheet", (0, 2.4, 1.3), (1.4, 1.2), material("sheet", (.1, .2, .1), (.9, .85, .8), 6), 12)
        me = o.data
        meshes = []
        rng = np.random.default_rng(4)
        v = [tuple(q.co) for q in me.vertices]
        f = [tuple(p.vertices) for p in me.polygons]
        for i in range(LAST + 1):
            r = rng.permutation(len(f))
            n = bpy.data.meshes.new(f"sheet{i}")
            n.from_pydata(v, [], [f[j] for j in r])
            n.materials.append(me.materials[0])
            n.use_fake_user = True
        # by name: the scene is saved and loaded between the two renders
        def swap(scene, *_):
            bpy.data.objects["sheet"].data = bpy.data.meshes[f"sheet{min(scene.frame_current, LAST)}"]
        bpy.app.handlers.frame_change_pre.append(swap)
        self.check(reuse=False)

    # ---- changes that neither key frame knows

    def test_resume_after_an_interruption(self):
        world()
        key(bpy.data.objects["near"], "location", (-.7, 2.6, .5), (0, 2.6, .5))
        self.check()
        lost = [f"{self.dir}/tool/{f:04d}.png" for f in (3, 4, 9)]
        for p in lost:
            os.remove(p)
        bpy.ops.wm.open_mainfile(filepath=self.dir + "/scene.blend")
        self.tool("--resume")
        self.assertLess(worst(self.dir + "/tool", self.dir + "/full")[0], LIMIT)

    def test_flash_of_a_single_frame(self):
        world()
        l = bpy.data.lights["lamp"]
        for f, e in ((3, 220), (4, 900), (5, 220)):
            l.energy = e
            l.keyframe_insert("energy", frame=f)
        self.check()

    def test_small_bright_thing_passes(self):
        world()
        o = cube("spark", (0, 1, 1), (.05, .05, .05), material("spark", (1, .8, .3), emit=8.))
        key(o, "location", (-1, 1.5, 1.7), (1.1, 1.5, 1.1))
        self.check()

    def moving_shadow(self):
        s = world()
        s.world.node_tree.nodes["Background"].inputs[1].default_value = .05
        o = cube("blocker", (0, 1, 5), (.7, .7, .1), material("dark", (.1, .1, .1)))
        o.visible_camera = False
        key(o, "location", (-2, 2.2, 3), (1, 3.2, 3))
        l = bpy.data.lights["lamp"]
        l.size = .1
        return s, l

    def test_moving_shadow(self):
        self.moving_shadow()
        self.check(reuse=False)

    def test_moving_shadow_in_a_dark_scene_with_raised_exposure(self):
        s, l = self.moving_shadow()
        s.view_settings.exposure = 6
        l.energy /= 64
        s.world.node_tree.nodes["Background"].inputs[1].default_value /= 64
        self.check(reuse=False)

    def test_moving_shadow_in_a_bright_scene_with_lowered_exposure(self):
        s, l = self.moving_shadow()
        s.view_settings.exposure = -6
        l.energy *= 64
        s.world.node_tree.nodes["Background"].inputs[1].default_value *= 64
        self.check(reuse=False)

    def test_simulation_that_was_not_baked(self):
        """The tool visits frames out of order. A live simulation then differs from one played from the start.
        It must be right, or refused with a message."""
        world()
        m = material("chip", (.9, .7, .1))
        chip = cube("chip", (0, 0, -9), (.14, .14, .14), m)
        o = plane("emitter", (0, 2, 2.4), (1.6, .3), m, 4)
        o.show_instancer_for_render = False
        o.show_instancer_for_viewport = False
        p = o.modifiers.new("p", "PARTICLE_SYSTEM").particle_system.settings
        p.count, p.frame_start, p.frame_end, p.lifetime = 40, -10, 5, 200
        p.render_type, p.instance_object, p.particle_size, p.normal_factor = "OBJECT", chip, 1., .5
        try:
            self.check(reuse=False)
        except SystemExit as e:
            self.assertTrue(str(e))

    def test_simulation_nodes_that_were_not_baked(self):
        """The same with a simulation zone in geometry nodes: the box moves a step per frame played."""
        world()
        o = cube("walker", (-.8, 2, 1.5), (.4, .4, .4), material("yellow", (.8, .7, .1)))
        g = bpy.data.node_groups.new("walk", "GeometryNodeTree")
        for d in ("INPUT", "OUTPUT"):
            g.interface.new_socket("Geometry", in_out=d, socket_type="NodeSocketGeometry")
        N, L = g.nodes, g.links
        a, z, i, u, p = (N.new(x) for x in ("NodeGroupInput", "NodeGroupOutput", "GeometryNodeSimulationInput", "GeometryNodeSimulationOutput", "GeometryNodeSetPosition"))
        i.pair_with_output(u)
        p.inputs["Offset"].default_value = (.2, 0, 0)
        L.new(a.outputs[0], i.inputs["Geometry"]); L.new(i.outputs["Geometry"], p.inputs["Geometry"])
        L.new(p.outputs[0], u.inputs["Geometry"]); L.new(u.outputs["Geometry"], z.inputs[0])
        o.modifiers.new("n", "NODES").node_group = g
        try:
            self.check(reuse=False)
        except SystemExit as e:
            self.assertTrue(str(e))


if __name__ == "__main__":
    unittest.main(verbosity=2)
