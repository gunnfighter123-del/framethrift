# SPDX-License-Identifier: GPL-2.0-or-later
"""Builds the three benchmark scenes: python scenes.py OUT_DIR  (with the bpy module) or blender -b -P scenes.py -- OUT_DIR"""
import bpy, math, os, sys
OUT = os.path.abspath(sys.argv[-1]); os.makedirs(OUT, exist_ok=True)
W, H, N, SPP = 640, 360, 37, 64


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"; s.render.resolution_x, s.render.resolution_y = W, H
    s.frame_start, s.frame_end, s.render.fps = 1, 25, 24
    s.cycles.samples, s.cycles.use_denoising, s.cycles.max_bounces = SPP, True, 6
    w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.02, .025, .04, 1)
    return s


def mat(name, a, b=None, scale=6, rough=.6, metal=0, glass=0, emit=0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    N_, L = m.node_tree.nodes, m.node_tree.links; p = N_["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*a, 1); p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal; p.inputs["Transmission Weight"].default_value = glass
    if emit: p.inputs["Emission Color"].default_value = (*a, 1); p.inputs["Emission Strength"].default_value = emit
    if b:
        t = N_.new("ShaderNodeTexNoise"); c = N_.new("ShaderNodeTexCoord"); r = N_.new("ShaderNodeValToRGB")
        t.inputs["Scale"].default_value = scale; t.inputs["Detail"].default_value = 8
        r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = .4, .6
        r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = (*a, 1), (*b, 1)
        L.new(c.outputs["Object"], t.inputs["Vector"]); L.new(t.outputs[0], r.inputs[0]); L.new(r.outputs[0], p.inputs["Base Color"])
    return m


def box(n, loc, size, m):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc); o = bpy.context.object; o.name = n; o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True); o.data.materials.append(m); return o


def monkey(n, loc, m, size=.5, sub=2):
    bpy.ops.mesh.primitive_monkey_add(size=size * 2, location=loc); o = bpy.context.object; o.name = n
    s = o.modifiers.new("s", "SUBSURF"); s.levels = 0; s.render_levels = sub; bpy.ops.object.shade_smooth(); o.data.materials.append(m); return o


def light(loc, e, col, size=.6):
    bpy.ops.object.light_add(type="AREA", location=loc); o = bpy.context.object; o.data.energy, o.data.color, o.data.size = e, col, size; return o


def cam(lens=28):
    bpy.ops.object.camera_add(); c = bpy.context.object; bpy.context.scene.camera = c; c.data.lens = lens; return c


def key(o, path, vals, ix=-1):
    for f, v in vals: setattr(o, path, v) if ix < 0 else getattr(o, path).__setitem__(ix, v); o.keyframe_insert(path, index=ix, frame=f)


def room(front=True):
    wood, wall = mat("wood", (.20, .09, .035), (.33, .17, .07), 5, .45), mat("wall", (.24, .30, .27), (.32, .37, .33), 9, .9)
    box("floor", (0, 0, -.05), (6, 9, .1), wood); box("ceiling", (0, 0, 3.05), (6, 9, .1), wall)
    box("left", (-3, 0, 1.5), (.1, 9, 3), wall); box("right", (3, 0, 1.5), (.1, 9, 3), wall); box("back", (0, 4.5, 1.5), (6, .1, 3), wall)
    return wood, wall


def furniture(wood):
    red, dark, brass = mat("red", (.35, .03, .03), (.22, .02, .02), 20, .85), mat("dark", (.03, .03, .035), rough=.5), mat("brass", (.6, .4, .15), rough=.35, metal=1)
    box("table", (.4, 1.2, .72), (1.6, .9, .06), wood)
    for i, (x, y) in enumerate([(-.3, .85), (1.1, .85), (-.3, 1.55), (1.1, 1.55)]): box(f"leg{i}", (x, y, .35), (.07, .07, .7), wood)
    box("sofa", (-1.9, 2.4, .3), (1.2, 2.2, .5), red); box("sofaback", (-2.5, 2.4, .7), (.25, 2.2, .9), red); box("shelf", (2.6, 2.8, 1.1), (.5, 1.6, 2.2), wood)
    for i in range(14): box(f"book{i}", (2.36, 2.12 + i * .1, 1.4 + .02 * (i % 3)), (.1, .07, .34 + .05 * (i % 3)), (red, dark, brass)[i % 3])
    box("frame", (.6, 4.43, 1.7), (1.3, .05, .9), dark); box("canvas", (.6, 4.40, 1.7), (1.1, .02, .7), mat("paint", (.05, .1, .2), (.6, .45, .2), 4))
    return red, dark, brass


def save(n): bpy.ops.wm.save_as_mainfile(filepath=f"{OUT}/{n}.blend")


# 1. camera walks through a still room
s = reset(); wood, wall = room(); red, dark, brass = furniture(wood); monkey("statue", (.4, 1.2, 1.05), brass, .28)
light((0, 1, 2.8), 90, (1, .75, .5)); light((-2, 3.8, 1.6), 25, (.4, .6, 1), .3); c = cam()
key(c, "location", [(1, (-.7, -3.2, 1.5)), (N, (.1, -1.9, 1.45))]); key(c, "rotation_euler", [(1, (math.radians(84), 0, -.10)), (N, (math.radians(83), 0, .05))]); save("walk")

# 2. deforming character, mirror, swinging lamp (moving shadows and reflections)
s = reset(); wood, wall = room(); red, dark, brass = furniture(wood)
box("mirror", (-.9, 4.40, 1.5), (1.1, .03, 1.7), mat("mirror", (.9, .9, .9), rough=.02, metal=1))
o = monkey("head", (-.3, .4, 1.35), mat("skin", (.45, .25, .18), (.38, .19, .13), 14, .5), .38)
b = o.modifiers.new("bend", "SIMPLE_DEFORM"); b.deform_method = "TWIST"; b.deform_axis = "Z"
for f, v in ((1, -.35), (N, .5)): b.angle = v; b.keyframe_insert("angle", frame=f)
key(o, "rotation_euler", [(1, (0, 0, -.4)), (N, (.12, 0, .5))]); l = light((0, 1, 2.7), 90, (1, .75, .5), .35)
key(l, "location", [(1, (-.5, 1, 2.6)), (N // 2, (.5, 1, 2.6)), (N, (-.3, 1, 2.6))]); c = cam()
key(c, "location", [(1, (.2, -2.6, 1.5)), (N, (-.1, -2.2, 1.5))]); key(c, "rotation_euler", [(1, (math.radians(87), 0, .03)), (N, (math.radians(87), 0, .06))]); save("mirror")

# 3. bad case on purpose: everything spins, glass, a lightning flash
s = reset(); wood, wall = room(); red, dark, brass = furniture(wood); g = mat("glass", (.9, 1, .95), rough=.02, glass=1)
for i in range(9):
    o = monkey(f"m{i}", ((i % 3 - 1) * 1.1, .2 + .3 * (i % 2), .7 + (i // 3) * .8), (g, red, brass)[i % 3], .3); key(o, "rotation_euler", [(1, (0, 0, i)), (N, (3 + i % 4, 2, i + 5))])
light((0, -1, 2.8), 90, (1, .8, .6)); f = light((2, -2, 2.5), 0, (.6, .75, 1), 1.); key(f.data, "energy", [(1, 0), (17, 0), (18, 400), (19, 60), (20, 300), (22, 0)]); c = cam()
key(c, "location", [(1, (-1.2, -3.2, 1.6)), (N, (1.2, -3.2, 1.6))]); key(c, "rotation_euler", [(1, (math.radians(86), 0, -.3)), (N, (math.radians(86), 0, .3))]); save("chaos")
