"""blender -b SCENE -P in_blender.py    with the extension installed: warnings, fixes, refusals, translations."""
import ast, glob, os, sys, tempfile, traceback
import bpy
MOD = next(a.module for a in bpy.context.preferences.addons if a.module.endswith(".framethrift"))
ft = sys.modules[MOD]; C = sys.modules[MOD + ".checks"]
s = bpy.context.scene; r = s.render
def texts(): return [(i.stop, i.fix) for i in C.check(s)]
def refused():
    try: bpy.ops.framethrift.start(); return False
    except RuntimeError as e: return str(e)
def fixable(name, prepare):
    prepare(); assert (True, name) in texts(), (name, texts()); assert refused(), name
    bpy.ops.framethrift.fix(what=name); assert not any(t[0] for t in texts()), (name, texts())
def t_clean(): assert texts() == [], texts()
def t_motion_blur(): r.use_motion_blur = True; assert texts() == [], texts(); r.use_motion_blur = False
def t_engine(): fixable("cycles", lambda: setattr(r, "engine", "BLENDER_WORKBENCH"))
def t_stamp(): fixable("stamp", lambda: setattr(r, "use_stamp", True))
def t_multiview(): fixable("multiview", lambda: setattr(r, "use_multiview", True))
def t_compositor():
    g = bpy.data.node_groups.new("c", "CompositorNodeTree")
    def p():
        r.use_compositing = True
        if hasattr(s, "compositor_effects"): s.compositor_effects.new("e").node_group = g; s.compositor_effects.new("empty")
        elif hasattr(s, "compositing_node_group"): s.compositing_node_group = g
        else: s.use_nodes = True
    fixable("compositor", p)
def t_sequencer():
    def p():
        e = s.sequence_editor_create(); e.strips.new_effect("c", "COLOR", 1, 1, **{"length" if bpy.app.version >= (5, 0) else "frame_end": 9}); r.use_sequencer = True
    fixable("sequencer", p)
def t_camera():
    c = s.camera; s.camera = None; assert any(t[0] for t in texts()) and refused(); s.camera = c
    c.data.type = "PANO"; assert any(t[0] for t in texts()); c.data.type = "PERSP"
def t_physics():
    o = bpy.data.objects["table"] if "table" in bpy.data.objects else next(o for o in s.objects if o.type == "MESH")
    m = o.modifiers.new("cloth", "CLOTH"); assert any(q.stop and o.name in q.text for q in C.check(s)); o.modifiers.remove(m); assert texts() == []
def t_simulation():
    o = next(o for o in s.objects if o.type == "MESH")
    m = o.modifiers.new("f", "FLUID"); m.fluid_type = "DOMAIN"; assert any(q.stop and o.name in q.text for q in C.check(s)); o.modifiers.remove(m)
def t_warnings():
    r.use_border = True; s.frame_step = 2; assert [t[0] for t in texts()] == [False, False], texts(); r.use_border = False; s.frame_step = 1
def t_foreign_files():
    d = tempfile.mkdtemp(); open(d + "/0003.png", "w").close(); s.framethrift.output = d
    assert "0003.png" in refused(); assert os.listdir(d) == ["0003.png"]; s.framethrift.output = ""
def t_unsaved():
    p = ft.output_folder(s); assert p.endswith("_framethrift"), p
    s.framethrift.output = "//x"; assert ft.output_folder(s) == os.path.join(os.path.dirname(bpy.data.filepath), "x"); s.framethrift.output = ""
def t_translations():
    TR = sys.modules[MOD + ".translations"].TR; miss = set()
    for f in glob.glob(os.path.dirname(ft.__file__) + "/*.py"):
        if f.endswith(("translations.py", "runner.py")): continue
        for n in ast.walk(ast.parse(open(f).read())):
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("_", "_i") and isinstance(n.args[0], ast.Constant): miss.add(n.args[0].value)
            if isinstance(n, ast.keyword) and n.arg in ("description", "name") and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str): miss.add(n.value.value)
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("bl_description",) and isinstance(n.value, ast.Constant): miss.add(n.value.value)
    miss |= {v[0] for v in C.FIXES.values()}
    assert not miss - set(TR), miss - set(TR)
    import string
    for k, v in TR.items():
        g = lambda x: sorted(q[1] for q in string.Formatter().parse(x) if q[1])
        assert g(k) == g(v), k
bad = 0
for n, f in list(globals().items()):
    if n.startswith("t_"):
        try: f(); print("ok  ", n)
        except Exception: bad += 1; print("FAIL", n); traceback.print_exc()
print("RESULT", "fail" if bad else "pass", bad)
