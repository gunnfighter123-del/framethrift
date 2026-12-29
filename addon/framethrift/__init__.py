# SPDX-License-Identifier: GPL-2.0-or-later
"""framethrift inside Blender: a panel that renders the animation in a second, invisible Blender."""
import json, os, sys, time
import bpy
from bpy.app.translations import pgettext_iface as _i, pgettext_rpt as _
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from . import checks, translations
from .job import FOLDER, Job, frame_name

ACTIVE = None               # the job this Blender is running
SEEN = {}                   # output folder -> (time read, job), so that drawing does not hit the disk every time
TICK = 1.


def output_folder(scene):
    """Absolute output folder, or "" when the file was never saved and no folder is chosen."""
    p = scene.framethrift.output
    if not p:
        if not bpy.data.filepath:
            return ""
        base = os.path.splitext(bpy.data.filepath)[0] + "_framethrift"
        return base if len(bpy.data.scenes) == 1 else f"{base}_{bpy.path.clean_name(scene.name)}"
    if p.startswith("//") and not bpy.data.filepath:
        return ""
    return os.path.normpath(bpy.path.abspath(p))


def stored(out, fresh=False):
    if ACTIVE and ACTIVE.out == out:
        return ACTIVE
    t, job = SEEN.get(out, (0, None))
    if fresh or time.monotonic() - t > 2 or not t:
        job = Job.load(out) if out else None
        SEEN[out] = time.monotonic(), job
    return job


def duration(s):
    s = int(round(s))
    if s < 60:
        return _i("{s} s").format(s=s)
    if s < 3600:
        return _i("{m} min {s} s").format(m=s // 60, s=s % 60)
    return _i("{h} h {m} min").format(h=s // 3600, m=s % 3600 // 60)


def redraw():
    """Only the panels: drawing the 3D view again takes time away from the render."""
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            for r in a.regions:
                if (a.type, r.type) in {("PROPERTIES", "WINDOW"), ("VIEW_3D", "UI")}:
                    r.tag_redraw()


def tick():
    global ACTIVE
    if ACTIVE is None:
        return None
    try:
        going = ACTIVE.poll()
    except OSError as e:            # disk full, folder removed ...
        ACTIVE.kill()
        ACTIVE.error, going = str(e), False
    if not going:
        SEEN[ACTIVE.out] = time.monotonic() + 1e9, ACTIVE        # keep its error message until something changes
        ACTIVE = None
    redraw()
    return TICK if going else None


def environment():
    """What the background Blender cannot find out by itself, see runner.py."""
    env = {"FRAMETHRIFT_PATH": json.dumps(sys.path)}
    c = bpy.context.preferences.addons.get("cycles")
    kind = c.preferences.compute_device_type if c else "NONE"
    if kind != "NONE":
        env["FRAMETHRIFT_DEVICES"] = json.dumps(dict(type=kind, ids=[d.id for d in c.preferences.devices if d.use]))
    return env


def launch(job):
    global ACTIVE
    # scripts and drivers run in the background exactly if they are allowed to run here
    job.start(bpy.app.binary_path, env=environment(), autoexec=not bpy.app.autoexec_fail)
    if job.running:
        ACTIVE = job
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=TICK, persistent=True)
    SEEN.pop(job.out, None)
    redraw()


# ---------------------------------------------------------------- operators

class Start(bpy.types.Operator):
    bl_idname = "framethrift.start"
    bl_label = "Render Animation"
    bl_description = "Render the frame range in the background. You can keep working in Blender"

    @classmethod
    def poll(cls, context):
        return ACTIVE is None

    def invoke(self, context, event):
        if stored(output_folder(context.scene), True):
            return context.window_manager.invoke_confirm(
                self, event, title=_i("Start over?"), confirm_text=_i("Delete and Start Over"), icon="WARNING",
                message=_i("The frames framethrift rendered into this folder will be deleted"))
        return self.execute(context)

    def execute(self, context):
        s = context.scene
        for issue in checks.check(s):
            if issue.stop:
                self.report({"ERROR"}, issue.text)
                return {"CANCELLED"}
        out = output_folder(s)
        if not out:
            self.report({"ERROR"}, _("Save the file first, or choose an output folder"))
            return {"CANCELLED"}
        old = Job.load(out)
        if old and (old.data["source"], old.data["scene"]) != (bpy.data.filepath, s.name):
            self.report({"ERROR"}, _("This folder belongs to another scene. Choose another output folder"))
            return {"CANCELLED"}
        mine = set(old.data["done"]) if old else set()
        for f in range(s.frame_start, s.frame_end + 1):
            if str(f) not in mine and os.path.exists(os.path.join(out, frame_name(f))):
                self.report({"ERROR"}, _("The folder already has a file named {name}. Choose another output folder").format(name=frame_name(f)))
                return {"CANCELLED"}
        p = s.framethrift
        try:
            if old:
                old.clear()
            job = Job.create(out, bpy.data.filepath, s.name, s.frame_start, s.frame_end,
                             dict(stride=p.stride, threshold=round(p.threshold, 4)))
            bpy.ops.wm.save_as_mainfile(filepath=job.path("scene.blend"), copy=True, check_existing=False)
            launch(job)
        except (OSError, RuntimeError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class Resume(bpy.types.Operator):
    bl_idname = "framethrift.resume"
    bl_label = "Continue"
    bl_description = "Render the missing frames, with the scene as it was when the render was started"

    @classmethod
    def poll(cls, context):
        return ACTIVE is None

    def execute(self, context):
        job = stored(output_folder(context.scene), True)
        if not job or not job.resumable:
            self.report({"ERROR"}, _("There is nothing to continue in this folder"))
            return {"CANCELLED"}
        try:
            launch(job)
        except OSError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class Stop(bpy.types.Operator):
    bl_idname = "framethrift.stop"
    bl_label = "Stop"
    bl_description = "Stop rendering. Finished frames are kept and you can continue later"

    @classmethod
    def poll(cls, context):
        return ACTIVE is not None

    def execute(self, context):
        global ACTIVE
        ACTIVE.stop()
        SEEN.clear()
        ACTIVE = None
        redraw()
        return {"FINISHED"}


class Fix(bpy.types.Operator):
    bl_idname = "framethrift.fix"
    bl_label = "Fix"
    bl_description = "Change this scene setting. You can undo it"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}
    what: EnumProperty(items=[(k, v[0], "") for k, v in checks.FIXES.items()])

    def execute(self, context):
        checks.FIXES[self.what][1](context.scene)
        return {"FINISHED"}


class Open(bpy.types.Operator):
    bl_idname = "framethrift.open"
    bl_label = "Open"
    bl_description = "Open in the system's file browser or text editor"
    bl_options = {"INTERNAL"}
    path: StringProperty()

    def execute(self, context):
        if not os.path.exists(self.path):
            self.report({"ERROR"}, _("Not found: {path}").format(path=self.path))
            return {"CANCELLED"}
        bpy.ops.wm.path_open(filepath=self.path)
        return {"FINISHED"}


# ---------------------------------------------------------------- panels

class Settings(bpy.types.PropertyGroup):
    output: StringProperty(name="Output", subtype="DIR_PATH", options={"PATH_SUPPORTS_BLEND_RELATIVE"},
                           description="Folder for the finished frames. Empty: a new folder next to the .blend file")
    threshold: FloatProperty(name="Tolerance", default=.05, min=.005, max=.5, step=1, precision=3,
                             description="Difference from the real picture at which an area is rendered again. Lower is stricter and slower")
    stride: IntProperty(name="Key Interval", default=12, min=1, max=100,
                        description="Longest distance between two fully rendered frames")


def paragraph(layout, context, text, icon="NONE"):
    """Labels do not wrap by themselves."""
    scale = context.preferences.system.ui_scale
    room = max(12, int((context.region.width / scale - 60) / 6.9))
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > room:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    col = layout.column(align=True)
    for i, l in enumerate(lines + [line]):
        col.label(text=l, icon=icon if i == 0 else ("NONE" if icon == "NONE" else "BLANK1"), translate=False)


def draw_running(layout, context, job):
    n = job.count
    layout.progress(factor=n / job.total, text=_i("{n} of {total} frames").format(n=n, total=job.total), translate=False)
    left = job.remaining()
    row = layout.row()
    row.label(text=duration(job.seconds()), icon="TIME", translate=False)
    row.label(text=_i("about {time} left").format(time=duration(left)) if left is not None else _i("Estimating time"), translate=False)
    layout.operator("framethrift.stop", icon="CANCEL")


def draw_result(layout, context, job):
    r = job.data["result"]
    box = layout.box()
    box.label(text=_i("{total} frames finished in {time}").format(total=r["frames"], time=duration(r["seconds"])), icon="CHECKMARK", translate=False)
    col = box.column(align=True)
    v = r["speed_estimate"]
    if v is None:
        paragraph(col, context, _("Too few full frames to estimate the speed"))
    elif v >= 1.05:
        paragraph(col, context, _("About {speed}x as fast as a normal render (estimate: {time})").format(
            speed=f"{v:.1f}", time=duration(r["normal_render_seconds_estimate"])))
    else:
        paragraph(col, context, _("No time saved: a normal render would take about {time} (estimate)").format(
            time=duration(r["normal_render_seconds_estimate"])))
    col.label(text=_i("{share}% of the pixels were rendered").format(share=round(100 * r["path_traced_share"])), translate=False)
    box.operator("framethrift.open", text="Open Folder", icon="FILE_FOLDER").path = job.out


def draw(layout, context):
    s = context.scene
    if ACTIVE:
        draw_running(layout, context, ACTIVE)
        return
    out = output_folder(s)
    job = stored(out)
    issues = checks.check(s)
    for q in issues:
        box = layout.box()
        paragraph(box, context, q.text, "ERROR" if q.stop else "INFO")
        if q.fix:
            box.operator("framethrift.fix", text=checks.FIXES[q.fix][0]).what = q.fix
    col = layout.column()
    col.use_property_split, col.use_property_decorate = True, False
    p = s.framethrift
    col.prop(p, "output", placeholder=os.path.basename(out) if out else "")
    col.prop(p, "threshold")
    col.prop(p, "stride")
    if not out:
        paragraph(layout, context, _("Save the file first, or choose an output folder"), "INFO")
    if job and job.error:
        box = layout.box()
        paragraph(box, context, _("Rendering failed: {reason}").format(reason=job.error[:300]), "ERROR")
        box.operator("framethrift.open", text="Open Log", icon="TEXT").path = job.path("log.txt")
    if job and job.resumable:
        n = job.count
        layout.progress(factor=n / job.total, text=_i("{n} of {total} frames").format(n=n, total=job.total), translate=False)
        row = layout.row()
        row.scale_y = 1.4
        row.operator("framethrift.resume", icon="PLAY")
    elif job and job.data["finished"]:
        draw_result(layout, context, job)
    row = layout.row()
    again = job is not None
    row.scale_y = 1 if again else 1.4
    row.enabled = bool(out) and not any(q.stop for q in issues)
    row.operator("framethrift.start", text="Start Over" if again else "Render Animation", icon="FILE_REFRESH" if again else "RENDER_ANIMATION")


class RenderPanel(bpy.types.Panel):
    bl_idname = "RENDER_PT_framethrift"
    bl_label = "framethrift"
    bl_space_type, bl_region_type, bl_context = "PROPERTIES", "WINDOW", "render"

    def draw(self, context):
        draw(self.layout, context)


class SidebarPanel(bpy.types.Panel):
    bl_idname = "VIEW3D_PT_framethrift"
    bl_label = "framethrift"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "framethrift"

    def draw(self, context):
        draw(self.layout, context)


CLASSES = Settings, Start, Resume, Stop, Fix, Open, RenderPanel, SidebarPanel


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.framethrift = PointerProperty(type=Settings)
    bpy.app.translations.register(__package__, translations.DICT)


def unregister():
    global ACTIVE
    if ACTIVE:                      # Blender quits or the add-on is switched off: the job can be continued later
        ACTIVE.stop()
        ACTIVE = None
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    bpy.app.translations.unregister(__package__)
    del bpy.types.Scene.framethrift
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
