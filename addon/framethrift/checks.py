# SPDX-License-Identifier: GPL-2.0-or-later
"""What in this scene framethrift cannot do (STOP), can fix with one click (fix), or handles with care (WARN)."""
import collections
import bpy
from bpy.app.translations import pgettext_rpt as _

Issue = collections.namedtuple("Issue", "stop text fix")      # fix: key into FIXES or ""


def _motion_blur(s): s.render.use_motion_blur = False
def _compositor(s): s.render.use_compositing = False
def _sequencer(s): s.render.use_sequencer = False
def _stamp(s): s.render.use_stamp = False
def _multiview(s): s.render.use_multiview = False
def _cycles(s): s.render.engine = "CYCLES"


FIXES = {
    "motion_blur": ("Turn Off Motion Blur", _motion_blur),
    "compositor": ("Turn Off Compositing", _compositor),
    "sequencer": ("Turn Off Sequencer", _sequencer),
    "stamp": ("Turn Off Burned-In Text", _stamp),
    "multiview": ("Turn Off Stereoscopy", _multiview),
    "cycles": ("Switch to Cycles", _cycles),
}


def _strips(s):
    e = s.sequence_editor
    return bool(e and len(getattr(e, "strips", None) or getattr(e, "sequences", ())))


def _composites(s):
    if hasattr(s, "compositor_effects"):        # 5.3 and later: a stack of effects
        return any(e.node_group and e.enable_for_render for e in s.compositor_effects)
    if hasattr(s, "compositing_node_group"):    # 5.0 to 5.2
        return bool(s.compositing_node_group)
    return bool(s.use_nodes and s.node_tree)


def _cameras(s):
    return {c for c in [s.camera, *(m.camera for m in s.timeline_markers)] if c}


def _physics(s):
    """Names of objects whose simulation is not baked, and of those baked to a disk cache next to the file."""
    loose, disk = [], []
    for ob in s.objects:
        if ob.hide_render:
            continue
        caches = [m.point_cache for m in ob.modifiers if m.type in {"CLOTH", "SOFT_BODY"} and m.show_render]
        caches += [p.point_cache for p in ob.particle_systems
                   if p.settings.physics_type != "NO" and (p.settings.type != "HAIR" or p.use_hair_dynamics)]
        for m in ob.modifiers:
            if m.type == "DYNAMIC_PAINT" and m.canvas_settings:
                caches += [q.point_cache for q in m.canvas_settings.canvas_surfaces if q.is_active and q.surface_format == "VERTEX"]
            if m.type == "FLUID" and m.fluid_type == "DOMAIN":
                d = m.domain_settings
                if d.cache_type == "REPLAY" or not d.has_cache_baked_data:
                    loose.append(ob.name)
        for c in caches:
            if not c.is_baked:
                loose.append(ob.name)
            elif c.use_disk_cache and not c.use_external:
                disk.append(ob.name)
    w = s.rigidbody_world
    if w and w.enabled and w.collection and len(w.collection.objects):
        if not w.point_cache.is_baked:
            loose.append(_("rigid bodies"))
        elif w.point_cache.use_disk_cache:
            disk.append(_("rigid bodies"))
    return sorted(set(loose)), sorted(set(disk))


def check(s):
    r, out = s.render, []

    def stop(text, fix=""): out.append(Issue(True, text, fix))
    def warn(text, fix=""): out.append(Issue(False, text, fix))

    if r.engine != "CYCLES":
        stop(_("This scene is not rendered with Cycles. framethrift only speeds up Cycles"), "cycles")
    if s.camera is None:
        stop(_("The scene has no camera"))
    if any(c.type != "CAMERA" or c.data.type not in {"PERSP", "ORTHO"} for c in _cameras(s)):
        stop(_("Only perspective and orthographic cameras are supported"))
    if r.use_motion_blur:
        stop(_("Motion blur is not supported. The frames would come out sharp, so nothing is rendered"), "motion_blur")
    if r.use_compositing and _composites(s):
        stop(_("Compositor nodes are not supported. Turn them off here and apply them to the finished frames"), "compositor")
    if r.use_sequencer and _strips(s):
        stop(_("The Video Sequencer has strips, so Blender would render those instead of the scene"), "sequencer")
    if r.use_stamp:
        stop(_("Burned-in text (Metadata) would be repeated all over the picture"), "stamp")
    if r.use_multiview:
        stop(_("Stereoscopy is not supported"), "multiview")
    if s.frame_end < s.frame_start:
        stop(_("The frame range is empty"))
    loose, disk = _physics(s)
    if loose:
        stop(_("Bake the physics first, frames are not rendered in order: {names}").format(names=", ".join(loose[:3])))
    if disk:
        stop(_("Physics baked to a disk cache is not supported. Turn off Disk Cache and bake again: {names}").format(names=", ".join(disk[:3])))
    if r.use_border:
        warn(_("The render region is ignored, whole frames are rendered"))
    if s.frame_step != 1:
        warn(_("Frame step is ignored, every frame is rendered"))
    if r.use_freestyle:
        warn(_("Freestyle lines are untested, check the result"))
    if r.image_settings.file_format != "PNG" or r.image_settings.color_depth != "8":
        warn(_("The result is always 8-bit PNG images"))
    return out
