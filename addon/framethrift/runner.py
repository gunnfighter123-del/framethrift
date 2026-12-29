# SPDX-License-Identifier: GPL-2.0-or-later
"""Runs inside the background Blender: applies the render devices, then hands over to core/framethrift.py.

Environment: FRAMETHRIFT_DEVICES = {"type": "OPTIX", "ids": [...]} or empty.
             FRAMETHRIFT_PATH = sys.path of the visible Blender. Some Linux packages start Blender through a script
             that makes numpy importable, and we are started without that script.
"""
import json, os, runpy, sys, threading, traceback
import bpy

sys.path += [p for p in json.loads(os.environ.get("FRAMETHRIFT_PATH") or "[]") if p not in sys.path]


def follow_parent():
    """The add-on holds our stdin open. When it closes (Blender quit or crashed) there is nobody left to render for."""
    try:
        while os.read(0, 1024):
            pass
    except OSError:
        pass
    os._exit(4)


def devices():
    """Preferences changed but not saved in the visible Blender are unknown here, so they are passed along."""
    want = json.loads(os.environ.get("FRAMETHRIFT_DEVICES") or "null")
    cycles = bpy.context.preferences.addons.get("cycles")
    if not want or not cycles:
        return
    p = cycles.preferences
    p.compute_device_type = want["type"]
    p.refresh_devices()
    for d in p.devices:
        d.use = d.id in want["ids"]


threading.Thread(target=follow_parent, daemon=True).start()
code = 0
print("framethrift: ready", flush=True)     # errors before this line belong to other add-ons
try:
    try:
        devices()
    except Exception as e:
        print("framethrift: could not apply the render devices, using the saved preferences:", e, flush=True)
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "core", "framethrift.py"), run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        code = 3
        if isinstance(e.code, str):
            print("framethrift stopped:", e.code.removeprefix("framethrift: "), flush=True)      # job.py looks for this
except BaseException:
    code = 3
    traceback.print_exc()
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)          # skip Blender's teardown: every frame is on disk already
