# SPDX-License-Identifier: GPL-2.0-or-later
"""One command measurement on a GPU, full renders against framethrift:
    blender -b -P bench/gpu.py -- OUT_DIR [--tool other/framethrift.py ...] [--size 1080] [--samples 64] [--device OPTIX] [--scenes walk,mirror]
Renders 25 frames per scene, one run after the other. Prints a table and writes OUT_DIR/result.json."""
import argparse, json, os, subprocess, sys, time
import bpy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
# the 25 frames are rendered twice in full (two seeds) and once per tool
p.add_argument("out"); p.add_argument("--tool", nargs="*", default=[os.path.join(HERE, "..", "framethrift.py")])
p.add_argument("--size", type=int, default=1080, help="long side; the scenes are 16:9"); p.add_argument("--samples", type=int, default=64)
p.add_argument("--device", default="OPTIX"); p.add_argument("--cpu-denoise", action="store_true", help="full renders denoise on the CPU, as a new Blender file does"); p.add_argument("--scenes", default="walk,mirror")
a = p.parse_args(sys.argv[sys.argv.index("--") + 1:]); out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
BLENDER = os.environ.get("BLENDER") or bpy.app.binary_path


def run(*q):
    t = time.time(); r = subprocess.run([BLENDER, "-b", *q], capture_output=True, text=True, errors="replace"); t = time.time() - t
    if r.returncode or "Traceback" in r.stdout + r.stderr:
        sys.exit("FAILED: " + " ".join(q) + "\n" + (r.stdout + r.stderr)[-3000:])
    return t


def pixels(path):
    im = bpy.data.images.load(path); im.colorspace_settings.name = "Non-Color"; x = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(x); bpy.data.images.remove(im); return x.reshape(-1, 4)[:, :3]


psnr = lambda x, y: [float(10 * np.log10(1 / max(np.mean((pixels(f"{x}/{f:04d}.png") - pixels(f"{y}/{f:04d}.png")) ** 2), 1e-9))) for f in range(1, 26)]
if not os.path.exists(f"{out}/{a.scenes.split(',')[-1]}.blend"):
    run("-P", os.path.join(HERE, "scenes.py"), "--", out)
W = a.size // 2 * 2; H = W * 9 // 16 // 2 * 2; dev = ["--cycles-device", a.device] if a.device != "CPU" else []; rows = []
for s in a.scenes.split(","):
    blend = f"{out}/{s}-{W}.blend"
    bpy.ops.wm.open_mainfile(filepath=f"{out}/{s}.blend"); S = bpy.context.scene
    S.render.resolution_x, S.render.resolution_y, S.cycles.samples = W, H, a.samples; S.cycles.device = "CPU" if a.device == "CPU" else "GPU"
    if a.device != "CPU": S.cycles.denoising_use_gpu = not a.cpu_denoise      # full renders and framethrift alike
    bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True)
    for seed in (0, 1): run(blend, "-P", os.path.join(HERE, "reference.py"), "--", f"{out}/{s}-full{seed}", str(seed), *(["1"] + dev))
    t = json.load(open(f"{out}/{s}-full0/time.json")); full = t["total"]; other = psnr(f"{out}/{s}-full1", f"{out}/{s}-full0")
    print(f"RESULT {s} {W}x{H} {a.samples} samples {a.device}: full {full:.1f} s, {np.median(t['frames']):.2f} s a frame, second full run {json.load(open(f'{out}/{s}-full1/time.json'))['total']:.1f} s, other seed {np.mean(other):.1f} dB", flush=True)
    for i, tool in enumerate(a.tool):
        d = f"{out}/{s}-tool{i}"; run(blend, "-P", os.path.abspath(tool), "--", "--out", d, *dev); r = json.load(open(d + "/report.json")); q = psnr(d, f"{out}/{s}-full0")
        reused = [q[k["frame"] - 1] for k in r["log"] if k["how"] != "full"]
        rows.append(dict(scene=s, tool=tool, size=[W, H], samples=a.samples, device=a.device, full=full, seconds=r["seconds"], speedup=full / r["seconds"]["total"], traced=r["path_traced_share"],
                         psnr=float(np.mean(reused)) if reused else None, psnr_worst=min(reused, default=None), other_seed=float(np.mean(other)), blender=bpy.app.version_string))
        print(f"RESULT   tool {i}: {r['seconds']['total']:.1f} s, {rows[-1]['speedup']:.2f}x, {100 * r['path_traced_share']:.0f}% path traced, reused frames {rows[-1]['psnr'] or 0:.1f} dB, worst {rows[-1]['psnr_worst'] or 0:.1f}, parts {json.dumps(r['seconds'])}", flush=True)
        json.dump(rows, open(out + "/result.json", "w"), indent=1)
