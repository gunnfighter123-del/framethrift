# SPDX-License-Identifier: GPL-2.0-or-later
"""V2 against plain Cycles in the same time on a scene that a script builds, on the graphics card. One job per process, so that a tour can stop between jobs:
blender -b -P film.py -- PACKAGE SCENE MODE OUT FIRST LAST WIDTH [RUN]     MODE: v2, v2q (quick settings), auto, cyc (plain Cycles as auto would do it), plainq, plain (needs v2), own, ref (512 samples, 6 frames), compare (needs the others)
Files: OUT/SCENE/MODE-RUN/0001.bmp or .npy and OUT/SCENE/MODE-RUN.json. PACKAGE holds mekan.py, plan.json and tarif/SCENE.json, or cal.py, vapur.blend and SCENE.npz (wide pictures, characters with hair). There, own is the setting that film is made with."""
import json, os, sys, time
import bpy, numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]; has, scene, mode, out = argv[:4]; a, b, width = map(int, argv[4:7]); run = int(argv[7]) if len(argv) > 7 else 0
SAMPLES, REF = 64, int(os.environ.get("FILM_REF", 512)); W = os.path.join(os.path.abspath(out), scene); has = os.path.abspath(has); os.makedirs(W, exist_ok=True)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
name = os.path.join(W, f"{mode}-{run}")


def card():
    p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
    if not any(d.type == "OPTIX" for d in p.devices):
        raise SystemExit("no OptiX card")
    for d in p.devices:
        d.use = d.type == "OPTIX"


def ferry():
    import runpy
    sys.argv = ["film.py", f"{has}/vapur.blend", "--", "--klip", f"{has}/{scene}.npz"]; bpy.ops.wm.open_mainfile(filepath=sys.argv[1])
    m = runpy.run_path(f"{has}/cal.py", run_name="cal"); m["isik"](); S = bpy.context.scene; C, r = S.cycles, S.render; r.engine = "CYCLES"
    if not os.environ.get("FILM_CPU"):
        card(); C.device = "GPU"; C.denoising_use_gpu = True
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, width * 9 // 16, 100; C.use_denoising = True; C.denoiser = "OPENIMAGEDENOISE"; r.use_persistent_data = True
    C.use_adaptive_sampling, C.adaptive_threshold = mode == "own", .03; C.samples, C.seed = 40, run * 100; return S, m["kare"]


def setup():
    global REF
    if os.path.exists(f"{has}/cal.py"):
        REF = int(os.environ.get("FILM_REF", 256)); return ferry()   # hair: 512 would not fit into the 15 minutes a job may take
    os.chdir(has); sys.path.insert(0, has); import mekan; sys.path.insert(0, mekan.KUT); import tarif as TR, tanim as T, motor
    mekan.kaydet(); t = TR.oku(f"{has}/tarif/{scene}.json", f"{has}/plan.json", scene); motor.hazirla(T.MEKAN[t.mekan["ad"]]["sis"], t.fps, False)
    s = motor.Sahne(t); s.ayarla(width, SAMPLES, False); S = s.kit.S; C = S.cycles
    if not os.environ.get("FILM_CPU"):
        card(); C.device = "GPU"; C.denoising_use_gpu = True
    C.use_adaptive_sampling = False; C.samples = SAMPLES; C.seed = run * 100; S.render.use_persistent_data = True
    return S, lambda f: s.kare(f / t.fps)


def read(d, f):
    if os.path.exists(f"{d}/{f:04d}.npy"):
        return np.load(f"{d}/{f:04d}.npy").astype(np.float32)
    i = bpy.data.images.load(f"{d}/{f:04d}.bmp"); i.colorspace_settings.name = "Non-Color"; w, h = i.size
    p = np.empty(w * h * i.channels, np.float32); i.pixels.foreach_get(p); bpy.data.images.remove(i); return p.reshape(h, w, -1)[::-1, :, :3] * 255


def ssim(x, y, n=8):
    x, y = (q @ np.float32([.2126, .7152, .0722]) for q in (x, y)); h, w = (s // n * n for s in x.shape)
    m = lambda q: q[:h, :w].reshape(h // n, n, w // n, n).mean((1, 3), dtype=np.float64)
    p, q = m(x), m(y); return float(((2 * p * q + 6.5) * (2 * (m(x * y) - p * q) + 58.5) / ((p * p + q * q + 6.5) * (m(x * x) - p * p + m(y * y) - q * q + 58.5))).mean())


if mode == "compare":
    R = f"{W}/ref-0"; F = sorted(int(p[:4]) for p in os.listdir(R)); refs = {f: read(R, f) for f in F}; res = {}
    for d in sorted(os.listdir(W)):
        if not os.path.isdir(f"{W}/{d}") or d == "ref-0" or not all(any(os.path.exists(f"{W}/{d}/{f:04d}{q}") for q in (".npy", ".bmp")) for f in F):
            continue
        X = {f: read(f"{W}/{d}", f) for f in F}; e = {f: X[f] - refs[f] for f in F}; db = [float(10 * np.log10(65025 / np.mean(e[f] ** 2))) for f in F]
        res[d] = dict(psnr=float(np.mean(db)), worst=min(db), ssim=float(np.mean([ssim(X[f], refs[f]) for f in F])), flicker=float(np.mean([np.abs(e[f + 1] - e[f]).mean() for f in F if f + 1 in e])), bias=float(np.mean([e[f].mean() for f in F])))
        res[d]["frames"] = [round(q, 2) for q in db]; res[d]["black"] = [round(float(100 * ((X[f].max(-1) < 4) & (refs[f].max(-1) > 12)).mean()), 3) for f in F]
        print("COMPARE", scene, d, res[d], flush=True)
    json.dump(res, open(f"{W}/compare.json", "w"), indent=1); sys.exit()

S, seek = setup()
if mode in ("v2", "auto", "v2q", "cyc"):
    sys.path[:0] = [REPO, REPO + "/v2"]; import render
    render.T0 = time.time()
    render.main(["--out", name, "--report", name + ".json", "--start", str(a), "--end", str(b), "--method", dict(auto="auto", cyc="cycles").get(mode, "v2")]
                + (["--samples", "24", "--first", "8", "--most", "16", "--limit", ".004"] if mode == "v2q" else []), seek)
    sys.exit()
os.makedirs(name, exist_ok=True); im = S.render.image_settings; im.file_format, im.color_mode, im.color_depth = "BMP", "RGB", "8"   # uncompressed like the raw frames of V2


def one(f, spp, path):
    q = time.time(); seek(f); S.cycles.samples, S.cycles.seed = spp, run * 100000 + f + (7000000 if mode == "ref" else 0)
    S.render.filepath = path; bpy.ops.render.render(write_still=True, scene=S.name); return time.time() - q


if mode == "own":
    T = [one(f, 40, f"{name}/{f:04d}.bmp") for f in range(a, b + 1)]; json.dump(dict(spp=40, total=sum(T), frames=T), open(name + ".json", "w"))
elif mode == "ref":
    n = b - a; T = [one(f, REF, f"{name}/{f:04d}.bmp") for f in sorted({a + round(n * x) + d for x in (.2, .5, .8) for d in (0, 1)})]
    json.dump(dict(samples=REF, frames=T), open(name + ".json", "w"))
else:   # samples a frame that take as long as the median V2 run; plainq: as the quick settings
    runs = sorted(json.load(open(f"{W}/{p}"))["total"] for p in os.listdir(W) if p.startswith("v2q-" if mode == "plainq" else "v2-") and p.endswith(".json")); goal = runs[len(runs) // 2] / (b - a + 1); tmp = f"{W}/try.bmp"
    one(a, 4, tmp); t4, t24 = (sorted(one(f, n, tmp) for f in (a + 1, (a + b) // 2, b - 1))[1] for n in (4, 24))
    spp = max(1, round(4 + (goal - t4) * 20 / (t24 - t4))); T = [one(f, spp, f"{name}/{f:04d}.bmp") for f in range(a, b + 1)]
    json.dump(dict(goal=goal, spp=spp, total=sum(T), t4=t4, t24=t24, frames=T), open(name + ".json", "w")); print("PLAIN", spp, sum(T), goal * (b - a + 1), flush=True)
