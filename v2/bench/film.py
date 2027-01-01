# SPDX-License-Identifier: GPL-2.0-or-later
"""V2 against plain Cycles in the same time on a scene that a script builds, on the graphics card. One job per process, so that a tour can stop between jobs:
blender -b -P film.py -- PACKAGE SCENE MODE OUT FIRST LAST WIDTH [RUN]     MODE: v2, v2q (quick settings), v2half (half the samples in the views), v2share (the same, views share them), gather2, gather4 (--method gather, every 2nd or 4th frame at least), gather4x (three times the samples), gather8x (the same from up to 24 frames away), sppN (plain Cycles with N samples), auto, cyc (plain Cycles as auto would do it), plainq, plainhalf, plain (need v2q, v2half, v2), own, ref (512 samples, 6 frames), compare (needs the others)
Files: OUT/SCENE/MODE-RUN/0001.bmp or .npy and OUT/SCENE/MODE-RUN.json. PACKAGE holds mekan.py, plan.json and tarif/SCENE.json, or cal.py, vapur.blend and SCENE.npz (wide pictures, characters with hair). There, own is the setting that film is made with."""
import json, os, sys, time
import bpy, numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]; has, scene, mode, out = argv[:4]; a, b, width = map(int, argv[4:7]); run = int(argv[7]) if len(argv) > 7 else 0
OWN = 40, .03; SAMPLES, REF = 64, int(os.environ.get("FILM_REF", 512)); W = os.path.join(os.path.abspath(out), scene); has = os.path.abspath(has); os.makedirs(W, exist_ok=True)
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


def part3():
    """A shot of the film's third part, set up by its own scripts: SCENE is the number of the shot, OWN gets its samples and threshold."""
    global OWN
    import ast, builtins, runpy
    t = open(f"{has}/kart.py", encoding="utf-8").read(); line = lambda k: next(q for q in t.splitlines() if q.startswith(k))
    row = next(q for q in ast.literal_eval(line("IS=")[3:]) if q[0] == int(scene)); E, EK = (ast.literal_eval(q.split("=", 1)[1]) for q in line("E=").split("; "))
    OWN = row[3], row[4]; more = "foto3.blend,kol.blend" if row[0] == 53 else E + EK.get(row[0], "")
    sys.argv = ["film.py", f"{has}/vapur.blend", "--", "--cekim", scene, "--klip", f"{has}/cikti/klip{scene}.npz", "--kare", f"{a}-{b}", "--cikti", W, "--ornek", str(row[3]), "--esik", str(row[4]), "--ucuz", "--en", str(width),
                "--ek", more] + ([] if os.environ.get("FILM_CPU") else ["--gpu"])
    os.chdir(has); bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); got, real = {}, builtins.open

    class Ready(Exception):
        pass

    def ready(kare):
        got["kare"] = kare; raise Ready

    def patched(p, *q, **k):                       # the script goes on to render everything: stop it once the scene stands
        if os.path.basename(str(p)) == "cal.py":
            import io
            x = real(p, *q, **k).read(); mark = "    for f in range(b,s+1,"; assert x.count(mark) == 1; return io.StringIO(x.replace(mark, "    READY(kare)\n" + mark))
        return real(p, *q, **k)
    builtins.open, builtins.READY = patched, ready
    try:
        runpy.run_path(f"{has}/p3cal.py", run_name="__main__")
    except Ready:
        pass
    finally:
        builtins.open = real
    S = bpy.context.scene; C = S.cycles; bpy.context.view_layer.use_pass_mist = False
    if hasattr(S.render.image_settings, "media_type"):
        S.render.image_settings.media_type = "IMAGE"
    C.use_adaptive_sampling, C.samples, C.seed = mode == "own", OWN[0], run * 100; S.render.use_file_extension = True; return S, got["kare"]


def setup():
    global REF
    if os.path.exists(f"{has}/p3cal.py"):
        REF = int(os.environ.get("FILM_REF", 256)); return part3()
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

S, seek = setup(); fast = os.environ.get("FILM_FAST")     # a folder with hizli_kare.py and dogrudan.py: poses the ferry scenes, and tells V2 where things are, without Blender
if fast:
    sys.path.insert(0, fast); import hizli_kare; G = seek.__globals__; seek = hizli_kare.kur(G)
if mode in ("v2", "auto", "v2q", "cyc", "v2half", "v2share", "gather2", "gather4", "gather4x", "gather8x"):
    sys.path[:0] = [REPO, REPO + "/v2"]; import render
    render.T0 = time.time()
    if fast:
        import dogrudan; dogrudan.kur(render, G)
    render.main(["--out", name, "--report", name + ".json", "--start", str(a), "--end", str(b), "--method", dict(auto="auto", cyc="cycles", gather2="gather", gather4="gather", gather4x="gather", gather8x="gather").get(mode, "v2")]
                + (["--samples", "24", "--first", "8", "--most", "16", "--limit", ".004"] if mode == "v2q" else ["--samples", str(max(4, OWN[0] // 2))] + ["--share"] * (mode == "v2share") if mode in ("v2half", "v2share") else ["--samples", str(OWN[0] * (3 if mode[-1] == "x" else 1)), "--every", mode[6]] + ["--reach", "24"] * (mode[6] == "8") if mode[:6] == "gather" else []) + os.environ.get("FILM_MORE", "").split(), seek)
    sys.exit()
os.makedirs(name, exist_ok=True); im = S.render.image_settings; im.file_format, im.color_mode, im.color_depth = "BMP", "RGB", "8"   # uncompressed like the raw frames of V2


def one(f, spp, path):
    q = time.time(); seek(f); S.cycles.samples, S.cycles.seed = spp, run * 100000 + f + (7000000 if mode == "ref" else 0)
    S.render.filepath = path; bpy.ops.render.render(write_still=True, scene=S.name); return time.time() - q


if mode == "own":
    T = [one(f, OWN[0], f"{name}/{f:04d}.bmp") for f in range(a, b + 1)]; json.dump(dict(spp=OWN[0], total=sum(T), frames=T), open(name + ".json", "w"))
elif mode[:3] == "spp":
    T = [one(f, int(mode[3:]), f"{name}/{f:04d}.bmp") for f in range(a, b + 1)]; json.dump(dict(spp=int(mode[3:]), total=sum(T), frames=T), open(name + ".json", "w"))
elif mode == "ref":
    n = b - a; T = [one(f, REF, f"{name}/{f:04d}.bmp") for f in sorted({a + round(n * x) + d for x in (.2, .5, .8) for d in (0, 1)})]
    json.dump(dict(samples=REF, frames=T), open(name + ".json", "w"))
else:   # samples a frame that take as long as the median V2 run; plainq: as the quick settings
    mine = f"{W}/{dict(plainq='v2q', plainhalf='v2half').get(mode, 'v2')}-{run}.json"; runs = [json.load(open(mine))["total"]] if os.path.exists(mine) else sorted(json.load(open(f"{W}/{p}"))["total"] for p in os.listdir(W) if p.startswith(dict(plainq="v2q-", plainhalf="v2half-").get(mode, "v2-")) and p.endswith(".json")); goal = runs[len(runs) // 2] / (b - a + 1); tmp = f"{W}/try.bmp"
    one(a, 4, tmp); t4, t24 = (sorted(one(f, n, tmp) for f in (a + 1, (a + b) // 2, b - 1))[1] for n in (4, 24))
    spp = max(1, round(4 + (goal - t4) * 20 / (t24 - t4))); T = [one(f, spp, f"{name}/{f:04d}.bmp") for f in range(a, b + 1)]
    json.dump(dict(goal=goal, spp=spp, total=sum(T), t4=t4, t24=t24, frames=T), open(name + ".json", "w")); print("PLAIN", spp, sum(T), goal * (b - a + 1), flush=True)
