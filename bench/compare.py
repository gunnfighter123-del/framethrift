# SPDX-License-Identifier: GPL-2.0-or-later
"""python compare.py RESULT_DIR REFERENCE_DIR OTHER_SEED_DIR [--video out.mp4]     needs numpy, opencv, ffmpeg
Reports quality against full renders. Two controls:
  other seed  two honest full renders that differ only in noise: the best score that means anything
  flow        the usual shortcut: same key frames, frames in between guessed from optical flow (DIS)"""
import cv2, glob, json, os, subprocess, sys
import numpy as np
R, T, N = sys.argv[1:4]
name = lambda p: os.path.basename(p)
psnr = lambda a, b: 10 * np.log10(65025 / max(((a.astype(float) - b) ** 2).mean(), 1e-9))
worst = lambda a, b: float(np.sqrt(cv2.blur(((a.astype(float) - b) ** 2).mean(2), (16, 16)).max()))
ref = {name(p): cv2.imread(p) for p in sorted(glob.glob(T + "/*.png"))}
rep = json.load(open(R + "/report.json")); first = rep["log"][0]["frame"]; last = rep["log"][-1]["frame"]
full = [q["frame"] for q in rep["log"] if q["how"] == "full"]
res = {k: v for k in ref if (v := cv2.imread(f"{R}/{k}")) is not None}
assert len(res) == rep["frames"] == len(ref), "missing frames"


def flow(A, B, u):
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); g = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (A, B)]
    f, b = d.calc(g[0], g[1], None), d.calc(g[1], g[0], None); y, x = np.mgrid[:A.shape[0], :A.shape[1]].astype("f4")
    p = cv2.remap(A, x - u * f[..., 0], y - u * f[..., 1], 1, borderMode=1); q = cv2.remap(B, x - (1 - u) * b[..., 0], y - (1 - u) * b[..., 1], 1, borderMode=1)
    return cv2.addWeighted(p, 1 - u, q, u, 0)


# give flow as many key frames as the tool's whole path tracing budget would buy, evenly spread
nk = max(2, round(rep["path_traced_share"] * len(ref))); keys = sorted({round(k) for k in np.linspace(first, last, nk)}); fl = {}
for a, b in zip(keys, keys[1:]):
    for f in range(a, b + 1): k = f"{f:04d}.png"; fl[k] = ref[k] if f in (a, b) else flow(ref[f"{a:04d}.png"], ref[f"{b:04d}.png"], (f - a) / (b - a))
out = {}
for label, X, keep in (("framethrift", res, lambda k: int(k[:4]) not in full), ("flow", fl, lambda k: int(k[:4]) not in keys), ("other seed", {name(p): cv2.imread(p) for p in glob.glob(N + "/*.png")}, lambda k: True)):
    ks = [k for k in X if keep(k)]
    out[label] = dict(frames=len(ks), psnr=round(float(np.mean([psnr(X[k], ref[k]) for k in ks])), 1), psnr_worst=round(min(psnr(X[k], ref[k]) for k in ks), 1), block_worst=round(max(worst(X[k], ref[k]) for k in ks), 1)) if ks else None
t = json.load(open(T + "/time.json"))["total"]
print(json.dumps(dict(scene=os.path.basename(R), seconds_full=round(t, 1), seconds_framethrift=round(rep["seconds"]["total"], 1), speedup=round(t / rep["seconds"]["total"], 2), path_traced=rep["path_traced_share"], full_frames=len(full), **out)))
if "--video" in sys.argv:
    h, w = next(iter(ref.values())).shape[:2]
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w*2}x{h}", "-r", "12", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "16", sys.argv[sys.argv.index("--video") + 1]], stdin=subprocess.PIPE)
    for _ in range(2):
        for k in ref:
            x = np.hstack([ref[k], res[k]])
            for i, s in enumerate(("every pixel path traced", f"framethrift ({100 * rep['log'][int(k[:4]) - first]['shaded']:.0f}% path traced)")):
                x[6:36, w * i + 6:w * i + 350] //= 4; cv2.putText(x, s, (w * i + 12, 26), 0, .6, (255, 255, 255), 1, cv2.LINE_AA)
            p.stdin.write(x[..., ::-1].tobytes())
    p.stdin.close(); p.wait()
