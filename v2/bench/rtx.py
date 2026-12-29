# SPDX-License-Identifier: GPL-2.0-or-later
"""Runs jobs one after the other on a warm consumer PC: BLENDER_PYTHON rtx.py WORKDIR BLENDER JOBS.json
Waits until the card has cooled, records temperature, memory and paging, stops a job that overheats. Never touches other programs. Starts nothing while the card is busy
or when WORKDIR/STOP exists; run it again and it goes on after the last finished job."""
import ctypes, json, os, subprocess, sys, threading, time
work, blender, jobs = sys.argv[1:4]
os.makedirs(work, exist_ok=True)


class Mem(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("ram", "ram_free", "page", "page_free", "virt", "virt_free", "ext")]


def card():
    q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,utilization.gpu,clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split("\n")[0]
    return [int(x) for x in q.split(",")]


def ram():
    if os.name != "nt":
        return 0, 0
    m = Mem(); m.size = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ram_free >> 20, m.page_free >> 20


out = os.path.join(work, "jobs-result.json"); done = json.load(open(out)) if os.path.exists(out) else {}
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for name, args in json.load(open(jobs)).items():
    args = [q.replace("REPO", REPO).replace("WORK", os.path.abspath(work)) for q in args]
    if name in done:
        continue
    if os.path.exists(os.path.join(work, "STOP")):
        print("STOP found"); break
    use = []
    for i in range(10):
        use.append(card()[2]); time.sleep(1)
    if sorted(use)[5] > 25:
        print("card is busy with something else", use); break
    t = time.time()
    while card()[0] > 62 and time.time() - t < 240:
        time.sleep(5)
    start = card(); log = open(os.path.join(work, name + ".log"), "w"); seen = []; hot = 0; t = time.time()
    p = subprocess.Popen([blender, *args], stdout=log, stderr=subprocess.STDOUT, cwd=work)
    why = ""
    while p.poll() is None:
        time.sleep(1); q = card(); seen.append(q + list(ram())); hot = hot + 1 if q[0] >= 88 else 0
        if hot > 10 or time.time() - t > 900:
            why = "too hot" if hot > 10 else "too long"; p.kill(); p.wait()
    log.close(); s = list(zip(*seen)) or [[0]] * 6
    done[name] = dict(seconds=round(time.time() - t, 1), code=p.returncode, stopped=why, start_temp=start[0], max_temp=max(s[0]), vram_before=start[1], vram_max=max(s[1]), clock_median=sorted(s[3])[len(s[3]) // 2], ram_free_min=min(s[4]), page_free_min=min(s[5]))
    json.dump(done, open(out, "w"), indent=1); print(name, done[name], flush=True)
