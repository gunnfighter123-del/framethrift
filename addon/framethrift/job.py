# SPDX-License-Identifier: GPL-2.0-or-later
"""One render job on disk and the background process that works on it. No bpy in here.

    <out>/0001.png ...            the frames
    <out>/framethrift_job/        job.json, scene.blend (frozen copy of the scene), log.txt, report.json per part
"""
import json, os, re, shutil, subprocess, time

FOLDER = "framethrift_job"
LINE = re.compile(r"framethrift: frame (-?\d+) (\w+), ([\d.]+)% path traced")
MERGE = 4           # frames; re-rendering a short finished gap is cheaper than two more key frames and a restart


def frame_name(f):
    return f"{f:04d}.png"


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def ranges(missing):
    """Sorted frame numbers to (first, last) runs, joining runs separated by at most MERGE frames."""
    out = []
    for f in missing:
        if out and f - out[-1][1] <= MERGE + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [tuple(r) for r in out]


class Job:
    def __init__(self, out, data):
        self.out, self.data = out, data
        self.proc = self.log = None
        self.tail, self.began, self.error = "", 0., ""

    # ---- on disk

    @classmethod
    def create(cls, out, source, scene, start, end, options):
        os.makedirs(os.path.join(out, FOLDER), exist_ok=True)
        j = cls(out, dict(version=1, source=source, scene=scene, start=start, end=end, options=options,
                          done={}, parts=[], finished=False))
        j.save()
        return j

    @classmethod
    def load(cls, out):
        """The job stored in a folder, or None."""
        try:
            with open(os.path.join(out, FOLDER, "job.json"), encoding="utf-8") as f:
                d = json.load(f)
            if d["version"] != 1:
                return None
            d["start"], d["end"], d["done"], d["parts"], d["options"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return cls(out, d)

    def path(self, *p):
        return os.path.join(self.out, FOLDER, *p)

    def save(self):
        write_json(self.path("job.json"), self.data)

    def clear(self):
        """Delete what this job wrote, and nothing else."""
        names = [os.path.join(self.out, frame_name(int(f))) for f in self.data["done"]]
        names += [os.path.join(self.out, n) for n in ("report.json", "settings.json")]
        names += [self.path(n) for n in ("scene.blend", "log.txt", "job.json")]
        for n in names:
            if os.path.isfile(n):
                os.remove(n)

    # ---- progress

    @property
    def total(self):
        return self.data["end"] - self.data["start"] + 1

    def missing(self):
        d = self.data["done"]
        return [f for f in range(self.data["start"], self.data["end"] + 1)
                if str(f) not in d or not os.path.isfile(os.path.join(self.out, frame_name(f)))]

    @property
    def count(self):
        return len(self.data["done"])

    @property
    def running(self):
        return self.proc is not None

    @property
    def resumable(self):
        return not self.running and not self.data["finished"] and os.path.isfile(self.path("scene.blend"))

    def seconds(self):
        return sum(p["seconds"] for p in self.data["parts"]) + (time.time() - self.began if self.running else 0)

    def remaining(self):
        """Estimated seconds left, or None while there is too little to go by."""
        new = self.count - self.before if self.running else 0
        return (time.time() - self.session) / new * (self.total - self.count) if new >= 3 else None

    # ---- process

    def start(self, blender, core_args=(), env=None, autoexec=False):
        """Render everything that is missing. Call poll() regularly afterwards."""
        self.command = [blender, "-b", "-y" if autoexec else "-Y", self.path("scene.blend"), "--python-exit-code", "3",
                        "-P", os.path.join(os.path.dirname(os.path.abspath(__file__)), "runner.py"), "--", *core_args]
        # temporary images go where they are cleaned up even if the process is killed
        self.env = {**os.environ, **{k: self.path("tmp") for k in ("TMPDIR", "TEMP", "TMP")}, **(env or {})}
        gone = set(self.missing())
        self.data["done"] = {f: v for f, v in self.data["done"].items() if int(f) not in gone}
        self.data["finished"] = False
        self.error, self.session, self.before = "", time.time(), self.count
        open(self.path("log.txt"), "w").close()
        self.log = open(self.path("log.txt"), "rb")
        shutil.rmtree(self.path("tmp"), ignore_errors=True)
        os.mkdir(self.path("tmp"))
        self._next()

    def _next(self):
        todo = ranges(self.missing())
        if not todo:
            self._finish()
            return
        a, b = todo[0]
        report = os.path.join(self.out, "report.json")
        if os.path.isfile(report):
            os.remove(report)
        o = self.data["options"]
        cmd = self.command + ["--out", self.out, "--start", str(a), "--end", str(b)]
        for k in ("stride", "threshold"):          # the rest is left to the core
            if k in o:
                cmd += [f"--{k}", str(o[k])]
        self.part = dict(start=a, end=b, seconds=0., shares={})
        self.tail, self.began = "", time.time()
        with open(self.path("log.txt"), "ab") as w:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=w, stderr=subprocess.STDOUT, env=self.env,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _read(self):
        chunk = self.log.read()
        if not chunk:
            return False
        lines = (self.tail + chunk.decode("utf-8", "replace")).split("\n")
        self.tail = lines.pop()
        new = False
        for l in lines:
            m = LINE.search(l)
            if m:
                self.data["done"][m[1]] = [m[2], float(m[3])]
                self.part["shares"][m[1]] = float(m[3])
                new = True
        return new

    def poll(self):
        """Take in what happened since the last call. Returns True while the job is running."""
        if not self.running:
            return False
        code = self.proc.poll()         # before reading, so that no last line is missed
        if self._read():
            self.save()
        if code is None:
            return True
        self._close_part()
        if code or any(p for p in self.missing() if self.part["start"] <= p <= self.part["end"]):
            self.error = self.reason() or f"Blender exited with code {code}"
            self._ended()
            self.save()
            return False
        self._next()
        return self.running

    def _close_part(self):
        self.part["seconds"] = round(time.time() - self.began, 2)
        try:
            with open(os.path.join(self.out, "report.json"), encoding="utf-8") as f:
                r = json.load(f)
            self.part["full_frame_seconds"] = r["full_frame_seconds"]
        except (OSError, ValueError, KeyError):
            pass
        if self.part["shares"]:         # an attempt that failed before its first frame is not rendering time
            self.data["parts"].append(self.part)
        self.proc.stdin.close()

    def _ended(self):
        self.proc = None
        self.log.close()
        shutil.rmtree(self.path("tmp"), ignore_errors=True)

    def _finish(self):
        self._ended()
        self.data["finished"] = True
        self.data["result"] = self.result()
        self.save()
        write_json(os.path.join(self.out, "report.json"), self.data["result"])
        if os.path.isfile(self.path("scene.blend")):
            os.remove(self.path("scene.blend"))

    def stop(self):
        if not self.running:
            return
        self.proc.terminate()
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self._read()
        self._close_part()
        self._ended()
        self.save()

    def kill(self):
        """Stop without touching the disk, for when writing to it is what failed."""
        if self.running:
            self.proc.kill()
            self.proc.wait()
            self._ended()

    def reason(self):
        """The most useful line of the log after a failure."""
        with open(self.path("log.txt"), encoding="utf-8", errors="replace") as f:
            lines = [l.strip() for l in f.read().rpartition("framethrift: ready")[2].splitlines()]
        said = [l.split("stopped: ", 1)[1] for l in lines if l.startswith("framethrift stopped: ")]
        bad = [l for l in lines if re.match(r"(\w+\.)*\w*(Error|Exception)\b", l)]
        return (said or bad or [""])[-1]

    # ---- result

    def result(self):
        """Totals over every part. speed is None when there is no fair estimate of a normal render."""
        parts, done = self.data["parts"], self.data["done"]
        sec = sum(p["seconds"] for p in parts)
        # the first full frame of a part includes the scene set-up; with three or more the median ignores it
        fair = [(sum(s >= 100 for s in p["shares"].values()), p["full_frame_seconds"]) for p in parts if p.get("full_frame_seconds")]
        fair = max((q for q in fair if q[0] >= 3), default=None)
        normal = fair[1] * self.total if fair else None
        return dict(frames=self.total, seconds=round(sec, 1), sessions=len(parts),
                    full_frame_seconds=fair[1] if fair else None,
                    normal_render_seconds_estimate=round(normal, 1) if normal else None,
                    speed_estimate=round(normal / sec, 2) if normal and sec else None,
                    path_traced_share=round(sum(v[1] for v in done.values()) / 100 / max(len(done), 1), 4),
                    log=[dict(frame=int(f), how=v[0], shaded=round(v[1] / 100, 4))
                         for f, v in sorted(done.items(), key=lambda q: int(q[0]))])
