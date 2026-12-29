"""python3 -m unittest: job.py without Blender, a fake process stands in for it."""
import importlib.util, json, os, stat, sys, tempfile, time, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("job", os.path.join(HERE, "..", "framethrift", "job.py"))
J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)
FAKE = '''#!%s
import json, os, sys, time
a = sys.argv; g = lambda k: a[a.index(k) + 1]
print("ImportError: some other add-on"); print("framethrift: ready"); print("framethrift: denoising on the GPU instead of the CPU", flush=True)
if "REFUSE" in os.environ: print("framethrift stopped: no camera"); sys.exit(3)
out, s, e = g("--out"), int(g("--start")), int(g("--end"))
for f in range(s, e + 1):
    if str(f) == os.environ.get("FAIL"): print("ValueError: boom"); sys.exit(3)
    if str(f) == os.environ.get("CRASH"): os.abort()
    open(os.path.join(out, "%%04d.png" %% f), "w").close()
    print("framethrift: frame %%d %%s, %%.1f%%%% path traced" %% (f, "full" if f %% 3 == 0 else "reused", 100. if f %% 3 == 0 else 10.), flush=True)
    time.sleep(float(os.environ.get("NAP", 0)))
json.dump(dict(full_frame_seconds=2.), open(os.path.join(out, "report.json"), "w"))
''' % sys.executable

class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.exe = os.path.join(self.d, "fake")
        with open(self.exe, "w") as f: f.write(FAKE)
        os.chmod(self.exe, 0o755)
        self.out = os.path.join(self.d, "çıktı klasörü")
        self.j = J.Job.create(self.out, "a.blend", "S", 1, 12, dict(stride=4))
        open(self.j.path("scene.blend"), "w").close()
    def wait(self, j):
        while j.poll(): time.sleep(.02)
    def test_ranges(self):
        self.assertEqual(J.ranges([1, 2, 3, 9, 15]), [(1, 3), (9, 9), (15, 15)])
        self.assertEqual(J.ranges([1, 2, 3, 8, 13]), [(1, 13)])
        self.assertEqual(J.ranges([]), [])
    def test_full_run(self):
        self.j.start(self.exe); self.wait(self.j)
        self.assertTrue(self.j.data["finished"]); r = self.j.data["result"]
        self.assertEqual(r["frames"], 12); self.assertAlmostEqual(r["path_traced_share"], .4)
        self.assertEqual(r["normal_render_seconds_estimate"], 24)
        self.assertFalse(os.path.exists(self.j.path("scene.blend")))
    def test_stop_and_continue_after_reload(self):
        self.j.start(self.exe, env=dict(NAP=".1")); t = time.time()
        while self.j.count < 5 and time.time() - t < 20: self.j.poll(); time.sleep(.02)
        self.j.stop(); n = self.j.count
        self.assertTrue(5 <= n < 12 and not self.j.running and self.j.resumable)
        k = J.Job.load(self.out); self.assertEqual(k.count, n)
        os.remove(os.path.join(self.out, "0002.png"))           # a deleted frame is rendered again
        k.start(self.exe); self.wait(k)
        self.assertTrue(k.data["finished"]); self.assertEqual(k.missing(), []); self.assertGreaterEqual(k.data["result"]["sessions"], 2)
    def test_failure_keeps_frames_and_says_why(self):
        self.j.start(self.exe, env=dict(FAIL="6")); self.wait(self.j)
        self.assertEqual(self.j.error, "ValueError: boom"); self.assertEqual(self.j.count, 5); self.assertTrue(self.j.resumable)
    def test_reason_is_not_an_information_line(self):
        self.j.start(self.exe, env=dict(CRASH="3")); self.wait(self.j); self.assertIn("exited with code", self.j.error)
        self.j.start(self.exe, env=dict(REFUSE="1")); self.wait(self.j); self.assertEqual(self.j.error, "no camera")
    def test_clear_leaves_foreign_files(self):
        self.j.start(self.exe); self.wait(self.j)
        keep = os.path.join(self.out, "0099.png"); open(keep, "w").close()
        self.j.clear(); self.assertEqual([f for f in os.listdir(self.out) if f != J.FOLDER], ["0099.png"])
    def test_broken_job_file(self):
        with open(self.j.path("job.json"), "w") as f: f.write("{")
        self.assertIsNone(J.Job.load(self.out))
if __name__ == "__main__": unittest.main()
