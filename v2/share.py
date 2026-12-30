# SPDX-License-Identifier: GPL-2.0-or-later
"""Views that share their samples: every view averages its own raw picture with what the others saw of the same surface points, and is
denoised after that. Two things Cycles does not hand over: the passes of a render (read from its EXR) and its denoiser (called in the
library that comes with Blender)."""
import ctypes
import glob
import os
import struct
import numpy as np


def read(path, *want):
    """Passes of an uncompressed EXR with one part, as Blender writes it: for each name in `want` an array (height, width, 3), half floats."""
    b = np.memmap(path, np.uint8, "r")
    head = bytes(b[:1 << 20])
    if head[:4] != b"\x76\x2f\x31\x01" or head[5] & 0x12:
        raise ValueError("not an EXR with one part and scan lines")
    text = lambda p: (head[p:head.index(b"\0", p)].decode(), head.index(b"\0", p) + 1)
    p, a = 8, {}
    while head[p]:
        name, p = text(p)
        kind, p = text(p)
        n, = struct.unpack_from("<i", head, p)
        a[name] = p + 4, n
        p += 4 + n
    p += 1
    if head[a["compression"][0]]:
        raise ValueError("compressed EXR")
    x0, y0, x1, y1 = struct.unpack_from("<4i", head, a["dataWindow"][0])
    W, H = x1 - x0 + 1, y1 - y0 + 1
    at, q, end = {}, a["channels"][0], 0
    while head[q]:
        name, q = text(q)
        kind, = struct.unpack_from("<i", head, q)
        q += 16
        size = 2 if kind == 1 else 4
        at[name] = end, "<f2" if kind == 1 else "<f4" if kind == 2 else "<u4", size
        end += W * size
    rows = b[p + 8 * H:p + 8 * H + H * (8 + end)].reshape(H, 8 + end)
    out = []
    for w in want:
        found = sorted(k for k in at if w + "." in k)
        order = [k for c in ("RGB", "XYZ") for e in c for k in found if k.endswith("." + e)]
        if len(order) != 3:
            raise KeyError(f"{w}: {sorted(at)}")
        x = np.empty((H, W, 3), np.float16)
        for i, k in enumerate(order):
            start, kind, size = at[k]
            x[..., i] = np.ascontiguousarray(rows[:, 8 + start:8 + start + W * size]).view(kind)
        out.append(x)
    return out


class Denoiser:
    """OpenImageDenoise as Cycles uses it: albedo and normal are cleaned first, then guide the light."""

    def __init__(self, card, memory=2500):
        import bpy
        home, h = [os.path.dirname(bpy.app.binary_path)] if bpy.app.binary_path else [], os.path.dirname(os.path.abspath(bpy.__file__))
        for _ in range(5):                                     # Blender's own folder is above that of its scripts
            home.append(h)
            h = os.path.dirname(h)
        places = [p for h in home for q in ("blender.shared/OpenImageDenoise.dll", "OpenImageDenoise.dll", "lib/libOpenImageDenoise.so*", "Resources/lib/libOpenImageDenoise*.dylib") for p in sorted(glob.glob(os.path.join(h, q)))]
        if not places:
            raise OSError(f"no OpenImageDenoise near {home[0]}")
        if os.name == "nt":
            os.add_dll_directory(os.path.dirname(os.path.abspath(places[0])))
        L = self.L = ctypes.CDLL(places[0])
        P, S, Z = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        for name, back, *take in (("NewDevice", P, ctypes.c_int), ("CommitDevice", None, P), ("GetDeviceError", ctypes.c_int, P, ctypes.POINTER(S)), ("GetDeviceInt", ctypes.c_int, P, S),
                                  ("NewBuffer", P, P, Z), ("WriteBuffer", None, P, Z, Z, P), ("ReadBuffer", None, P, Z, Z, P), ("ReleaseBuffer", None, P),
                                  ("NewFilter", P, P, S), ("SetFilterImage", None, P, S, P, ctypes.c_int, Z, Z, Z, Z, Z), ("SetFilterBool", None, P, S, ctypes.c_bool), ("SetFilterInt", None, P, S, ctypes.c_int),
                                  ("CommitFilter", None, P), ("ExecuteFilter", None, P), ("ReleaseFilter", None, P), ("ReleaseDevice", None, P)):
            f = getattr(L, "oidn" + name)
            f.restype, f.argtypes = back, take
            setattr(self, name, f)
        self.memory = memory
        for kind in (3, 0) if card else (0,):                  # CUDA, or whatever is fastest here
            self.dev = self.NewDevice(kind)
            if self.dev:
                self.CommitDevice(self.dev)
                e = ctypes.c_char_p()
                if not self.GetDeviceError(self.dev, ctypes.byref(e)):
                    break
                self.ReleaseDevice(self.dev)
                self.dev = None
        if not self.dev:
            raise OSError("OpenImageDenoise found no device")
        self.kind = {1: "CPU", 2: "SYCL", 3: "CUDA", 4: "HIP", 5: "METAL"}.get(self.GetDeviceInt(self.dev, b"type"), "?")
        self.size, self.buf = None, {}

    def run(self, out, hdr=False, clean=False, **images):
        H, W = self.size
        f = self.NewFilter(self.dev, b"RT")
        for name, b in [*images.items(), ("output", out)]:
            self.SetFilterImage(f, name.encode(), self.buf[b], 3, W, H, 0, 12, 12 * W)
        self.SetFilterBool(f, b"hdr", hdr)
        self.SetFilterBool(f, b"cleanAux", clean)
        self.SetFilterInt(f, b"maxMemoryMB", self.memory)
        self.CommitFilter(f)
        self.ExecuteFilter(f)
        self.ReleaseFilter(f)
        e = ctypes.c_char_p()
        if self.GetDeviceError(self.dev, ctypes.byref(e)):
            raise RuntimeError(f"OpenImageDenoise: {(e.value or b'').decode()}")

    def __call__(self, rgb, albedo, normal):
        """(height, width, 3) each, linear light; gives the clean picture."""
        if self.size != rgb.shape[:2]:
            self.close(False)
            self.size = rgb.shape[:2]
            self.buf = {k: self.NewBuffer(self.dev, rgb.shape[0] * rgb.shape[1] * 12) for k in ("color", "albedo", "normal")}
        for k, x in (("color", np.maximum(rgb, 0)), ("albedo", np.clip(albedo, 0, 1)), ("normal", np.clip(normal, -1, 1))):
            x = np.ascontiguousarray(np.nan_to_num(x), np.float32)
            self.WriteBuffer(self.buf[k], 0, x.nbytes, x.ctypes.data)
        self.run("albedo", albedo="albedo")
        self.run("normal", normal="normal")
        self.run("color", True, True, color="color", albedo="albedo", normal="normal")
        x = np.empty((*self.size, 3), np.float32)
        self.ReadBuffer(self.buf["color"], 0, x.nbytes, x.ctypes.data)
        return x

    def close(self, all=True):
        for b in self.buf.values():
            self.ReleaseBuffer(b)
        self.buf = {}
        if all and self.dev:
            self.ReleaseDevice(self.dev)
            self.dev = None
