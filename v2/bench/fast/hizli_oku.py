"""V2 render.py'nin ribbons() işlevinin hızlı hali; aynı seçim, aynı üçgen sırası."""
import ctypes as ct, os, numpy as np
L = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kemik.dll' if os.name == 'nt' else 'kemik.so')); L.serit.restype = L.ucgen.restype = None
_p = lambda a: a.ctypes.data_as(ct.c_void_p)
def ribbons(ob, m, eye, most=30000, points=24, short=.01):
    d = ob.data; n = len(d.points)
    if not n: return None
    first = np.empty(len(d.curves) + 1, np.int32); d.curve_offset_data.foreach_get("value", first)
    p, w = np.empty(n * 3, np.float32), np.full(n, .01, np.float32); d.position_data.foreach_get("vector", p)
    if "radius" in d.attributes: d.attributes["radius"].data.foreach_get("value", w)
    p = p.reshape(-1, 3); yer = lambda i: p[i] @ m[:3, :3].T + m[:3, 3]
    a, size = first[:-1], np.diff(first); few = slice(None, None, max(1, len(a) // 500)); uc, kok = yer((a + size - 1)[few]), yer(a[few])
    if np.median(np.linalg.norm(uc - kok, axis=1) / np.linalg.norm(kok - eye, axis=1)) < short: return None
    step = -(-len(a) // most); a, size = a[::step], size[::step]; k = int(size.max())
    if k > 2:
        t = np.linspace(0, 1, k); x = yer(a[few][:, None] + np.rint(t[None] * (size[few][:, None] - 1)).astype(np.int32))
        bend = np.sqrt(np.linalg.norm(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2], axis=2).mean(0) + 1e-9); bend = np.concatenate([[bend[0]], (bend[1:] + bend[:-1]) / 2, [bend[-1]]])
        far = np.concatenate([[0], np.cumsum(bend / bend.sum() + .2 / (k - 1))]); t = np.interp(np.linspace(0, far[-1], points), far, t)
    else: t = np.array([0., 1.])
    t = np.ascontiguousarray(t, np.float64); out = np.empty((len(a) * (len(t) - 1) * 2, 3, 3), np.float32); a = np.ascontiguousarray(a, np.int32); size = np.ascontiguousarray(size, np.int32)
    L.serit(_p(p), _p(w), _p(a), _p(size), ct.c_longlong(len(a)), _p(t), len(t), _p(np.ascontiguousarray(m[:3, :4], np.float64)), ct.c_double(abs(np.linalg.det(m[:3, :3])) ** (1 / 3)), ct.c_double(step), _p(np.ascontiguousarray(eye, np.float64)), _p(out)); return out
L.oynadi.restype = ct.c_int
def corners(co, ix, m):
    """co[ix] dünya yerinde, (n, 3, 3)"""
    out = np.empty((len(ix) // 3, 3, 3), np.float32); L.ucgen(_p(np.ascontiguousarray(co, np.float32)), _p(np.ascontiguousarray(ix, np.int32)), ct.c_longlong(len(ix)), _p(np.ascontiguousarray(m[:3, :4], np.float32)), _p(out)); return out
def moved(a, b, by=1e-6):
    a, b = np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32); return bool(L.oynadi(_p(a), _p(b), ct.c_longlong(a.size), ct.c_float(by)))
