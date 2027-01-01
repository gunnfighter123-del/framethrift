"""cal.py'deki kare() yerine geçen hızlı hali. Kullanım: import hizli_kare; kare = hizli_kare.kur(globals())
Kütüphane yüklenemezse eski kare() aynen döner."""
import ctypes as ct, os, sys, numpy as np
def kur(G, esik=0.):
    """esik (metre): son yazılan yerinden hiçbir noktası bundan çok kaymayan nesne yeniden yazılmaz, Cycles da onu yeniden hazırlamaz"""
    try: L = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kemik.dll' if os.name == 'nt' else 'kemik.so'))
    except OSError as e: print('hizli_kare yuklenemedi, eski yol:', e); return G['kare']
    L.kemik.restype = None; L.oynadi.restype = ct.c_int; SON = {}; OB, S, z_, RZ, Z, P, Matrix = (G[k] for k in ('OB', 'S', 'z_', 'RZ', 'Z', 'P', 'Matrix')); p = lambda a: None if a is None else a.ctypes.data_as(ct.c_void_p)
    son = {q[0]: i for i, q in enumerate(P)}; H = []       # aynı ad iki kez geçiyorsa yalnız sonuncusu kalıcıdır
    for i, (ad, ki, X, I, W, K) in enumerate(P):
        if son[ad] != i: continue
        X = np.ascontiguousarray(X, np.float32); I = np.ascontiguousarray(I, np.int32); W = np.ascontiguousarray(W, np.float32); tb = int(K > 0 and len(I) == len(X) // K and K > 1); g = None
        if K and ad in RZ: g = np.ascontiguousarray(np.broadcast_to(np.asarray(RZ[ad], np.float64).reshape(-1, 1), (len(X) // K, 1)).ravel())
        H.append((ad, ki, X, I, W, K, tb, g, np.empty_like(X)))
    def kare(f):
        S.frame_set(f)
        for ad, ki, X, I, W, K, tb, g, O in H:
            o = OB[ad]
            if ki not in z_: o.hide_render = True; continue
            M = np.ascontiguousarray(z_[ki][f].reshape(-1, 12), np.float32); L.kemik(p(X), p(I), p(W), p(M), ct.c_longlong(len(X)), int(K), tb, I.shape[1], p(g), ct.c_double(f / 24), p(O)); d = o.data
            if esik:
                if ad in SON and not L.oynadi(p(O), p(SON[ad]), ct.c_longlong(O.size), ct.c_float(esik)): continue
                SON[ad] = O.copy()
            if K: d.attributes['position'].data.foreach_set('vector', O.ravel()); d.update_tag()
            else: d.vertices.foreach_set('co', O.ravel()); d.update()       # 'position' ile yazınca Blender kutuyu ve normalleri eski bırakıyor
        for ad in Z['nes']: OB[str(ad)].matrix_world = Matrix(z_['nes_' + str(ad)][f].tolist())
        k = S.camera.data; k.lens, k.dof.focus_distance, k.dof.aperture_fstop = map(float, Z['lens'][f])
    return kare
