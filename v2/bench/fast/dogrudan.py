"""V2'nin okumadığı kareler Blender'a sorulmadan kurulur: iskeletten kafes, kafesten kalınlık ve alt bölme (seyrek çarpım), tellerden şerit.
Kullanım: import dogrudan; dogrudan.kur(render, globals()) ; yalnız kare()'si cal.py gibi olan sahneler. Öğrenilen her nesne, Blender'ın okuduğu karelerle sınanır; tutmazsa eski yola dönülür."""
import ctypes as ct, os, time, hashlib, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); L = ct.CDLL(os.path.join(D, 'ek.dll' if os.name == 'nt' else 'ek.so'))
for q in ('kemik', 'serit', 'ucgen', 'normal', 'seyrek'): getattr(L, q).restype = None
_ = lambda a: None if a is None else a.ctypes.data_as(ct.c_void_p); q64 = ct.c_longlong; KASA = os.environ.get('DOGRUDAN_KASA', os.path.join(D, 'kasa'))
f32 = lambda a: np.ascontiguousarray(a, np.float32); i32 = lambda a: np.ascontiguousarray(a, np.int32)

def altbolme(bpy, me, mod):
    """Alt bölmenin seyrek matrisi: (satır başları, kafes noktası, pay). Rastgele sayılarla sorulup yüz yüz çözülür; aynı ağ bir daha sorulmaz."""
    n, S = len(me.vertices), bpy.context.scene; ps = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', ps); ps = np.append(ps, len(me.loops)).astype(np.int32); pv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', pv)
    cr = np.zeros(len(me.edges), np.float32)
    if 'crease_edge' in me.attributes: me.attributes['crease_edge'].data.foreach_get('value', cr)
    ay = (mod.levels, mod.use_limit_surface, mod.boundary_smooth, mod.use_creases, mod.quality); y = os.path.join(KASA, hashlib.sha1(b''.join([ps.tobytes(), pv.tobytes(), cr.tobytes(), str(ay).encode()])).hexdigest()[:20] + '.npz')
    if os.path.exists(y): z = np.load(y); return z['rs'], z['ci'], z['w']
    vf = [[] for _x in range(n)]
    for f in range(len(ps) - 1):
        for v in pv[ps[f]:ps[f + 1]]: vf[v].append(f)
    fv = [pv[ps[f]:ps[f + 1]] for f in range(len(ps) - 1)]; N = [np.unique(np.concatenate([fv[g] for v in q for g in vf[v]])) for q in fv]
    ob = bpy.data.objects.new('_alt', me); S.collection.objects.link(ob); m = ob.modifiers.new('a', 'SUBSURF')
    for k in ('levels', 'use_limit_surface', 'boundary_smooth', 'use_creases', 'quality'): setattr(m, k, getattr(mod, k))
    R = max(map(len, N)) + 14; r = np.random.default_rng(0); A, B = [], []
    for _x in range(-(-R // 3)):
        a = r.uniform(-1, 1, (n, 3)).astype(np.float32); me.vertices.foreach_set('co', a.ravel()); me.update(); e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; b = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get('co', b); A.append(a); B.append(b.reshape(-1, 3))
    A, B = np.concatenate(A, 1).astype(np.float64), np.concatenate(B, 1).astype(np.float64); es, el = np.empty(len(e.polygons), np.int32), np.empty(len(e.loops), np.int32); e.polygons.foreach_get('loop_start', es); e.loops.foreach_get('vertex_index', el)
    kat = np.repeat(np.arange(len(fv)), [len(q) * 4 ** (mod.levels - 1) for q in fv]); assert len(kat) == len(es), 'yuz sirasi'
    yuz = np.full(len(B), -1); yuz[el] = np.repeat(kat, np.diff(np.append(es, len(el)))); sira = np.argsort(yuz, kind='stable'); bas = np.searchsorted(yuz[sira], np.arange(len(fv) + 1)); RS, CI, W = [None] * len(B), [None] * len(B), [None] * len(B); hata = 0.
    for f in range(len(fv)):
        s = sira[bas[f]:bas[f + 1]]
        if not len(s): continue
        X, *_y = np.linalg.lstsq(A[N[f]].T, B[s].T, rcond=None); hata = max(hata, np.abs(A[N[f]].T @ X - B[s].T).max())
        for v, x in zip(s, X.T): k = np.abs(x) > 2e-6; x = x[k] / x[k].sum(); o = np.argsort(-x); CI[v], W[v] = N[f][k][o], x[o]
    for v in np.nonzero(yuz < 0)[0]: CI[v], W[v] = np.array([0]), np.array([1.])       # yüzü olmayan nokta, hiçbir üçgende yok
    assert hata < 2e-5, f'alt bolme cozulemedi {hata}'
    bpy.data.objects.remove(ob); rs = i32(np.cumsum([0] + [len(q) for q in CI])); ci, w = i32(np.concatenate(CI)), f32(np.concatenate(W)); os.makedirs(KASA, exist_ok=True); np.savez(y, rs=rs, ci=ci, w=w); return rs, ci, w

BILINEN = [], ['SUBSURF'], ['MASK', 'SUBSURF'], ['SOLIDIFY', 'SUBSURF'], ['SOLIDIFY'], ['MASK']
class Et:
    """Bükülen bir ağ: iskelet -> kafes -> (seçilen noktalar | iki yüz) -> alt bölme -> üçgen köşeleri"""
    def __init__(s, bpy, ob, giris, ix):
        s.ob, s.M, s.ix = ob, giris, i32(ix); ob = bpy.data.objects[ob]; mod = [m for m in ob.modifiers if m.show_viewport]; tip = [m.type for m in mod]; s.secim = s.kat = s.alt = None; s.hazir = False
        if tip not in BILINEN: raise ValueError(f'{ob.name}: {tip}')
        if not tip: return
        me0 = ob.data; s.ps, s.pv = np.empty(len(me0.polygons), np.int32), np.empty(len(me0.loops), np.int32); me0.polygons.foreach_get('loop_start', s.ps); me0.loops.foreach_get('vertex_index', s.pv); s.ps = i32(np.append(s.ps, len(me0.loops)))
        ayar = [(m.type, [(q.identifier, str(getattr(m, q.identifier))) for q in m.bl_rna.properties if q.type in ('FLOAT', 'INT', 'BOOLEAN', 'ENUM', 'STRING') and q.identifier not in ('name', 'execution_time', 'persistent_uid', 'is_active', 'show_expanded')]) for m in mod]
        s.yol = os.path.join(KASA, 'usta-' + hashlib.sha1(b''.join([s.ps.tobytes(), s.pv.tobytes(), str((ob.name, len(me0.vertices), ayar, len(s.ix))).encode()])).hexdigest()[:20] + '.npy')
        if os.path.exists(s.yol):                              # bir kez öğrenilmiş: Blender'a hiç sorulmaz. Eskimişse sınama yakalar, more() dosyayı silip yeniden öğrenir
            try:
                with open(s.yol, 'rb') as h: q = [np.load(h) for _x in range(5)]
                s.secim, s.kat, s.alt = q[0] if len(q[0]) else None, q[1] if len(q[1]) else None, tuple(q[2:]) if len(q[2]) else None; s.hazir = True; return
            except (ValueError, EOFError, OSError): pass
        dg = bpy.context.evaluated_depsgraph_get; al = lambda e: (lambda b: (e.vertices.foreach_get('co', b), b.reshape(-1, 3))[1])(np.empty(len(e.vertices) * 3, np.float32)); son = mod[-1] if tip[-1] == 'SUBSURF' else None
        if son: son.show_viewport = False
        ev = ob.evaluated_get(dg()); P = al(ev.data).copy(); me = bpy.data.meshes.new_from_object(ev, depsgraph=dg()) if son else None
        if son: son.show_viewport = True
        co = al(ob.data); n = len(co)
        if tip[0] == 'MASK':
            g = {}; s.secim = np.empty(len(P), np.int32); i = 0
            for j, p in enumerate(P):          # sıra korunur
                while (co[i] != p).any(): i += 1
                s.secim[j] = i; i += 1
        if tip[0] == 'SOLIDIFY':
            assert len(P) == 2 * n, 'kalinlik nokta sayisi'
            N = s.nor(co); s.kat = f32(((P - np.concatenate([co, co])) * np.concatenate([N, N])).sum(1)[:, None])
        if son: s.alt = altbolme(bpy, me, son); bpy.data.meshes.remove(me)
        os.makedirs(KASA, exist_ok=True); y = f'{s.yol}.{os.getpid()}'
        with open(y, 'wb') as h: [np.save(h, np.zeros(0) if q is None else q) for q in (s.secim, s.kat, *(s.alt or (None,) * 3))]
        os.replace(y, s.yol)
    def nor(s, co): N = np.empty_like(co); L.normal(_(co), q64(len(co)), _(s.ps), _(s.pv), q64(len(s.ps) - 1), _(N)); return N
    def noktalar(s, f):
        co = s.M(f)
        if s.secim is not None: co = co[s.secim]
        if s.kat is not None: N = s.nor(co); co = f32(np.concatenate([co, co]) + np.concatenate([N, N]) * s.kat)
        if s.alt: rs, ci, w = s.alt; O = np.empty((len(rs) - 1, 3), np.float32); L.seyrek(_(rs), _(ci), _(w), q64(len(O)), _(co), _(O)); co = O
        return co
    def yaz(s, f, m, eye, O): L.ucgen(_(s.noktalar(f)), _(s.ix), q64(len(s.ix)), _(f32(m[:3, :4])), _(O))

class Sorulan:
    """Pah gibi yüz sayısı değişebilen küçük ağ: yalnız bunlar her karede Blender'a sorulur, V2'nin kendi kuralıyla (tied).
    Pahtan sonraki alt bölmeyi Blender ağ başına 0,3-0,7 saniyede yapıyor: o kapatılır, yerine öğrenilmiş seyrek çarpım geçer"""
    def __init__(s, film, k, giris):
        s.F, s.k, s.M, s.kare, s.alt, s.yavas = film, k, giris, {}, {}, 0; m = [q for q in bpy_().data.objects[k[0]].modifiers if q.show_viewport]; s.son = m[-1] if len(m) > 1 and m[-1].type == 'SUBSURF' and m[-1].levels > 0 else None
    def koy(s, f):
        d = bpy_().data.objects[s.k[0]].data; d.vertices.foreach_set('co', s.M(f).ravel()); d.update()
        if s.son and s.son.show_viewport: s.son.show_viewport = False
    def geri(s):
        if s.son: s.son.show_viewport = True
    def ucgenler(s, me, m):
        me.calc_loop_triangles(); ix = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', ix); co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); return s.dunya(co, ix, m)
    def dunya(s, co, ix, m): t = np.empty((len(ix) // 3, 3, 3), np.float32); L.ucgen(_(co), _(ix), q64(len(ix)), _(np.ascontiguousarray(m[:3, :4])), _(t)); return t
    def cabuk(s, ob, m, n):
        """Alt bölme kapalıyken; None: bu karede bölünmüşü sorulmalı"""
        F, k, bpy = s.F, s.k, bpy_(); me = ob.data; kat = 4 ** (s.son.levels - 1); nl = len(me.loops)
        if nl * 2 * kat != n: return F.tied(k, ob, m, s.ucgenler(me, m))
        pv, ps = np.empty(nl, np.int32), np.empty(len(me.polygons), np.int32); me.loops.foreach_get('vertex_index', pv); me.polygons.foreach_get('loop_start', ps); h = hashlib.sha1(pv.tobytes() + ps.tobytes()).digest()
        if h not in s.alt:
            if len(s.alt) >= 4: return None                     # yüz düzeni durmadan değişiyorsa öğrenmek pahalı
            y = bpy.data.meshes.new_from_object(ob, depsgraph=bpy.context.evaluated_depsgraph_get())
            try: s.alt[h] = altbolme(bpy, y, s.son)
            except AssertionError: s.alt[h] = None
            bpy.data.meshes.remove(y)
        if s.alt[h] is None: return None
        rs, ci, w = s.alt[h]; ix = F.corners.get((k, len(rs) - 1, nl * kat))
        if ix is None: return None
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); O = np.empty((len(rs) - 1, 3), np.float32); L.seyrek(_(rs), _(ci), _(w), q64(len(O)), _(co), _(O)); return s.dunya(O, ix, m)
    def al(s, f, m):
        F, k, bpy = s.F, s.k, bpy_(); n = F.first.table[k][1]; m = f32(m); dg = bpy.context.evaluated_depsgraph_get; ob = bpy.data.objects[k[0]].evaluated_get(dg()); t = None
        if s.son:
            t = s.cabuk(ob, m, n)
            if t is None: s.yavas += 1; s.geri(); ob = bpy.data.objects[k[0]].evaluated_get(dg())
        if t is None:
            me = ob.data; co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); sekil = k, len(me.vertices), len(me.polygons); ix = F.corners.get(sekil)
            if ix is None: me.calc_loop_triangles(); ix = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', ix); F.corners[sekil] = ix
            t = s.dunya(co, ix, m); g = F.tied(k, ob, m, t); t = t if g is None else g
            if s.son: s.son.show_viewport = False
        if len(t) != n: raise ValueError(f'{k[0]}: yuz sayisi degisti')
        s.kare[f] = t
    def yaz(s, f, m, eye, O): O[:] = s.kare[f]
def bpy_(): import bpy; return bpy

def icinde(box, c, more=0.):
    """Film.inside ile aynı hesap, numpy çağrıları olmadan (bir çekimde on binlerce kez soruluyor)"""
    k = c.get('_duz')
    if k is None: l = lambda v: [float(x) for x in v]; k = c['_duz'] = l(c['eye']), l(c['forward']), [(l(c[a]), float(np.linalg.norm(c[a])), float(c['shift'][i])) for i, a in enumerate(('right', 'up'))], float(c['lens']), float(c['focus'])
    e, w, yon, lens, focus = k; a, b = box.tolist(); q = [(x - e[0], y - e[1], z - e[2]) for z in (a[2], b[2]) for y in (a[1], b[1]) for x in (a[0], b[0])]
    z = [x * w[0] + y * w[1] + t * w[2] for x, y, t in q]; en = min(z)
    if en <= 1e-4: return max(z) > 1e-4
    for v, n, kay in yon:
        x = [(p[0] * v[0] + p[1] * v[1] + p[2] * v[2]) / (n * n * t) - kay for p, t in zip(q, z)]; rim = 1.05 + more + lens * abs(1 / en - 1 / focus) / n + lens / en / n
        if min(x) > rim or max(x) < -rim: return False
    return True

class Sac:
    """Teller: ribbons() ile aynı seçim ve aynı sayılar, yalnız gereken teller bükülür"""
    def __init__(s, bpy, ob, giris, K, n, most=30000, points=24):
        d = bpy.data.objects[ob].data; r = np.full(n * K, .01, np.float32); s.K = K; s.nk = points if K > 2 else 2
        if 'radius' in d.attributes: d.attributes['radius'].data.foreach_get('value', r)
        s.step = -(-n // most); q = np.arange(n)[::s.step]; s.few = giris(q[::max(1, n // 500)]); s.cok = giris(q); s.r = f32(r.reshape(n, K)[q].ravel()); s.a = i32(np.arange(len(q)) * K); s.size = i32(np.full(len(q), K)); s.n = len(q) * (s.nk - 1) * 2
    def yaz(s, f, m, eye, O):
        K = s.K; t = np.array([0., 1.])
        if K > 2:
            x = (s.few(f) @ m[:3, :3].T + m[:3, 3]).reshape(-1, K, 3); bend = np.sqrt(np.linalg.norm(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2], axis=2).mean(0) + 1e-9); bend = np.concatenate([[bend[0]], (bend[1:] + bend[:-1]) / 2, [bend[-1]]])
            far = np.concatenate([[0], np.cumsum(bend / bend.sum() + .2 / (K - 1))]); t = np.interp(np.linspace(0, far[-1], s.nk), far, np.linspace(0, 1, K))
        t = np.ascontiguousarray(t, np.float64); p = s.cok(f); L.serit(_(p), _(s.r), _(s.a), _(s.size), q64(len(s.a)), _(t), len(t), _(np.ascontiguousarray(m[:3, :4], np.float64)), ct.c_double(abs(np.linalg.det(m[:3, :3])) ** (1 / 3)), ct.c_double(s.step), _(np.ascontiguousarray(eye, np.float64)), _(O))

def kur(render, G, okunan=3):
    import bpy
    from mathutils import Matrix
    P, z_, RZ, Z, OB, S = (G[k] for k in ('P', 'z_', 'RZ', 'Z', 'OB', 'S')); Kept, Film = render.Kept, render.Film; son = {q[0]: i for i, q in enumerate(P)}; H = {q[0]: q for i, q in enumerate(P) if son[q[0]] == i and q[1] in z_}
    def giris(ad):
        a_, ki, X, I, W, K = H[ad]; X, I, W = f32(X), i32(I), f32(W); k = K or 1; n = len(X) // k; tb = int(K > 1 and len(I) == n)
        def al(tel=None):
            x, ii, w = X, I, W; g = np.broadcast_to(np.asarray(RZ[ad], np.float64).reshape(-1, 1), (n, 1)).ravel() if K and ad in RZ else None
            if tel is not None: x = f32(X.reshape(n, k, 3)[tel].reshape(-1, 3)); ii, w = (np.ascontiguousarray(q[tel] if tb else q.reshape(n, k, -1)[tel].reshape(-1, q.shape[1])) for q in (I, W)); g = g if g is None else g[tel]
            g = None if g is None else np.ascontiguousarray(g)
            def kos(f): O = np.empty_like(x); M = f32(z_[ki][f].reshape(-1, 12)); L.kemik(_(x), _(ii), _(w), _(M), q64(len(x)), int(K), tb, ii.shape[1], _(g), ct.c_double(f / 24), _(O)); return O
            return kos
        return al, K, n
    def hafif(f):                                              # kare()'nin ağlara dokunmayan yarısı
        S.frame_set(f)
        for ad in Z['nes']: OB[str(ad)].matrix_world = Matrix(z_['nes_' + str(ad)][f].tolist())
        k = S.camera.data; k.lens, k.dof.focus_distance, k.dof.aperture_fstop = map(float, Z['lens'][f])
    class Tembel(Kept):
        """Bir karenin üçgenleri, istenince kurulur"""
        def __init__(s, film, f, M, eye, var): s.film, s.f, s.M, s.eye, s.at, s.width = film, f, M, eye, var, {k: 1. for k in var if var[k] is not None}
        def __getitem__(s, k):
            if s.at[k] is None: return None
            O = np.empty((s.film.first.table[k][1], 3, 3), np.float32); s.yaz(k, O); return O
        def yaz(s, k, O):
            if k in s.film.adlar: usta_al(s.film, k)
            U = s.film.usta.get(k)
            if U: U.yaz(s.f, s.M[k], s.eye, O)
            else:
                if s.film.ters[k] is None: O[:] = s.film.kok[k].reshape(O.shape); return
                m = f32((s.M[k] @ s.film.ters[k])[:3, :4]); a, n = s.film.first.table[k]; q = np.ascontiguousarray(s.film.kok[k]); L.ucgen(_(q), _(np.arange(n * 3, dtype=np.int32)), q64(n * 3), _(m), _(O))
    def durus(film):
        return {(i.object.name_full, i.parent.name_full if i.is_instance and i.parent else '', tuple(i.persistent_id) if i.is_instance else ()): np.array(i.matrix_world, np.float64) for i in bpy.context.evaluated_depsgraph_get().object_instances}
    def dik(film):                                             # durus(), ama yalnız yerinden oynayabilen nesneler yeniden okunur
        if film.sabit is None: return durus(film)
        M = dict(film.sabit); dg = bpy.context.evaluated_depsgraph_get()
        for k in film.oynak: M[k] = np.array(OB[k[0]].evaluated_get(dg).matrix_world, np.float64)
        return M
    def ayir(film, M):
        """Kancanın oynattıkları, canlandırması ya da bağı olanlar ve onlara bağlı olanlar her karede okunur; kopya üreten varsa hepsi"""
        oy = {str(q) for q in Z['nes']} | {o.name_full for o in S.objects if o.animation_data or o.constraints or o.parent_type not in ('OBJECT',)}; once = -1
        while len(oy) != once: once = len(oy); oy |= {o.name_full for o in S.objects if o.parent and o.parent.name_full in oy}
        kopya = any(o.instance_type != 'NONE' for o in S.objects) or any(k[1] and (k[1] in oy or k[0] in oy) for k in M if k in film.first.table and film.ters.get(k) is not None)
        film.sabit = None if kopya else M; film.oynak = [k for k in M if k[0] in oy and not k[1]]
    eski_look, eski_more = Film.look_at, Film.more
    def look_at(self, frames):
        if not self.cams and self.blur is False and len(self.all) >= 24: a = self.all; frames = sorted({a[round(i)] for i in np.linspace(0, len(a) - 1, okunan)})
        return eski_look(self, frames)
    def ogren(self):
        F = sorted(self.cams); self.usta, self.kok, self.ters, self.kutu = {}, {}, {}, {}; ex = self.first.table; oynar = sorted(set().union(*(set(q) for q in self.there.values())), key=str); adlar = {}
        self.hook(F[0]); bpy.context.view_layer.update(); MF = {}
        for f in F: hafif(f); bpy.context.view_layer.update(); MF[f] = durus(self)
        for k in ex:
            if k[0] in H and not k[1] and k not in self.bare:
                al, K, n = giris(k[0])
                if K: self.usta[k] = Sac(bpy, k[0], al, K, n); assert self.usta[k].n == ex[k][1], k
                elif [m.type for m in OB[k[0]].modifiers if m.show_viewport] not in BILINEN and len(OB[k[0]].data.polygons): self.usta[k] = Sorulan(self, k, al())
                adlar[k] = al, K
        self.adlar = adlar
        # kamera hangi karede neyi görebilir: seyrek noktaların kutusu, payıyla
        self.seyr = {}
        for k, (al, K) in adlar.items():
            X = H[k[0]][2]; n = len(X) // (K or 1); q = np.unique(np.linspace(0, n - 1, min(n, 600)).astype(int))
            if not K and any(m.type == 'MASK' for m in OB[k[0]].modifiers): usta_al(self, k); w = self.usta[k].secim; q = w[np.unique(np.linspace(0, len(w) - 1, min(len(w), 600)).astype(int))]    # gizli noktalar kutuyu büyütmesin
            if K: self.seyr[k] = al(q)
            else: a_, ki, X, I, W, K_ = H[k[0]]; x, ii, w = f32(X[q]), i32(I[q]), f32(W[q]); self.seyr[k] = lambda f, x=x, ii=ii, w=w, ki=ki: (lambda O: (L.kemik(_(x), _(ii), _(w), _(f32(z_[ki][f].reshape(-1, 12))), q64(len(x)), 0, 0, ii.shape[1], None, ct.c_double(0), _(O)), O)[1])(np.empty_like(x))
        for k in oynar:
            if k in self.usta or k in adlar: continue
            f = next((f for f in F if self.there[f].get(k) is not None), None); q = None if f is None else self.there[f][k]; s, n = ex[k]; self.kok[k] = (self.first.tri[s:s + n] if q is None else np.array(q)).reshape(-1, 3).copy(); self.ters[k] = None if q is None or not np.ptp(self.kok[k], axis=0).any() else np.linalg.inv(MF[f][k]); self.kutu[k] = None if self.ters[k] is None else np.array(bpy.data.objects[k[0]].evaluated_get(bpy.context.evaluated_depsgraph_get()).bound_box, np.float64) @ MF[f][k][:3, :3].T + MF[f][k][:3, 3]    # None: bir noktaya toplanmış, hep orada
        self.katilar = [k for k in oynar if k in self.kok]; ayir(self, MF[F[-1]])
    def usta_al(self, k):
        if k not in self.usta:
            ex = self.first.table[k]; ix = next((v for q, v in self.corners.items() if q[0] == k and len(v) == ex[1] * 3), None)
            if ix is None: me = OB[k[0]].evaluated_get(bpy.context.evaluated_depsgraph_get()).data; me.calc_loop_triangles(); ix = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', ix); assert len(ix) == ex[1] * 3, k
            self.usta[k] = Et(bpy, k[0], self.adlar[k][0](), ix)
    def away(self, cam=None):
        f = self.now_f; M = dik(self); eye = np.array(S.camera.matrix_world.translation, np.float32); var = {}
        for k in self.adlar:
            b = self.box(self.seyr[k](f) @ M[k][:3, :3].T + M[k][:3, 3]); p = .01 + .02 * (b[1] - b[0]).max(); g = self.inside(b, cam)
            if not g and self.inside(b + np.array([[-p], [p]]), cam):      # kenarda: gerçek kutusuna bakılır
                usta_al(self, k); U = self.usta[k]
                if isinstance(U, Sorulan): g = True
                elif isinstance(U, Et): g = self.inside(self.box(U.noktalar(f) @ M[k][:3, :3].T + M[k][:3, 3]), cam)
                else: O = np.empty((U.n, 3, 3), np.float32); U.yaz(f, M[k], eye, O); g = self.inside(self.box(O[::15]), cam)
            var[k] = True if g else None
            if g and isinstance(self.usta.get(k), Sorulan):
                self.usta[k].al(f, M[k])
                if not self.inside(self.box(self.usta[k].kare[f]), cam): var[k] = None; del self.usta[k].kare[f]      # kenardaydı, gerçek kutusu dışarıda
        for k in self.katilar:
            if self.ters[k] is None: var[k] = None; continue
            var[k] = True if self.inside(self.box(self.kutu[k] @ (M[k] @ self.ters[k])[:3, :3].T + (M[k] @ self.ters[k])[:3, 3]), cam) else None
        self.visible.update(k for k in var if var[k]); return Tembel(self, f, M, eye, var)
    def ac(self):
        for u in getattr(self, 'usta', {}).values():
            if isinstance(u, Sorulan): u.geri()
    def more(self):
        left = [f for f in self.all if f not in self.cams]
        if not left: return False
        t = time.perf_counter(); tam = self.hook
        try:
            if self.blur or any(k[0] not in H and any(k not in q for q in self.there.values()) for k in self.extra): raise ValueError(f'hareket bulanikligi {self.blur} ya da sonradan gelen nesne {self.extra}')
            ogren(self); t1 = time.perf_counter()
            def kanca(f):
                self.now_f = f; hafif(f)
                for u in self.usta.values():
                    if isinstance(u, Sorulan): u.koy(f)
            gor = set(self.visible); self.hook, self.away, self.keep, self.inside = kanca, lambda cam=None: away(self, cam), lambda f, q: q, icinde
            eski_look(self, left); self.hook = tam
            for k in list(self.table):
                if k in self.adlar: usta_al(self, k)
            t2 = time.perf_counter(); en, okundu = {}, {}
            for f in sorted(q for q in self.cams if q not in left):
                q = self.there[f]; self.hook = kanca; self.seek(f); self.hook = tam; bpy.context.view_layer.update(); okundu[f] = T = away(self, self.cams[f])
                for k in self.table:
                    g = q.get(k) if k in q else None
                    if g is not None and (k in self.usta or k in self.kok): v = T.get(k); e = np.linalg.norm(v - g, axis=2) if v is not None else np.array([float(np.ptp(g.reshape(-1, 3), axis=0).any() and self.inside(self.box(g), self.cams[f]))]); en[k[0]] = max(en.get(k[0], 0), float(np.percentile(e, 99.9)))
            kotu = {k: v for k, v in en.items() if v > 5e-5}; sor = {k[0]: u.yavas for k, u in self.usta.items() if isinstance(u, Sorulan) and u.kare}
            if sor: print('dogrudan: her karede sorulan kucuk aglar (sayi: kac kez alt bolme de soruldu)', sor, flush=True)
            print(f'dogrudan: {len(left)} kare Blender sorulmadan; ogrenme {t1 - t:.2f}+{t2 - t1:.2f} sn, sinama {time.perf_counter() - t2:.2f}; en buyuk fark (mikrometre)', {k: round(v * 1e6, 1) for k, v in sorted(en.items(), key=lambda q: -q[1])[:12]}, flush=True)
            if kotu:
                eskiler = [u.yol for k, u in self.usta.items() if k[0] in kotu and isinstance(u, Et) and u.hazir]
                if eskiler:
                    print('dogrudan: kasadaki ag eskimis, yeniden ogreniliyor', kotu, flush=True); [os.remove(y) for y in eskiler]
                    for n in ('away', 'keep', 'inside'): self.__dict__.pop(n, None)
                    for c in self.cams.values(): c.pop('_duz', None)
                    for f in left: [d.pop(f, None) for d in (self.cams, self.there, self.expo)]
                    self.hook = tam; ac(self); return more(self)
                raise ValueError(f'fark buyuk: {kotu}')
        except (ValueError, AssertionError) as e:
            import traceback; print('dogrudan: eski yol,', repr(e), traceback.format_exc().splitlines()[-4:], flush=True); self.hook = tam
            for n in ('away', 'keep', 'inside'): self.__dict__.pop(n, None)
            for c in self.cams.values(): c.pop('_duz', None)
            for f in left: [d.pop(f, None) for d in (self.cams, self.there, self.expo)]
            ac(self); self.follow_formula(); eski_look(self, left); return True
        finally: self.hook = tam; ac(self)
        for n in ('away', 'keep', 'inside'): self.__dict__.pop(n, None)
        for c in self.cams.values(): c.pop('_duz', None)
        yer, a, kal, tampon = {}, 0, {}, np.empty((len(self.move_ids), 3, 3), np.float32)
        for k, (_s, n) in self.table.items(): yer[k] = slice(a, a + n); a += n; kal[k] = self.first.tri[_s:_s + n]; tampon[yer[k]] = kal[k]
        for k in [k for k in self.usta if k not in self.table]: del self.usta[k]      # görünmeyenlerin öğrenilmişleri bellekte durmasın
        for f in self.cams:                                    # okunan kareler de aynı yoldan: sınandı, diskten okumaktan hızlı
            if f not in left: self.there[f] = okundu[f]
        hal, orta = dict.fromkeys(yer), {k: q.mean((0, 1)) for k, q in kal.items()}
        def put(q):
            for k, d in yer.items():
                y = 'yok' if k not in q.at else 'nokta' if q.at[k] is None else 'nokta2' if self.ters.get(k, 0) is None else q.M[k].tobytes() if k in self.kok else None
                if y is not None and y == hal[k]: continue     # yerinde duruyor, tamponda zaten doğru
                hal[k] = y
                if y == 'yok': tampon[d] = kal[k]
                elif y == 'nokta': tampon[d] = orta[k]
                else: q.yaz(k, tampon[d])
            return tampon
        self.poses.put = put; return True
    Film.look_at, Film.more = look_at, more
    ft = render.ft
    def ilk(self):                                             # ft.Geometry.__init__ ile aynı sayılar, ağları kopyalamadan
        kasa, parca, self.table, bas = {}, [], {}, 0
        for inst in bpy.context.evaluated_depsgraph_get().object_instances:
            ob = inst.object
            if ob.type not in ft.GEOMETRY or not ob.visible_camera or ob.hide_render: continue
            key = (ob.name_full, inst.parent.name_full if inst.is_instance and inst.parent else '', tuple(inst.persistent_id) if inst.is_instance else ()); src = ob.original.as_pointer(), ob.data.as_pointer() if ob.data else 0
            if src not in kasa:
                me = ob.data if ob.type == 'MESH' else ob.to_mesh(); kasa[src] = None
                if me is not None and len(me.polygons):
                    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); me.calc_loop_triangles(); ix = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', ix); kasa[src] = co, ix
                if ob.type != 'MESH': ob.to_mesh_clear()
            if kasa[src] is None: continue
            co, ix = kasa[src]; n = len(ix) // 3; self.table[key] = bas, n; bas += n; parca.append((co, ix, f32(np.array(inst.matrix_world)[:3, :4])))
        self.tri = np.empty((bas, 3, 3), np.float32)
        for (co, ix, m), (b, n) in zip(parca, self.table.values()): self.tri[b:b + n] = (co.reshape(-1, 3) @ m[:, :3].T + m[:, 3]).astype(np.float32)[ix].reshape(-1, 3, 3)      # Film.away() ile aynı işlem: uzak sahnede son basamak bile yerinden oynamış sayılır
    ft.Geometry.__init__ = ilk
