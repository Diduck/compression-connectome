import os
import bisect
import struct
import sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import base as B
import cmgap
import vec
import nbt
import wfeat
import graft15
import wpass15
import idgol
import bigw
import json
PERM_FILE = os.path.join(HERE, '..', '..', 'recherche', 'ordres', 'perm_v3.npy')
SIGMA_FILE = os.path.join(HERE, '..', '..', 'recherche', 'jumeaux', 'sigma_large.npy')
VEC_FILE = os.path.join(HERE, '..', '..', 'recherche', 'v26', 'vec_p03x18.npz')
COEF_FILE = os.path.join(HERE, '..', '..', 'recherche', 'v12', 'wreg_coef.npy')
NB_FILE = os.path.join(HERE, '..', '..', 'recherche', 'poids2', 'nb_mlp32f24.npz')
CORR_FILE = os.path.join(HERE, '..', '..', 'recherche', 'v15_poids', 'corr_team_v14.json')
CFG15 = dict(team=True, tctx=True)
TYPES_FILE = os.path.join(HERE, '..', '..', 'recherche', 'v20', 'types_hemi.npz')
DL_FILE = os.path.join(HERE, '..', '..', 'recherche', 'v26', 'dl_p03x18.json')
DYN17 = True
COLS_FILE = os.path.join(HERE, '..', '..', 'recherche', 'v20', 'cols_rid.npz')
P78R = 6
_C78 = None

def _cols78(ids, perm):
    with np.load(COLS_FILE) as z:
        rid, col, eye, A = (z['root_id'].astype(np.int64), z['col'].astype(np.int64), z['eye'].astype(np.int64), z['A'])
    k = np.minimum(np.searchsorted(rid, ids), len(rid) - 1)
    ok = rid[k] == ids
    cp = np.where(ok, col[k], -1)[perm]
    ep = np.where(ok, eye[k], 0)[perm]
    cp = np.where(ep > 0, cp, -1)
    ep = np.where(cp >= 0, ep, 0)
    return (cp, ep, A)

def _mk78(cp, ep, A):
    import addr78
    lab = addr78.bfs_order(A)
    Ab = np.zeros_like(A)
    ii, jj = np.nonzero(A)
    Ab[lab[ii], lab[jj]] = True
    return dict(c=np.where(cp >= 0, lab[np.maximum(cp, 0)], -1), e=ep, D=addr78.dist(Ab), R=P78R)

def _set78(cp, ep, A):
    global _C78
    _C78 = _mk78(cp, ep, A)

def _types17(ids, perm):
    with np.load(TYPES_FILE) as z:
        rid, ty = (z['root_id'].astype(np.int64), z['type'].astype(np.int64))
    k = np.minimum(np.searchsorted(rid, ids), len(rid) - 1)
    g = np.where(rid[k] == ids, ty[k], -1)[perm]
    G = int(g.max(initial=-1)) + 1
    fo = np.unique(g[g >= 0], return_index=True)[1]
    rk = np.full(G + 1, -1, np.int64)
    u = g[g >= 0][np.sort(fo)]
    rk[u] = np.arange(len(u))
    return (np.where(g >= 0, rk[np.maximum(g, 0)], -1), len(u))

def _blk17_enc(g, G, deg, tw=None, a78=None):
    if G == 0:
        return b''
    with open(DL_FILE, encoding='utf-8') as f:
        jd = json.load(f)
    DL, nb = ([int(v) for v in jd['delta']], int(jd['nb']))
    import lzma
    d = lzma.compress(struct.pack(f'<{len(DL)}b', *DL), preset=9 | lzma.PRESET_EXTREME)
    global _C78
    ab = b''
    _C78 = None
    if a78 is not None:
        import addr78
        ab = addr78.encode(a78[0], a78[1], tw, g, a78[2])
        _set78(*a78)
    _set17(g, DL, nb, deg)
    return struct.pack('<BHI', nb, len(DL), len(d)) + d + ab

def _blk17_dec(b, g, deg, tw=None):
    import lzma
    global _C78
    nb, nd, nx = struct.unpack_from('<BHI', b, 0)
    DL = list(struct.unpack(f'<{nd}b', lzma.decompress(bytes(b[7:7 + nx]))))
    _C78 = None
    if len(b) > 7 + nx:
        import addr78
        cp, ep, A = addr78.decode(b[7 + nx:], tw, g, len(g), _AD)
        _C78 = dict(c=cp, e=ep, D=addr78.dist(A), R=P78R)
    _set17(g, DL, nb, deg)

def _set17(g, DL, nb, deg):
    import lat
    cmgap.LAT2 = cmgap.DYN = lat.DynLatent(cmgap.LAT, g, np.asarray(DL, np.int64), nb, deg, _C78)

def _cfg15():
    cfg = dict(CFG15)
    with open(CORR_FILE, encoding='utf-8') as f:
        j = json.load(f)
    cfg['corr'] = dict(bmu=[int(v) for v in j['bmu']], br=[int(v) for v in j['br']])
    return cfg
GROUP_NAMES = ['P41', 'P41b', 'P41c', 'P42p2', 'P42si', 'P42so', 'P42rp', 'P42n', 'P42x', 'P46', 'LAT', 'LAT2', 'REG', 'NBd', 'NBa']
GROUPS = list(GROUP_NAMES)
HDR12 = '<I'
J65N = ['cnt', 'dj2', 'dj3', 'dj4', 'dj6', 'dj8']
J65 = ['cnt', 'dj4']
P68 = ['ci', 'cir']

def _twin_early(tw):
    i = np.arange(len(tw))
    return np.where((tw >= 0) & (tw < i), tw, -1)

def _fen_pref(tree, i):
    r = 0
    while i > 0:
        r += tree[i]
        i -= i & -i
    return r

def _fen_del(tree, i, S):
    i += 1
    while i <= S:
        tree[i] -= 1
        i += i & -i

def _fen_find(tree, r, S):
    pos = 0
    step = 1 << S.bit_length()
    while step:
        nx = pos + step
        if nx <= S and tree[nx] <= r:
            pos = nx
            r -= tree[nx]
        step >>= 1
    return pos

def _tb(r, n):
    if n <= 1:
        return (0, 0)
    k = n.bit_length() - 1
    u = (1 << k + 1) - n
    return (r, k) if r < u else (r + u, k + 1)

class _AD:

    def __init__(self, buf, nctx, A):
        self.x = int(np.frombuffer(buf, np.uint32, 1, 12)[0])
        self.w = np.frombuffer(buf, np.uint16, (len(buf) - 16) // 2, 16).tolist()
        self.p = 0
        self.C, self.T = B._adapt_scalar(nctx, A)
        self.A = A
        self.K = B.AM - A

    def get(self, c):
        row = self.C[c]
        tc = self.T[c]
        x = self.x
        slot = x & B.AM - 1
        cs = 0
        v = 0
        while True:
            f = row[v] * self.K // tc + 1
            if cs + f > slot or v == self.A - 1:
                break
            cs += f
            v += 1
        x = f * (x >> B.SB) + slot - cs
        if x < B.RL:
            x = x << 16 | self.w[self.p]
            self.p += 1
        self.x = x
        B._upd_scalar(self.C, self.T, c, v)
        return v

def _walk(L, tgt, t=-1, r=-1):
    j = bisect.bisect_left(L, tgt)
    i = j - 1
    n = 0
    while True:
        if i >= 0 and (j >= len(L) or tgt - L[i] <= L[j] - tgt):
            s = L[i]
            i -= 1
        else:
            s = L[j]
            j += 1
        if s == t or n == r:
            return (n, s)
        n += 1

def _sig_enc(tw, g, G):
    N = len(tw)
    st = np.where(tw < 0, 0, np.where(tw > np.arange(N), 1, 2))
    inner = [struct.pack('<I', G)]
    lab = np.where(g >= 0, g, G) if G else np.zeros(N, np.int64)
    if G:
        import labels15
        inner.append(B._blk(labels15.encode(lab, np.ones(G, np.int64))))
    inner.append(B._blk(B.adaptive_encode(st, np.r_[3, st[:-1]], 4, 3, 1)))
    sec = np.flatnonzero(st == 2)
    S = len(sec)
    tree = B._fenwick_full(S)
    vals, widths, fs, fc, hs, hc = ([], [], [], [], [], [])
    free = {}
    labl = lab.tolist()
    for x in sec.tolist():
        if labl[x] < G:
            free.setdefault(labl[x], []).append(x)
    last = {}
    fp = np.flatnonzero(st == 1)
    for p, t, k, lo in zip(fp.tolist(), tw[fp].tolist(), np.searchsorted(sec, tw[fp]).tolist(), np.searchsorted(sec, fp).tolist()):
        a = labl[p]
        L = free.get(a) if a < G else None
        sm = False
        if L:
            assert L[0] > p
            h = a in last
            sm = labl[t] == a
            fc.append(2 * h + (len(L) > 1))
            fs.append(int(sm))
        if sm:
            if len(L) > 1:
                r = _walk(L, last[a] + 1 if h else p, t=t)[0] + 1
                b = r.bit_length() - 1
                if b <= 1:
                    hs.append(r - 1)
                else:
                    hs.append(2 * b - 1 + (r >> b - 1 & 1))
                    vals.append(r & (1 << b - 1) - 1)
                    widths.append(b - 1)
                hc.append(4 * h + min(3, (len(L) - 1).bit_length() // 3))
        else:
            base = _fen_pref(tree, lo)
            n = _fen_pref(tree, S) - base
            v, w = _tb(_fen_pref(tree, k) - base, n)
            vals.append(v)
            widths.append(w)
        if a < G:
            last[a] = t
        _fen_del(tree, k, S)
        if labl[t] < G:
            Lt = free[labl[t]]
            del Lt[bisect.bisect_left(Lt, t)]
    if G:
        A = max(hs, default=0) + 1
        inner += [B._blk(B.adaptive_encode(np.array(fs, np.int64), np.array(fc, np.int64), 4, 2, 1)), struct.pack('<B', A), B._blk(B.adaptive_encode(np.array(hs, np.int64), np.array(hc, np.int64), 8, A, 1))]
    return B._blk(b''.join(inner)) + B.bits_pack(np.array(vals, np.int64), np.array(widths, np.int64))

def _sig_dec(data, off, N):
    b, off = B._rd(data, off)
    G = struct.unpack_from('<I', b, 0)[0]
    o = 4
    if G:
        import labels15
        lb, o = B._rd(b, o)
        lab = labels15.decode(bytes(lb), np.ones(G, np.int64))
    else:
        lab = np.zeros(N, np.int64)
    sb, o = B._rd(b, o)
    st = B.adaptive_decode_prev(sb, 4, 3, 3)
    if G:
        fb, o = B._rd(b, o)
        A = b[o]
        o += 1
        hb, o = B._rd(b, o)
        FD = _AD(fb, 4, 2)
        HD = _AD(hb, 8, A)
    sec = np.flatnonzero(st == 2)
    S = len(sec)
    hdr, off = B._rd(data, off)
    tot = struct.unpack_from('<Q', hdr, 0)[0]
    bits = np.unpackbits(np.frombuffer(hdr, np.uint8, len(hdr) - 8, 8))[:tot].tolist()
    bp = 0
    tree = B._fenwick_full(S)
    tw = np.full(N, -1, np.int64)
    fp = np.flatnonzero(st == 1)
    secl = sec.tolist()
    pairs = []
    free = {}
    labl = lab.tolist()
    for x in secl:
        if labl[x] < G:
            free.setdefault(labl[x], []).append(x)
    last = {}
    for p, lo in zip(fp.tolist(), np.searchsorted(sec, fp).tolist()):
        a = labl[p]
        L = free.get(a) if a < G else None
        sm = 0
        if L:
            h = a in last
            sm = FD.get(2 * h + (len(L) > 1))
        if sm:
            t = L[0]
            if len(L) > 1:
                y = HD.get(4 * h + min(3, (len(L) - 1).bit_length() // 3))
                if y < 3:
                    r = y + 1
                else:
                    e = (y + 1) // 2 - 1
                    v = 0
                    for _ in range(e):
                        v = v << 1 | bits[bp]
                        bp += 1
                    r = (2 | y + 1 & 1) << e | v
                t = _walk(L, last[a] + 1 if h else p, r=r - 1)[1]
            idx = bisect.bisect_left(secl, t)
        else:
            base = _fen_pref(tree, lo)
            n = _fen_pref(tree, S) - base
            r = 0
            if n > 1:
                k = n.bit_length() - 1
                u = (1 << k + 1) - n
                v = 0
                for _ in range(k):
                    v = v << 1 | bits[bp]
                    bp += 1
                if v >= u:
                    v = v << 1 | bits[bp]
                    bp += 1
                    v -= u
                r = v
            idx = _fen_find(tree, base + r, S)
            t = secl[idx]
        pairs.append((p, t))
        if a < G:
            last[a] = t
        _fen_del(tree, idx, S)
        if labl[t] < G:
            Lt = free[labl[t]]
            del Lt[bisect.bisect_left(Lt, t)]
    if pairs:
        pq = np.array(pairs, np.int64)
        tw[pq[:, 0]] = pq[:, 1]
        tw[pq[:, 1]] = pq[:, 0]
    return (tw, off, np.where(lab < G, lab, -1) if G else None, G)

class _TC:

    def __init__(self, g, twe, A, mode):
        self.g = [-1] * len(twe) if g is None else g.tolist()
        self.twe = twe.tolist()
        self.A = A
        self.m = mode
        self.pv = 3 if mode == 's' else A
        self.S = {}
        self.n = {}
        self.last = {}

    def ctx(self, i, out):
        tj = self.twe[i]
        a = self.g[i]
        A = self.A
        if self.m == 's':
            return (4 + out[tj] * 4 + self.pv if tj >= 0 else self.pv) * 4 + (1 + self.last[a] if a in self.last else 0)
        if a in self.n:
            tm = (2 * self.S[a] + self.n[a]) // (2 * self.n[a])
            if tj >= 0:
                return 3 * A + 1 + out[tj] * 5 + min(max(tm - out[tj], -2), 2) + 2
            return 2 * A + 1 + tm
        return A + 1 + out[tj] if tj >= 0 else self.pv

    def upd(self, i, v):
        self.pv = v
        a = self.g[i]
        if a >= 0:
            self.S[a] = self.S.get(a, 0) + v
            self.n[a] = self.n.get(a, 0) + 1
            self.last[a] = v

def _tc_enc(sym, g, twe, A, mode):
    sym = np.asarray(sym, np.int64)
    sl = sym.tolist()
    tc = _TC(g, twe, A, mode)
    ctx = []
    for i in range(len(sl)):
        ctx.append(tc.ctx(i, sl))
        tc.upd(i, sl[i])
    nctx, na = (64, 3) if mode == 's' else (8 * A + 1, A)
    return B._blk(B.adaptive_encode(sym, np.array(ctx, np.int64), nctx, na, 1))

def _tc_dec(buf, g, twe, A, mode):
    n = struct.unpack_from('<Q', buf, 0)[0]
    nctx, na = (64, 3) if mode == 's' else (8 * A + 1, A)
    D = _AD(buf, nctx, na)
    tc = _TC(g, twe, A, mode)
    out = [0] * n
    for i in range(n):
        v = D.get(tc.ctx(i, out))
        out[i] = v
        tc.upd(i, v)
    return np.array(out, np.int64)
PARALLEL = True

def encode(c, perm=None, sigma=None, groups=None):
    ids, post0, pre0, w0, sign0 = (np.asarray(c[k]) for k in ('ids', 'pre', 'post', 'w', 'sign'))
    N, E = (len(ids), len(pre0))
    assert (np.diff(ids) > 0).all()
    if perm is None:
        perm = np.load(PERM_FILE).astype(np.int64)
    assert np.array_equal(np.sort(perm), np.arange(N))
    inv = np.empty(N, np.int64)
    inv[perm] = np.arange(N)
    pre, post = (inv[pre0], inv[post0])
    o = np.lexsort((post, pre))
    pre, post, w = (pre[o], post[o], w0[o].astype(np.int64))
    deg = np.bincount(pre, minlength=N)
    sg = (np.load(SIGMA_FILE) if sigma is None else np.asarray(sigma)).astype(np.int64)
    tw = np.where(sg[perm] >= 0, inv[np.maximum(sg[perm], 0)], -1)
    tw[tw == np.arange(N)] = -1
    assert np.all(tw[tw[tw >= 0]] == np.flatnonzero(tw >= 0))
    ws = np.minimum(w, B.WCAP) - 1
    with np.load(VEC_FILE) as z:
        model = {k: z[k] for k in z.files}
    kout = np.bincount(post, minlength=N)
    s0 = sign0[perm] == 0
    groups = list(GROUPS if groups is None else groups)
    assert all((g in GROUP_NAMES for g in groups))
    groups = [g for g in GROUP_NAMES if g in groups]
    coef = np.load(COEF_FILE).astype(np.int64) if 'REG' in groups else None
    if coef is not None:
        assert np.abs(coef).max() < 1 << 15
    nbp = None
    if {'NBd', 'NBa'} & set(groups):
        assert 'REG' in groups
        with np.load(NB_FILE) as z:
            nbp = {k: z[k].astype(np.int64) for k in nbt.PK}
            nbp['S'] = int(z['S'])
    LATo = vec.build(model, deg, kout, s0, N, tw)
    cfg15 = _cfg15()
    g17, G17 = _types17(ids, perm) if E and DYN17 and LATo.fast else (None, 0)
    cfg15['types'] = g17 if G17 else None
    a78 = _cols78(ids, perm) if G17 else None
    cfg15['c78'] = _mk78(*a78) if a78 is not None else None
    ex = None
    if PARALLEL:
        try:
            import concurrent.futures as cf
            import multiprocessing as mp
            ex = cf.ProcessPoolExecutor(2, mp_context=mp.get_context('spawn'))
            f_w = ex.submit(graft15.job_weights15, N, E, pre, post, ws, tw, groups, LATo.wf, coef, nbp, cfg15)
            f_l = ex.submit(vec.encode_stream, model, deg, kout, s0, N, tw)
        except Exception:
            ex = None
    out = [struct.pack('<QQ', N, E)]
    out.append(idgol.encode(ids))
    out.append(B._perm_enc(perm))
    out.append(_sig_enc(tw, g17, G17))
    h12 = struct.pack(HDR12, sum((1 << GROUP_NAMES.index(g) for g in groups)))
    if J65:
        h12 += struct.pack('<I', sum((1 << J65N.index(x) for x in J65)))
    if P68:
        assert J65
        h12 += struct.pack('<I', sum((1 << cmgap.P68N.index(x) for x in P68)))
    out.append(struct.pack('<I', len(h12)) + h12)
    cmgap.TWIN = True
    cmgap.MODE = 'xor'
    cmgap.TWMAP = tw
    cmgap.J65 = set(J65)
    cmgap.P68 = set(P68)
    twe = _twin_early(tw)
    sg = sign0[perm].astype(np.int64) + 1
    out.append(_tc_enc(sg, g17, twe, 3, 's'))
    ds, draw, dw = B.bucket(deg + 1, 2)
    A_ = int(ds.max()) + 1
    out.append(struct.pack('<I', A_))
    out.append(_tc_enc(ds, g17, twe, A_, 'd'))
    out.append(B.bits_pack(draw, dw))
    cmgap.LAT = LATo
    i_lat = len(out)
    out.append(None)
    out.append(B._blk(coef.astype('<i2').tobytes() if coef is not None else b''))
    out.append(B._blk(nbt.pack(nbp) if nbp is not None else b''))
    out.append(B._blk(graft15.pack_header(cfg15)))
    out.append(B._blk(_blk17_enc(g17, G17, deg, tw, a78)))
    if E == 0:
        if ex is not None:
            out[i_lat] = f_l.result()
            ex.shutdown()
        else:
            out[i_lat] = vec.encode_stream(model, deg, kout, s0, N, tw)
        out += [B._blk(b''), B._blk(b''), B._xz(w, np.uint32)]
        return b''.join(out)
    ac = cmgap.LaneAC()
    cmgap.gap_pass(N, E, pre, deg, ac, POST_true=post)
    cmgap.LAT2 = cmgap.DYN = None
    out.append(B._blk(ac.finish()))
    if ex is not None:
        out[i_lat] = f_l.result()
        out.append(B._blk(f_w.result()))
        ex.shutdown()
    else:
        out[i_lat] = vec.encode_stream(model, deg, kout, s0, N, tw)
        out.append(B._blk(graft15.job_weights15(N, E, pre, post, ws, tw, groups, LATo.wf, coef, nbp, cfg15)))
    out.append(bigw.encode(N, pre, post, w, tw, B.WCAP))
    return b''.join(out)

def decode(data):
    ex = f_tab = None
    if PARALLEL:
        try:
            import concurrent.futures as cf
            import multiprocessing as mp
            ex = cf.ProcessPoolExecutor(3, mp_context=mp.get_context('spawn'))
            f_tab = ex.submit(nbt.tab)
        except Exception:
            ex = f_tab = None
    N, E = struct.unpack_from('<QQ', data, 0)
    off = 16
    ids, off = idgol.decode(data, off, _AD)
    perm, off = B._perm_dec(data, off, N)
    tw, off, g17, G17 = _sig_dec(data, off, N)
    hl = struct.unpack_from('<I', data, off)[0]
    off += 4
    gm = struct.unpack_from(HDR12, data, off)[0]
    j65m = struct.unpack_from('<I', data, off + 4)[0] if hl >= 8 else 0
    p68m = struct.unpack_from('<I', data, off + 8)[0] if hl >= 12 else 0
    off += hl
    groups = [g for i, g in enumerate(GROUP_NAMES) if gm >> i & 1]
    cmgap.TWIN = True
    cmgap.MODE = 'xor'
    cmgap.TWMAP = tw
    cmgap.J65 = set((x for i, x in enumerate(J65N) if j65m >> i & 1))
    cmgap.P68 = set((x for i, x in enumerate(cmgap.P68N) if p68m >> i & 1))
    twe = _twin_early(tw)
    b, off = B._rd(data, off)
    s = _tc_dec(b, g17, twe, 3, 's')
    sign_new = s - 1
    A = struct.unpack_from('<I', data, off)[0]
    off += 4
    b, off = B._rd(data, off)
    ds = _tc_dec(b, g17, twe, A, 'd')
    head, dw = B.unbucket(ds, 2)
    draw, off = B.bits_unpack(data, off, dw)
    deg = (head << dw | draw) - 1
    pre = np.repeat(np.arange(N, dtype=np.int64), deg)
    cmgap.LAT, off = vec.decode(data, off, deg, sign_new == 0, N, tw)
    f_rol = {}
    if ex is not None and E:
        try:
            need_ = {k for k, v in wfeat.NEED.items() if v & set(groups)} & {'role64', 'role256'}
            if need_:
                wf_ = cmgap.LAT.wf
                rec_ = np.hstack([np.asarray(wf_['U'], np.int64), np.asarray(wf_['V'], np.int64)])
                f_rol = {k: ex.submit(wfeat.ikmeans, rec_, int(k[4:])) for k in sorted(need_)}
        except Exception:
            f_rol = {}
    b, off = B._rd(data, off)
    coef = np.frombuffer(b, '<i2').astype(np.int64) if len(b) else None
    b, off = B._rd(data, off)
    nbp = nbt.unpack(b) if len(b) else None
    b, off = B._rd(data, off)
    cfg15, _ = graft15.unpack_header(b, 0)
    cfg15['types'] = g17
    b, off = B._rd(data, off)
    if E and G17:
        _blk17_dec(b, g17, deg, tw)
    cfg15['c78'] = _C78 if E and G17 else None
    b, off = B._rd(data, off)
    if E == 0:
        if ex is not None:
            ex.shutdown(cancel_futures=True)
        post = pre.copy()
        cmgap.LAT = None
        b, off = B._rd(data, off)
        w = np.zeros(0, np.int64)
        big, off = B._unxz(data, off, np.uint32)
        src, dst = (perm[post], perm[pre])
        sign = np.zeros(N, np.int64)
        sign[perm] = sign_new
        return dict(ids=ids, pre=src, post=dst, w=w, sign=sign.astype(np.int8))
    post, _ = cmgap.gap_pass(N, E, pre, deg, cmgap.LaneAC(b))
    cmgap.LAT2 = cmgap.DYN = None
    wf = cmgap.LAT.wf
    cmgap.LAT = None
    cmgap.EXTRA = groups
    roles = None
    if f_rol:
        try:
            roles = {k: f.result() for k, f in f_rol.items()}
        except Exception:
            roles = None
    cmgap.FEAT = wfeat.compute(groups, N, pre, post, wf, coef, roles) if groups else None
    tab = None
    if ex is not None:
        try:
            tab = f_tab.result()
        except Exception:
            tab = None
        ex.shutdown()
    cmgap.NB = cmgap.nb_setup(nbp, cmgap.FEAT, tab) if nbp is not None else None
    b, off = B._rd(data, off)
    graft15.configure(cfg15, cmgap.FEAT)
    ws, _ = wpass15.weight_pass(N, E, pre, post, cmgap.LaneAC(b))
    wpass15.TEAM = wpass15.CORR = None
    cmgap.FEAT = cmgap.NB = None
    w, off = bigw.decode(N, pre, post, ws + 1, tw, B.WCAP, data, off)
    src, dst = (perm[post], perm[pre])
    o = np.lexsort((dst, src))
    sign = np.zeros(N, np.int64)
    sign[perm] = sign_new
    return dict(ids=ids, pre=src[o], post=dst[o], w=w[o], sign=sign.astype(np.int8))
