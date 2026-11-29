import struct
import numpy as np
import cm
import cmgap as G
import lat
WSH = 24
KAR = 4
NB_R = 5

def ksteps(deg):
    deg = np.asarray(deg, np.int64)
    return np.where(deg <= 1, 4, np.where(deg <= 6, 3, np.where(deg <= 30, 2, np.where(deg <= 126, 1, 0))))

def rhe(P):
    q = P >> WSH
    r = P & (1 << WSH) - 1
    h = 1 << WSH - 1
    return q + ((r > h) | (r == h) & (q & 1 == 1)).astype(np.int64)

def _shape(R, kst, wi):
    R = np.asarray(R, np.int64)
    N, D = R.shape
    KS = kst[:, None] if kst.ndim == 1 else kst
    W = np.broadcast_to(np.asarray(wi, np.int64).reshape(KAR, -1), (KAR, D))
    return (R, np.broadcast_to(KS, (N, D)), W)

def _tws(N, tw, wt):
    if tw is None or wt is None or (not np.any(wt)):
        return None
    i = np.arange(N)
    return (tw >= 0) & (tw < i) & (i >= KAR)

def predict_known(ref, wi, tw=None, wt=None):
    ref = np.asarray(ref, np.int64)
    N, D = ref.shape
    W = np.broadcast_to(np.asarray(wi, np.int64).reshape(KAR, -1), (KAR, D))
    pi = np.zeros_like(ref)
    n0 = min(KAR, N)
    pi[1:n0] = ref[:n0 - 1]
    if N > KAR:
        P = np.zeros((N - KAR, D), np.int64)
        for k in range(1, KAR + 1):
            P += W[k - 1] * ref[KAR - k:N - k]
        pi[KAR:] = rhe(P)
    sec = _tws(N, tw, wt)
    if sec is not None and sec.any():
        Wt = np.broadcast_to(np.asarray(wt, np.int64).reshape(KAR + 1, -1), (KAR + 1, D))
        ii = np.flatnonzero(sec)
        P = Wt[KAR] * ref[tw[ii]]
        for k in range(1, KAR + 1):
            P = P + Wt[k - 1] * ref[ii - k]
        pi[ii] = rhe(P)
    return pi

def reconstruct(R, kst, wi, tw=None, wt=None):
    R, KS, W = _shape(R, kst, wi)
    N, D = R.shape
    sec = _tws(N, tw, wt)
    if sec is not None:
        Wt = np.broadcast_to(np.asarray(wt, np.int64).reshape(KAR + 1, -1), (KAR + 1, D))
        Wtr = np.ascontiguousarray(Wt[KAR - 1::-1])
        Wtt = Wt[KAR]
        secl = sec.tolist()
    add = R << KS
    rec = np.zeros((N, D), np.int64)
    rec[0] = add[0]
    for i in range(1, min(KAR, N)):
        rec[i] = rec[i - 1] + add[i]
    Wr = np.ascontiguousarray(W[::-1])
    for i in range(KAR, N):
        P = (Wtr * rec[i - KAR:i]).sum(0) + Wtt * rec[tw[i]] if sec is not None and secl[i] else (Wr * rec[i - KAR:i]).sum(0)
        q = P >> WSH
        r = P & (1 << WSH) - 1
        rec[i] = q + ((r > 1 << WSH - 1) | (r == 1 << WSH - 1) & (q & 1 == 1)) + add[i]
    return rec

def seq_run2(n, code, sizes, nmix, napm, ctxf, ac, S=None):
    L = G.L
    T = -(-n // L) if n else 0
    nxt = code['nxt']
    cbits = code['bits']
    nn = code['nn']
    mx = cm.Mixer(sizes, nn, nmix, napm, L, {'lr': 6, 'mdiv': 'sqrt', 'w0': 65536 // len(sizes)})
    out = np.zeros(L * T, np.int64)
    li = np.arange(L)
    defer = not mx.hashed.any()
    for t in range(T):
        pos = li * T + t
        act = li[pos < n]
        pos = pos[act]
        X, ms, aps = ctxf(pos, out, t, T)
        X = np.stack(X)
        node = np.full(len(act), code['root'], np.int64)
        a = np.arange(len(act))
        dep = 0
        while len(a):
            idx = mx.index(X[:, a], node)
            p = mx.predict(idx, ms[a] * nn + node, aps[a] * nn + node)
            y = ac.bit(t, act[a], p, None if S is None else cbits[S[pos[a]], dep])
            if defer:
                mx.push(y)
            else:
                mx.update(y)
            nx = nxt[node, y]
            lf = nx < 0
            out[pos[a[lf]]] = -nx[lf] - 1
            a = a[~lf]
            node = nx[~lf]
            dep += 1
        mx.flush()
    return out[:n]

def _ksym(ac, dcx, S=None):
    code = cm.code_bin(3)

    def f(pos, out, t, T):
        pv = out[pos - 1] if t else np.full(len(pos), 7, np.int64)
        d = dcx[pos]
        z = np.zeros(len(pos), np.int64)
        return ([z, d, pv, d * 8 + pv], z, z)
    return seq_run2(len(dcx), code, [1, 16, 8, 128], 1, 1, f, ac, S)

def _mag(z):
    return np.minimum(z + 1 >> 1, 3)

def _resid(ac, kc, D, S=None, ex=None):
    code = cm.code_uexp(NB_R)
    n = len(kc) * D

    def f(pos, out, t, T):
        j = pos % D
        k = kc[pos // D]
        z4 = np.full(len(pos), 4, np.int64)
        a1 = np.where((j > 0) & (t >= 1), _mag(out[pos - 1]), 4) if t >= 1 else z4
        a2 = _mag(out[pos - D]) if t >= D else z4
        a3 = _mag(out[pos - 2 * D]) if t >= 2 * D else z4
        c0 = j * 6 + k
        X = [c0, c0 * 5 + a2, c0 * 5 + a1, (c0 * 5 + a2) * 5 + a1, (k * 5 + a2) * 5 + a3]
        if ex is not None:
            e = ex[pos // D]
            X += [j * 24 + e, (e * 5 + a2) * 5 + a1]
        return (X, k, a2)
    return seq_run2(n, code, [D * 6, D * 30, D * 30, D * 150, 150] + ([D * 24, 600] if ex is not None else []), 6, 5, f, ac, S)

def _bias2(ac, hl, kU, ns, S=None):

    def f(pos, prev, t):
        pv = np.minimum(prev >> 3, 255) if t else np.full(len(pos), 256, np.int64)
        d = hl[pos]
        e = kU[pos]
        return [np.zeros(len(pos), np.int64), d, pv, d * 257 + pv, e, e * 40 + d]
    return lat.seq_run(len(hl), lat._nb(ns), [1, 40, 257, 40 * 257, 6, 240], f, ac, S)

def _hl(deg):
    return np.minimum(G.hlog(np.asarray(deg, np.int64) + 1), 39)

def _zz(r):
    return np.where(r >= 0, 2 * r, -2 * r - 1)

def _unzz(z):
    return np.where(z & 1, -(z + 1 >> 1), z >> 1)
HDR = '<IIiiQBi' + 'q' * (2 * KAR) + 'iiii'

def quantize(ref, kst, wi, zero, tw=None, wt=None):
    ref = np.asarray(ref, np.int64)
    R0 = residuals_loose(ref, kst, wi, zero, tw, wt)
    if R0 is not None:
        return (R0, ref)
    N, D = ref.shape
    KS = np.broadcast_to(kst[:, None] if kst.ndim == 1 else kst, (N, D))
    W = np.broadcast_to(np.asarray(wi, np.int64).reshape(KAR, -1), (KAR, D))
    Wr = np.ascontiguousarray(W[::-1])
    sec = _tws(N, tw, wt)
    if sec is not None:
        Wt = np.broadcast_to(np.asarray(wt, np.int64).reshape(KAR + 1, -1), (KAR + 1, D))
        Wtr = np.ascontiguousarray(Wt[KAR - 1::-1])
        Wtt = Wt[KAR]
    rec = np.zeros((N, D), np.int64)
    R = np.zeros((N, D), np.int64)
    for i in range(N):
        if i == 0:
            pi = np.zeros(D, np.int64)
        elif i < KAR:
            pi = rec[i - 1]
        else:
            P = (Wtr * rec[i - KAR:i]).sum(0) + Wtt * rec[tw[i]] if sec is not None and sec[i] else (Wr * rec[i - KAR:i]).sum(0)
            q = P >> WSH
            r = P & (1 << WSH) - 1
            pi = q + ((r > 1 << WSH - 1) | (r == 1 << WSH - 1) & (q & 1 == 1))
        k = KS[i]
        r = np.where(zero[i], 0, ref[i] - pi + np.where(k > 0, np.int64(1) << np.maximum(k - 1, 0), 0) >> k)
        R[i] = r
        rec[i] = pi + (R[i] << k)
    return (R, rec)

def residuals_loose(ref, kst, wi, zero, tw=None, wt=None):
    dl = ref - predict_known(ref, wi, tw, wt)
    KS = kst[:, None] if kst.ndim == 1 else kst
    if np.any(dl & (np.int64(1) << KS) - 1):
        return None
    R = dl >> KS
    if R[zero].any():
        return None
    return R

def _join(kU, kV, wU, wV, d):
    return (np.hstack([np.repeat(kU[:, None], d, 1), np.repeat(kV[:, None], d, 1)]), np.hstack([np.repeat(np.asarray(wU, np.int64)[:, None], d, 1), np.repeat(np.asarray(wV, np.int64)[:, None], d, 1)]))

def _wt(model, tw, d):
    if tw is None:
        return None
    wUt = np.asarray(model.get('wUt', np.zeros(KAR + d)), np.int64)
    wVt = np.asarray(model.get('wVt', np.zeros(KAR + d)), np.int64)
    assert wUt.shape == (KAR + d,) and wVt.shape == (KAR + d,) and (np.abs(np.r_[wUt, wVt]).max(initial=0) < 1 << 31)
    return (wUt, wVt, _wtm(wUt, wVt, d))

def _wtm(wUt, wVt, d):
    L = np.hstack([np.repeat(wUt[:KAR, None], d, 1), np.repeat(wVt[:KAR, None], d, 1)])
    return np.vstack([L, np.r_[wUt[KAR:], wVt[KAR:]][None, :]])

def _prep(model, deg, kout, sign0, tw=None):
    d = model['sU'].shape[1]
    wU = model['wU'].astype(np.int64)
    wV = model['wV'].astype(np.int64)
    A = model['A'].astype(np.int64)
    B = model['B'].astype(np.int64)
    kA = int(model['kA'])
    h = float(model['h'])
    kU = ksteps(kout)
    kV = ksteps(deg)
    zU = np.asarray(sign0, bool)
    zV = deg == 0
    KS, WW = _join(kU, kV, wU, wV, d)
    T = _wt(model, tw, d)
    WT = None if T is None else T[2]
    ref = np.hstack([model['sU'], model['sV']]).astype(np.int64)
    R, rec = quantize(ref, KS, WW, zU[:, None] & np.r_[[True] * d, [False] * d][None, :] | zV[:, None] & np.r_[[False] * d, [True] * d][None, :], tw, WT)
    hn, hd = h.as_integer_ratio()
    he = hd.bit_length() - 1
    assert hd == 1 << he
    imin = int(np.floor(-26.0 / h))
    imax = int(np.ceil(15.0 / h))
    return (d, wU, wV, A, B, kA, kU, kV, zU, zV, KS, WW, R, rec, hn, he, imin, imax, T)

def build(model, deg, kout, sign0, N, tw=None):
    d, wU, wV, A, B, kA, kU, kV, zU, zV, KS, WW, R, rec, hn, he, imin, imax, T = _prep(model, deg, kout, sign0, tw)
    o = lat.Latent(rec[:, :d], rec[:, d:], A * kA, B * kA, imin, imax, hn, he, N)
    o.wf = dict(U=rec[:, :d], V=rec[:, d:], A=A, B=B, kA=kA, hn=hn, he=he)
    return o

def _kc(kX, sec):
    return kX if sec is None else np.where(sec, 5, kX)

def encode_stream(model, deg, kout, sign0, N, tw=None):
    d, wU, wV, A, B, kA, kU, kV, zU, zV, KS, WW, R, rec, hn, he, imin, imax, T = _prep(model, deg, kout, sign0, tw)
    sec = None if T is None else _tws(N, tw, T[2])
    RU, RV = (R[:, :d], R[:, d:])
    dcx = lat.degctx(deg)
    ac = G.LaneAC()
    _ksym(ac, dcx, kU)
    sU = _zz(RU[~zU])
    sV = _zz(RV[~zV])
    assert sU.max(initial=0) < (1 << NB_R) - 1 and sV.max(initial=0) < (1 << NB_R) - 1, 'résidu hors plage'
    _resid(ac, _kc(kU, sec)[~zU], d, sU.ravel())
    hl = _hl(deg)
    _resid(ac, _kc(kV, sec)[~zV], d, sV.ravel(), np.minimum(hl, 23)[~zV])
    hb = []
    for X in (A, B):
        mn = int(X.min())
        ns = int(X.max()) - mn + 1
        _bias2(ac, hl, kU, ns, X - mn)
        hb += [mn, ns]
    hdr = struct.pack(HDR, N, d, imin, imax, hn, he, kA, *wU.tolist(), *wV.tolist(), *hb)
    WT = None if T is None else T[2]
    assert np.array_equal(rec, reconstruct(R, KS, WW, tw, WT))
    pre = b'' if T is None else struct.pack('<' + 'i' * (2 * KAR + 2 * d), *T[0].tolist(), *T[1].tolist())
    return hdr + G.C._blk(pre + ac.finish())

def decode(data, off, deg, sign0, N, tw=None):
    hs = struct.calcsize(HDR)
    v = struct.unpack_from(HDR, data, off)
    off += hs
    N_, d, imin, imax, hn, he, kA = v[:7]
    wU = np.array(v[7:7 + KAR], np.int64)
    wV = np.array(v[7 + KAR:7 + 2 * KAR], np.int64)
    mnA, nsA, mnB, nsB = v[7 + 2 * KAR:]
    assert N_ == N
    b, off = G.C._rd(data, off)
    T = None
    sec = None
    if tw is not None:
        ns = 4 * (2 * KAR + 2 * d)
        t_ = struct.unpack_from('<' + 'i' * (2 * KAR + 2 * d), b, 0)
        b = b[ns:]
        wUt = np.array(t_[:KAR + d], np.int64)
        wVt = np.array(t_[KAR + d:], np.int64)
        T = (wUt, wVt, _wtm(wUt, wVt, d))
        sec = _tws(N, tw, T[2])
    ac = G.LaneAC(b)
    dcx = lat.degctx(deg)
    kU = _ksym(ac, dcx)
    kV = ksteps(deg)
    zU = sign0
    zV = deg == 0
    RU = np.zeros((N, d), np.int64)
    RV = np.zeros((N, d), np.int64)
    RU[~zU] = _unzz(_resid(ac, _kc(kU, sec)[~zU], d).reshape(-1, d))
    hl = _hl(deg)
    RV[~zV] = _unzz(_resid(ac, _kc(kV, sec)[~zV], d, ex=np.minimum(hl, 23)[~zV]).reshape(-1, d))
    A = _bias2(ac, hl, kU, nsA) + mnA
    B = _bias2(ac, hl, kU, nsB) + mnB
    KS, WW = _join(kU, kV, wU, wV, d)
    rec = reconstruct(np.hstack([RU, RV]), KS, WW, tw, None if T is None else T[2])
    o = lat.Latent(rec[:, :d], rec[:, d:], A * kA, B * kA, imin, imax, hn, he, N)
    o.wf = dict(U=rec[:, :d], V=rec[:, d:], A=A, B=B, kA=kA, hn=hn, he=he)
    return (o, off)
