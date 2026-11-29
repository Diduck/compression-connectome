import numpy as np
import scipy.sparse as sp
import cmgap as G
SCL = 12
NCOEF = 300
NEED = {'lat': {'LAT', 'LAT2'}, 'p2': {'P42p2', 'P42n', 'P42x', 'LAT2', 'REG'}, 'si': {'P42si', 'REG'}, 'so': {'P42so', 'REG'}, 'rp': {'P42rp', 'REG'}, 'role64': {'P41', 'P41c'}, 'role256': {'P41b'}}

def masked_prod(Arow, Bm, pre, post, N, blk=2000):
    E = len(pre)
    out = np.zeros(E, np.int64)
    rs = np.r_[0, np.cumsum(np.bincount(pre, minlength=N))]
    Bm = Bm.tocsr()
    for r0 in range(0, N, blk):
        r1 = min(N, r0 + blk)
        e0, e1 = (rs[r0], rs[r1])
        if e1 == e0:
            continue
        P = (Arow[r0:r1] @ Bm).tocsr()
        M = sp.csr_matrix((np.ones(e1 - e0, np.int64), post[e0:e1], rs[r0:r1 + 1] - e0), shape=(r1 - r0, N))
        Q = (P.multiply(M) + M).tocsr()
        Q.sort_indices()
        assert Q.nnz == e1 - e0
        out[e0:e1] = Q.data - 1
    return out

def ikmeans(X, K, iters=20, scale=16):
    X = np.asarray(X, np.int64) * scale
    n = len(X)
    nr = (X * X).sum(1)
    assert int(nr.max(initial=0)) * 4 < 1 << 52
    o = np.lexsort((np.arange(n), nr))
    Cc = X[o[np.arange(K) * n // K + n // (2 * K)]].copy()
    Xf = X.astype(np.float64)
    x2 = nr.astype(np.float64)
    lab = np.zeros(n, np.int64)
    for it in range(iters):
        c2 = (Cc * Cc).sum(1).astype(np.float64)
        D = Xf @ Cc.T.astype(np.float64)
        D *= -2.0
        D += c2[None, :]
        nl = D.argmin(1)
        ch = int((nl != lab).sum())
        lab = nl
        cnt = np.bincount(lab, minlength=K)
        S = np.zeros_like(Cc)
        np.add.at(S, lab, X)
        ok = cnt > 0
        Cc[ok] = S[ok] // cnt[ok, None]
        if ch == 0 and it:
            break
    return lab

def _edot(Va, Ub, pre, post, ch=1 << 21):
    E = len(pre)
    out = np.zeros(E, np.int64)
    for s in range(0, E, ch):
        out[s:s + ch] = (Va[pre[s:s + ch]] * Ub[post[s:s + ch]]).sum(1)
    return out

def _recip(pre, post, N):
    key = pre * N + post
    rk = post * N + pre
    ii = np.minimum(np.searchsorted(key, rk), len(key) - 1)
    return (key[ii] == rk).astype(np.int64)

def wreg(F, wf, coef, pre, post, N):
    U = np.asarray(wf['U'], np.int64)
    V = np.asarray(wf['V'], np.int64)
    A = np.asarray(wf['A'], np.int64)
    Bb = np.asarray(wf['B'], np.int64)
    coef = np.asarray(coef, np.int64)
    assert len(coef) == NCOEF and U.shape[1] == 16 and (V.shape[1] == 16)
    bil = coef[:256].reshape(16, 16)
    M = U @ bil.T
    o = 256
    rowc = V @ coef[o:o + 16]
    o += 16
    colc = U @ coef[o:o + 16]
    o += 16
    colc = colc + A * coef[o]
    o += 1
    rowc = rowc + Bb * coef[o]
    o += 1
    deg = np.bincount(pre, minlength=N)
    kout = np.bincount(post, minlength=N)
    il = G.ilog2
    rowc = rowc + il(deg + 1) * coef[o]
    o += 1
    colc = colc + il(kout + 1) * coef[o]
    o += 1
    colc = colc + il(deg + 1) * coef[o]
    o += 1
    rowc = rowc + il(kout + 1) * coef[o]
    o += 1
    pred = _edot(V, M, pre, post)
    pred += rowc[pre]
    pred += colc[post]
    for f in ('p2', 'si', 'so', 'rp'):
        pred += il(F[f] + 1) * coef[o]
        o += 1
    pred += _recip(pre, post, N) * coef[o]
    o += 1
    pred += coef[o]
    o += 1
    assert o == NCOEF
    return (np.clip((pred >> SCL - 3) + 8, 0, 63), pred)

def compute(groups, N, pre, post, wf, coef=None, roles=None):
    gs = set(groups)
    need = {k for k, v in NEED.items() if v & gs}
    F = {}
    E = len(pre)
    if need & {'p2', 'si', 'so', 'rp'}:
        from concurrent.futures import ThreadPoolExecutor
        Am = sp.csr_matrix((np.ones(E, np.int64), (pre, post)), shape=(N, N))
        At = Am.T.tocsr()

        def rp_():
            o = np.lexsort((pre, post))
            v = masked_prod(Am, Am, post[o], pre[o], N)
            rp = np.zeros(E, np.int64)
            rp[o] = v
            return rp
        jobs = dict(p2=lambda: masked_prod(Am, Am, pre, post, N), si=lambda: masked_prod(Am, At, pre, post, N), so=lambda: masked_prod(At, Am, pre, post, N), rp=rp_)
        ks = [k for k in ('p2', 'si', 'so', 'rp') if k in need]
        with ThreadPoolExecutor(len(ks)) as ex:
            fu = {k: ex.submit(jobs[k]) for k in ks}
            for k in ks:
                F[k] = fu[k].result()
    if 'lat' in need:
        U = np.asarray(wf['U'], np.int64)
        V = np.asarray(wf['V'], np.int64)
        kA = int(wf['kA'])
        F['lat'] = _edot(V, U, pre, post) + kA * (np.asarray(wf['A'], np.int64)[post] + np.asarray(wf['B'], np.int64)[pre])
        F['h'] = np.array([wf['hn'], wf['he']], np.int64)
    if need & {'role64', 'role256'}:
        rec = np.hstack([np.asarray(wf['U'], np.int64), np.asarray(wf['V'], np.int64)])
        for k_, K_ in (('role64', 64), ('role256', 256)):
            if k_ in need:
                F[k_] = roles[k_] if roles is not None and k_ in roles else ikmeans(rec, K_)
    if 'REG' in gs:
        F['wreg'], F['rg'] = wreg(F, wf, coef, pre, post, N)
    return F
