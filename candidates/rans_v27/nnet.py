import numba as nb
import numpy as np
H = 64
NE = 8
N4H = 16384
C3B = 32 + 512 + 66
NC4 = 4
NCAT = C3B + 2 * (N4H + 1)
LR = 0.002
F32 = np.float32
NBK = 16
PMIN = 24
AMIN = 64
ACH = 2048
FCH = 8

def lcg_init(n, scale, seed):
    s = seed * 2654435761 + 1 & 18446744073709551615
    a, c = (6364136223846793005, 1442695040888963407)
    out = np.empty(n, np.float64)
    for i in range(n):
        s = s * a + c & 18446744073709551615
        out[i] = (s >> 40) / float(1 << 24) * 2 - 1
    return (out * scale).astype(F32)

def make(d0, seed, L):
    assert L <= NBK * 64, L
    h, ne = (H, NE)
    d = d0 + NC4 * ne
    sz = [d * h, h, h * h, h, h * 2, 2, NCAT * ne]
    off = np.r_[0, np.cumsum(sz)].astype(np.int64)
    P = np.zeros(int(off[-1]), F32)
    P[off[0]:off[1]] = lcg_init(d * h, np.sqrt(3.0 / d), seed + 1)
    P[off[2]:off[3]] = lcg_init(h * h, np.sqrt(3.0 / h), seed + 2)
    P[off[6]:off[7]] = lcg_init(NCAT * ne, 1.0, seed + 3)
    M = np.zeros_like(P)
    V = np.zeros_like(P)
    G = np.zeros((NBK, len(P)), F32)
    BC = np.ones(2, np.float64)
    Xd = np.zeros((L, d0), F32)
    cat = np.zeros((L, NC4), np.int64)
    st = np.zeros(L, F32)
    Qn = np.zeros(L, np.int64)
    CL = np.zeros(L, np.int64)
    S = [np.zeros((L, h), F32) for _ in range(6)]
    W2T = np.zeros((h, h), F32)
    WET = np.zeros((h, NC4 * ne), F32)
    S24 = np.zeros((L, NC4 * ne), F32)
    KL = np.zeros((L, h), np.int64)
    return (P, M, V, G, BC, off, Xd, cat, st, Qn, CL) + tuple(S) + (W2T, WET, S24, KL)

@nb.njit(cache=True, nogil=True)
def _views(A, off, d):
    W1 = A[off[0]:off[1]].reshape((d, H))
    b1 = A[off[1]:off[2]]
    W2 = A[off[2]:off[3]].reshape((H, H))
    b2 = A[off[3]:off[4]]
    W3 = A[off[4]:off[5]].reshape((H, 2))
    b3 = A[off[5]:off[6]]
    EM = A[off[6]:off[7]].reshape((NCAT, NE))
    return (W1, b1, W2, b2, W3, b3, EM)

@nb.njit(cache=True, nogil=True)
def _fwd_rng(lo, hi, d0, Xd, cat, st, W1, b1, W2, b2, W3, b3, EM, Q, CL, H1, H2, Z1, Z2, SQ, KL):
    for i in range(lo, hi):
        _fwd1(i, d0, Xd, cat, st, W1, b1, W2, b2, W3, b3, EM, Q, CL, H1, H2, Z1, Z2, SQ, KL)

@nb.njit(cache=True, nogil=True, inline='always')
def _fwd1(i, d0, Xd, cat, st, W1, b1, W2, b2, W3, b3, EM, Q, CL, H1, H2, Z1, Z2, SQ, KL):
    for j in range(H):
        H1[i, j] = b1[j]
    for kq in range(d0 // 4):
        k = 4 * kq
        v0 = Xd[i, k]
        v1 = Xd[i, k + 1]
        v2 = Xd[i, k + 2]
        v3 = Xd[i, k + 3]
        for j in range(H):
            H1[i, j] = H1[i, j] + v0 * W1[k, j] + v1 * W1[k + 1, j] + v2 * W1[k + 2, j] + v3 * W1[k + 3, j]
    for k in range(d0 - d0 % 4, d0):
        v = Xd[i, k]
        for j in range(H):
            H1[i, j] += v * W1[k, j]
    for c in range(NC4):
        r = cat[i, c]
        for qq in range(NE // 4):
            q = 4 * qq
            v0 = EM[r, q]
            v1 = EM[r, q + 1]
            v2 = EM[r, q + 2]
            v3 = EM[r, q + 3]
            kk = d0 + c * NE + q
            for j in range(H):
                H1[i, j] = H1[i, j] + v0 * W1[kk, j] + v1 * W1[kk + 1, j] + v2 * W1[kk + 2, j] + v3 * W1[kk + 3, j]
    for j in range(H):
        z = H1[i, j]
        Z1[i, j] = z
        H1[i, j] = z if z > 0 else np.float32(0)
    for j in range(H):
        H2[i, j] = b2[j]
    na = 0
    for k in range(H):
        KL[i, na] = k
        na += 1 if H1[i, k] != 0 else 0
    for aq in range(na // 4):
        a = 4 * aq
        k0 = KL[i, a]
        k1 = KL[i, a + 1]
        k2 = KL[i, a + 2]
        k3 = KL[i, a + 3]
        v0 = H1[i, k0]
        v1 = H1[i, k1]
        v2 = H1[i, k2]
        v3 = H1[i, k3]
        for j in range(H):
            H2[i, j] = H2[i, j] + v0 * W2[k0, j] + v1 * W2[k1, j] + v2 * W2[k2, j] + v3 * W2[k3, j]
    for a in range(na - na % 4, na):
        k = KL[i, a]
        v = H1[i, k]
        for j in range(H):
            H2[i, j] += v * W2[k, j]
    for j in range(H):
        z = H2[i, j]
        Z2[i, j] = z
        H2[i, j] = z if z > 0 else np.float32(0)
    o0 = b3[0]
    o1 = b3[1]
    for k in range(H):
        v = H2[i, k]
        o0 += v * W3[k, 0]
        o1 += v * W3[k, 1]
    lg = st[i] * (np.float32(1) + o1) + o0
    qf = np.floor(lg * np.float32(256) + np.float32(0.5))
    CL[i] = 0
    if not qf == qf:
        qi = 0
    elif qf > 2047:
        qi = 2047
        CL[i] = 1
    elif qf < -2047:
        qi = -2047
        CL[i] = -1
    else:
        qi = int(qf)
    Q[i] = SQ[qi + 2047]

@nb.njit(cache=True, nogil=True, parallel=True)
def _fwd_par(n, Xd, cat, st, P, off, Q, CL, H1, H2, Z1, Z2, SQ, KL):
    d0 = Xd.shape[1]
    W1, b1, W2, b2, W3, b3, EM = _views(P, off, d0 + NC4 * NE)
    nch = (n + FCH - 1) // FCH
    for c in nb.prange(nch):
        _fwd_rng(c * FCH, min(n, c * FCH + FCH), d0, Xd, cat, st, W1, b1, W2, b2, W3, b3, EM, Q, CL, H1, H2, Z1, Z2, SQ, KL)

@nb.njit(cache=True, nogil=True)
def nn_fwd(n, Xd, cat, st, P, off, Q, CL, H1, H2, Z1, Z2, SQ, KL):
    if n >= PMIN:
        _fwd_par(n, Xd, cat, st, P, off, Q, CL, H1, H2, Z1, Z2, SQ, KL)
    else:
        d0 = Xd.shape[1]
        W1, b1, W2, b2, W3, b3, EM = _views(P, off, d0 + NC4 * NE)
        _fwd_rng(0, n, d0, Xd, cat, st, W1, b1, W2, b2, W3, b3, EM, Q, CL, H1, H2, Z1, Z2, SQ, KL)

@nb.njit(cache=True, nogil=True)
def _bwd_blk(bk, n, inv, d0, Xd, cat, st, y, W1, b1, W2, b2, W3, b3, EM, off, Q, CL, Gb, H1, H2, Z1, Z2, D1, D2, W2T, WET, S24):
    gW1, gb1, gW2, gb2, gW3, gb3, gEM = _views(Gb, off, d0 + NC4 * NE)
    ne3 = NC4 * NE
    AL = np.empty(64, np.int64)
    JL = np.empty(H, np.int64)
    na = 0
    for i in range(bk * 64, min(n, bk * 64 + 64)):
        yi = y[i]
        g = (np.float32(Q[i]) / np.float32(4096) - np.float32(yi)) * inv
        if CL[i] == 1 and yi == 1 or (CL[i] == -1 and yi == 0):
            g = np.float32(0)
        if g == 0:
            continue
        AL[na] = i
        na += 1
        g0 = g
        g1 = g * st[i]
        gb3[0] += g0
        gb3[1] += g1
        for k in range(H):
            v = H2[i, k]
            gW3[k, 0] += v * g0
            gW3[k, 1] += v * g1
            D2[i, k] = (W3[k, 0] * g0 + W3[k, 1] * g1) * (np.float32(1) if Z2[i, k] > 0 else np.float32(0))
        for j in range(H):
            gb2[j] += D2[i, j]
        nj = 0
        for j in range(H):
            JL[nj] = j
            nj += 1 if D2[i, j] != 0 else 0
        for k in range(H):
            D1[i, k] = np.float32(0)
        for aq in range(nj // 4):
            a = 4 * aq
            j0 = JL[a]
            j1 = JL[a + 1]
            j2 = JL[a + 2]
            j3 = JL[a + 3]
            e0 = D2[i, j0]
            e1 = D2[i, j1]
            e2 = D2[i, j2]
            e3 = D2[i, j3]
            for k in range(H):
                D1[i, k] = D1[i, k] + W2T[j0, k] * e0 + W2T[j1, k] * e1 + W2T[j2, k] * e2 + W2T[j3, k] * e3
        for a in range(nj - nj % 4, nj):
            j = JL[a]
            e = D2[i, j]
            for k in range(H):
                D1[i, k] += W2T[j, k] * e
        for k in range(H):
            D1[i, k] = D1[i, k] * (np.float32(1) if Z1[i, k] > 0 else np.float32(0))
        for j in range(H):
            gb1[j] += D1[i, j]
        for m in range(ne3):
            S24[i, m] = np.float32(0)
        nj = 0
        for j in range(H):
            JL[nj] = j
            nj += 1 if D1[i, j] != 0 else 0
        for aq in range(nj // 4):
            a = 4 * aq
            j0 = JL[a]
            j1 = JL[a + 1]
            j2 = JL[a + 2]
            j3 = JL[a + 3]
            e0 = D1[i, j0]
            e1 = D1[i, j1]
            e2 = D1[i, j2]
            e3 = D1[i, j3]
            for m in range(ne3):
                S24[i, m] = S24[i, m] + WET[j0, m] * e0 + WET[j1, m] * e1 + WET[j2, m] * e2 + WET[j3, m] * e3
        for a in range(nj - nj % 4, nj):
            j = JL[a]
            e = D1[i, j]
            for m in range(ne3):
                S24[i, m] += WET[j, m] * e
        for c in range(NC4):
            r = cat[i, c]
            for q in range(NE):
                gEM[r, q] += S24[i, c * NE + q]
    nq = na // 4
    for k in range(H):
        for aq in range(nq):
            a = 4 * aq
            i0 = AL[a]
            i1 = AL[a + 1]
            i2 = AL[a + 2]
            i3 = AL[a + 3]
            v0 = H1[i0, k]
            v1 = H1[i1, k]
            v2 = H1[i2, k]
            v3 = H1[i3, k]
            for j in range(H):
                gW2[k, j] = gW2[k, j] + v0 * D2[i0, j] + v1 * D2[i1, j] + v2 * D2[i2, j] + v3 * D2[i3, j]
        for a in range(4 * nq, na):
            i = AL[a]
            v = H1[i, k]
            for j in range(H):
                gW2[k, j] += v * D2[i, j]
    for k in range(d0):
        for aq in range(nq):
            a = 4 * aq
            i0 = AL[a]
            i1 = AL[a + 1]
            i2 = AL[a + 2]
            i3 = AL[a + 3]
            v0 = Xd[i0, k]
            v1 = Xd[i1, k]
            v2 = Xd[i2, k]
            v3 = Xd[i3, k]
            for j in range(H):
                gW1[k, j] = gW1[k, j] + v0 * D1[i0, j] + v1 * D1[i1, j] + v2 * D1[i2, j] + v3 * D1[i3, j]
        for a in range(4 * nq, na):
            i = AL[a]
            v = Xd[i, k]
            for j in range(H):
                gW1[k, j] += v * D1[i, j]
    for c in range(NC4):
        for q in range(NE):
            kk = d0 + c * NE + q
            for aq in range(nq):
                a = 4 * aq
                i0 = AL[a]
                i1 = AL[a + 1]
                i2 = AL[a + 2]
                i3 = AL[a + 3]
                v0 = EM[cat[i0, c], q]
                v1 = EM[cat[i1, c], q]
                v2 = EM[cat[i2, c], q]
                v3 = EM[cat[i3, c], q]
                for j in range(H):
                    gW1[kk, j] = gW1[kk, j] + v0 * D1[i0, j] + v1 * D1[i1, j] + v2 * D1[i2, j] + v3 * D1[i3, j]
            for a in range(4 * nq, na):
                i = AL[a]
                v = EM[cat[i, c], q]
                for j in range(H):
                    gW1[kk, j] += v * D1[i, j]

@nb.njit(cache=True, nogil=True, parallel=True)
def _bwd_par(nbk, n, inv, d0, Xd, cat, st, y, P, off, Q, CL, G, H1, H2, Z1, Z2, D1, D2, W2T, WET, S24):
    W1, b1, W2, b2, W3, b3, EM = _views(P, off, d0 + NC4 * NE)
    for bk in nb.prange(nbk):
        _bwd_blk(bk, n, inv, d0, Xd, cat, st, y, W1, b1, W2, b2, W3, b3, EM, off, Q, CL, G[bk], H1, H2, Z1, Z2, D1, D2, W2T, WET, S24)

@nb.njit(cache=True, nogil=True)
def nn_bwd(n, Xd, cat, st, y, P, off, Q, CL, G, H1, H2, Z1, Z2, D1, D2, W2T, WET, S24):
    d0 = Xd.shape[1]
    W1, b1, W2, b2, W3, b3, EM = _views(P, off, d0 + NC4 * NE)
    for k in range(H):
        for j in range(H):
            W2T[j, k] = W2[k, j]
    for m in range(NC4 * NE):
        for j in range(H):
            WET[j, m] = W1[d0 + m, j]
    nbk = (n + 63) // 64
    inv = np.float32(1.0) / np.float32(n)
    if nbk > 1 and n >= PMIN:
        _bwd_par(nbk, n, inv, d0, Xd, cat, st, y, P, off, Q, CL, G, H1, H2, Z1, Z2, D1, D2, W2T, WET, S24)
    else:
        for bk in range(nbk):
            _bwd_blk(bk, n, inv, d0, Xd, cat, st, y, W1, b1, W2, b2, W3, b3, EM, off, Q, CL, G[bk], H1, H2, Z1, Z2, D1, D2, W2T, WET, S24)

@nb.njit(cache=True, nogil=True, error_model='numpy')
def _adam_rng(lo, hi, nbk, P, G, M, V, c1, c2, lr):
    b1 = np.float32(0.9)
    b2 = np.float32(0.999)
    eps = np.float32(1e-08)
    g0 = G[0, lo:hi]
    Ps = P[lo:hi]
    Ms = M[lo:hi]
    Vs = V[lo:hi]
    m = hi - lo
    for bk in range(1, nbk):
        gb = G[bk, lo:hi]
        for k in range(m):
            g0[k] += gb[k]
            gb[k] = 0
    for k in range(m):
        g = g0[k]
        g0[k] = 0
        Ms[k] = b1 * Ms[k] + (np.float32(1) - b1) * g
        Vs[k] = b2 * Vs[k] + (np.float32(1) - b2) * g * g
        Ps[k] -= lr * (Ms[k] / c1) / (np.sqrt(Vs[k] / c2) + eps)

@nb.njit(cache=True, nogil=True, parallel=True)
def _adam_par(nbk, P, G, M, V, c1, c2, lr):
    npar = P.shape[0]
    nch = (npar + ACH - 1) // ACH
    for c in nb.prange(nch):
        _adam_rng(c * ACH, min(npar, c * ACH + ACH), nbk, P, G, M, V, c1, c2, lr)

@nb.njit(cache=True, nogil=True)
def nn_adam(n, P, G, M, V, BC, lr):
    nbk = (n + 63) // 64
    BC[0] *= 0.9
    BC[1] *= 0.999
    c1 = np.float32(1.0 - BC[0])
    c2 = np.float32(1.0 - BC[1])
    if n >= AMIN:
        _adam_par(nbk, P, G, M, V, c1, c2, lr)
    else:
        _adam_rng(0, P.shape[0], nbk, P, G, M, V, c1, c2, lr)

@nb.njit(cache=True, nogil=True)
def _prep1(i, lanes, x, nx, cont, p, STRETCH, dep, node, Xd, cat, st, c3):
    nf = cont.shape[1]
    l = lanes[i]
    for k in range(nx):
        v = x[k, i]
        if v > 32767:
            v = 32767
        elif v < -32768:
            v = -32768
        Xd[i, k] = np.float32(v) / np.float32(1024)
    for k in range(nf):
        Xd[i, nx + k] = cont[l, k]
    s = np.float32(STRETCH[p[i]]) / np.float32(256)
    st[i] = s
    Xd[i, nx + nf] = s / np.float32(4)
    cat[i, 0] = dep
    cat[i, 1] = 32 + node[l]
    if c3.shape[0] > 1:
        cat[i, 2] = C3B + c3[l, 0]
        cat[i, 3] = C3B + N4H + 1 + c3[l, 1]
    else:
        cat[i, 2] = 32 + 512
        cat[i, 3] = 32 + 512

@nb.njit(cache=True, nogil=True, parallel=True)
def _prep_par(n, lanes, x, nx, cont, p, STRETCH, dep, node, Xd, cat, st, c3):
    for i in nb.prange(n):
        _prep1(i, lanes, x, nx, cont, p, STRETCH, dep, node, Xd, cat, st, c3)

@nb.njit(cache=True, nogil=True)
def nn_prep(n, lanes, x, nx, cont, p, STRETCH, dep, node, Xd, cat, st, c3):
    if n >= 256:
        _prep_par(n, lanes, x, nx, cont, p, STRETCH, dep, node, Xd, cat, st, c3)
    else:
        for i in range(n):
            _prep1(i, lanes, x, nx, cont, p, STRETCH, dep, node, Xd, cat, st, c3)

@nb.njit(cache=True, nogil=True)
def nn_pred(n, lanes, x, nx, cont, p, STRETCH, dep, node, SQ, NET, c3):
    P, M, V, G, BC, off, Xd, cat, st, Qn, CL, H1, H2, Z1, Z2, D1, D2, W2T, WET, S24, KL = NET
    nn_prep(n, lanes, x, nx, cont, p, STRETCH, dep, node, Xd, cat, st, c3)
    nn_fwd(n, Xd, cat, st, P, off, Qn, CL, H1, H2, Z1, Z2, SQ, KL)
    for i in range(n):
        p[i] = Qn[i]

@nb.njit(cache=True, nogil=True)
def nn_learn(n, y, NET, lr):
    P, M, V, G, BC, off, Xd, cat, st, Qn, CL, H1, H2, Z1, Z2, D1, D2, W2T, WET, S24, KL = NET
    nn_bwd(n, Xd, cat, st, y, P, off, Qn, CL, G, H1, H2, Z1, Z2, D1, D2, W2T, WET, S24)
    nn_adam(n, P, G, M, V, BC, lr)

def lg16(x):
    v = 1 + np.maximum(np.asarray(x, np.int64), 0)
    _, ex = np.frexp(v.astype(np.float64))
    e = ex.astype(np.int64) - 1
    m = np.where(e >= 4, v >> np.maximum(e - 4, 0), v << np.maximum(4 - e, 0)) & 15
    return 16 * e + m
