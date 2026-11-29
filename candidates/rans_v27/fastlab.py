import numba as nb
import numpy as np
M_BITS = 24
M = 1 << M_BITS

@nb.njit(cache=True, nogil=True)
def _bitlen(x):
    n = 0
    while x > 0:
        x >>= 1
        n += 1
    return n

@nb.njit(cache=True, nogil=True)
def _freqs(i, lab, cnt, bn, EC, L0, K, LK, pdb, ns, bsuf, SC, G, fq, f):
    for y in range(ns):
        f[y] = L0 * (cnt[y] * SC + bn[y] + EC)
    f[ns] = L0 * (bsuf[ns] + (G - ns) * EC)
    f[ns + 1] = L0 * (cnt[G] * SC + bn[G] + EC)
    pd = i * SC + pdb
    wsum = 0
    for k in range(1, K + 1):
        if i - k < 0:
            break
        y = lab[i - k]
        f[y if y < G else ns + 1] += LK[k - 1] * pd
        wsum += LK[k - 1]
    tot = (wsum + L0) * pd
    sh = max(0, _bitlen(tot) - 38)
    ts = tot >> sh
    nS = ns + 2
    sm = 0
    best = 0
    bv = -1
    MN = M - nS
    for y in range(nS):
        fq[y] = 1 + (f[y] >> sh) * MN // ts
    for y in range(nS):
        v = fq[y]
        sm += v
        if v > bv:
            bv = v
            best = y
    r = M - sm
    fq[best] += r
    return r

@nb.njit(cache=True, nogil=True)
def enc_tab(lab, G, bn, EC, L0, K, LK, pdb, bsuf, SC, starts, fr):
    N = len(lab)
    cnt = np.zeros(G + 1, np.int64)
    fq = np.zeros(G + 2, np.int64)
    f = np.zeros(G + 2, np.int64)
    ns = 0
    for i in range(N):
        r = _freqs(i, lab, cnt, bn, EC, L0, K, LK, pdb, ns, bsuf, SC, G, fq, f)
        if r < 0:
            return -1
        y = lab[i]
        if not (y == G or y <= ns):
            return -1
        s = y if y < G else ns + 1
        acc = 0
        for z in range(s):
            acc += fq[z]
        starts[i] = acc
        fr[i] = fq[s]
        cnt[y] += 1
        if y == ns and ns < G:
            ns += 1
    return 0

@nb.njit(cache=True, nogil=True)
def dec_lab(N, words, G, bn, EC, L0, K, LK, pdb, bsuf, SC, lab):
    cnt = np.zeros(G + 1, np.int64)
    fq = np.zeros(G + 2, np.int64)
    f = np.zeros(G + 2, np.int64)
    ns = 0
    RL = np.uint64(1) << np.uint64(32)
    x = np.uint64(words[0]) << np.uint64(32) | np.uint64(words[1])
    p = 2
    MK = np.uint64(M - 1)
    for i in range(N):
        r = _freqs(i, lab, cnt, bn, EC, L0, K, LK, pdb, ns, bsuf, SC, G, fq, f)
        if r < 0:
            return -1
        slot = np.int64(x & MK)
        c0 = 0
        s = 0
        nS = ns + 2
        while s < nS:
            if c0 + fq[s] > slot:
                break
            c0 += fq[s]
            s += 1
        fs = fq[s]
        x = np.uint64(fs) * (x >> np.uint64(M_BITS)) + np.uint64(slot - c0)
        while x < RL:
            x = x << np.uint64(32) | np.uint64(words[p])
            p += 1
        y = s if s <= ns else G
        lab[i] = y
        cnt[y] += 1
        if y == ns and ns < G:
            ns += 1
    return 0
