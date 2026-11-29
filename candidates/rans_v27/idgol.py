import struct
import numpy as np
import base as B
MB, LC = (3, 24)
SS = (0, 4, 6, 8, 10)

def _lg(g):
    return B._ilog2(np.asarray(g, np.int64))

def _enc_s(ids, s):
    hi = ids >> s
    lo = (ids & (1 << s) - 1).tolist()
    g = np.diff(hi) + 1
    sym, raw, wd = B.bucket(g, MB)
    L = _lg(g)
    ctx = np.minimum(np.r_[0, L[:-1]], LC - 1)
    A = int(sym.max()) + 1
    out = struct.pack('<I', A) + B._blk(B.adaptive_encode(sym, ctx, LC, A, 1)) + B.bits_pack(raw, wd)
    if s:
        mtf = list(range(1 << s))
        rk = []
        for v in lo:
            r = mtf.index(v)
            rk.append(r)
            mtf.pop(r)
            mtf.insert(0, v)
        rk = np.array(rk, np.int64)
        r0 = rk[0]
        rk = rk[1:]
        c2 = np.minimum(np.r_[0, rk[:-1]], 3) * 7 + np.minimum(L, 6)
        A2 = int(rk.max()) + 1
        out += struct.pack('<II', int(r0), A2) + B._blk(B.adaptive_encode(rk, c2, 28, A2, 1))
    return out

def encode(ids, ss=SS):
    ids = np.asarray(ids, np.int64)
    n = len(ids)
    if n < 2:
        return struct.pack('<Iqb', n, int(ids[0]) if n else 0, 0)
    s, b = min(((s, _enc_s(ids, s)) for s in ss), key=lambda t: len(t[1]))
    return struct.pack('<Iqb', n, int(ids[0] >> s), s) + b

def decode(data, off, AD):
    n, h0, s = struct.unpack_from('<Iqb', data, off)
    off += 13
    if n < 2:
        return (np.array([h0][:n], np.int64), off)
    A, = struct.unpack_from('<I', data, off)
    off += 4
    b, off = B._rd(data, off)
    D = AD(b, LC, A)
    sym = np.zeros(n - 1, np.int64)
    p = 0
    for i in range(n - 1):
        v = D.get(min(p, LC - 1))
        sym[i] = v
        hd, wd = B.unbucket(np.array([v]), MB)
        p = int(_lg(np.array([int(hd[0]) << int(wd[0])]))[0])
    hd, wd = B.unbucket(sym, MB)
    raw, off = B.bits_unpack(data, off, wd)
    g = hd << wd | raw
    hi = np.r_[h0, h0 + np.cumsum(g - 1)]
    if not s:
        return (hi.astype(np.int64), off)
    r0, A2 = struct.unpack_from('<II', data, off)
    off += 8
    b, off = B._rd(data, off)
    D = AD(b, 28, A2)
    L = _lg(g).tolist()
    mtf = list(range(1 << s))
    lo = [0] * n
    v = mtf.pop(r0)
    mtf.insert(0, v)
    lo[0] = v
    pr = 0
    for i in range(1, n):
        r = D.get(min(pr, 3) * 7 + min(L[i - 1], 6))
        pr = r
        v = mtf.pop(r)
        mtf.insert(0, v)
        lo[i] = v
    return ((hi << s | np.array(lo, np.int64)).astype(np.int64), off)
