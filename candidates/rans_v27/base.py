import lzma
import struct
import numpy as np
P = 9 | lzma.PRESET_EXTREME
SB = 15
LANES = 1024
RL = 1 << 16
AM = 1 << SB
INC = 24
LIMIT = 1 << 16

def _adapt_scalar(nctx, A):
    return ([[1] * A for _ in range(nctx)], [A] * nctx)

def _upd_scalar(C, tot, c, s):
    row = C[c]
    row[s] += INC
    tc = tot[c] + INC
    if tc > LIMIT:
        for a in range(len(row)):
            row[a] = (row[a] + 1) // 2
        tc = sum(row)
    tot[c] = tc

def adaptive_encode(sym, ctx, nctx, A, lanes):
    assert lanes == 1
    if True:
        n = len(sym)
        Cs, tot = _adapt_scalar(nctx, A)
        Kf = AM - A
        F = [0] * n
        CU = [0] * n
        for t, (c, s) in enumerate(zip(np.asarray(ctx).tolist(), np.asarray(sym).tolist())):
            row = Cs[c]
            tc = tot[c]
            cu = 0
            for a in range(s):
                cu += row[a] * Kf // tc + 1
            F[t] = row[s] * Kf // tc + 1
            CU[t] = cu
            _upd_scalar(Cs, tot, c, s)
        x = RL
        words = []
        for t in range(n - 1, -1, -1):
            ft = F[t]
            if x >= ft << 32 - SB:
                words.append(x & 65535)
                x >>= 16
            x = (x // ft << SB) + x % ft + CU[t]
        return struct.pack('<QI', n, lanes) + np.array([x], np.uint32).tobytes() + np.array(words[::-1], np.uint16).tobytes()

def adaptive_decode_prev(buf, nctx, A, c0):
    n, lanes = struct.unpack_from('<QI', buf, 0)
    assert lanes == 1
    x = int(np.frombuffer(buf, np.uint32, 1, 12)[0])
    words = np.frombuffer(buf, np.uint16, (len(buf) - 16) // 2, 16).tolist()
    ptr = 0
    Cs, tot = _adapt_scalar(nctx, A)
    Kf = AM - A
    out = [0] * n
    c = c0
    for t in range(n):
        row = Cs[c]
        tc = tot[c]
        slot = x & AM - 1
        cs = 0
        s = 0
        while True:
            f = row[s] * Kf // tc + 1
            if cs + f > slot or s == A - 1:
                break
            cs += f
            s += 1
        f = row[s] * Kf // tc + 1
        x = f * (x >> SB) + slot - cs
        if x < RL:
            x = x << 16 | words[ptr]
            ptr += 1
        _upd_scalar(Cs, tot, c, s)
        out[t] = s
        c = s
    return np.array(out, np.int64)

def _blk(b):
    return struct.pack('<Q', len(b)) + b

def _rd(buf, off):
    n = struct.unpack_from('<Q', buf, off)[0]
    return (buf[off + 8:off + 8 + n], off + 8 + n)

def _xz(a, dt):
    return _blk(lzma.compress(np.asarray(a).astype(dt).tobytes(), preset=P))

def _unxz(buf, off, dt):
    b, off = _rd(buf, off)
    return (np.frombuffer(lzma.decompress(b), dt).astype(np.int64), off)

def lane_starts(n):
    T = -(-n // LANES)
    s = np.zeros(n, bool)
    s[np.arange(0, n, T)] = True
    return s

def bits_pack(val, width):
    width = width.astype(np.int64)
    tot = int(width.sum())
    bits = np.zeros(tot, np.uint8)
    ends = np.cumsum(width)
    for k in range(int(width.max()) if len(width) else 0):
        m = width > k
        bits[ends[m] - 1 - k] = val[m] >> k & 1
    return _blk(struct.pack('<Q', tot) + np.packbits(bits).tobytes())

def bits_unpack(buf, off, width):
    b, off = _rd(buf, off)
    tot = struct.unpack_from('<Q', b, 0)[0]
    bits = np.unpackbits(np.frombuffer(b, np.uint8, len(b) - 8, 8))[:tot].astype(np.int64)
    width = width.astype(np.int64)
    ends = np.cumsum(width)
    val = np.zeros(len(width), np.int64)
    for k in range(int(width.max()) if len(width) else 0):
        m = width > k
        val[m] |= bits[ends[m] - 1 - k] << k
    return (val, off)
_POW2 = np.int64(1) << np.arange(63, dtype=np.int64)

def _ilog2(g):
    b = np.searchsorted(_POW2, np.asarray(g, np.int64), side='right').astype(np.int64)
    b -= 1
    np.maximum(b, 0, out=b)
    return b

def bucket(g, mb):
    b = _ilog2(g)
    e = np.minimum(b, mb)
    sym = np.where(b <= mb, g - 1, (1 << mb + 1) - 1 + (b - mb - 1) * (1 << mb) + ((g >> b - mb) - (1 << mb)))
    width = b - e
    return (sym, g & (1 << width) - 1, width)

def unbucket(sym, mb):
    small = sym < (1 << mb + 1) - 1
    r = sym - ((1 << mb + 1) - 1)
    b_big = mb + 1 + np.maximum(r, 0) // (1 << mb)
    head = np.where(small, sym + 1, (1 << mb) + np.maximum(r, 0) % (1 << mb))
    width = np.where(small, 0, b_big - mb)
    return (head, width)
MB_G = 2
WCAP = 64
NRQ = 16
NIQ = 12

def _indq(post, N):
    ind = np.bincount(post, minlength=N)
    return np.minimum(_ilog2(ind + 1), NIQ - 1)

def _segments(first, n):
    seg = first | lane_starts(n)
    st = np.flatnonzero(seg)
    rs = np.repeat(st, np.diff(np.r_[st, n]))
    return (seg, np.arange(n) - rs, rs)

def _fenwick_full(N):
    tree = [0] * (N + 1)
    for i in range(1, N + 1):
        tree[i] += 1
        j = i + (i & -i)
        if j <= N:
            tree[j] += tree[i]
    return tree

def _perm_ranks(perm):
    N = len(perm)
    tree = _fenwick_full(N)
    ranks = []
    for v in perm.tolist():
        i = v
        r = 0
        while i > 0:
            r += tree[i]
            i -= i & -i
        ranks.append(r)
        i = v + 1
        while i <= N:
            tree[i] -= 1
            i += i & -i
    return ranks

def _mr_levels(N):
    levels = [list(range(N, 0, -1))]
    while len(levels[-1]) > 1:
        r = levels[-1]
        levels.append([r[k] * r[k + 1] for k in range(0, len(r) - 1, 2)] + ([r[-1]] if len(r) % 2 else []))
    return levels

def _perm_nbytes(R):
    return ((R - 1).bit_length() + 7) // 8

def _perm_enc(perm):
    N = len(perm)
    if N <= 1:
        return _blk(b'')
    vals = _perm_ranks(perm)
    rads = list(range(N, 0, -1))
    while len(vals) > 1:
        nv, nr = ([], [])
        for k in range(0, len(vals) - 1, 2):
            nv.append(vals[k] * rads[k + 1] + vals[k + 1])
            nr.append(rads[k] * rads[k + 1])
        if len(vals) % 2:
            nv.append(vals[-1])
            nr.append(rads[-1])
        vals, rads = (nv, nr)
    return _blk(vals[0].to_bytes(_perm_nbytes(rads[0]), 'little'))

def _perm_dec(buf, off, N):
    b, off = _rd(buf, off)
    if N <= 1:
        return (np.zeros(N, np.int64), off)
    levels = _mr_levels(N)
    nb = _perm_nbytes(levels[-1][0])
    assert len(b) == nb
    vals = [int.from_bytes(b, 'little')]
    for lv in range(len(levels) - 2, -1, -1):
        r = levels[lv]
        nv = []
        for k, v in enumerate(vals):
            if 2 * k + 1 < len(r):
                q, m = divmod(v, r[2 * k + 1])
                nv += [q, m]
            else:
                nv.append(v)
        vals = nv
    ranks = vals
    tree = _fenwick_full(N)
    LOG = 1 << N.bit_length()
    perm = np.empty(N, np.int64)
    for k, r in enumerate(ranks):
        pos = 0
        step = LOG
        rem = r
        while step:
            nx = pos + step
            if nx <= N and tree[nx] <= rem:
                pos = nx
                rem -= tree[nx]
            step >>= 1
        perm[k] = pos
        i = pos + 1
        while i <= N:
            tree[i] -= 1
            i += i & -i
    return (perm, off)
ND = 8

def _nbr_index(pre, post, N, E):
    T = -(-E // LANES)
    key = pre * N + post
    lane = np.arange(E) // T
    out = []
    for d in range(1, ND + 1):
        q = (pre - d) * N + post
        i = np.minimum(np.searchsorted(key, q), E - 1)
        ok = (key[i] == q) & (pre - d >= 0) & (i // T == lane)
        out.append(np.where(ok, i, -1))
    return np.stack(out)
NWC = NRQ * NIQ * 2 * 6 * (ND + 1)
