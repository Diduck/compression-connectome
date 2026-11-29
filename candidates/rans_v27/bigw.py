import lzma
import struct
import numpy as np
import cm
import cmgap as G
NL = 64

class AC(G.LaneAC):

    def __init__(self, data=None):
        G.L, L0 = (NL, G.L)
        super().__init__(data)
        G.L = L0

    def finish(self):
        G.L, L0 = (NL, G.L)
        b = super().finish()
        G.L = L0
        return b

def _run(n, nb, sizes, X, ac, S=None):
    sizes = list(sizes) + [16, sizes[1] * 16]
    T = -(-n // NL) if n else 0
    code = cm.code_uexp(nb)
    nxt = code['nxt']
    cbits = code['bits']
    mx = cm.Mixer(sizes, code['nn'], 1, 1, NL, {'lr': 6, 'mdiv': 'sqrt', 'w0': 65536 // len(sizes)})
    out = np.zeros(NL * T, np.int64)
    li = np.arange(NL)
    X = np.asarray(X, np.int64)
    for t in range(T):
        pos = li * T + t
        act = li[pos < n]
        pos = pos[act]
        pv = G.ilog2(out[pos - 1] + 1) + 1 if t else np.zeros(len(pos), np.int64)
        Xt = np.vstack([X[:, pos], pv, X[1, pos] * 16 + pv])
        node = np.full(len(act), code['root'], np.int64)
        a = np.arange(len(act))
        dep = 0
        while len(a):
            p = mx.predict(mx.index(Xt[:, a], node), node, node)
            y = ac.bit(t, act[a], p, None if S is None else cbits[S[pos[a]], dep])
            mx.push(y)
            nx = nxt[node, y]
            lf = nx < 0
            out[pos[a[lf]]] = -nx[lf] - 1
            a = a[~lf]
            node = nx[~lf]
            dep += 1
        mx.flush()
    return out[:n]

def _setup(N, pre, post, wc, tw, cap):
    key = pre * N + post
    bi = np.flatnonzero(wc >= cap)
    tp = tw[pre[bi]]
    tq = tw[post[bi]]
    ok = (tp >= 0) & (tq >= 0)
    tk = np.where(ok, tp * N + tq, -1)
    p = np.minimum(np.searchsorted(key, tk), max(len(key) - 1, 0))
    hit = ok & (key[p] == tk) if len(key) else ok
    wt = np.where(hit, wc[p], 0)
    g2 = hit & (wt >= cap) & (p < bi)
    ct = np.where(~hit, 0, np.where(wt >= cap, 7, G.ilog2(np.maximum(wt, 1)) + 1))
    dg = np.minimum(G.ilog2(np.bincount(pre, minlength=N)[pre[bi]] + 1), 15) * 16 + np.minimum(G.ilog2(np.bincount(post, minlength=N)[post[bi]] + 1), 15)
    return (bi, g2, ct, dg, np.searchsorted(bi, p))

def _streams(ac, nb, bi, g2, ct, dg, rk, w, cap, s=None):
    m = ~g2
    d1, d0 = (dg >> 4, dg & 15)
    X = [0 * ct[m], ct[m], d1[m], ct[m] * 16 + d1[m], d0[m], ct[m] * 16 + d0[m]]
    r = _run(int(m.sum()), nb, [1, 8, 16, 128, 16, 128], X, ac, None if s is None else s[m])
    if s is None:
        w[bi[m]] = r + cap
    he = np.maximum(np.minimum(G.hlog(w[bi[rk[g2]]]) - 12, 31), 0)
    X = [0 * he, he, he * 16 + d1[g2], he * 16 + d0[g2]]
    r = _run(int(g2.sum()), nb, [1, 32, 512, 512], X, ac, None if s is None else s[g2])
    if s is None:
        w[bi[g2]] = r + cap
NBMAX = 16

def encode(N, pre, post, w, tw, cap):
    w = np.asarray(w, np.int64)
    bi, g2, ct, dg, rk = _setup(N, pre, post, np.minimum(w, cap), tw, cap)
    s = w[bi] - cap
    nb = max(1, int(s.max(initial=0) + 1).bit_length())
    ac = AC()
    if nb <= NBMAX:
        _streams(ac, nb, bi, g2, ct, dg, rk, w, cap, s)
        b = bytes([nb]) + ac.finish()
    else:
        M = (1 << NBMAX) - 1
        sc = np.minimum(s, M)
        wq = w.copy()
        wq[bi] = sc + cap
        _streams(ac, NBMAX, bi, g2, ct, dg, rk, wq, cap, sc)
        a_ = ac.finish()
        x = lzma.compress((s[sc == M] - M).astype('<u8').tobytes(), preset=9 | lzma.PRESET_EXTREME)
        b = bytes([nb]) + struct.pack('<I', len(a_)) + a_ + x
    return struct.pack('<Q', len(b)) + b

def decode(N, pre, post, wc, tw, cap, data, off):
    ln = struct.unpack_from('<Q', data, off)[0]
    off += 8
    w = np.array(wc, np.int64)
    bi, g2, ct, dg, rk = _setup(N, pre, post, w, tw, cap)
    nb = data[off]
    if nb <= NBMAX:
        _streams(AC(data[off + 1:off + ln]), nb, bi, g2, ct, dg, rk, w, cap)
    else:
        la = struct.unpack_from('<I', data, off + 1)[0]
        M = (1 << NBMAX) - 1
        _streams(AC(data[off + 5:off + 5 + la]), NBMAX, bi, g2, ct, dg, rk, w, cap)
        e = np.frombuffer(lzma.decompress(bytes(data[off + 5 + la:off + ln])), '<u8').astype(np.int64)
        k = bi[w[bi] - cap == M]
        assert len(k) == len(e)
        w[k] += e
    return (w, off + ln)
