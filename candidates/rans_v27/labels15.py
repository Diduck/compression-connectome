import struct
import numpy as np
import fastlab
M_BITS = 24
M = 1 << M_BITS
RL = 1 << 32
SC = 1024
PRM = None

def default_prm():
    lt, lk, l0, beta, eps, ucov = (245.76, [1.2, 1.92, 3, 0.32, 0.22, 0.22, 0.15, 0.15, 0.11, 0.06, 0.11, 0.06, 0.06, 0.06, 0.11, 0.11], 4.096, 16.384, 1.64, 0.011)
    return [int(round(lt * 64)), int(round(l0 * 64)), int(round(beta * 64)), int(round(eps * SC)), int(round(ucov * 10000.0)), len(lk)] + [int(round(x * 64)) for x in lk]

def _model(nref, G, prm):
    LT, L0, BETA64, EC, UC4, K = prm[:6]
    LK = prm[6:6 + K]
    nref = np.asarray(nref, np.int64)
    S = int(nref.sum())
    bn = np.r_[BETA64 * 1000 * SC * nref // (64 * S), UC4 * S * SC // 10000]
    return (LT, L0, K, LK, bn.astype(np.int64), EC)

def encode(lab, nref, prm=None):
    prm = list(default_prm() if prm is None else prm)
    G = len(nref)
    lab = np.asarray(lab, np.int64)
    N = len(lab)
    st = _model(nref, G, prm)
    pdb = int(st[4].sum()) + st[5] * (G + 1)
    bsuf = np.r_[np.cumsum(st[4][:G][::-1])[::-1], 0]
    starts = np.zeros(N, np.int64)
    fr = np.zeros(N, np.int64)
    LT_, L0_, K_, LK_, bn_, EC_ = st
    assert fastlab.enc_tab(lab, G, np.asarray(bn_, np.int64), int(EC_), int(L0_), int(K_), np.asarray(LK_, np.int64), int(pdb), np.asarray(bsuf, np.int64), SC, starts, fr) == 0
    x = RL
    words = []
    for i in range(N - 1, -1, -1):
        f = int(fr[i])
        s = int(starts[i])
        xmax = (RL >> M_BITS << 32) * f
        while x >= xmax:
            words.append(x & 4294967295)
            x >>= 32
        x = x // f * M + x % f + s
    words.append(x & 4294967295)
    words.append(x >> 32)
    hdr = struct.pack('<IH', N, len(prm)) + struct.pack(f'<{len(prm)}H', *prm)
    return hdr + np.array(words[::-1], np.uint32).tobytes()

def decode(buf, nref):
    N, npr = struct.unpack_from('<IH', buf, 0)
    prm = list(struct.unpack_from(f'<{npr}H', buf, 6))
    off = 6 + 2 * npr
    G = len(nref)
    st = _model(nref, G, prm)
    pdb = int(st[4].sum()) + st[5] * (G + 1)
    bsuf = np.r_[np.cumsum(st[4][:G][::-1])[::-1], 0]
    lab = np.zeros(N, np.int64)
    if N >= 1:
        LT_, L0_, K_, LK_, bn_, EC_ = st
        assert fastlab.dec_lab(N, np.frombuffer(buf, np.uint32, (len(buf) - off) // 4, off), G, np.asarray(bn_, np.int64), int(EC_), int(L0_), int(K_), np.asarray(LK_, np.int64), int(pdb), np.asarray(bsuf, np.int64), SC, lab) == 0
    return lab
