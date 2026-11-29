import math
import numpy as np
ISQ = np.array([math.isqrt(i) for i in range(1 << 16)], np.int64)
_T33 = np.array([1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094], np.int64)

def _squash_scalar(d):
    if d > 2047:
        return 4095
    if d < -2047:
        return 1
    w = d & 127
    i = (d >> 7) + 16
    return int(_T33[i] * (128 - w) + _T33[i + 1] * w + 64 >> 7)
SQUASH = np.array([_squash_scalar(d) for d in range(-2047, 2048)], np.int64)
STRETCH = np.zeros(4096, np.int64)
_pi = 0
for _x in range(-2047, 2048):
    _v = _squash_scalar(_x)
    for _j in range(_pi, _v + 1):
        STRETCH[_j] = _x
    _pi = _v + 1
STRETCH[_pi:] = 2047

def code_bin(nbits):
    A = 1 << nbits
    nn = A
    nxt = np.zeros((nn, 2), np.int64)
    for node in range(1, A >> 1):
        nxt[node] = (2 * node, 2 * node + 1)
    for node in range(A >> 1, A):
        nxt[node] = (-(2 * node - A) - 1, -(2 * node + 1 - A) - 1)
    return dict(nn=nn, root=1, nxt=nxt, bits=_bits_from(nxt, 1, A), A=A)

def code_uexp(nbits):
    A = 1 << nbits
    E = nbits
    nn = E + (E + 1) * A
    nxt = np.full((nn, 2), 0, np.int64)

    def mant_node(e, p):
        return E + e * A + p

    def after_exp(e):
        if e == 0:
            return -0 - 1
        if e == E:
            return -(A - 1) - 1
        return mant_node(e, 1)
    for u in range(E):
        nxt[u, 0] = after_exp(u)
        nxt[u, 1] = u + 1 if u + 1 < E else after_exp(E)
    for e in range(1, E):
        for ln in range(e):
            for p in range(1 << ln, 1 << ln + 1):
                for b in (0, 1):
                    q = 2 * p + b
                    if ln + 1 == e:
                        v = q
                        nxt[mant_node(e, p), b] = -(v - 1) - 1 if v - 1 < A else -(A - 1) - 1
                    else:
                        nxt[mant_node(e, p), b] = mant_node(e, q)
    return dict(nn=nn, root=0, nxt=nxt, bits=_bits_from(nxt, 0, A), A=A)

def _bits_from(nxt, root, A):
    paths = {}
    stack = [(root, [])]
    while stack:
        n, pth = stack.pop()
        for b in (0, 1):
            v = nxt[n, b]
            if v < 0:
                s = -v - 1
                if s not in paths:
                    paths[s] = pth + [b]
            else:
                stack.append((v, pth + [b]))
    ml = max((len(p) for p in paths.values()))
    bits = np.full((A, ml), -1, np.int64)
    for s, p in paths.items():
        bits[s, :len(p)] = p
    return bits
STRETCH16 = STRETCH[np.arange(1 << 16) >> 4]
STA = STRETCH16 + 2048
SQST = STRETCH[SQUASH] + 2047
import fastgap as FG
import os as _os
import numba as _nb
_nb.set_num_threads(max(1, min(int(_os.environ.get('V19F_THREADS', '8')), _nb.config.NUMBA_NUM_THREADS)))

class Mixer:

    def __init__(self, sizes, nn, nmix, napm, lanes, prm, nd=0):
        self.prm = prm
        self.nn = nn
        self.k = len(sizes)
        self.nd = nd
        self.hsz = []
        offs = [0]
        for s in sizes:
            full = s * nn
            h = full if full <= prm.get('hmax', 1 << 22) else prm.get('hmax', 1 << 22)
            self.hsz.append(h)
            offs.append(offs[-1] + h)
        self.off = np.array(offs[:-1], np.int64)
        self.hsz = np.array(self.hsz, np.int64)
        self.hashed = np.array([s * nn > h for s, h in zip(sizes, self.hsz)])
        tot = offs[-1]
        self.lim_u = prm.get('lim', 255)
        n0 = prm.get('n0', 1)
        assert 'lims' not in prm and 0 <= n0 < 32768 and (self.lim_u < 32768)
        self.Q = np.zeros((tot, 2), np.int64)
        self.PN = self.Q[:, 0]
        self.tag = self.Q[:, 1]
        self.PN[:] = 32768 | n0 << 16 | int(STRETCH16[32768]) + 2048 << 32
        ni = self.k + 1 + nd
        self.ni = ni
        self.W = np.full((nmix * nn, ni), prm.get('w0', 20000), np.int64)
        self.lr = prm.get('lr', 6)
        self.mean = prm.get('mdiv', 'mean') == 'mean'
        assert not prm.get('conf', 0)
        self.pend = []
        assert napm > 0
        a = np.array([SQUASH[min(max((i - 16) * 128, -2047), 2047) + 2047] * 16 for i in range(33)], np.int64)
        self.AP = np.tile(a, napm * nn)
        self.AN = np.zeros(napm * nn * 33, np.int64)
        self.taga = np.zeros(napm * nn * 33, np.int64)
        self.an0 = prm.get('an0', 6)
        self.alim = prm.get('alim', 255)

    def kstate(self, nl):
        bf = self.__dict__.setdefault('k_st', {}).get(nl)
        if bf is None:
            if not hasattr(self, 'RM'):
                self.RM = np.zeros(len(self.W), np.int64)
            bf = self.k_st[nl] = (self.RM, self.taga, np.zeros((nl, self.ni), np.int64), np.zeros((6, nl), np.int64))
        return bf

    def index(self, X, node):
        X = np.ascontiguousarray(X, np.int64)
        out = np.empty(X.shape, np.int64)
        FG.mindex(X, np.ascontiguousarray(node, np.int64), self.nn, self.hashed, self.hsz, self.off, out)
        return out

    def predict(self, idx, mrow, arow, xd=None):
        k, nl = idx.shape
        idx = np.ascontiguousarray(idx, np.int64)
        mrow = np.ascontiguousarray(mrow, np.int64)
        xm = np.empty((self.nd, nl), np.int64)
        for j, v in enumerate(xd or ()):
            xm[j] = v
        bf = self.__dict__.setdefault('f_buf', {}).get((k, nl))
        if bf is None:
            bf = self.f_buf[k, nl] = (np.empty((self.ni, nl), np.int64), np.empty((k, nl), np.int64), np.empty(nl, np.int64), np.empty(nl, np.int64))
        x, q, pm, ab = bf
        p = np.empty(nl, np.int64)
        FG.mxp_predict(nl, k, self.nd, self.Q, self.W, self.AP, idx, xm, mrow, np.ascontiguousarray(arow, np.int64), x, q, pm, ab, p, SQUASH, SQST)
        self.s_idx, self.s_q, self.s_x, self.s_mrow, self.s_pm, self.s_ab = (idx, q, x, mrow, pm, ab)
        return p

    def push(self, y):
        self.pend.append((self.s_idx, self.s_x.copy(), self.s_mrow, self.s_pm.copy(), self.s_ab.copy(), y, self.s_q.copy()))

    def flush(self):
        pd = self.pend
        if not pd:
            return
        if len(pd) == 1:
            self.s_idx, self.s_x, self.s_mrow, self.s_pm, self.s_ab, y, self.s_q = pd[0]
        else:
            self.s_idx, self.s_x, self.s_mrow, self.s_pm, self.s_ab, y, self.s_q = (np.concatenate([q[i] for q in pd], 1 if i in (0, 1, 6) else 0) for i in range(7))
        self.pend = []
        self.update(y)

    def update(self, y):
        y = np.ascontiguousarray(y, np.int64)
        k, nl = self.s_idx.shape
        RM, AM, Gs, SCR = self.kstate(nl)
        FG.mxp_update(nl, k, self.Q, self.W, self.AP, self.AN, self.s_idx, self.s_x, self.s_q, self.s_pm, self.s_ab, self.s_mrow, y, RM, AM, Gs, SCR, self.lim_u, STA, self.lr, self.mean, ISQ, self.an0, self.alim, np.empty(nl, np.int64))
