import decimal as dc
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cm
import cmgap as G
NLEV = 1 + 16 * 63
SC = 40
CLN = 1586314038624
NTHR = 4
PREF = 384
DNTHR = 8
DLA = 96
NWK = 3

def _ctx(prec=80):
    return dc.Context(prec=prec, rounding=dc.ROUND_HALF_EVEN, Emin=-999999, Emax=999999)

def _rint(x, c):
    return int(x.to_integral_value(rounding=dc.ROUND_HALF_EVEN, context=c))

def ct_table(imin, imax, hn, he):
    c = _ctx()
    with dc.localcontext(c) as c:
        h = c.divide(dc.Decimal(hn), c.power(dc.Decimal(2), he))
        l2 = c.ln(dc.Decimal(2))
        s40 = dc.Decimal(1 << SC)
        lo = _rint(c.divide(c.multiply(c.minus(c.ln(c.subtract(1, c.power(2, -36)))), s40), l2), c)
        out = []
        for i in range(imin, imax + 1):
            v = c.divide(c.multiply(c.ln(c.add(1, c.exp(c.multiply(i, h)))), s40), l2)
            out.append(min(max(_rint(v, c), lo), 20 << SC))
    return np.array(out, np.int64)

def f_table():
    c = _ctx()
    U1 = np.zeros(NLEV, np.int64)
    V1 = np.zeros(NLEV, np.int64)
    with dc.localcontext(c) as c:
        l2 = c.ln(dc.Decimal(2))
        S = dc.Decimal(256 << 20)
        for lv in range(1, NLEV):
            e, m = ((lv - 1) // 16, (lv - 1) % 16)
            x = c.multiply(33 + 2 * m, c.power(dc.Decimal(2), e - 45))
            l1 = dc.Decimal(0) if c.compare(x, 400) > 0 else c.ln(c.subtract(1, c.exp(c.multiply(c.minus(x), l2))))
            U1[lv] = _rint(c.multiply(c.subtract(c.multiply(c.minus(x), l2), l1), S), c)
            V1[lv] = _rint(c.multiply(l1, S), c)
    F = np.clip(U1[:, None] + V1[None, :] + (1 << 19) >> 20, -2047, 2047)
    F[0, :] = 2047
    F[:, 0] = -2047
    F[0, 0] = 0
    return F.ravel()

def _lev(x):
    x = np.asarray(x, np.int64)
    e = G.ilog2(x)
    m = np.where(e >= 4, x >> np.maximum(e - 4, 0), x << np.maximum(4 - e, 0)) & 15
    return np.where(x > 0, 1 + 16 * e + m, 0)

class Latent:

    def __init__(self, sU, sV, Ac, Br, imin, imax, hn, he, N):
        self.UT = np.ascontiguousarray(sU.T.astype(np.int64))
        self.V = sV.astype(np.int64)
        self.Ac, self.Br = (Ac, Br)
        self.imin, self.imax = (imin, imax)
        self.CT = ct_table(imin, imax, hn, he)
        self.F = f_table()
        self.N = N
        self.W1 = N + 1
        self.buf = np.zeros(G.L * (N + 1), np.int64)
        self.b2 = self.buf.reshape(G.L, N + 1)
        Ac = np.asarray(Ac, np.int64)
        Br = np.asarray(Br, np.int64)
        bnd = int((np.abs(self.V).max(0) * np.abs(self.UT).max(1)).sum()) if self.V.size else 0
        smin = -bnd + int(Ac.min()) + int(Br.min())
        smax = bnd + int(Ac.max()) + int(Br.max())
        tot = bnd + int(np.abs(Br).max()) + int(np.abs(Ac - smin).max())
        self.fast = tot < 1 << 24 and int(np.abs(self.V).max(initial=0)) < 1 << 24 and (int(np.abs(self.UT).max(initial=0)) < 1 << 24)
        if self.fast:
            self.CTX = self.CT[np.clip(np.arange(smin, smax + 1), imin, imax) - imin]
            self.UTa = np.ascontiguousarray(np.vstack([self.UT, np.ones((1, N), np.int64), (Ac - smin)[None, :]]).astype(np.float32))
            self.Va = np.hstack([self.V, Br[:, None], np.ones((len(self.V), 1), np.int64)]).astype(np.float32)
            self.nt = max(1, min(NTHR, os.cpu_count() or 1))
            self.tmp = [(np.empty(N, np.intp), np.empty(N, np.int64)) for _ in range(self.nt)]
            self.pool = ThreadPoolExecutor(self.nt) if self.nt > 1 else None

    def _rows(self, S, js, lanes, w):
        tmp, tmpc = self.tmp[w]
        b2 = self.b2
        CTX = self.CTX
        for j in js:
            np.copyto(tmp, S[j], casting='unsafe')
            CTX.take(tmp, out=tmpc, mode='clip')
            row = b2[lanes[j]]
            row[0] = 0
            np.cumsum(tmpc, out=row[1:])

    def load_rows(self, lanes, rows):
        if not self.fast:
            for i in range(0, len(lanes), 32):
                ln = lanes[i:i + 32]
                rr = rows[i:i + 32]
                S = self.V[rr] @ self.UT
                S += self.Ac[None, :]
                S += self.Br[rr, None]
                np.clip(S, self.imin, self.imax, out=S)
                S -= self.imin
                c = self.CT[S]
                np.cumsum(c, axis=1, out=c)
                self.b2[ln, 1:] = c
                self.b2[ln, 0] = 0
            return
        for i in range(0, len(lanes), 64):
            ln = lanes[i:i + 64].tolist()
            rr = rows[i:i + 64]
            S = self.Va[rr] @ self.UTa
            n = len(ln)
            if self.pool is None or n < 2:
                self._rows(S, range(n), ln, 0)
            else:
                nt = min(self.nt, n)
                fs = [self.pool.submit(self._rows, S, range(w, n, nt), ln, w) for w in range(nt)]
                for f in fs:
                    f.result()

    def start(self, lanes, rows, cnt):
        L = G.L
        self.nslot = L + (PREF if self.fast else 0)
        self.buf = np.zeros(self.nslot * self.W1, np.int64)
        self.b2 = self.buf.reshape(self.nslot, self.W1)
        self.slot = np.arange(L, dtype=np.int64)
        self.s_lanes, self.s_rows, self.s_end = (lanes, rows, np.cumsum(cnt))
        n0 = int(cnt[0]) if len(cnt) else 0
        self.load_rows(lanes[:n0], rows[:n0])
        if not self.fast or PREF == 0:
            self.thr = None
            self.ptr = n0
            return
        self.free = queue.SimpleQueue()
        for sl in range(L, self.nslot):
            self.free.put(sl)
        self.ready = np.full(len(lanes), -1, np.int64)
        self.cons = n0
        self.err = None
        self.cv = threading.Condition()
        self.nw = max(1, min(NWK, len(self.tmp), PREF // 2))
        self.thr = [threading.Thread(target=self._worker, args=(n0 + w, self.nw, w), daemon=True) for w in range(self.nw)]
        for th in self.thr:
            th.start()

    def _worker(self, i0, step=1, w=0):
        try:
            tmp, tmpc = self.tmp[w]
            CTX = self.CTX
            b2 = self.b2
            Va = self.Va
            UTa = self.UTa
            rows = self.s_rows.tolist()
            lim = PREF - self.nw
            for i in range(i0, len(rows), step):
                if i >= self.cons + lim:
                    with self.cv:
                        while i >= self.cons + lim and self.err is None:
                            self.cv.wait()
                    if self.err is not None:
                        return
                sl = self.free.get()
                S = Va[rows[i]] @ UTa
                np.copyto(tmp, S, casting='unsafe')
                CTX.take(tmp, out=tmpc, mode='clip')
                row = b2[sl]
                row[0] = 0
                np.cumsum(tmpc, out=row[1:])
                self.ready[i] = sl
                with self.cv:
                    self.cv.notify_all()
        except BaseException as ex:
            with self.cv:
                self.err = ex
                self.cv.notify_all()

    def advance(self, t):
        a = int(self.s_end[t - 1])
        b = int(self.s_end[t])
        if a == b:
            return
        if self.thr is None:
            self.load_rows(self.s_lanes[a:b], self.s_rows[a:b])
            return
        ch = PREF - self.nw
        while a < b:
            c = min(b, a + ch)
            if (self.ready[a:c] < 0).any():
                with self.cv:
                    while (self.ready[a:c] < 0).any() and self.err is None:
                        self.cv.wait()
            if self.err is not None:
                raise self.err
            ln = self.s_lanes[a:c]
            old = self.slot[ln].tolist()
            self.slot[ln] = self.ready[a:c]
            for sl in old:
                self.free.put(sl)
            with self.cv:
                self.cons = c
                self.cv.notify_all()
            a = c

def seq_run(n, nb, sizes, ctxf, ac, S=None):
    L = G.L
    T = -(-n // L)
    code = cm.code_bin(nb)
    nxt = code['nxt']
    cbits = code['bits']
    mx = cm.Mixer(sizes, code['nn'], 1, 1, L, {'lr': 6, 'mdiv': 'sqrt', 'w0': 65536 // len(sizes)})
    out = np.zeros(L * T, np.int64)
    li = np.arange(L)
    defer = not mx.hashed.any()
    for t in range(T):
        pos = li * T + t
        act = li[pos < n]
        pos = pos[act]
        prev = out[pos - 1] if t else np.zeros(len(pos), np.int64)
        X = np.stack(ctxf(pos, prev, t))
        node = np.ones(len(act), np.int64)
        a = np.arange(len(act))
        dep = 0
        while len(a):
            idx = mx.index(X[:, a], node)
            p = mx.predict(idx, node, node)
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

def _nb(ns):
    return max(1, int(ns - 1).bit_length())

def _bias(ac, dc_, ns, S=None):

    def f(pos, prev, t):
        pv = np.minimum(prev >> 3, 255) if t else np.full(len(pos), 256, np.int64)
        d = dc_[pos]
        return [np.zeros(len(pos), np.int64), d, pv, d * 257 + pv]
    return seq_run(len(dc_), _nb(ns), [1, 16, 257, 16 * 257], f, ac, S)

def degctx(deg):
    return np.minimum(G.ilog2(deg + 1), 15)

class DynLatent(Latent):

    def __init__(self, base, g, DL, nb, deg, c78=None):
        import dyncls
        assert base.fast, 'DynLatent : chemin rapide requis'
        for k in ('UT', 'V', 'Ac', 'Br', 'imin', 'imax', 'CT', 'F', 'N', 'W1', 'fast', 'UTa', 'Va'):
            setattr(self, k, getattr(base, k))
        self.wf = getattr(base, 'wf', None)
        self._dc = dyncls
        N = self.N
        Ac = np.asarray(self.Ac, np.int64)
        Br = np.asarray(self.Br, np.int64)
        bnd = int((np.abs(self.V).max(0) * np.abs(self.UT).max(1)).sum()) if self.V.size else 0
        smin = -bnd + int(Ac.min()) + int(Br.min())
        smax = bnd + int(Ac.max()) + int(Br.max())
        DL = np.asarray(DL, np.int64)
        self.c78 = c78
        XR = c78['R'] if c78 is not None else 1
        assert len(DL) == dyncls.NCLS * XR * nb
        dmin, dmax = (int(DL.min()), int(DL.max()))
        CTX = self.CT[np.clip(np.arange(smin + dmin, smax + dmax + 1), self.imin, self.imax) - self.imin]
        ed = np.array([self.imin + k * (self.imax - self.imin) // nb for k in range(1, nb)], np.int64)
        BINT = np.searchsorted(ed, np.clip(np.arange(smin, smax + 1), self.imin, self.imax), 'right')
        self.slo = lo = max(self.imin - dmax - smin, 0)
        self.shi = hi = min(self.imax - dmin - smin, smax - smin)
        self.NI = hi - lo + 1
        s_ = np.arange(lo, hi + 1)
        self.TAB = CTX.take(s_[None, :] + (DL - dmin).reshape(dyncls.NCLS * XR, nb)[:, BINT[s_]], mode='clip').ravel()
        self.nb = nb
        g = np.asarray(g, np.int64)
        G1 = int(np.max(g, initial=-1)) + 2
        self.G = G = G1 - 1
        self.gq = np.where(g >= 0, g, G)
        nsz = np.bincount(self.gq, minlength=G1).astype(np.int64)
        mx = int(nsz[:G].max(initial=0))
        assert (4 * mx * mx + 2) ** 2 < 1 << 62
        self.covg = np.arange(G1) < G
        self.nszg = np.where(self.covg, nsz, 1)
        self.CNT = np.zeros((G1, G1), np.int32)
        self.deg = np.asarray(deg, np.int64)
        self.NPREV = np.bincount(self.gq[self.deg == 0], minlength=G1).astype(np.int64)
        self.ver = np.zeros(G1, np.int64)
        self.tmpm = (np.empty(N, np.intp), np.empty(N, np.int64), np.empty(N, np.intp))
        self.nfall = 0
        import fastgap
        self.kf = fastgap.dyn_fill
        self.UTi = np.ascontiguousarray(self.UTa.astype(np.int32))
        self.Vai = np.ascontiguousarray(self.Va.astype(np.int32))
        assert np.array_equal(self.UTi, self.UTa) and np.array_equal(self.Vai, self.Va)
        self.offn = np.full(G1, -self.slo, np.int64)
        self.kAb, self.kO, self.kBt = (fastgap.dyn_stageA_blk, fastgap.dyn_off, fastgap.dyn_batch)
        self.OFFB = np.empty((16, G1), np.int64)
        self.ACCB = np.empty((16, N), np.int32)
        self.gq32 = np.ascontiguousarray(self.gq, np.int32)
        self.nszg64 = np.ascontiguousarray(self.nszg, np.int64)
        self.covgb = np.ascontiguousarray(self.covg, np.bool_)
        if c78 is not None:
            R = c78['R']
            C = c78['D'].shape[0]
            cp = np.asarray(c78['c'], np.int64)
            ep = np.asarray(c78['e'], np.int64)
            ok = cp >= 0
            self.K78 = np.ascontiguousarray(np.where(ok, 2 * np.maximum(cp, 0) + (ep == 2), 2 * C), np.int64)
            self.KR = np.ascontiguousarray(np.where(ok, self.K78, -1), np.int64)
            Dc = (1 + np.minimum(np.asarray(c78['D'], np.int64), R - 3)) * (dyncls.NCLS * self.NI)
            OFF = np.zeros((2 * C + 1, 2 * C + 1), np.int64)
            OFF[0:2 * C:2, 0:2 * C:2] = Dc
            OFF[1:2 * C:2, 1:2 * C:2] = Dc
            OFF[0:2 * C:2, 1:2 * C:2] = (R - 1) * dyncls.NCLS * self.NI
            OFF[1:2 * C:2, 0:2 * C:2] = (R - 1) * dyncls.NCLS * self.NI
            self.OFF78 = OFF
        else:
            self.K78 = np.zeros(1, np.int64)
            self.KR = np.full(N, -1, np.int64)
            self.OFF78 = np.zeros((1, 1), np.int64)

    def update(self, rows_c, cols, rid):
        a = self.gq[rows_c]
        np.add.at(self.CNT, (a[rid], self.gq[cols]), 1)
        self.NPREV += np.bincount(a, minlength=self.G + 1)
        u = np.unique(a)
        self.ver[u[u < self.G]] += 1

    def _fill(self, r, tmp, tmpc, tmpd, row):
        off = self._off(int(self.gq[r]), tmpd)
        self.kf(self.Vai[r], self.UTi, tmp.view(np.int32), self.slo, self.shi, off, self.gq, self.TAB, row, int(self.KR[r]), self.K78, self.OFF78)

    def start(self, lanes, rows, cnt):
        L = G.L
        T = len(cnt)
        self.nslot = L + PREF
        self.buf = np.zeros(self.nslot * self.W1, np.int64)
        self.b2 = self.buf.reshape(self.nslot, self.W1)
        self.slot = np.arange(L, dtype=np.int64)
        self.s_lanes, self.s_rows, self.s_end = (lanes, rows, np.cumsum(cnt))
        n0 = int(cnt[0]) if len(cnt) else 0
        for j in range(n0):
            self._fill(int(rows[j]), *self.tmpm, self.b2[lanes[j]])
        deg = self.deg
        rs = np.r_[0, np.cumsum(deg)]
        rend = rs[1:] - 1
        cr = np.flatnonzero((deg > 0) & (rend // T == rs[:-1] // T) & (self.gq < self.G))
        key = np.sort(self.gq[cr] * (T + 1) + rend[cr] % T)
        ga = self.gq[rows]
        st = np.searchsorted(self.s_end, np.arange(len(rows)), 'right')
        k = np.searchsorted(key, ga * (T + 1) + st) - 1
        kv = key[np.maximum(k, 0)] if len(key) else np.zeros(len(rows), np.int64)
        self.need = np.where((k >= 0) & (kv // (T + 1) == ga), kv % (T + 1), -1)
        self.free = queue.SimpleQueue()
        for sl in range(L, self.nslot):
            self.free.put(sl)
        self.ready = np.full(len(lanes), -1, np.int64)
        self.vrec = np.zeros(len(lanes), np.int64)
        self.done = n0
        self.err = None
        self.mdone = -1
        self.cv = threading.Condition()
        self.cv2 = threading.Condition()
        self.Aidx = None
        if len(rows) > n0:
            self.LA = DLA
            self.stopA = False
            self.cvA = threading.Condition()
            self.Abuf = np.empty((self.LA, self.N), np.int32)
            self.Aidx = np.full(self.LA, -1, np.int64)
            self.thrA = [threading.Thread(target=self._workerA2, args=(n0,), daemon=True)]
            for th in self.thrA:
                th.start()
        self.thr = threading.Thread(target=self._worker, args=(n0,), daemon=True)
        self.thr.start()

    def _off(self, a, tmpd):
        if a < self.G:
            off = tmpd[:self.G + 1] if len(tmpd) > self.G else np.empty(self.G + 1, np.int64)
            self.kO(self.CNT[a], int(self.NPREV[a]), self.nszg64, self.covgb, self.NI, self.slo, off)
            return off
        return self.offn

    def _batch(self, bt):
        import numba as _nb
        if not getattr(self, '_nbset', False):
            _nb.set_num_threads(max(1, min(DNTHR, _nb.config.NUMBA_NUM_THREADS)))
            self._nbset = True
        ks = np.array([k for k, _ in bt], np.int64)
        sls = np.array([sl for _, sl in bt], np.int64)
        rws = self.s_rows[ks].astype(np.int64)
        slA = ks % self.LA
        okA = self.Aidx[slA] == ks
        self.kBt(rws, sls, okA, slA, self.gq32, self.G, self.CNT, self.NPREV, self.nszg64, self.covgb, self.NI, self.slo, self.shi, self.Vai, self.UTi, self.Abuf, self.TAB, self.b2, self.OFFB, self.ACCB, self.KR, self.K78, self.OFF78)

    def _workerA2(self, i0):
        import numba as _nb
        try:
            _nb.set_num_threads(max(1, min(4, _nb.config.NUMBA_NUM_THREADS)))
            n = len(self.s_rows)
            LA = self.LA
            k0 = i0
            rows = np.ascontiguousarray(self.s_rows, np.int64)
            while k0 < n:
                if self.err is not None or self.stopA:
                    return
                k1 = min(n, self.done + LA, k0 + 32)
                if k1 <= k0:
                    with self.cvA:
                        self.cvA.wait(0.05)
                    continue
                ks = np.arange(k0, k1, dtype=np.int64)
                slA = ks % LA
                self.Aidx[slA] = -1
                self.kAb(rows[k0:k1], slA, self.Vai, self.UTi, self.Abuf, self.slo, self.shi)
                self.Aidx[slA] = ks
                k0 = k1
        except BaseException:
            return

    def _worker(self, i0):
        try:
            self.wrows = rows = self.s_rows.tolist()
            need = self.need.tolist()
            gq = self.gq
            n = len(rows)
            i = i0
            while i < n:
                bt = [(i, self.free.get())]
                if self.mdone < need[i]:
                    with self.cv2:
                        while self.mdone < need[i]:
                            self.cv2.wait()
                j = i + 1
                while j < n and len(bt) < 16 and (need[j] <= self.mdone):
                    try:
                        bt.append((j, self.free.get_nowait()))
                    except queue.Empty:
                        break
                    j += 1
                for k, _ in bt:
                    self.vrec[k] = self.ver[gq[rows[k]]]
                self._batch(bt)
                for k, sl in bt:
                    self.ready[k] = sl
                with self.cv:
                    self.done = j
                    self.cv.notify()
                if self.Aidx is not None:
                    with self.cvA:
                        self.cvA.notify_all()
                i = j
        except BaseException as ex:
            with self.cv:
                self.err = ex
                self.done = 1 << 62
                self.cv.notify()

    def signal(self, t):
        with self.cv2:
            if self.mdone < t - 1:
                self.mdone = t - 1
            self.cv2.notify()

    def advance(self, t):
        with self.cv2:
            if self.mdone < t - 1:
                self.mdone = t - 1
            self.cv2.notify()
        a = int(self.s_end[t - 1])
        b = int(self.s_end[t])
        while a < b:
            c = min(b, a + PREF)
            if self.done < c:
                with self.cv:
                    while self.done < c:
                        self.cv.wait()
            if self.err is not None:
                raise self.err
            ln = self.s_lanes[a:c]
            old = self.slot[ln].tolist()
            sl = self.ready[a:c]
            self.slot[ln] = sl
            for j in np.flatnonzero(self.ver[self.gq[self.s_rows[a:c]]] != self.vrec[a:c]).tolist():
                self._fill(int(self.s_rows[a + j]), *self.tmpm, self.b2[sl[j]])
                self.nfall += 1
            for s_ in old:
                self.free.put(s_)
            a = c
