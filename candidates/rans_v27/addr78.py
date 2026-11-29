import lzma
import struct
import bisect
import numpy as np
import base as B

def bfs_order(A):
    C = A.shape[0]
    seen = np.zeros(C, bool)
    order = []
    for s0 in range(C):
        if seen[s0]:
            continue
        seen[s0] = True
        q = [s0]
        k = 0
        while k < len(q):
            u = q[k]
            k += 1
            order.append(u)
            for v in np.flatnonzero(A[u]).tolist():
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
    lab = np.empty(C, np.int64)
    lab[np.array(order)] = np.arange(C)
    return lab

def _adj_enc(A):
    C = A.shape[0]
    cnt = []
    dl = []
    for i in range(C):
        js = np.flatnonzero(A[i])
        js = js[js > i]
        cnt.append(len(js))
        dl += (js - i).tolist()
    assert max(dl, default=0) < 65536
    big = max(dl, default=0) >= 256
    body = np.array(cnt, np.uint8).tobytes() + np.array(dl, np.uint16 if big else np.uint8).tobytes()
    return struct.pack('<HIB', C, len(dl), big) + lzma.compress(body, preset=9 | lzma.PRESET_EXTREME)

def _adj_dec(b):
    C, nd, big = struct.unpack_from('<HIB', b, 0)
    body = lzma.decompress(bytes(b[7:]))
    cnt = np.frombuffer(body, np.uint8, C).astype(np.int64)
    dl = np.frombuffer(body, np.uint16 if big else np.uint8, nd, C).astype(np.int64)
    A = np.zeros((C, C), bool)
    i = np.repeat(np.arange(C), cnt)
    j = i + dl
    A[i, j] = True
    A[j, i] = True
    return A

def dist(A):
    C = A.shape[0]
    D = np.full((C, C), -1, np.int64)
    nb = [np.flatnonzero(A[c]).tolist() for c in range(C)]
    for s0 in range(C):
        Ds = D[s0]
        Ds[s0] = 0
        fr = [s0]
        d = 0
        while fr:
            d += 1
            nx = []
            for u in fr:
                for v in nb[u]:
                    if Ds[v] < 0:
                        Ds[v] = d
                        nx.append(v)
            fr = nx
    D[D < 0] = D.max() + 1
    return D

class _St:

    def __init__(self, g, tw, A):
        self.g = g
        self.tw = tw
        self.C = C = A.shape[0]
        self.G1 = int(max(g.max(initial=-1), -1)) + 2
        self.D = D = dist(A)
        self.ND = int(D.max()) + 1
        self.U = {}
        self.last = {}
        self.ld = {}
        self.pe = 0
        self.ring = [[np.flatnonzero(D[c] == d).tolist() for d in range(self.ND)] for c in range(C)]

    def ctx_e(self, i, cp, ep):
        j = self.tw[i]
        ts = 0 if j < 0 or j >= i else 1 if cp[j] < 0 else 1 + int(ep[j])
        return (ts * self.G1 + int(self.g[i]) + 1) * 3 + self.pe

    def ref(self, i, cp, ep, e):
        j = self.tw[i]
        if 0 <= j < i and cp[j] >= 0 and (ep[j] != e):
            return (int(cp[j]), 0)
        k = (int(self.g[i]), e)
        return (self.last[k], 1) if k in self.last else (-1, -1)

    def cands(self, ref, d, L, used):
        R = self.ring[ref][d]
        if used:
            return [c for c in R if _has(L, c)]
        return [c for c in R if not _has(L, c)]

def _has(L, c):
    k = bisect.bisect_left(L, c)
    return k < len(L) and L[k] == c

def _free_rank(L, r):
    c = r
    for v in L:
        if v <= c:
            c += 1
        else:
            break
    return c

def encode(cp, ep, tw, g, A):
    lab = bfs_order(A)
    Ab = np.zeros_like(A)
    ii, jj = np.nonzero(A)
    Ab[lab[ii], lab[jj]] = True
    cp = np.where(cp >= 0, lab[np.maximum(cp, 0)], -1)
    ep = np.where(cp >= 0, ep, 0)
    N = len(cp)
    st = _St(g, tw, Ab)
    C = st.C
    se, ce, sf, cf, sd, cd, ranks = ([], [], [], [], [], [], [])
    for i in range(N):
        e = int(ep[i]) if cp[i] >= 0 else 0
        se.append(e)
        ce.append(st.ctx_e(i, cp, ep))
        if e == 0:
            continue
        st.pe = e
        c = int(cp[i])
        ref, kind = st.ref(i, cp, ep, e)
        key = (int(g[i]), e)
        L = st.U.setdefault(key, [])
        if kind == 0:
            same = int(ref == c)
            sf.append(same)
            cf.append(0)
            if same:
                if not _has(L, c):
                    L.insert(bisect.bisect_left(L, c), c)
                st.last[key] = c
                continue
        used = int(_has(L, c))
        sf.append(used)
        cf.append(1 + int(g[i]) + 1)
        if ref < 0:
            if used:
                ranks.append((bisect.bisect_left(L, c), len(L)))
            else:
                ranks.append((c - bisect.bisect_left(L, c), C - len(L)))
        else:
            d = int(st.D[ref, c])
            sd.append(d)
            cd.append((2 * kind + used) * 4 + min(st.ld.get(key, 3), 3))
            st.ld[key] = d
            cs = st.cands(ref, d, L, used)
            ranks.append((cs.index(c), len(cs)))
        if not used:
            L.insert(bisect.bisect_left(L, c), c)
        st.last[key] = c
    X = 0
    for r, n in reversed(ranks):
        X = X * n + r
    xb = X.to_bytes((X.bit_length() + 7) // 8, 'little')
    b1 = B.adaptive_encode(np.array(se, np.int64), np.array(ce, np.int64), 12 * st.G1, 3, 1)
    b2 = B.adaptive_encode(np.array(sf, np.int64), np.array(cf, np.int64), 2 + st.G1, 2, 1) if sf else b''
    b3 = B.adaptive_encode(np.array(sd, np.int64), np.array(cd, np.int64), 16, st.ND, 1) if sd else b''
    return B._blk(_adj_enc(Ab)) + B._blk(b1) + B._blk(b2) + B._blk(b3) + B._blk(xb)

def decode(buf, tw, g, N, AD):
    off = 0
    ba, off = B._rd(buf, off)
    A = _adj_dec(ba)
    b1, off = B._rd(buf, off)
    b2, off = B._rd(buf, off)
    b3, off = B._rd(buf, off)
    xb, off = B._rd(buf, off)
    st = _St(g, tw, A)
    C = st.C
    D1 = AD(b1, 12 * st.G1, 3)
    D2 = AD(b2, 2 + st.G1, 2) if len(b2) else None
    D3 = AD(b3, 16, st.ND) if len(b3) else None
    X = int.from_bytes(bytes(xb), 'little')
    cp = np.full(N, -1, np.int64)
    ep = np.zeros(N, np.int64)
    for i in range(N):
        e = D1.get(st.ctx_e(i, cp, ep))
        if e == 0:
            continue
        ep[i] = e
        st.pe = e
        ref, kind = st.ref(i, cp, ep, e)
        key = (int(g[i]), e)
        L = st.U.setdefault(key, [])
        if kind == 0 and D2.get(0):
            c = ref
            if not _has(L, c):
                L.insert(bisect.bisect_left(L, c), c)
            cp[i] = c
            st.last[key] = c
            continue
        used = D2.get(1 + int(g[i]) + 1)
        if ref < 0:
            if used:
                X, r = divmod(X, len(L))
                c = L[r]
            else:
                X, r = divmod(X, C - len(L))
                c = _free_rank(L, r)
        else:
            d = D3.get((2 * kind + used) * 4 + min(st.ld.get(key, 3), 3))
            st.ld[key] = d
            cs = st.cands(ref, d, L, used)
            X, r = divmod(X, len(cs))
            c = cs[r]
        if not used:
            L.insert(bisect.bisect_left(L, c), c)
        cp[i] = c
        st.last[key] = c
    return (cp, ep, A)
