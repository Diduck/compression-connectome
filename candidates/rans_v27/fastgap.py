import numba as nb
import numpy as np
from nnet import nn_pred, nn_learn
from lm import lm_fill, lm_upd
from hist100 import hist_fill, hist_upd, w_fill, w_upd
M32 = 4294967295
BIGV = 1 << 40
R_FST, R_FR, R_R, R_K, R_CP, R_REMX, R_NMAX, R_LB, R_DL, R_LB2, R_DL2, R_JROW, R_HASJ, R_DJ, R_OKR, R_HASR, R_DR, R_HASX, R_DX, R_JHV, R_LD, R_P1, R_QB, R_DLC, R_HEAD, R_W, R_GS, R_RAW, R_U, R_PLO, R_PHI, R_VLO, R_VHI, R_WLO, R_WHI, R_CLO, R_CHI, R_RT, R_GST, R_RAWT, R_NODE, R_VA, R_VB, R_VA2, R_VB2, R_SLO, R_JSEL, R_PE, R_G, R_DLK, R_KLO, R_KHI, R_KMI, R_DLB, R_BVA, R_BVB, R_BVM, R_BLO, R_BHI, R_BMI = range(60)
NWK = 60

@nb.njit(cache=True, nogil=True)
def _ilog2(x):
    if x <= 1:
        return 0
    e = 0
    while x >> e + 1 > 0:
        e += 1
    return e

@nb.njit(cache=True, nogil=True)
def _lev(x):
    if x <= 0:
        return 0
    e = 0
    while x >> e + 1 > 0:
        e += 1
    m = x >> e - 4 & 15 if e >= 4 else x << 4 - e & 15
    return 1 + 16 * e + m

@nb.njit(cache=True, nogil=True)
def _ix(n, i):
    return i + n if i < 0 else i

@nb.njit(cache=True, nogil=True)
def _pfin(va, vm, vb, d, F, NLEV):
    q0 = _lev(vm - va)
    q1 = _lev(vb - vm)
    f0 = F[q0 * NLEV + q1]
    a = 0
    if q0 != 0:
        a = q0 + d
        a = 1 if a < 1 else NLEV - 1 if a > NLEV - 1 else a
    b = 0
    if q1 != 0:
        b = q1 + d
        b = 1 if b < 1 else NLEV - 1 if b > NLEV - 1 else b
    return (f0, F[a * NLEV + b])

@nb.njit(cache=True, nogil=True)
def _bs(Z, a, b, v):
    while a < b:
        mid = a + b >> 1
        if Z[mid] > v:
            b = mid
        else:
            a = mid + 1
    return a

@nb.njit(cache=True, nogil=True)
def _ss_right(K, n, v):
    a = 0
    b = n
    while a < b:
        mid = a + b >> 1
        if K[mid] > v:
            b = mid
        else:
            a = mid + 1
    return a

@nb.njit(cache=True, nogil=True)
def _ss_left(K, n, v):
    a = 0
    b = n
    while a < b:
        mid = a + b >> 1
        if K[mid] < v:
            a = mid + 1
        else:
            b = mid
    return a

@nb.njit(cache=True, nogil=True)
def _rk(KBg, nKB, KMd, nKM, KSm, nKS, rN, x, KW):
    c = 0
    if nKB:
        c += _ss_left(KBg, nKB, rN + x) - _ss_left(KBg, nKB, rN)
    if nKM:
        c += _ss_left(KMd, nKM, rN + x) - _ss_left(KMd, nKM, rN)
    if nKS:
        c += _ss_left(KSm, nKS, rN + x) - _ss_left(KSm, nKS, rN)
    return x + KW * c

@nb.njit(cache=True, nogil=True)
def _bt(BT, l, x, KB):
    BTT, BTM, BTN, TPOS, TOFF, BPR = BT
    s = 0
    for i in range(BTN[l]):
        T_ = BTT[l, i]
        a = TOFF[T_]
        b = TOFF[T_ + 1]
        a0 = a
        while a < b:
            mid = a + b >> 1
            if TPOS[mid] < x:
                a = mid + 1
            else:
                b = mid
        m = BTM[l, i]
        s += (m if m < BPR[0] else BPR[0]) * (a - a0)
    return x + KB * s

@nb.njit(cache=True, nogil=True)
def _ci(QC, SPC, SPN, l, qb, x, CIW):
    n = SPN[l]
    if n < 0:
        return QC[qb + x]
    a = 0
    b = n
    while a < b:
        mid = a + b >> 1
        if SPC[l, mid] < x:
            a = mid + 1
        else:
            b = mid
    return x + CIW * a

@nb.njit(cache=True, nogil=True, parallel=True)
def ci_refresh2(lanes, rows, KBg, KMd, KSm, N, deg, rowstart, T, t, POST, CIB, CIW, SPC, SPN, CRB):
    CAP = SPC.shape[1]
    W68 = CIB.shape[1]
    for ii in nb.prange(len(lanes)):
        l = lanes[ii]
        r = rows[ii]
        lo = r * N
        hi = (r + 1) * N
        m = 0
        dense = False
        for z in range(3):
            Kx = KBg if z == 0 else KMd if z == 1 else KSm
            if len(Kx) == 0:
                continue
            i0 = np.searchsorted(Kx, lo)
            i1 = np.searchsorted(Kx, hi)
            for i in range(i0, i1):
                kk = Kx[i] - lo
                for e in range(rowstart[kk] - CRB, rowstart[kk + 1]):
                    if e < rowstart[kk] or e % T < t:
                        c = kk if e < rowstart[kk] else POST[e]
                        if dense:
                            CIB[l, c + 1] += CIW
                        elif m < CAP:
                            SPC[l, m] = c
                            m += 1
                        else:
                            dense = True
                            for x in range(W68):
                                CIB[l, x] = 0
                            for u in range(m):
                                CIB[l, SPC[l, u] + 1] += CIW
                            CIB[l, c + 1] += CIW
        if dense:
            acc = 0
            for x in range(1, W68):
                acc += CIB[l, x] + 1
                CIB[l, x] = acc
            SPN[l] = -1
        else:
            SPC[l, :m].sort()
            SPN[l] = m

@nb.njit(cache=True, nogil=True, parallel=True)
def mxp_predict(na, k, nd, Q, W, AP, idx, xd, mrow, arow, x, q, pm, ab, p, SQUASH, SQST):
    ni = W.shape[1]
    for j in nb.prange(k):
        for i in range(na):
            v = Q[idx[j, i], 0]
            q[j, i] = v
            x[j, i] = (v >> 32) - 2048
    for i in nb.prange(na):
        for j in range(nd):
            x[k + j, i] = xd[j, i]
        x[ni - 1, i] = 256
        r = mrow[i]
        dot = 0
        for j in range(ni):
            dot += W[r, j] * x[j, i]
        d = dot >> 16
        if d > 2047:
            d = 2047
        elif d < -2047:
            d = -2047
        d += 2047
        m = SQUASH[d]
        pm[i] = m
        s = SQST[d]
        lo = s >> 7
        wt = s & 127
        b = arow[i] * 33 + lo
        pa = AP[b] * (128 - wt) + AP[b + 1] * wt >> 11
        if wt >= 64:
            b += 1
        ab[i] = b
        pp = m + 3 * pa >> 2
        if pp < 1:
            pp = 1
        elif pp > 4095:
            pp = 4095
        p[i] = pp

@nb.njit(cache=True, nogil=True, parallel=True)
def mxp_update(na, k, Q, W, AP, AN, idx, x, q, pm, ab, mrow, y, RM, AM, Gs, SCR, lim, STA, lr, mean, ISQ, an0, alim, err):
    for j in nb.prange(k):
        for i in range(na):
            Q[idx[j, i], 1] += 1 + (y[i] << 32)
        for i in range(na):
            ix = idx[j, i]
            tg = Q[ix, 1]
            if tg != 0:
                c = tg & 4294967295
                s = tg >> 32
                v = q[j, i]
                n = v >> 16 & 65535
                pr = v & 65535
                pn = (pr * n + 65536 * s) // (n + c)
                if pn < 64:
                    pn = 64
                elif pn > 65472:
                    pn = 65472
                n += c
                if n > lim:
                    n = lim
                Q[ix, 0] = pn | n << 16 | STA[pn] << 32
                Q[ix, 1] = 0
    ni = W.shape[1]
    ur = SCR[0]
    uc = SCR[1]
    sl = SCR[2]
    bu = SCR[3]
    bc = SCR[4]
    bs = SCR[5]
    nu = 0
    nbu = 0
    for i in range(na):
        err[i] = (y[i] << 12) - pm[i]
        r = mrow[i]
        if RM[r] == 0:
            ur[nu] = r
            uc[nu] = 0
            nu += 1
            RM[r] = nu
        u = RM[r] - 1
        uc[u] += 1
        sl[i] = u
        b = ab[i]
        if AM[b] == 0:
            bu[nbu] = b
            bc[nbu] = 0
            bs[nbu] = 0
            nbu += 1
            AM[b] = nbu
        v = AM[b] - 1
        bc[v] += 1
        bs[v] += y[i]
    for jj in nb.prange(ni):
        for u in range(nu):
            Gs[u, jj] = 0
        for i in range(na):
            Gs[sl[i], jj] += x[jj, i] * err[i]
        for u in range(nu):
            c = uc[u]
            dv = c if mean else ISQ[c]
            W[ur[u], jj] += Gs[u, jj] * lr // (dv << 14)
    for u in range(nu):
        RM[ur[u]] = 0
    for v in range(nbu):
        b = bu[v]
        c = bc[v]
        s = bs[v]
        an = AN[b]
        n = an + an0
        pr = AP[b]
        pa = (pr * n + 65536 * s) // (n + c)
        if pa < 16:
            pa = 16
        elif pa > 65520:
            pa = 65520
        AP[b] = pa
        an += c
        if an > alim:
            an = alim
        AN[b] = an
        AM[b] = 0

@nb.njit(cache=True, nogil=True)
def mindex(X, node, nn, hashed, hsz, off, out):
    k, nl = X.shape
    for j in range(k):
        h = hashed[j]
        m = hsz[j]
        o = off[j]
        for l in range(nl):
            raw = X[j, l] * nn + node[l]
            if h:
                raw = raw * 2654435761 % m
            out[j, l] = raw + o

@nb.njit(cache=True, nogil=True)
def ac_bits(enc, na, lanes, p, y, X1, X2, X, buf, st, ln, ptr, ol, ob, cnt):
    nb_ = len(buf)
    for i in range(na):
        l = lanes[i]
        x1 = X1[l]
        x2 = X2[l]
        xmid = x1 + (x2 - x1 >> 12) * p[i]
        if enc:
            yy = y[i]
        else:
            yy = 1 if X[l] <= xmid else 0
            y[i] = yy
        if yy == 1:
            x2 = xmid
        else:
            x1 = xmid + 1
        while (x1 ^ x2) & 4278190080 == 0:
            if enc:
                ol[cnt] = l
                ob[cnt] = x2 >> 24 & 255
                cnt += 1
            else:
                pp = ptr[0]
                v = 0
                if pp < nb_:
                    v = buf[pp]
                ptr[0] = pp + 1
                X[l] = X[l] << 8 & M32 | v
            x1 = x1 << 8 & M32
            x2 = x2 << 8 & M32 | 255
        X1[l] = x1
        X2[l] = x2
    return cnt

@nb.njit(cache=True, nogil=True, parallel=True)
def gctx(t, m_, T, N, E, enc, POST_true, pre, first, rowstart, deg, TWMAP, tdone, Z, SUCC, NNEG, BKT, EGT, DQT, KQT, LDR, GLO, CLN, lbuf, lslot, l2buf, l2slot, NL2, QC, W68, KBg, nKB, KMd, nKM, KSm, nKS, SC, PTR, HI2, dvec, rst, jst, jh, xst, h1, h2, kk, NREF, NJX, DTHR, JQN, offh, nm0, wk, Dd, XB, taken, SPC, SPN, CIW, KW, BT, KB):
    W1 = N + 1
    S1 = 64
    S2 = 65
    ND_ = SC.shape[0]
    IJ2 = 11 + NREF + 2
    nBK = len(BKT)
    for l in nb.prange(m_):
        ee = l * T + t
        fr = first[ee]
        fst = fr or t == 0
        r = pre[ee]
        k = 0 if fst else kk[l] + 1
        cprev = -1 if fst else Z[max(ee - 1, 0)]
        lane0 = l * T
        remx = rowstart[r + 1] - ee
        Nmax = N - remx + 1
        c0 = max(cprev + 1, 0)
        lb = lslot[l] * W1
        dl = _lev(remx * CLN) - _lev(max(lbuf[lb + Nmax] - lbuf[lb + c0], 1))
        lb2 = 0
        dl2 = 0
        if NL2:
            lb2 = l2slot[l] * W1
            dl2 = _lev(remx * CLN) - _lev(max(l2buf[lb2 + Nmax] - l2buf[lb2 + c0], 1))
        for d in range(1, 9):
            RR = r - d
            if RR >= 0:
                LO = max(rowstart[RR], lane0)
                HI = max(rowstart[RR + 1], LO)
            else:
                LO = 0
                HI = 0
            IX = _bs(Z, LO, HI, cprev)
            Dd[d - 1 if d <= 4 else d, l] = Z[min(IX, E - 1)] - cprev if IX < HI else 0
            if d == 1:
                ix1 = IX + 1
                Dd[4, l] = Z[min(ix1, E - 1)] - cprev if ix1 < HI else 0
        rt = TWMAP[r]
        rt0 = max(rt, 0)
        okj = rt >= 0 and tdone[rt0] < t
        lo = rowstart[rt0] if okj else 0
        hi = rowstart[rt0 + 1] if okj else 0
        ix = _bs(Z, lo + E, hi + E, cprev) - E
        sc = SUCC[max(cprev, 0)]
        Dd[9, l] = sc - cprev if cprev >= 0 and sc > cprev else 0
        if fst:
            for di in range(ND_):
                SC[di, l] = 0
                rows = r - dvec[di]
                rows0 = max(rows, 0)
                lo2 = rowstart[rows0]
                hi2 = rowstart[rows0 + 1]
                ok2 = rows >= 0 and lo2 >= lane0 and (hi2 > lo2)
                PTR[di, l] = lo2 if ok2 else 0
                HI2[di, l] = hi2 if ok2 else 0
        bi = 0
        bv = SC[0, l]
        for di in range(1, ND_):
            if SC[di, l] > bv:
                bv = SC[di, l]
                bi = di
        okR = bv >= DTHR and HI2[bi, l] > 0
        cR = Z[min(PTR[bi, l], E - 1)] if PTR[bi, l] < HI2[bi, l] else -1
        hasR = okR and cR >= 0
        DR = cR - cprev if hasR else 0
        Dd[10, l] = DR
        for di in range(ND_):
            taken[di, l] = 0
        bq = bi
        for qq in range(2, NREF + 1):
            taken[bq, l] = 1
            best = 0
            bval = -1 if taken[0, l] else SC[0, l]
            for di in range(1, ND_):
                v = -1 if taken[di, l] else SC[di, l]
                if v > bval:
                    best = di
                    bval = v
            bq = best
            cq = Z[min(PTR[bq, l], E - 1)] if PTR[bq, l] < HI2[bq, l] else -1
            Dd[11 + qq - 2, l] = cq - cprev if bval >= DTHR and HI2[bq, l] > 0 and (cq >= 0) else 0
        rs_ = 3 if fst else rst[l]
        rsel = 0 if not okR else 3 if not hasR else 1 if rs_ == 1 else 2
        cj = Z[E + min(ix, E - 1)] if ix < hi else BIGV
        hasj = cj < BIGV
        DJ = cj - cprev if hasj else 0
        Dd[10 + NREF, l] = DJ
        qlo = r * N + cprev
        qhi = qlo + (N - cprev)
        cx = BIGV
        nx = 0
        cx2 = BIGV
        for z in range(3):
            nK = nKB if z == 0 else nKM if z == 1 else nKS
            if nK:
                if z == 0:
                    i0 = _ss_right(KBg, nK, qlo)
                    i1 = _ss_left(KBg, nK, qhi)
                    v_ = KBg[min(i0, nK - 1)] - r * N if i0 < i1 else BIGV
                    w_ = KBg[min(i0 + 1, nK - 1)] - r * N if i0 + 1 < i1 else BIGV
                elif z == 1:
                    i0 = _ss_right(KMd, nK, qlo)
                    i1 = _ss_left(KMd, nK, qhi)
                    v_ = KMd[min(i0, nK - 1)] - r * N if i0 < i1 else BIGV
                    w_ = KMd[min(i0 + 1, nK - 1)] - r * N if i0 + 1 < i1 else BIGV
                else:
                    i0 = _ss_right(KSm, nK, qlo)
                    i1 = _ss_left(KSm, nK, qhi)
                    v_ = KSm[min(i0, nK - 1)] - r * N if i0 < i1 else BIGV
                    w_ = KSm[min(i0 + 1, nK - 1)] - r * N if i0 + 1 < i1 else BIGV
                cx2 = min(min(cx2, w_), max(cx, v_))
                cx = min(cx, v_)
                nx += i1 - i0
        hasx = cx < BIGV
        DX = cx - cprev if hasx else 0
        Dd[11 + NREF, l] = DX
        Dd[12 + NREF, l] = cx2 - cprev if cx2 < BIGV else 0
        xs_ = 3 if fst else xst[l]
        xsel = 0 if not hasx else 1 if xs_ == 1 else 3 if xs_ == 3 else 2
        nxq = min(_ilog2(nx) + 1, 11) if nx > 0 else 0
        for q_ in range(NJX):
            ix2 = ix + 1 + q_
            Dd[IJ2 + q_, l] = Z[E + min(ix2, E - 1)] - cprev if ix2 < hi else 0
        jrow = okj and hi > lo
        jhv = 0 if fst else jh[l]
        passed = ix - lo - NNEG[rt0] if jrow else 0
        trem = hi - ix if jrow else 0
        r5 = min(jhv * 4 // max(passed, 1), 4) if passed > 0 else 0
        jq = 1 + min(_ilog2(passed + 1), 3) * 5 + r5 if jrow else 0
        js = 3 if fst else jst[l]
        jsel = 0 if not jrow else 3 if not hasj else 1 if js == 1 else 2
        p1 = S1 if fr else S2 if t == 0 else h1[l]
        if fst and (not fr):
            p1 = S2
        p2 = S2 if k < 2 else h2[l]
        ld = LDR[r]
        kq = KQT[k]
        col0 = cprev + 1
        rem = max(deg[r] - k, 1)
        eg = EGT[(N - col0) // rem + 1]
        dq = DQT[r - col0 + N + 1]
        b1 = BKT[_ix(nBK, Dd[0, l])]
        b2 = BKT[_ix(nBK, Dd[1, l])]
        b3 = BKT[_ix(nBK, Dd[2, l])]
        bn = BKT[_ix(nBK, Dd[4, l])]
        dmin = BIGV
        npos = 0
        for z in range(4):
            v = Dd[z, l]
            if v > 0:
                npos += 1
                if v < dmin:
                    dmin = v
        bm = BKT[dmin if dmin < BIGV else 0]
        dmin2 = BIGV
        for z in range(5, 10 + NREF):
            v = Dd[z, l]
            if v > 0:
                npos += 1
                if v < dmin2:
                    dmin2 = v
        bm2 = BKT[dmin2 if dmin2 < BIGV else 0]
        nhit = min(npos, 8)
        bs = BKT[_ix(nBK, Dd[9, l])]
        bj = BKT[_ix(nBK, Dd[10 + NREF, l])]
        bR = BKT[_ix(nBK, Dd[10, l])]
        p12 = p1 * 66 + p2
        X = XB
        X[0, l] = 0
        X[1, l] = p1
        X[2, l] = p12
        X[3, l] = ld
        X[4, l] = p1 * 14 + ld
        X[5, l] = p12 * 14 + ld
        X[6, l] = eg * 14 + ld
        X[7, l] = dq * 14 + ld
        X[8, l] = kq * 14 + ld
        X[9, l] = b1 * 66 + p1
        X[10, l] = b1 * 65 + b2
        X[11, l] = b1 * 14 + ld
        X[12, l] = b2 * 66 + p1
        X[13, l] = b3 * 66 + p1
        X[14, l] = bm * 14 + ld
        X[15, l] = bn * 65 + b1
        X[16, l] = b2 * 65 + b3
        X[17, l] = bm * 40 + eg
        X[18, l] = bm2 * 14 + ld
        X[19, l] = bm * 65 + bm2
        X[20, l] = nhit * 65 + bm
        X[21, l] = bs * 66 + p1
        X[22, l] = bs * 14 + ld
        X[23, l] = bs * 65 + bm
        X[24, l] = bj * 66 + p1
        X[25, l] = (jsel * 65 + bj) * 14 + ld
        X[26, l] = bj * 65 + b1
        X[27, l] = bR * 66 + p1
        X[28, l] = (rsel * 65 + bR) * 14 + ld
        X[29, l] = bR * 65 + bm
        for qq in range(2, NREF + 1):
            bq_ = BKT[_ix(nBK, Dd[9 + qq, l])]
            X[26 + 2 * qq, l] = bq_ * 66 + p1
            X[27 + 2 * qq, l] = bq_ * 65 + bR
        bx = BKT[_ix(nBK, Dd[11 + NREF, l])]
        o_x = 28 + 2 * NREF
        X[o_x, l] = bx * 66 + p1
        X[o_x + 1, l] = (xsel * 65 + bx) * 14 + ld
        X[o_x + 2, l] = nxq * 65 + bx
        jx = o_x + 3
        rq = (1 if trem == 0 else 2 + min(rem * 4 // max(trem, 1), 8)) if jrow else 0
        X[jx, l] = (jq * 65 + bj) * 4 + jsel
        X[jx + 1, l] = (rq * 65 + bj) * JQN + jq
        jx += 2
        for q_ in range(NJX):
            X[jx, l] = (BKT[_ix(nBK, Dd[IJ2 + q_, l])] * 65 + bj) * 4 + jsel
            jx += 1
        for z in range(nm0):
            X[z, l] = X[z, l] * 64 + offh[z]
        qb = l * W68
        dlc = _lev(remx * CLN) - _lev(max(_ci(QC, SPC, SPN, l, qb, Nmax, CIW) - _ci(QC, SPC, SPN, l, qb, c0, CIW), 1))
        if KB:
            if fst:
                BT[2][l] = 0
            wk[R_DLB, l] = _lev(remx * CLN) - _lev(max(_bt(BT, l, Nmax, KB) - _bt(BT, l, c0, KB), 1))
        if KW:
            wk[R_DLK, l] = _lev(remx * CLN) - _lev(max(_rk(KBg, nKB, KMd, nKM, KSm, nKS, r * N, Nmax, KW) - _rk(KBg, nKB, KMd, nKM, KSm, nKS, r * N, c0, KW), 1))
        wk[R_FST, l] = fst
        wk[R_FR, l] = fr
        wk[R_R, l] = r
        wk[R_K, l] = k
        wk[R_CP, l] = cprev
        wk[R_REMX, l] = remx
        wk[R_NMAX, l] = Nmax
        wk[R_LB, l] = lb
        wk[R_DL, l] = dl
        wk[R_LB2, l] = lb2
        wk[R_DL2, l] = dl2
        wk[R_JROW, l] = jrow
        wk[R_HASJ, l] = hasj
        wk[R_DJ, l] = DJ
        wk[R_OKR, l] = okR
        wk[R_HASR, l] = hasR
        wk[R_DR, l] = DR
        wk[R_HASX, l] = hasx
        wk[R_DX, l] = DX
        wk[R_JHV, l] = jhv
        wk[R_LD, l] = ld
        wk[R_P1, l] = p1
        wk[R_QB, l] = qb
        wk[R_DLC, l] = dlc
        wk[R_RT, l] = rt0
        wk[R_JSEL, l] = jsel
        if enc:
            g_ = POST_true[ee] - cprev
            b_ = _ilog2(g_)
            e_ = min(b_, 2)
            if b_ <= 2:
                sym = g_ - 1
            else:
                sym = 7 + (b_ - 3) * 4 + ((g_ >> b_ - 2) - 4)
            wd = b_ - e_
            wk[R_GST, l] = sym
            wk[R_RAWT, l] = g_ & (1 << wd) - 1

@nb.njit(cache=True, nogil=True, parallel=True)
def ghead(m_, enc, wk, XB, nm0, nmod, offh, GLO, F, NLEV, lbuf, l2buf, NL2, QC, cbits, hQ, hW, hAP, hAN, hG, hcW, hcA, hsA, hlim, hlr, hmean, han0, halim, ndh, SQUASH, SQST, STA, ISQ, X1, X2, X, abuf, ast, aln, aptr, ol, ob, nab, idx, xd, x, q, pm, ab, p, y, err, mrow, arow, lanes, UBH, UBW, ur, dv, SPC, SPN, CIW, KBg, nKB, KMd, nKM, KSm, nKS, N, KW, BT, KB, nnon, nxh, contG, STRETCH, NETH, nnlr, C3G, HST, HMX, HFS, HSG, LMD, LMP, LRS):
    for l in nb.prange(m_):
        wk[R_NODE, l] = 1
        if KB:
            wk[R_BVA, l] = _bt(BT, l, min(wk[R_CP, l] + GLO[0], wk[R_NMAX, l]), KB)
            wk[R_BVB, l] = _bt(BT, l, wk[R_NMAX, l], KB)
        cprev = wk[R_CP, l]
        Nmax = wk[R_NMAX, l]
        wk[R_VA, l] = lbuf[wk[R_LB, l] + min(cprev + GLO[0], Nmax)]
        wk[R_VB, l] = lbuf[wk[R_LB, l] + Nmax]
        if NL2:
            wk[R_VA2, l] = l2buf[wk[R_LB2, l] + min(cprev + GLO[0], Nmax)]
            wk[R_VB2, l] = l2buf[wk[R_LB2, l] + Nmax]
        wk[R_SLO, l] = 0
        lanes[l] = l
    o2h = nm0 + 6 + (3 if KW else 0) + (3 if KB else 0)
    obh = nm0 + 6 + (3 if KW else 0)
    for dep in range(6):
        sh = 6 - dep
        for l in nb.prange(m_):
            node = wk[R_NODE, l]
            cprev = wk[R_CP, l]
            Nmax = wk[R_NMAX, l]
            ld = wk[R_LD, l]
            p1 = wk[R_P1, l]
            slo = wk[R_SLO, l]
            smid = slo + (1 << sh - 1)
            vM = lbuf[wk[R_LB, l] + min(cprev + GLO[smid], Nmax)]
            sl, sl2 = _pfin(wk[R_VA, l], vM, wk[R_VB, l], wk[R_DL, l], F, NLEV)
            ql = sl + 2048 >> 6
            for z in range(nm0):
                idx[z, l] = XB[z, l] + node
            idx[nm0, l] = ql * 64
            idx[nm0 + 1, l] = (ql * 14 + ld) * 64
            idx[nm0 + 2, l] = (ql * 66 + p1) * 64
            qb = wk[R_QB, l]
            _, sk2 = _pfin(_ci(QC, SPC, SPN, l, qb, min(cprev + GLO[slo], Nmax), CIW), _ci(QC, SPC, SPN, l, qb, min(cprev + GLO[smid], Nmax), CIW), _ci(QC, SPC, SPN, l, qb, min(cprev + GLO[slo + (1 << sh)], Nmax), CIW), wk[R_DLC, l], F, NLEV)
            qk_ = sk2 + 2048 >> 6
            idx[nm0 + 3, l] = qk_ * 64
            idx[nm0 + 4, l] = (qk_ * 14 + ld) * 64
            idx[nm0 + 5, l] = (qk_ * 64 + ql) * 64
            if KW:
                rN = wk[R_R, l] * N
                _, sr2 = _pfin(_rk(KBg, nKB, KMd, nKM, KSm, nKS, rN, min(cprev + GLO[slo], Nmax), KW), _rk(KBg, nKB, KMd, nKM, KSm, nKS, rN, min(cprev + GLO[smid], Nmax), KW), _rk(KBg, nKB, KMd, nKM, KSm, nKS, rN, min(cprev + GLO[slo + (1 << sh)], Nmax), KW), wk[R_DLK, l], F, NLEV)
                qr_ = sr2 + 2048 >> 6
                idx[nm0 + 6, l] = qr_ * 64
                idx[nm0 + 7, l] = (qr_ * 14 + ld) * 64
                idx[nm0 + 8, l] = (qr_ * 64 + ql) * 64
            if KB:
                bvm = _bt(BT, l, min(cprev + GLO[smid], Nmax), KB)
                _, sb2 = _pfin(wk[R_BVA, l], bvm, wk[R_BVB, l], wk[R_DLB, l], F, NLEV)
                qb_ = sb2 + 2048 >> 6
                idx[obh, l] = qb_ * 64
                idx[obh + 1, l] = (qb_ * 14 + ld) * 64
                idx[obh + 2, l] = (qb_ * 64 + ql) * 64
                wk[R_BVM, l] = bvm
            xd[0, l] = sl
            xd[1, l] = sl2
            if NL2:
                vM2 = l2buf[wk[R_LB2, l] + min(cprev + GLO[smid], Nmax)]
                tl, tl2 = _pfin(wk[R_VA2, l], vM2, wk[R_VB2, l], wk[R_DL2, l], F, NLEV)
                q2 = tl + 2048 >> 6
                idx[o2h, l] = q2 * 64
                idx[o2h + 1, l] = (q2 * 14 + ld) * 64
                idx[o2h + 2, l] = (q2 * 66 + p1) * 64
                xd[2, l] = tl
                xd[3, l] = tl2
                wk[R_WLO, l] = vM2
            for z in range(nm0, nmod):
                idx[z, l] += node + offh[z]
            mrow[l] = (ld * 4 + wk[R_JSEL, l]) * 64 + node
            arow[l] = p1 * 64 + node
            wk[R_HEAD, l] = vM
            if enc:
                y[l] = cbits[wk[R_GST, l], dep]
        mxp_predict(m_, nmod, ndh, hQ, hW, hAP, idx, xd, mrow, arow, x, q, pm, ab, p, SQUASH, SQST)
        if nnon:
            hist_fill(m_, dep, wk[R_NODE], p, x, HST, HMX, contG, HFS)
            lm_fill(m_, lanes, p, x, LMD, LMP, contG, STRETCH, SQUASH)
            nn_pred(m_, lanes, x, nxh, contG, p, STRETCH, dep, wk[R_NODE], SQUASH, NETH, C3G)
        nab = ac_bits(enc, m_, lanes, p, y, X1, X2, X, abuf, ast, aln, aptr, ol, ob, nab)
        if nnon:
            nn_learn(m_, y, NETH, nnlr)
            hist_upd(m_, dep, wk[R_NODE], y, p, x, HST, HMX, STRETCH, HSG)
            lm_upd(m_, lanes, y, x, LMD, LMP, LRS)
        mxp_update(m_, nmod, hQ, hW, hAP, hAN, idx, x, q, pm, ab, mrow, y, hG, hcW, hcA, hsA, hlim, STA, hlr, hmean, ISQ, han0, halim, err)
        for l in nb.prange(m_):
            yy = y[l]
            wk[R_NODE, l] = wk[R_NODE, l] * 2 + yy
            if yy == 1:
                wk[R_VA, l] = wk[R_HEAD, l]
                wk[R_SLO, l] = wk[R_SLO, l] + (1 << sh - 1)
                if KB:
                    wk[R_BVA, l] = wk[R_BVM, l]
                if NL2:
                    wk[R_VA2, l] = wk[R_WLO, l]
            else:
                wk[R_VB, l] = wk[R_HEAD, l]
                if KB:
                    wk[R_BVB, l] = wk[R_BVM, l]
                if NL2:
                    wk[R_VB2, l] = wk[R_WLO, l]
    for l in range(m_):
        gs = wk[R_NODE, l] - 64
        wk[R_GS, l] = gs
        wk[R_HEAD, l] = UBH[gs]
        wk[R_W, l] = UBW[gs]
    return nab

@nb.njit(cache=True, nogil=True, parallel=True)
def graw(m_, enc, N, wk, Dd, nDd, okA, Pm, STRETCH, F, NLEV, lbuf, l2buf, NL2, QC, NREF, NJX, MW, nxr, offr, rQ, rW, rAP, rAN, rG, rcW, rcA, rsA, rlim, rlr, rmean, ran0, ralim, ndr, SQUASH, SQST, STA, ISQ, X1, X2, X, abuf, ast, aln, aptr, ol, ob, nab, idx, xd, x, q, pm, ab, p, y, err, mrow, arow, a, acta, ur, dv, SPC, SPN, CIW, KBg, nKB, KMd, nKM, KSm, nKS, KW, BT, KB, nnr, nxi, contR, NETR, nnlr, C3G, HR, HRP, SHR):
    IJ2 = 11 + NREF + 2
    NX = 4
    na = 0
    for l in range(m_):
        w = wk[R_W, l]
        head = wk[R_HEAD, l]
        for d in range(nDd):
            v = Dd[d, l]
            okA[d, l] = v > 0 and v >> w == head
        wk[R_RAW, l] = 0
        if w > 0:
            a[na] = l
            na += 1
            cprev = wk[R_CP, l]
            nm = wk[R_NMAX, l]
            u = cprev + (head << w)
            wk[R_U, l] = u
            lo_c = min(u, N)
            hi_c = min(u + (1 << w), N)
            wk[R_PLO, l] = Pm[lo_c]
            wk[R_PHI, l] = Pm[hi_c]
            lb = wk[R_LB, l]
            wk[R_VLO, l] = lbuf[lb + min(lo_c, nm)]
            wk[R_VHI, l] = lbuf[lb + min(hi_c, nm)]
            if NL2:
                lb2 = wk[R_LB2, l]
                wk[R_WLO, l] = l2buf[lb2 + min(lo_c, nm)]
                wk[R_WHI, l] = l2buf[lb2 + min(hi_c, nm)]
            qb = wk[R_QB, l]
            wk[R_CLO, l] = _ci(QC, SPC, SPN, l, qb, min(lo_c, nm), CIW)
            wk[R_CHI, l] = _ci(QC, SPC, SPN, l, qb, min(hi_c, nm), CIW)
            if KW:
                rN = wk[R_R, l] * N
                wk[R_KLO, l] = _rk(KBg, nKB, KMd, nKM, KSm, nKS, rN, min(lo_c, nm), KW)
                wk[R_KHI, l] = _rk(KBg, nKB, KMd, nKM, KSm, nKS, rN, min(hi_c, nm), KW)
            if KB:
                wk[R_BLO, l] = _bt(BT, l, min(lo_c, nm), KB)
                wk[R_BHI, l] = _bt(BT, l, min(hi_c, nm), KB)
    j = 0
    sj_row = 10 + NREF
    o2 = 18 + NREF + NX + NJX + 2 + (3 if KW else 0) + (3 if KB else 0)
    ork = 18 + NREF + NX + NJX + 2
    obr = ork + (3 if KW else 0)
    while na:
        for i in nb.prange(na):
            l = a[i]
            acta[i] = l
            w = wk[R_W, l]
            sh = w - 1 - j
            n1 = 0
            nok = 0
            s0 = 0
            s1_ = 0
            s2_ = 0
            sj = 0
            sx = 0
            wj = w * MW + j
            w3 = wj * 3
            for d in range(nDd):
                ok = okA[d, l]
                bkk = Dd[d, l] >> sh & 1
                st = 0
                if ok:
                    nok += 1
                    st = 1 + bkk
                    if bkk == 1:
                        n1 += 1
                if d < 5:
                    idx[1 + d, i] = w3 + st
                if d == 0:
                    s0 = st
                elif d == 1:
                    s1_ = st
                elif d == 2:
                    s2_ = st
                if d == sj_row:
                    sj = st
                if d >= 10 and d < 10 + NREF:
                    idx[15 + d - 10, i] = w3 + st
                if d == 11 + NREF:
                    sx = st
                if d == 12 + NREF:
                    idx[21 + NREF, i] = w3 + st
                if d >= IJ2:
                    idx[18 + NREF + NX + d - IJ2, i] = st
            n0 = min(nok - n1, 5)
            n1 = min(n1, 5)
            nn_ = n1 * 6 + n0
            u = wk[R_U, l]
            nm = wk[R_NMAX, l]
            mi_c = min(u + (1 << sh), N)
            pmi = Pm[mi_c]
            plo = wk[R_PLO, l]
            phi = wk[R_PHI, l]
            mt = phi - plo
            pp = 4096 * (phi - pmi) // max(mt, 1)
            pp = 1 if pp < 1 else 4095 if pp > 4095 else pp
            pq = STRETCH[pp] + 2047 >> 7
            vmi = lbuf[wk[R_LB, l] + min(mi_c, nm)]
            sl, sl2 = _pfin(wk[R_VLO, l], vmi, wk[R_VHI, l], wk[R_DL, l], F, NLEV)
            ql = sl + 2048 >> 6
            idx[0, i] = wj
            idx[6, i] = j * 27 + (s0 * 3 + s1_) * 3 + s2_
            idx[7, i] = j * 36 + nn_
            idx[8, i] = wj * 36 + nn_
            idx[9, i] = pq * MW + j
            idx[10, i] = pq * 36 + nn_
            idx[11, i] = pq * 3 + s0
            idx[12, i] = w3 + sj
            idx[13, i] = j * 27 + (sj * 3 + s0) * 3 + s1_
            idx[14, i] = pq * 3 + sj
            idx[15 + NREF, i] = ql * MW + j
            idx[16 + NREF, i] = ql * 36 + nn_
            idx[17 + NREF, i] = ql * 3 + s0
            idx[18 + NREF, i] = w3 + sx
            idx[19 + NREF, i] = j * 27 + (sx * 3 + s0) * 3 + s1_
            idx[20 + NREF, i] = pq * 3 + sx
            for q_ in range(NJX):
                idx[18 + NREF + NX + q_, i] = (idx[18 + NREF + NX + q_, i] * 3 + sj) * MW * MW + wj
            cmi = _ci(QC, SPC, SPN, l, wk[R_QB, l], min(mi_c, nm), CIW)
            _, sk2 = _pfin(wk[R_CLO, l], cmi, wk[R_CHI, l], wk[R_DLC, l], F, NLEV)
            qk_ = sk2 + 2048 >> 6
            idx[18 + NREF + NX + NJX, i] = qk_ * MW + j
            idx[19 + NREF + NX + NJX, i] = qk_ * 3 + s0
            if KW:
                kmi = _rk(KBg, nKB, KMd, nKM, KSm, nKS, wk[R_R, l] * N, min(mi_c, nm), KW)
                _, sr2 = _pfin(wk[R_KLO, l], kmi, wk[R_KHI, l], wk[R_DLK, l], F, NLEV)
                qr_ = sr2 + 2048 >> 6
                idx[ork, i] = qr_ * MW + j
                idx[ork + 1, i] = qr_ * 3 + s0
                idx[ork + 2, i] = qr_ * 64 + ql
                wk[R_KMI, l] = kmi
            if KB:
                bmi = _bt(BT, l, min(mi_c, nm), KB)
                _, sb2 = _pfin(wk[R_BLO, l], bmi, wk[R_BHI, l], wk[R_DLB, l], F, NLEV)
                qb_ = sb2 + 2048 >> 6
                idx[obr, i] = qb_ * MW + j
                idx[obr + 1, i] = qb_ * 3 + s0
                idx[obr + 2, i] = qb_ * 64 + ql
                wk[R_BMI, l] = bmi
            xd[0, i] = sl
            xd[1, i] = sl2
            if NL2:
                wmi = l2buf[wk[R_LB2, l] + min(mi_c, nm)]
                tl, tl2 = _pfin(wk[R_WLO, l], wmi, wk[R_WHI, l], wk[R_DL2, l], F, NLEV)
                q2 = tl + 2048 >> 6
                idx[o2, i] = q2 * MW + j
                idx[o2 + 1, i] = q2 * 36 + nn_
                idx[o2 + 2, i] = q2 * 3 + s0
                xd[2, i] = tl
                xd[3, i] = tl2
                wk[R_G, l] = wmi
            for z in range(nxr):
                idx[z, i] += offr[z]
            mrow[i] = nn_
            arow[i] = (sj * 3 + s0) * 3 + s1_
            wk[R_PE, l] = pmi
            wk[R_FR, l] = vmi
            wk[R_FST, l] = cmi
            if enc:
                y[i] = wk[R_RAWT, l] >> sh & 1
        mxp_predict(na, nxr, ndr, rQ, rW, rAP, idx, xd, mrow, arow, x, q, pm, ab, p, SQUASH, SQST)
        if nnr:
            w_fill(na, acta, p, HR, HRP, contR, SHR)
            nn_pred(na, acta, x, nxi, contR, p, STRETCH, min(j, 31), wk[R_GS], SQUASH, NETR, C3G)
        nab = ac_bits(enc, na, acta, p, y, X1, X2, X, abuf, ast, aln, aptr, ol, ob, nab)
        if nnr:
            nn_learn(na, y, NETR, nnlr)
            w_upd(na, acta, y, x, HR, HRP, SHR)
        mxp_update(na, nxr, rQ, rW, rAP, rAN, idx, x, q, pm, ab, mrow, y, rG, rcW, rcA, rsA, rlim, STA, rlr, rmean, ISQ, ran0, ralim, err)
        j += 1
        for i in nb.prange(na):
            l = a[i]
            w = wk[R_W, l]
            sh = w - 1 - j + 1
            yy = y[i]
            wk[R_RAW, l] |= yy << sh
            for d in range(nDd):
                if okA[d, l] and Dd[d, l] >> sh & 1 != yy:
                    okA[d, l] = False
            wk[R_U, l] += yy << sh
            if yy == 1:
                wk[R_PLO, l] = wk[R_PE, l]
                wk[R_VLO, l] = wk[R_FR, l]
                wk[R_CLO, l] = wk[R_FST, l]
                wk[R_KLO, l] = wk[R_KMI, l]
                wk[R_BLO, l] = wk[R_BMI, l]
                if NL2:
                    wk[R_WLO, l] = wk[R_G, l]
            else:
                wk[R_PHI, l] = wk[R_PE, l]
                wk[R_VHI, l] = wk[R_FR, l]
                wk[R_CHI, l] = wk[R_FST, l]
                wk[R_KHI, l] = wk[R_KMI, l]
                wk[R_BHI, l] = wk[R_BMI, l]
                if NL2:
                    wk[R_WHI, l] = wk[R_G, l]
        nk = 0
        for i in range(na):
            l = a[i]
            if wk[R_W, l] > j:
                a[nk] = l
                nk += 1
        na = nk
    return nab

@nb.njit(cache=True, nogil=True, parallel=True)
def gpost(t, m_, T, N, E, wk, Dd, NREF, Z, SUCC, NNEG, TWMAP, rowstart, deg, cr, cr_ptr, SC, PTR, HI2, rst, jst, jh, xst, h1, h2, kk, kn, tmpv, BT, KB, gq, G):
    ND_ = SC.shape[0]
    S2 = 65
    for l in range(m_):
        g = wk[R_HEAD, l] << wk[R_W, l] | wk[R_RAW, l]
        wk[R_G, l] = g
        pe = wk[R_CP, l] + g
        wk[R_PE, l] = pe
        Z[l * T + t] = pe
        if KB:
            ty = gq[pe]
            if ty < G:
                BTT = BT[0]
                BTM = BT[1]
                BTN = BT[2]
                n = BTN[l]
                f = -1
                for i in range(n):
                    if BTT[l, i] == ty:
                        f = i
                        break
                if f >= 0:
                    BTM[l, f] += 1
                elif n < BTT.shape[1]:
                    BTT[l, n] = ty
                    BTM[l, n] = 1
                    BTN[l] = n + 1
    for l in range(m_):
        c = wk[R_CP, l]
        if c >= 0:
            SUCC[c] = wk[R_PE, l]
    for ii in nb.prange(cr_ptr[t], cr_ptr[t + 1]):
        rc = cr[ii]
        a0 = rowstart[rc]
        n = deg[rc]
        nneg = 0
        tv = np.empty(n, np.int64)
        for e in range(n):
            v = TWMAP[Z[a0 + e]]
            if v < 0:
                v = -1
                nneg += 1
            tv[e] = v
        tv.sort()
        for e in range(n):
            Z[E + a0 + e] = tv[e]
        NNEG[rc] = nneg
    for l in nb.prange(m_):
        k = wk[R_K, l]
        g = wk[R_G, l]
        pe = wk[R_PE, l]
        h2[l] = h1[l] if k >= 1 else S2
        h1[l] = wk[R_GS, l]
        kk[l] = k
        jrow = wk[R_JROW, l]
        hasj = wk[R_HASJ, l]
        jst[l] = 0 if not jrow else 1 if hasj and wk[R_DJ, l] == g else 2
        jh[l] = wk[R_JHV, l] + (1 if jrow and hasj and (wk[R_DJ, l] == g) else 0)
        rst[l] = 0 if not wk[R_OKR, l] else 1 if wk[R_HASR, l] and wk[R_DR, l] == g else 2
        xst[l] = 0 if not wk[R_HASX, l] else 1 if wk[R_DX, l] == g else 2
        kn[l] = pe * N + wk[R_R, l]
        ig = _ilog2(g)
        for di in range(ND_):
            p_ = PTR[di, l]
            h_ = HI2[di, l]
            nc = Z[min(p_, E - 1)] if p_ < h_ else -1
            if nc == pe:
                SC[di, l] += 1 + ig
            if nc >= 0 and nc <= pe:
                p_ += 1
                if not (p_ >= h_ or Z[min(p_, E - 1)] > pe):
                    p_ = _bs(Z, p_ + 1, h_, pe)
                PTR[di, l] = p_

@nb.njit(cache=True, nogil=True)
def dyn_fill(v, UT, acc, slo, shi, off, gq, TAB, row, kr, K78, OFF78):
    n = UT.shape[1]
    for c in range(n):
        acc[c] = 0
    for j in range(UT.shape[0]):
        vj = v[j]
        for c in range(n):
            acc[c] += vj * UT[j, c]
    s = 0
    row[0] = 0
    if kr < 0:
        for c in range(n):
            x = acc[c]
            x = slo if x < slo else shi if x > shi else x
            s += TAB[x + off[gq[c]]]
            row[c + 1] = s
    else:
        o78 = OFF78[kr]
        for c in range(n):
            x = acc[c]
            x = slo if x < slo else shi if x > shi else x
            s += TAB[x + off[gq[c]] + o78[K78[c]]]
            row[c + 1] = s

@nb.njit(cache=True, nogil=True)
def dyn_off(cnt, npv, ncol, colcov, NI, slo, off):
    nbin = 0
    if npv != 0:
        b = 0
        v = npv
        while v > 0:
            v >>= 1
            b += 1
        nbin = min(4, b)
    for g in range(len(cnt)):
        if colcov[g]:
            num = 4 * np.int64(cnt[g]) + 1
            den = 4 * npv * ncol[g] + 2
            x = den * den // (num * num)
            e = -1
            while x > 0:
                x >>= 1
                e += 1
            q = 0 if e < 0 else 31 if e > 31 else e
            off[g] = (1 + 32 * nbin + q) * NI - slo
        else:
            off[g] = -slo

@nb.njit(cache=True, nogil=True, parallel=True)
def dyn_batch(rws, sls, okA, slA, gq, G, CNT, NPREV, nszg, covg, NI, slo, shi, Vai, UT, Abuf, TAB, b2, OFFB, ACCB, KR, K78, OFF78):
    n = UT.shape[1]
    for i in nb.prange(len(rws)):
        r = rws[i]
        a = gq[r]
        off = OFFB[i]
        if a < G:
            dyn_off(CNT[a], NPREV[a], nszg, covg, NI, slo, off)
        else:
            for g in range(len(off)):
                off[g] = -slo
        row = b2[sls[i]]
        if okA[i]:
            acc = Abuf[slA[i]]
        else:
            acc = ACCB[i]
            v = Vai[r]
            for c in range(n):
                acc[c] = 0
            for j in range(UT.shape[0]):
                vj = v[j]
                for c in range(n):
                    acc[c] += vj * UT[j, c]
            for c in range(n):
                x = acc[c]
                acc[c] = slo if x < slo else shi if x > shi else x
        s = 0
        row[0] = 0
        kr = KR[r]
        if kr < 0:
            for c in range(n):
                s += TAB[acc[c] + off[gq[c]]]
                row[c + 1] = s
        else:
            o78 = OFF78[kr]
            for c in range(n):
                s += TAB[acc[c] + off[gq[c]] + o78[K78[c]]]
                row[c + 1] = s

@nb.njit(cache=True, nogil=True, parallel=True)
def dyn_stageA_blk(rws, slA, Vai, UT, Abuf, slo, shi):
    n = UT.shape[1]
    for i in nb.prange(len(rws)):
        acc = Abuf[slA[i]]
        v = Vai[rws[i]]
        for c in range(n):
            acc[c] = 0
        for j in range(UT.shape[0]):
            vj = v[j]
            for c in range(n):
                acc[c] += vj * UT[j, c]
        for c in range(n):
            x = acc[c]
            acc[c] = slo if x < slo else shi if x > shi else x
