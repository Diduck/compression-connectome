import numba as nb
import numpy as np
from fastgap import _ilog2, mxp_predict, mxp_update, ac_bits
from nnet import nn_pred, nn_learn
from hist100 import w_fill, w_upd
from lm import lm_fill_at, lm_upd
ND = 8
NIQ = 12
NRQ = 16

@nb.njit(cache=True, nogil=True)
def _rq(s, k):
    if k <= 0:
        return 0
    k3 = k * k * k
    v = s + k
    q = _ilog2(v * v * v // k3)
    return min(q, NRQ - 2) + 1

@nb.njit(cache=True, nogil=True)
def _hlog(x):
    x = max(x, 1)
    b = _ilog2(x)
    return 2 * b + (x >> b - 1 & 1 if b > 0 else 0)

@nb.njit(cache=True, nogil=True)
def _rqv(S, Cn):
    if Cn <= 0:
        return 0
    m8 = 8 * S // max(Cn, 1)
    v = _hlog(max(m8, 1)) - 5
    return 1 if v < 1 else 15 if v > 15 else v

@nb.njit(cache=True, nogil=True)
def _fq(fz, S, Nn):
    if fz:
        if Nn <= 0:
            return 0
        v = S // max(Nn, 1) + 1024 >> 7
        return 1 + (0 if v < 0 else 15 if v > 15 else v)
    return _rqv(S, Nn)

@nb.njit(cache=True, nogil=True)
def _lg8(x, MT):
    x = max(x, 1)
    e = _ilog2(x)
    m = x >> e - 8 if e >= 8 else x << 8 - e
    return 256 * e + MT[m - 256]

@nb.njit(cache=True, nogil=True)
def _clip(v, a, b):
    return a if v < a else b if v > b else v

@nb.njit(cache=True, nogil=True, parallel=True)
def wstep(t, m_, T, E, enc, flou, fz, d78, P, sgP, nbP, S, Xs, fe, h1, h2, o2, lmu, lrr, TI, ST, MXQT, KQT, MT, TAB, A1, c1, A2, c2, A3, c3, SH, TANH, SQ, STR, bmu, br, nxt, cbits, root, nn, hashed, hsz, off, Q, W, AP, AN, G, cW, cA, sA, lim, lr, mean, an0, alim, AP2, AN2, cA2, sA2, SQUASH, SQST, STA, ISQ, X1, X2, X, abuf, ast, aln, aptr, ol, ob, idx, xd, x, q, pm, ab, p, y, err, mrow, arow, lanes, ab2, out, ur, dv, nnon, nxw, contW, NETW, nnlr, C3W, HW, HWP, HWS, WMD, WMP, WLRS, WLC0):
    iqP, rcP, ldP, lgP, lgnP, cnP, twP, tmP, colP, rowP, pid64, pid256, kRC, kCR, c_p2, c_si, c_so, c_rp, p2nP, p2rP, lqP, lq4P, pq2P, regP, kfP, reP, rmP, ldrP, ldcP, rgP, aP, aQ, ajP, bP, bQ, bjP, WT, dP = P
    Wv, CS, CC, PS64, PC64, PS256, PC256, RCS, RCC, CRS, CRC, RS, RC, FZS, FZN, FZ2, TZS, TZN, AS, AN_, BS, BN, ssum, kk, w1s, w2s, pws, pws2 = S
    nmod = Xs.shape[0]
    T0 = TAB.shape[0]
    T1 = TAB.shape[1]
    for l in nb.prange(m_):
        sgt = sgP[t, l]
        kv = 0 if sgt else kk[l] + 1
        sm = 0 if sgt else ssum[l]
        W1 = 0 if sgt else w1s[l]
        W2 = 0 if sgt or kv < 2 else w2s[l]
        mx = 0
        nz = 0
        sv = 0
        for d in range(ND):
            v = Wv[nbP[t, d, l]]
            fe[l, 0, d] = v
            if v > mx:
                mx = v
            if v > 0:
                nz += 1
            sv += v
        v0 = fe[l, 0, 0]
        mx = fe[l, 0, 0]
        for d in range(1, ND):
            if fe[l, 0, d] > mx:
                mx = fe[l, 0, d]
        cn = cnP[t, l]
        RQ = _rq(sm, kv)
        IQ = iqP[t, l]
        REC = rcP[t, l]
        LD = ldP[t, l]
        LGt = lgP[t, l]
        LGNt = lgnP[t, l]
        MXQ = MXQT[mx]
        V1 = min(v0, 15)
        KQ = KQT[kv]
        RI = (RQ * NIQ + IQ) * 2 + REC
        WC = (RI * 6 + MXQ) * (ND + 1) + min(cn, ND)
        colj = colP[t, l]
        ccj = CC[colj]
        CQ = min(_rq(CS[colj], ccj), 15) + 1 if ccj > 0 else 0
        M9 = MXQ * 9 + cn
        Xs[0, l] = 0
        Xs[1, l] = WC
        Xs[2, l] = RI
        Xs[3, l] = (MXQ * 9 + cn) * 2 + REC
        Xs[4, l] = W1 * 12 + IQ
        Xs[5, l] = W1 * 16 + W2
        Xs[6, l] = V1 * 16 + RQ
        Xs[7, l] = (W1 * 6 + MXQ) * 2 + REC
        Xs[8, l] = LD * 16 + RQ
        Xs[9, l] = V1 * 54 + M9
        Xs[10, l] = WC * 16 + W1
        Xs[11, l] = LGt * 16 + W1
        Xs[12, l] = (LD * 12 + IQ) * 2 + REC
        Xs[13, l] = KQ * 14 + LD
        Xs[14, l] = LGt * 16 + RQ
        Xs[15, l] = (LGt * 19 + LGNt) * 2 + REC
        Xs[16, l] = LGt * 54 + M9
        Xs[17, l] = CQ
        Xs[18, l] = CQ * 16 + RQ
        Xs[19, l] = CQ * 16 + W1
        Xs[20, l] = (CQ * 12 + IQ) * 2 + REC
        Xs[21, l] = CQ * 54 + M9
        te = twP[t, l]
        tdec = tmP[t, l] < t
        JW = 0 if te < 0 else 2 + min(Wv[te] - 1, 14) if tdec else 1
        jsw = 0 if te < 0 else 2 if tdec else 1
        Xs[22, l] = JW
        Xs[23, l] = JW * 16 + RQ
        Xs[24, l] = JW * 16 + V1
        Xs[25, l] = (JW * 12 + IQ) * 2 + REC
        Xs[26, l] = JW * 54 + M9
        rr = rowP[t, l]
        o = 27
        pi = pid64[t, l]
        PQ = _rqv(PS64[pi], PC64[pi])
        Xs[o, l] = pi
        Xs[o + 1, l] = PQ
        Xs[o + 2, l] = PQ * 16 + RQ
        Xs[o + 3, l] = PQ * 17 + CQ
        Xs[o + 4, l] = PQ * 16 + W1
        Xs[o + 5, l] = PQ * 17 + JW
        o += 6
        pj = pid256[t, l]
        PQ2 = _rqv(PS256[pj], PC256[pj])
        Xs[o, l] = pj
        Xs[o + 1, l] = PQ2
        Xs[o + 2, l] = PQ2 * 16 + RQ
        Xs[o + 3, l] = PQ2 * 17 + CQ
        o += 4
        ka = kRC[t, l]
        kb = kCR[t, l]
        RCQ = _rqv(RCS[ka], RCC[ka])
        CRQ = _rqv(CRS[kb], CRC[kb])
        Xs[o, l] = RCQ
        Xs[o + 1, l] = RCQ * 16 + RQ
        Xs[o + 2, l] = RCQ * 17 + CQ
        Xs[o + 3, l] = CRQ * 16 + RQ
        Xs[o + 4, l] = RCQ * 17 + CRQ
        o += 5
        for f in range(4):
            qv = c_p2[t, l] if f == 0 else c_si[t, l] if f == 1 else c_so[t, l] if f == 2 else c_rp[t, l]
            Xs[o, l] = qv * 14 + LD
            Xs[o + 1, l] = qv * 16 + RQ
            Xs[o + 2, l] = qv * 12 + IQ
            o += 3
        qn = p2nP[t, l]
        qr = p2rP[t, l]
        Xs[o, l] = qn * 14 + LD
        Xs[o + 1, l] = qn * 16 + RQ
        Xs[o + 2, l] = qn * 17 + CQ
        Xs[o + 3, l] = qn * 12 + IQ
        o += 4
        Xs[o, l] = qr * 17 + CQ
        Xs[o + 1, l] = qr * 17 + JW
        Xs[o + 2, l] = qr * 16 + W1
        Xs[o + 3, l] = qr * 24 + qn
        o += 4
        NOUT = _rqv(CS[rr], CC[rr])
        NIN = _rqv(RS[colj], RC[colj])
        MR = _rqv(CS[rr] + RS[rr], CC[rr] + RC[rr])
        MC = _rqv(CS[colj] + RS[colj], CC[colj] + RC[colj])
        Xs[o, l] = NOUT * 16 + RQ
        Xs[o + 1, l] = NIN * 17 + CQ
        Xs[o + 2, l] = NOUT * 17 + NIN
        Xs[o + 3, l] = MR * 17 + MC
        o += 4
        l2 = lqP[t, l]
        Xs[o, l] = l2
        Xs[o + 1, l] = l2 * 16 + RQ
        Xs[o + 2, l] = l2 * 17 + CQ
        Xs[o + 3, l] = l2 * 14 + LD
        o += 4
        l4 = lq4P[t, l]
        Xs[o, l] = l4
        Xs[o + 1, l] = l4 * 16 + RQ
        Xs[o + 2, l] = l2 * 17 + JW
        Xs[o + 3, l] = l2 * 16 + W1
        Xs[o + 4, l] = l2 * 24 + pq2P[t, l]
        Xs[o + 5, l] = (l2 * 12 + IQ) * 2 + REC
        Xs[o + 6, l] = (l2 * 6 + MXQ) * 9 + cn
        o += 7
        qg = regP[t, l]
        Xs[o, l] = qg
        Xs[o + 1, l] = qg * 16 + RQ
        Xs[o + 2, l] = qg * 17 + CQ
        Xs[o + 3, l] = qg * 17 + JW
        Xs[o + 4, l] = qg * 16 + W1
        Xs[o + 5, l] = qg * 14 + LD
        o += 6
        kfx = kfP[t, l]
        nfv = FZN[kfx]
        ncv = TZN[colj]
        zfs = (FZS[kfx] // max(nfv, 1) if nfv > 0 else 0) * min(_lg8(nfv + 1, MT), 1536) // 1536
        zcs = (TZS[colj] // max(ncv, 1) if ncv > 0 else 0) * min(_lg8(ncv + 1, MT), 2048) >> 11
        TQ = 1 + _clip(zfs + 1024 >> 7, 0, 15) if nfv > 0 else 0
        TCq = 1 + _clip(zcs + 1024 >> 7, 0, 15) if ncv > 0 else 0
        mz_ = FZS[kfx] // max(nfv, 1)
        vz_ = max(FZ2[kfx] // max(nfv, 1) - mz_ * mz_, 0)
        DQ = 1 + min(_ilog2(vz_ + 1) >> 1, 15) if nfv > 1 else 0
        Xs[o, l] = TQ * 16 + RQ
        Xs[o + 1, l] = TQ * 17 + CQ
        Xs[o + 2, l] = TQ * 17 + TCq
        Xs[o + 3, l] = TQ * 17 + JW
        Xs[o + 4, l] = DQ * 17 + TQ
        Xs[o + 5, l] = DQ * 17 + JW
        o += 6
        if flou:
            ia = aQ[t, l]
            ja = ajP[t, l]
            ib = bQ[t, l]
            jb = bjP[t, l]
            sA_ = AS[ia]
            nA_ = AN_[ia]
            sAj = AS[ja]
            nAj = AN_[ja]
            sB_ = BS[ib]
            nB_ = BN[ib]
            sBj = BS[jb]
            nBj = BN[jb]
            QA = _fq(fz, sA_, nA_)
            QAj = _fq(fz, sAj, nAj)
            QB = _fq(fz, sB_, nB_)
            QBj = _fq(fz, sBj, nBj)
            QF = _fq(fz, sA_ + sAj + sB_ + sBj, nA_ + nAj + nB_ + nBj)
            Xs[o, l] = QA * 16 + RQ
            Xs[o + 1, l] = QA * 17 + JW
            Xs[o + 2, l] = QB * 17 + CQ
            Xs[o + 3, l] = QB * 17 + JW
            Xs[o + 4, l] = QA * 17 + QB
            Xs[o + 5, l] = QAj * 17 + QA
            Xs[o + 6, l] = QBj * 17 + QB
            Xs[o + 7, l] = QF * 17 + JW
            Xs[o + 8, l] = QF * 16 + W1
            o += 9
        o78 = o
        DC = dP[t, l] if d78 else 0
        FC = DC // 7
        DC = DC % 7
        if d78 & 1:
            Xs[o, l] = DC * 17 + JW
            Xs[o + 1, l] = DC * 17 + CQ
            Xs[o + 2, l] = DC * 16 + RQ
            Xs[o + 3, l] = DC * 16 + W1
            o += 5
            if d78 & 8:
                Xs[o, l] = DC * 17 + TQ
                Xs[o + 1, l] = DC * 17 + PQ
                Xs[o + 2, l] = DC * 64 + l2
                o += 3
        o8 = o
        if d78 & 16:
            Xs[o, l] = FC * 17 + JW
            Xs[o + 1, l] = FC * 17 + CQ
            Xs[o + 2, l] = FC * 16 + RQ
            Xs[o + 3, l] = FC * 16 + W1
            Xs[o + 4, l] = FC * 7 + DC
            o += 6
        tk = te >= 0 and tdec
        rx_ = reP[t, l]
        rkn = rx_ >= 0 and rmP[t, l] < t
        pw = 0 if sgt else pws[l]
        pw2 = 0 if sgt or kv < 2 else pws2[l]
        Jv = Wv[te] if tk else Wv[E]
        Rv = Wv[rx_] if rkn else Wv[E]
        ik = kv > 0
        ic = ccj > 0
        CSc = CS[colj]
        f = fe[l, 1]
        f[0] = 256
        f[1] = rgP[t, l] >> 4
        f[2] = _lg8(sm, MT) - _lg8(kv, MT) if ik else 0
        f[3] = 256 * ik
        f[4] = _lg8(kv + 1, MT)
        f[5] = _lg8(pw, MT) if ik else 0
        f[6] = _lg8(CSc, MT) - _lg8(ccj, MT) if ic else 0
        f[7] = 256 * ic
        f[8] = _lg8(ccj + 1, MT)
        f[9] = _lg8(Jv, MT) if tk else 0
        f[10] = 256 * tk
        f[11] = 256 * (te >= 0)
        f[12] = _lg8(mx, MT) if nz > 0 else 0
        f[13] = _lg8(sv, MT) - _lg8(nz, MT) if nz > 0 else 0
        f[14] = 256 * (nz > 0)
        f[15] = _lg8(nz + 1, MT)
        f[16] = f[9] * f[2] >> 8
        f[17] = _lg8(v0, MT) if v0 > 0 else 0
        f[18] = 256 * (v0 > 0)
        f[19] = _lg8(pw2, MT) if pw2 > 0 else 0
        f[20] = ldrP[t, l]
        f[21] = ldcP[t, l]
        f[22] = _lg8(Rv, MT) if rkn else 0
        f[23] = 256 * rkn
        f[24] = 256 * (rx_ >= 0)
        n1, dd = A1.shape
        n2 = A2.shape[0]
        for a_ in range(n1):
            s_ = c1[a_]
            for i in range(dd):
                s_ += A1[a_, i] * f[1 + i]
            h1[l, a_] = TANH[_clip(s_ >> SH, -2047, 2047) + 2047]
        for a_ in range(n2):
            s_ = c2[a_]
            for i in range(n1):
                s_ += A2[a_, i] * h1[l, i]
            h2[l, a_] = TANH[_clip(s_ >> SH, -2047, 2047) + 2047]
        for a_ in range(2):
            s_ = c3[a_]
            for i in range(n2):
                s_ += A3[a_, i] * h2[l, i]
            o2[l, a_] = s_ >> SH
        mu_ = o2[l, 0]
        r_ = o2[l, 1]
        if d78 & 1:
            Xs[o78 + 4, l] = DC * 16 + _clip(mu_ + 1024 >> 4, 0, T0 - 1) // 12
        if d78 & 16:
            Xs[o8 + 5, l] = FC * 16 + _clip(mu_ + 1024 >> 4, 0, T0 - 1) // 12
        TI[0, l] = _clip(mu_ + 1024 >> 4, 0, T0 - 1) * T1 + _clip(r_ + 1024 >> 6, 0, T1 - 1)
        zf_ = zfs
        zc_ = zcs
        hc_ = 256 * (ncv > 0)
        fm = bmu[0] * zf_ + bmu[1] * zc_ >> 12
        fr = br[0] * 256 + br[1] * hc_ + br[2] * abs(zc_) + br[4] * abs(zf_) >> 12
        TI[1, l] = _clip(mu_ + fm + 1024 >> 4, 0, T0 - 1) * T1 + _clip(r_ + fr + 1024 >> 6, 0, T1 - 1)
        ST[0, l] = 0
        ST[1, l] = 1 << 30
        ST[2, l] = root
        ST[3, l] = (cn * 3 + jsw) * nn
        ST[4, l] = W1 * nn
        ST[5, l] = 0
        ST[6, l] = kfx
        ST[7, l] = colj
        ST[8, l] = sm
        ST[9, l] = kv
        ST[10, l] = W1
        ST[11, l] = pi
        ST[12, l] = pj
        ST[13, l] = ka
        ST[14, l] = kb
        ST[15, l] = rr
        lanes[l] = l
    na = m_
    dep = 0
    nab = 0
    TABf = TAB.ravel()
    while na:
        for i in nb.prange(na):
            l = lanes[i]
            node = ST[2, l]
            for j in range(nmod):
                raw = Xs[j, l] * nn + node
                if hashed[j]:
                    raw = raw * 2654435761 % hsz[j]
                idx[j, i] = raw + off[j]
            sn = TABf[TI[1, l] * nn + node]
            xd[0, i] = sn
            mrow[i] = ST[3, l] + node
            arow[i] = ST[4, l] + node
            if enc:
                y[i] = cbits[WT[t, l], dep]
        mxp_predict(na, nmod, 1, Q, W, AP, idx, xd, mrow, arow, x, q, pm, ab, p, SQUASH, SQST)
        for i in nb.prange(na):
            l = lanes[i]
            sn = xd[0, i]
            pv = p[i]
            sv = STR[pv] + 2047
            lo = sv >> 7
            wt = sv & 127
            dv7 = dP[t, l]
            M7 = 56 if d78 & 64 else 7
            d7 = dv7 % 7 * 8 + dv7 // 7 if d78 & 64 else dv7 % 7
            b = (((sn + 2048 >> 6) * M7 + d7 if d78 & 4 else sn + 2048 >> 6) * nn + ST[2, l]) * 33 + lo
            pa = AP2[b] * (128 - wt) + AP2[b + 1] * wt >> 11
            if wt >= 64:
                b += 1
            ab2[i] = b
            p[i] = _clip(pv + pa >> 1, 1, 4095)
        if nnon:
            w_fill(na, lanes, p, HW, HWP, contW, HWS)
            lm_fill_at(na, lanes, p, x, WMD, WMP, contW, STR, SQUASH, WLC0)
            nn_pred(na, lanes, x, nxw, contW, p, STR, dep, ST[2], SQUASH, NETW, C3W)
        nab = ac_bits(enc, na, lanes, p, y, X1, X2, X, abuf, ast, aln, aptr, ol, ob, nab)
        if nnon:
            nn_learn(na, y, NETW, nnlr)
            w_upd(na, lanes, y, x, HW, HWP, HWS)
            lm_upd(na, lanes, y, x, WMD, WMP, WLRS)
        mxp_update(na, nmod, Q, W, AP, AN, idx, x, q, pm, ab, mrow, y, G, cW, cA, sA, lim, STA, lr, mean, ISQ, an0, alim, err)
        for i in range(na):
            b = ab2[i]
            cA2[b] += 1
            sA2[b] += y[i]
        for i in range(na):
            b = ab2[i]
            c = cA2[b]
            if c > 0:
                s_ = sA2[b]
                an = AN2[b]
                n = an + an0
                pr = AP2[b]
                pa = (pr * n + 65536 * s_) // (n + c)
                AP2[b] = _clip(pa, 16, 65520)
                an += c
                AN2[b] = min(an, alim)
                cA2[b] = 0
                sA2[b] = 0
        nk = 0
        for i in range(na):
            l = lanes[i]
            node = ST[2, l]
            yy = y[i]
            p1 = SQ[_clip(TABf[TI[0, l] * nn + node], -2047, 2047) + 2047]
            ms_ = ST[1, l]
            if yy == 1:
                ST[0, l] += ms_ * (4096 - p1) >> 12
                ST[1, l] = max(ms_ * p1 >> 12, 1)
            else:
                ST[1, l] = max(ms_ * (4096 - p1) >> 12, 1)
            nx = nxt[node, yy]
            if nx < 0:
                ST[5, l] = -nx - 1
            else:
                ST[2, l] = nx
                lanes[nk] = l
                nk += 1
        na = nk
        dep += 1
    for l in range(m_):
        s = ST[5, l]
        out[t, l] = s
        s1 = s + 1
        zres = STR[_clip(ST[0, l] + (ST[1, l] >> 1) >> 18, 1, 4095)]
        colj = ST[7, l]
        kfx = ST[6, l]
        TZS[colj] += zres
        TZN[colj] += 1
        FZS[kfx] += zres
        FZN[kfx] += 1
        FZ2[kfx] += zres * zres
        if flou:
            vz = zres if fz else s1
            AS[aP[t, l]] += vz
            AN_[aP[t, l]] += 1
            BS[bP[t, l]] += vz
            BN[bP[t, l]] += 1
        Wv[l * T + t] = s1
        CS[colj] += s1
        CC[colj] += 1
        PS64[ST[11, l]] += s1
        PC64[ST[11, l]] += 1
        PS256[ST[12, l]] += s1
        PC256[ST[12, l]] += 1
        RCS[ST[13, l]] += s1
        RCC[ST[13, l]] += 1
        CRS[ST[14, l]] += s1
        CRC[ST[14, l]] += 1
        RS[ST[15, l]] += s1
        RC[ST[15, l]] += 1
        ssum[l] = ST[8, l] + s1
        kk[l] = ST[9, l]
        w2s[l] = ST[10, l]
        w1s[l] = min(s, 14) + 1
        pws2[l] = pws[l]
        pws[l] = s1
    return nab
