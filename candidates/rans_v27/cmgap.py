import os
import sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import cm
import base as C
L = 1024
M32 = 4294967295

class LaneAC:

    def __init__(self, data=None):
        self.encoding = data is None
        self.x1 = np.zeros(L, np.int64)
        self.x2 = np.full(L, M32, np.int64)
        if self.encoding:
            self.ol = []
            self.ob = []
        else:
            self.buf = np.frombuffer(data, np.uint8).astype(np.int64)
            self.buf = np.r_[self.buf, np.zeros(8, np.int64)]
            self.st = np.zeros(1, np.int64)
            self.ln = np.zeros(1, np.int64)
            self.f_ol = np.zeros(1, np.int64)
            self.x = np.zeros(L, np.int64)
            for r_ in range(4):
                self.x = self.x << 8 | self.buf[r_ * L:(r_ + 1) * L]
            self.ptr = np.full(1, 4 * L, np.int64)

    def bit(self, t, act, p, y):
        act = np.ascontiguousarray(act, np.int64)
        p = np.ascontiguousarray(p, np.int64)
        if self.encoding:
            y = np.ascontiguousarray(y, np.int64)
            if not hasattr(self, 'f_ol') or len(self.f_ol) < 4 * len(act):
                self.f_ol = np.empty(4 * max(L, len(act)), np.int64)
                self.f_ob = np.empty(4 * max(L, len(act)), np.int64)
            z = np.zeros(1, np.int64)
            n = FG.ac_bits(True, len(act), act, p, y, self.x1, self.x2, z, z, z, z, z, self.f_ol, self.f_ob, 0)
            if n:
                self.ol.append(self.f_ol[:n].copy())
                self.ob.append(self.f_ob[:n].astype(np.uint8))
        else:
            y = np.empty(len(act), np.int64)
            FG.ac_bits(False, len(act), act, p, y, self.x1, self.x2, self.x, self.buf, self.st, self.ln, self.ptr, self.f_ol, self.f_ol, 0)
        return y

    def finish(self):
        for s in (24, 16, 8, 0):
            self.ol.append(np.arange(L))
            self.ob.append((self.x1 >> s & 255).astype(np.uint8))
        lanes = np.concatenate(self.ol)
        by = np.concatenate(self.ob)
        o = np.argsort(lanes, kind='stable')
        lens = np.bincount(lanes, minlength=L).astype(np.int64)
        st = np.r_[0, np.cumsum(lens)[:-1]]
        srt = by[o]
        nf = len(lanes) - 4 * L
        le = lanes[:nf]
        oe = np.argsort(le, kind='stable')
        rk = np.empty(nf, np.int64)
        st2 = np.r_[0, np.cumsum(np.bincount(le, minlength=L))[:-1]]
        rk[oe] = np.arange(nf) - st2[le[oe]]
        head = srt[(st[None, :] + np.arange(4)[:, None]).ravel()]
        body = srt[st[le] + rk + 4]
        return head.tobytes() + body.tobytes()

def ilog2(x):
    return C._ilog2(np.asarray(x, np.int64))

def hlog(x):
    x = np.maximum(np.asarray(x, np.int64), 1)
    b = ilog2(x)
    return 2 * b + np.where(b > 0, x >> np.maximum(b - 1, 0) & 1, 0)

def bk(d):
    return np.where(d > 0, C.bucket(np.maximum(d, 1), C.MB_G)[0] + 1, 0)
TWIN = True
MODE = 'xor'
TWMAP = None
HEAD_MODELS = ['o0', 'p1', 'p12', 'ld', 'p1ld', 'p12ld', 'egld', 'dqld', 'kld', 'prc1', 'prc12', 'prc1ld', 'prc2', 'prc3', 'prcm', 'prcn', 'prc23', 'prcmeg', 'prcm2', 'prcmm', 'prch', 'psc', 'pscld', 'pscm']
HEAD_MODELS_J = HEAD_MODELS + ['prcj', 'prcjh', 'prcj1']
HSIZE = dict(prcj=65 * 66, prcjh=4 * 65 * 14, prcj1=65 * 65, o0=1, p1=66, p12=66 * 66, ld=14, p1ld=66 * 14, p12ld=66 * 66 * 14, egld=40 * 14, dqld=37 * 14, kld=12 * 14, prc1=65 * 66, prc12=65 * 65, prc1ld=65 * 14, prc2=65 * 66, prc3=65 * 66, prcm=65 * 14, prcn=65 * 65, prc23=65 * 65, prcmeg=65 * 40, prcm2=65 * 14, prcmm=65 * 65, prch=9 * 65, psc=65 * 66, pscld=65 * 14, pscm=65 * 65)
PRM = {'lr': 6, 'mdiv': 'sqrt'}
PRMH = {'lr': 4, 'alim': 1023}
PRMR = {'lr': 4, 'lim': 1023}
MW = 18
K = 5
RECIP = True
HEAD_X = ['prcx', 'prcxh', 'prcxn']
LAT = None
HEAD_LAT = ['lat', 'latld', 'latp1']
HSIZE.update(lat=64, latld=64 * 14, latp1=64 * 66)
LAT2 = None
DYN = None
HEAD_LAT2 = ['rlat', 'rlatld', 'rlatp1']
HSIZE.update(rlat=64, rlatld=64 * 14, rlatp1=64 * 66)
HSIZE.update(prcx=65 * 66, prcxh=4 * 65 * 14, prcxn=12 * 65)
RD0, RD1 = (9, 64)
DNREF = 4
DTHR = 1
REF_MODELS = ['prcr', 'prcrh', 'prcrm'] + [f'prcr{q}{m}' for q in range(2, DNREF + 1) for m in ('', 'm')]
HSIZE.update(prcr=65 * 66, prcrh=4 * 65 * 14, prcrm=65 * 65)
for _q in range(2, DNREF + 1):
    HSIZE[f'prcr{_q}'] = 65 * 66
    HSIZE[f'prcr{_q}m'] = 65 * 65
J65 = set()
JQN, RQN = (21, 11)
HSIZE.update(pjq=JQN * 65 * 4, pjr=RQN * 65 * JQN)
for _q in range(2, 17):
    HSIZE[f'pj{_q}'] = 65 * 65 * 4
P68 = set()
P68N = ['pk', 'pn', 'kt', 'cr', 'pkd', 'ci', 'cid', 'cir']
CIR = 128
CIW = 32
RECIPB = 4
RECIPK = 16384
BURSTK = 256
BURSTM = 16
BURSTCAP = 256

def glo_table():
    s = np.arange(64)
    head, w = C.unbucket(s, C.MB_G)
    return np.r_[head << w, 1 << 40]
N4G = 1
RNET = True
SHR = [3, 6]
LMRS = [12, 14]
NNET = True

def _gfeat(t, m_, T, N, lane_t, pre, rowstart, deg, POST, cont):
    lt = lane_t[:m_]
    e = lt + t
    r = pre[e]
    rs = rowstart[r]
    seg = np.maximum(rs, lt)
    k = e - seg
    rem = rowstart[r + 1] - e

    def col(j):
        return np.where(k >= j, POST[np.maximum(e - j, 0)], -1)
    cp = col(1)
    c = [cp, col(2), col(3), col(4), col(5)]
    gp = [np.where(k >= j, c[j - 1] - c[j] - 1, -1) for j in (1, 2, 3, 4)]
    space = N - cp - 1
    exg = space // np.maximum(rem, 1)
    lg = NN.lg16
    v = np.stack([lg(k), lg(deg[r]), lg(rem), lg(space), lg(exg), lg(gp[0]), lg(gp[1]), lg(gp[2]), lg(gp[3]), 16 * (gp[0] < 0), 16 * (k == 0), 16 * (rs < seg), lg(cp)], 1)
    cont[:m_, :13] = v.astype(np.float32) / np.float32(256)

def gap_pass(N, E, pre, deg, ac, POST_true=None):
    lat = LAT
    lat2 = LAT2
    NL2 = 3 if lat2 is not None else 0
    NREF = DNREF
    RX = RECIP
    XM = HEAD_X if RX else []
    o_cnt = 'cnt' in J65
    NJX = max([int(x[2:]) - 1 for x in J65 if x.startswith('dj')] + [0])
    jmods = (['pjq', 'pjr'] if o_cnt else []) + [f'pj{q}' for q in range(2, NJX + 2)]
    nj = len(jmods)
    assert P68 <= {'ci', 'cir'}, P68
    o_ci = 'ci' in P68
    o_cir = 'cir' in P68
    assert not o_ci or RECIP
    o_rk = RECIPK > 0 and RECIP
    o_bt = BURSTK > 0 and DYN is not None
    models = HEAD_MODELS_J + REF_MODELS + XM + jmods + HEAD_LAT + (['ci', 'cild', 'cil'] if o_ci else []) + (['rk', 'rkld', 'rkl'] if o_rk else []) + (['bt', 'btld', 'btl'] if o_bt else []) + (HEAD_LAT2 if NL2 else [])
    HS = dict(HSIZE, ci=64, cild=64 * 14, cil=64 * 64, rk=64, rkld=64 * 14, rkl=64 * 64, bt=64, btld=64 * 14, btl=64 * 64)
    NNEG = np.zeros(N + 1, np.int64)
    jh = np.zeros(L, np.int64)
    X2 = RX
    NX = (3 if RX else 0) + (1 if X2 else 0)
    nmod = len(models)
    T = -(-E // L)
    rowstart = np.r_[0, np.cumsum(deg)]
    first = np.r_[True, pre[1:] != pre[:-1]]
    Z = np.zeros(2 * E, np.int64)
    POST = Z[:E]
    SUCC = np.full(N + 1, -1, np.int64)
    code = cm.code_bin(6)
    cbits = code['bits']
    GLO = glo_table()
    prmh = dict(PRM)
    prmh['w0'] = 65536 // len(models)
    prmh.update(PRMH)
    mh = cm.Mixer([HS[m] for m in models], 64, 14 * 4, 66, L, prmh, 4 if NL2 else 2)
    NR68 = 2 * o_ci
    NRK = 3 * o_rk + 3 * o_bt
    prmr = dict(PRM)
    prmr['w0'] = 65536 // (18 + NREF + NX + NJX + NR68 + NRK + NL2)
    prmr.update(PRMR)
    rsizes = [MW * MW] + [MW * MW * 3] * K + [MW * 27, MW * 36, MW * MW * 36, 32 * MW, 32 * 36, 32 * 3]
    rsizes += [MW * MW * 3, MW * 27, 32 * 3] + [MW * MW * 3] * NREF + [64 * MW, 64 * 36, 64 * 3]
    if RX:
        rsizes += [MW * MW * 3, MW * 27, 32 * 3] + ([MW * MW * 3] if X2 else [])
        KBg = np.empty(0, np.int64)
        KSm = np.empty(0, np.int64)
        xst = np.full(L, 3, np.int64)
    dvec = np.arange(RD0, RD1 + 1, dtype=np.int64)[:, None]
    ND_ = len(dvec)
    SC = np.zeros((ND_, L), np.int64)
    PTR = np.zeros((ND_, L), np.int64)
    HI2 = np.zeros((ND_, L), np.int64)
    rst = np.zeros(L, np.int64)
    Pm = np.r_[0, np.cumsum(deg + 32)]
    rsizes += [9 * MW * MW] * NJX
    rsizes += [64 * MW, 64 * 3] * o_ci
    rsizes += [64 * MW, 64 * 3, 64 * 64] * o_rk
    rsizes += [64 * MW, 64 * 3, 64 * 64] * o_bt
    rsizes += [64 * MW, 64 * 36, 64 * 3] if NL2 else []
    mr = cm.Mixer(rsizes, 1, 36, 27, L, prmr, 4 if NL2 else 2)
    jst = np.full(L, 3, np.int64)
    rend = rowstart[1:] - 1
    single = (deg > 0) & (rend // T == rowstart[:-1] // T)
    tdone = np.where(single, rend % T, T + 1)
    tdone = np.where(deg == 0, -1, tdone)
    cr = np.flatnonzero(single)
    cr = cr[np.argsort(tdone[cr], kind='stable')]
    cr_t = tdone[cr]
    cr_ptr = np.searchsorted(cr_t, np.arange(T + 1))
    h1 = np.zeros(L, np.int64)
    h2 = np.zeros(L, np.int64)
    kk = np.zeros(L, np.int64)
    enc = POST_true is not None
    nm0 = len(HEAD_MODELS_J) + len(REF_MODELS) + len(XM) + nj
    BKT = bk(np.arange(N + 2))
    EGT = np.minimum(hlog(np.arange(N + 3)), 39)
    ddr = np.arange(-N - 1, N + 1)
    DQT = np.clip(np.sign(ddr) * ilog2(np.abs(ddr) + 1), -18, 18) + 18
    KQT = np.minimum(ilog2(np.arange(int(deg.max()) + 2) + 1), 11)
    LDR = np.minimum(ilog2(deg), 13)
    UBH, UBW = C.unbucket(np.arange(64), C.MB_G)
    ef = np.flatnonzero(first | (np.arange(E) % T == 0))
    tt = ef % T
    o_ = np.lexsort((ef // T, tt))
    ef = ef[o_]
    lat.start(ef // T, pre[ef], np.bincount(tt, minlength=T))
    if NL2:
        lat2.start(ef // T, pre[ef], np.bincount(tt, minlength=T))
    del ef, tt, o_
    if o_ci:
        W68 = N + 1
        CIB = np.zeros((L, W68), np.int64)
        QC = CIB.reshape(-1)
    assert o_ci and RX and X2 and o_cnt and (NX == 4)
    import lat as LT
    KW = RECIPK if o_rk else 0
    KB = BURSTK if o_bt else 0
    if o_bt:
        gq_ = np.ascontiguousarray(DYN.gq, np.int64)
        G_ = int(DYN.G)
        TPOS = np.ascontiguousarray(np.argsort(gq_, kind='stable'), np.int64)
        TOFF = np.ascontiguousarray(np.searchsorted(gq_[TPOS], np.arange(G_ + 2)), np.int64)
    else:
        gq_ = np.zeros(1, np.int64)
        G_ = 0
        TPOS = np.zeros(1, np.int64)
        TOFF = np.zeros(2, np.int64)
    BT = (np.zeros((L, BURSTCAP), np.int64), np.zeros((L, BURSTCAP), np.int64), np.zeros(L, np.int64), TPOS, TOFF, np.array([BURSTM], np.int64))
    POST = Z[:E]

    def i64(a):
        return np.ascontiguousarray(a, np.int64)
    first_ = np.ascontiguousarray(first, np.bool_)
    pre_ = i64(pre)
    rowstart_ = i64(rowstart)
    deg_ = i64(deg)
    TW = i64(TWMAP)
    BKT = i64(BKT)
    EGT = i64(EGT)
    DQT = i64(DQT)
    KQT = i64(KQT)
    LDR = i64(LDR)
    UBH = i64(UBH)
    UBW = i64(UBW)
    GLO = i64(GLO)
    Pm = i64(Pm)
    cbits = i64(cbits)
    dvec_ = i64(dvec.ravel())
    tdone_ = i64(tdone)
    cr_ = i64(cr)
    cr_ptr_ = i64(cr_ptr)
    PT = i64(POST_true) if enc else np.zeros(1, np.int64)
    Fl = i64(lat.F)
    NLEV = LT.NLEV
    CLN = LT.CLN
    hs = _mx_state(mh)
    rs = _mx_state(mr)
    offh = i64(mh.off)
    offr = i64(mr.off)
    ndh = mh.nd
    ndr = mr.nd
    nxr = mr.k
    nDd = 11 + NREF + 2 + NJX
    wk = np.zeros((FG.NWK, L), np.int64)
    Dd = np.zeros((nDd, L), np.int64)
    XB = np.zeros((nm0, L), np.int64)
    okA = np.zeros((nDd, L), np.bool_)
    taken = np.zeros((SC.shape[0], L), np.int64)
    ur = np.zeros(L, np.int64)
    dvu = np.zeros(L, np.int64)
    SPC = np.zeros((L, max(64, N // 16)), np.int32)
    SPN = np.full(L, -1, np.int64)
    import numba as _nb
    _nth0 = _nb.get_num_threads()
    _nb.set_num_threads(max(1, min(int(os.environ.get('V19F_THREADS', '8')), _nb.config.NUMBA_NUM_THREADS)))
    hidx = np.zeros((nmod, L), np.int64)
    hxd = np.zeros((max(ndh, 1), L), np.int64)
    hx = np.zeros((mh.ni, L), np.int64)
    hq = np.zeros((nmod, L), np.int64)
    rbuf = [np.zeros(L, np.int64) for _ in range(8)]
    ridx = np.zeros((nxr, L), np.int64)
    rxd = np.zeros((max(ndr, 1), L), np.int64)
    rx = np.zeros((mr.ni, L), np.int64)
    rq = np.zeros((nxr, L), np.int64)
    sbuf = [np.zeros(L, np.int64) for _ in range(7)]
    ra = np.zeros(L, np.int64)
    racta = np.zeros(L, np.int64)
    kn = np.zeros(L, np.int64)
    tmpv = np.zeros(int(deg.max(initial=0)) + 1, np.int64)
    if enc:
        X1, X2, X = (ac.x1, ac.x2, np.zeros(1, np.int64))
        abuf = ast = aln = aptr = np.zeros(1, np.int64)
        ol = np.zeros(L * 160, np.int64)
        ob = np.zeros(L * 160, np.int64)
    else:
        X1, X2, X = (ac.x1, ac.x2, ac.x)
        abuf, ast, aln, aptr = (i64(ac.buf), i64(ac.st), i64(ac.ln), ac.ptr)
        ol = ob = np.zeros(1, np.int64)
    l2slot = lat2.slot if NL2 else np.zeros(1, np.int64)
    S_, SQ_, STA_, ISQ_ = (cm.SQUASH, cm.SQST, cm.STA, cm.ISQ)
    lane_t = np.arange(L, dtype=np.int64) * T
    nnon = NNET
    NETH = NN.make(mh.ni + 14 + H100.nh(mh.ni) + 2 * len(LMRS), 0, L)
    contG = np.zeros((L, 13 + H100.nh(mh.ni) + 2 * len(LMRS)), np.float32)
    LMD, LMP = LM.make(L, len(LMRS), mh.ni)
    LRS_ = np.array(LMRS, np.int64)
    HST, HMX = H100.make(L, len(H100.SHG), mh.ni)
    nnlr = np.float32(NN.LR)
    SHR_ = np.array(SHR, np.int64)
    nfr = 13 + len(SHR) * mr.ni
    NETR = NN.make(mr.ni + 1 + nfr, 3, L)
    contR = np.zeros((L, nfr), np.float32)
    HR = np.zeros((L, len(SHR), mr.ni), np.int64)
    HRP = np.zeros(L, np.int64)
    nnr = bool(RNET and NNET)
    STR_ = cm.STRETCH
    C3G = np.zeros((L if N4G and DYN is not None else 1, 2), np.int64)
    if C3G.shape[0] > 1:
        GQ4 = np.asarray(DYN.gq, np.int64)
        G4 = int(DYN.G)
    KMd = np.empty(0, np.int64)
    for t in range(T):
        m_ = min(L, (E - t + T - 1) // T)
        if t:
            lat.advance(t)
            if NL2:
                lat2.advance(t)
        l2buf = lat2.buf if NL2 else Fl
        if t == 0 or (o_cir and t % CIR == 0):
            lr_ = np.arange(m_, dtype=np.int64)
        else:
            lr_ = np.flatnonzero(first_[lane_t[:m_] + t])
        if len(lr_):
            FG.ci_refresh2(lr_, pre_[lane_t[lr_] + t], KBg, KMd, KSm, N, deg_, rowstart_, T, t, POST, CIB, CIW, SPC, SPN, RECIPB)
        FG.gctx(t, m_, T, N, E, enc, PT, pre_, first_, rowstart_, deg_, TW, tdone_, Z, SUCC, NNEG, BKT, EGT, DQT, KQT, LDR, GLO, CLN, lat.buf, lat.slot, l2buf, l2slot, NL2, QC, W68, KBg, len(KBg), KMd, len(KMd), KSm, len(KSm), SC, PTR, HI2, dvec_, rst, jst, jh, xst, h1, h2, kk, NREF, NJX, DTHR, JQN, offh, nm0, wk, Dd, XB, taken, SPC, SPN, CIW, KW, BT, KB)
        if nnon:
            _gfeat(t, m_, T, N, lane_t, pre_, rowstart_, deg_, POST, contG)
            if nnr:
                contR[:m_, :13] = contG[:m_, :13]
        if C3G.shape[0] > 1:
            e4 = lane_t[:m_] + t
            tr4 = GQ4[pre_[e4]]
            h4 = tr4 % NN.N4H
            C3G[:m_, 0] = np.where(tr4 < G4, h4, NN.N4H)
            k4b = (e4 > lane_t[:m_]) & (pre_[np.maximum(e4 - 1, 0)] == pre_[e4])
            tc4b = GQ4[POST[np.maximum(e4 - 1, 0)]]
            C3G[:m_, 1] = np.where(k4b & (tc4b < G4), tc4b % NN.N4H, NN.N4H)
        nab = FG.ghead(m_, enc, wk, XB, nm0, nmod, offh, GLO, Fl, NLEV, lat.buf, l2buf, NL2, QC, cbits, *hs, ndh, S_, SQ_, STA_, ISQ_, X1, X2, X, abuf, ast, aln, aptr, ol, ob, 0, hidx, hxd, hx, hq, *rbuf, UBH, UBW, ur, dvu, SPC, SPN, CIW, KBg, len(KBg), KMd, len(KMd), KSm, len(KSm), N, KW, BT, KB, nnon, mh.ni, contG, STR_, NETH, nnlr, C3G, HST, HMX, H100.FSEL, H100.SHG, LMD, LMP, LRS_)
        nab = FG.graw(m_, enc, N, wk, Dd, nDd, okA, Pm, cm.STRETCH, Fl, NLEV, lat.buf, l2buf, NL2, QC, NREF, NJX, MW, nxr, offr, *rs, ndr, S_, SQ_, STA_, ISQ_, X1, X2, X, abuf, ast, aln, aptr, ol, ob, nab, ridx, rxd, rx, rq, *sbuf, ra, racta, ur, dvu, SPC, SPN, CIW, KBg, len(KBg), KMd, len(KMd), KSm, len(KSm), KW, BT, KB, nnr, mr.ni, contR, NETR, nnlr, C3G, HR, HRP, SHR_)
        if enc and nab:
            ac.ol.append(ol[:nab].copy())
            ac.ob.append(ob[:nab].astype(np.uint8))
        FG.gpost(t, m_, T, N, E, wk, Dd, NREF, Z, SUCC, NNEG, TW, rowstart_, deg_, cr_, cr_ptr_, SC, PTR, HI2, rst, jst, jh, xst, h1, h2, kk, kn, tmpv, BT, KB, gq_, G_)
        if DYN is not None:
            rows_c = cr[cr_ptr[t]:cr_ptr[t + 1]]
            if len(rows_c):
                ln = deg[rows_c]
                st0 = rowstart[rows_c]
                rid = np.repeat(np.arange(len(rows_c)), ln)
                pos_ = np.repeat(st0 - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(ln.sum())
                DYN.update(rows_c, POST[pos_], rid)
            if t + 1 < T and hasattr(DYN, 'signal'):
                DYN.signal(t + 1)
        kn_ = np.sort(kn[:m_])
        KSm = np.r_[KSm, kn_] if len(KSm) == 0 else np.insert(KSm, np.searchsorted(KSm, kn_), kn_)
        if len(KSm) > 65536:
            KMd = KSm if len(KMd) == 0 else np.insert(KMd, np.searchsorted(KMd, KSm), KSm)
            KSm = np.empty(0, np.int64)
            if len(KMd) > 1 << 21:
                KBg = KMd if len(KBg) == 0 else np.insert(KBg, np.searchsorted(KBg, KMd), KMd)
                KMd = np.empty(0, np.int64)
    _nb.set_num_threads(_nth0)
    return (POST.copy(), 0.0)

def _mx_state(m):
    return (m.Q, m.W, m.AP, m.AN) + m.kstate(L) + (m.lim_u, m.lr, m.mean, m.an0, m.alim)
import fastgap as FG
import hist100 as H100
import lm as LM
import nnet as NN
MODELS = ['o0', 'wc', 'rir', 'mcr', 'w1iq', 'w12', 'v1rq', 'w1mx', 'ldrq', 'v1mx', 'w1wc', 'lgw1', 'ldiq', 'kld', 'lgrq', 'lgn', 'lgmx', 'cq', 'cqrq', 'cqw1', 'cqiq', 'cqmx']
NWC = C.NWC
MODELS_J = MODELS + ['jw', 'jwrq', 'jwv1', 'jwiq', 'jwmx']
SIZE = dict(jw=17, jwrq=17 * 16, jwv1=17 * 16, jwiq=17 * 24, jwmx=17 * 54, o0=1, wc=NWC, rir=384, mcr=108, w1iq=192, w12=256, v1rq=256, w1mx=192, ldrq=224, v1mx=16 * 54, w1wc=NWC * 16, lgw1=18 * 16, ldiq=336, kld=12 * 14, lgrq=18 * 16, lgn=18 * 19 * 2, lgmx=18 * 54, cq=17, cqrq=17 * 16, cqw1=17 * 16, cqiq=17 * 24, cqmx=17 * 54)

def _rq(sum_, k):
    kk = np.maximum(k, 1)
    k3 = kk ** 3
    q = np.minimum(ilog2((sum_ + kk) ** 3 // k3), C.NRQ - 2)
    return np.where(k > 0, q + 1, 0)
EXTRA = []
FEAT = None
HMAX = 1 << 22

def _rqv(S, Cn):
    m8 = 8 * S // np.maximum(Cn, 1)
    return np.where(Cn > 0, np.clip(hlog(np.maximum(m8, 1)) - 5, 1, 15), 0)
NB = None

def LG8(x):
    x = np.maximum(np.asarray(x, np.int64), 1)
    e = ilog2(x)
    return 256 * e + NB['MT'][np.where(e >= 8, x >> np.maximum(e - 8, 0), x << np.maximum(8 - e, 0)) - 256]

class MixerA(cm.Mixer):

    def __init__(self, *a):
        super().__init__(*a)
        t = np.array([cm.SQUASH[min(max((i - 16) * 128, -2047), 2047) + 2047] * 16 for i in range(33)], np.int64)
        self.AP2 = np.tile(t, 64 * self.nn)
        self.AN2 = np.zeros(64 * self.nn * 33, np.int64)
        self.taga2 = np.zeros(64 * self.nn * 33, np.int64)

def _recip_m(pre, post, N):
    key = pre * N + post
    rk = post * N + pre
    idx = np.minimum(np.searchsorted(key, rk), len(key) - 1)
    return (key[idx] == rk).astype(np.int64)

def nb_setup(P, F, tab=None):
    import nbt
    MT, TANH = nbt.small()
    assert int(np.abs(P['A1']).sum(1).max()) << 22 < 1 << 62 and int(np.abs(P['A2']).sum(1).max()) << 13 < 1 << 62
    assert int(np.abs(P['A3']).sum(1).max()) << 13 < 1 << 62 and int(np.abs(F['rg']).max(initial=0)) >> 4 < 1 << 22
    return dict(P=dict(P, TANH=TANH), tab=nbt.tab() if tab is None else tab, MT=MT, rg=F['rg'])
