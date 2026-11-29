import numpy as np
import cm
import cmgap as G
from cmgap import MODELS_J, SIZE, L, C, ilog2, hlog, _recip_m, MixerA, PRM, HMAX, _rqv, LG8
TEAM = None
CORR = None
FLOU = None
FLOU_MODE = 'w'
PRMW = {'lr': 4, 'lim': 2047, 'alim': 2047, 'an0': 12}
C78 = None
W78 = 13
A8 = 3
RW78 = 7
WLMRS = [10, 12, 14]
NFMU = 6
NFR = 5

def weight_pass(N, E, pre, post, ac, ws_true=None):
    EXTRA = G.EXTRA
    FEAT = G.FEAT
    TWMAP = G.TWMAP
    NB = G.NB
    MOD = list(MODELS_J)
    SIZE_ = dict(SIZE)
    ex = set(EXTRA)
    assert 'MSEL' not in ex
    F = FEAT
    T = -(-E // L)
    pad = T * L - E

    def lv(a):
        return np.ascontiguousarray(np.r_[np.asarray(a, np.int64), np.zeros(pad, np.int64)].reshape(L, T).T)
    first = np.r_[True, pre[1:] != pre[:-1]]
    seg, _, _ = C._segments(first, E)
    deg = np.bincount(pre, minlength=N)
    g = np.where(first, post + 1, np.r_[0, np.diff(post)])
    LG = np.minimum(ilog2(g), 17)
    last = np.r_[first[1:], True]
    LGN = np.where(last, 18, np.r_[LG[1:], 0])
    iqP = lv(C._indq(post, N)[post])
    rcP = lv(_recip_m(pre, post, N))
    sgP = lv(seg).astype(bool)
    ldP = lv(np.minimum(ilog2(deg[pre]), 13))
    lgP = lv(LG)
    lgnP = lv(LGN)
    nb = C._nbr_index(pre, post, N, E)
    cnP = lv((nb >= 0).sum(0))
    nb = np.where(nb >= 0, nb, E)
    nbP = np.ascontiguousarray(np.concatenate([nb, np.full((C.ND, pad), E, np.int64)], 1).reshape(C.ND, L, T).transpose(2, 0, 1))
    del nb
    keyE = pre * N + post
    tc = TWMAP[post]
    tr = TWMAP[pre]
    okq = (tr >= 0) & (tr < N) & (tc >= 0)
    qk = np.where(okq, tr, 0) * N + np.where(okq, tc, 0)
    ij = np.minimum(np.searchsorted(keyE, qk), E - 1)
    te_ = np.where(okq & (keyE[ij] == qk), ij, -1)
    del keyE, qk, ij, okq, tc, tr
    twP = lv(te_)
    tmP = lv(np.where(te_ >= 0, te_ % T, T + 1))
    del te_
    colP = lv(post)
    rowP = lv(pre)
    r64 = F['role64']
    pid64 = lv(r64[pre] * 64 + r64[post])
    PS64 = np.zeros(4096, np.int64)
    PC64 = np.zeros(4096, np.int64)
    MOD += ['rp64', 'pq', 'pqrq', 'pqcq', 'pqw1', 'pqjw']
    SIZE_.update(rp64=4096, pq=17, pqrq=17 * 16, pqcq=17 * 17, pqw1=17 * 16, pqjw=17 * 17)
    r256 = F['role256']
    pid256 = lv(r256[pre] * 256 + r256[post])
    PS256 = np.zeros(65536, np.int64)
    PC256 = np.zeros(65536, np.int64)
    MOD += ['rp256', 'pq2', 'pq2rq', 'pq2cq']
    SIZE_.update(rp256=65536, pq2=17, pq2rq=17 * 16, pq2cq=17 * 17)
    r64 = F['role64']
    kRC = lv(r64[pre] * N + post)
    kCR = lv(pre * 64 + r64[post])
    RCS = np.zeros(64 * N, np.int64)
    RCC = np.zeros(64 * N, np.int64)
    CRS = np.zeros(64 * N, np.int64)
    CRC = np.zeros(64 * N, np.int64)
    MOD += ['rcq', 'rcqrq', 'rcqcq', 'crqrq', 'rccr']
    SIZE_.update(rcq=17, rcqrq=17 * 16, rcqcq=17 * 17, crqrq=17 * 16, rccr=17 * 17)
    cnq = {}
    for f in ('p2', 'si', 'so', 'rp'):
        cnq[f] = lv(np.minimum(hlog(F[f] + 1), 23))
        MOD += [f + 'ld', f + 'rq', f + 'iq']
        SIZE_.update({f + 'ld': 24 * 14, f + 'rq': 24 * 16, f + 'iq': 24 * 12})
    kout_ = np.bincount(post, minlength=N)
    p2n = F['p2'] * 64 // np.maximum(np.minimum(deg[pre], kout_[post]), 1)
    p2nP = lv(np.minimum(hlog(p2n + 1), 23))
    p2rP = lv(np.minimum(hlog(F['p2'] + 1), 23))
    MOD += ['p2nld', 'p2nrq', 'p2ncq', 'p2niq']
    SIZE_.update(p2nld=24 * 14, p2nrq=24 * 16, p2ncq=24 * 17, p2niq=24 * 12)
    MOD += ['p2cq', 'p2jw', 'p2w1', 'p2nn']
    SIZE_.update(p2cq=24 * 17, p2jw=24 * 17, p2w1=24 * 16, p2nn=24 * 24)
    RS = np.zeros(N, np.int64)
    RC = np.zeros(N, np.int64)
    MOD += ['noutrq', 'nincq', 'nio', 'szp']
    SIZE_.update(noutrq=17 * 16, nincq=17 * 17, nio=17 * 17, szp=17 * 17)
    hn, he = (int(F['h'][0]), int(F['h'][1]))
    lqP = lv(np.clip((F['lat'] * hn >> max(he - 1, 0)) + 48, 0, 63))
    MOD += ['lat', 'latrq', 'latcq', 'latld']
    SIZE_.update(lat=64, latrq=64 * 16, latcq=64 * 17, latld=64 * 14)
    lq4P = lv(np.clip((F['lat'] * hn >> max(he - 2, 0)) + 96, 0, 127))
    pq2P = lv(np.minimum(hlog(F['p2'] + 1), 23))
    MOD += ['lat4', 'lat4rq', 'latjw', 'latw1', 'latp2', 'latiq', 'latmx']
    SIZE_.update(lat4=128, lat4rq=128 * 16, latjw=64 * 17, latw1=64 * 16, latp2=64 * 24, latiq=64 * 12 * 2, latmx=64 * 6 * 9)
    regs = [(k, gname) for k, gname in (('wreg', 'REG'), ('wregd', 'REGD')) if gname in ex]
    regP = {}
    for k, gname in regs:
        regP[k] = lv(F[k])
        MOD += [k, k + 'rq', k + 'cq', k + 'jw', k + 'w1', k + 'ld']
        SIZE_.update({k: 64, k + 'rq': 64 * 16, k + 'cq': 64 * 17, k + 'jw': 64 * 17, k + 'w1': 64 * 16, k + 'ld': 64 * 14})
    team = TEAM is not None
    tctx = team and TEAM.get('ctx', False)
    MOD += ['tqrq', 'tqcq', 'tqtc', 'tqjw', 'dqtq', 'dqjw']
    SIZE_.update(tqrq=17 * 16, tqcq=17 * 17, tqtc=17 * 17, tqjw=17 * 17, dqtq=17 * 17, dqjw=17 * 17)
    nbd = 'NBd' in ex
    nba = 'NBa' in ex
    nbon = nbd or nba
    corr = CORR is not None
    fam = np.asarray(TEAM['fam'], np.int64)
    cf = TEAM.get('cfam')
    kf_ = (post if cf is None else np.asarray(cf, np.int64)[post]) * (int(fam.max()) + 1) + fam[pre]
    uf, kfi = np.unique(kf_, return_inverse=True)
    del kf_
    kfP = lv(kfi.reshape(-1))
    nU = len(uf)
    del uf, kfi
    FZS = np.zeros(nU, np.int64)
    FZN = np.zeros(nU, np.int64)
    FZ2 = np.zeros(nU, np.int64)
    TZS = np.zeros(N, np.int64)
    TZN = np.zeros(N, np.int64)
    SQ = cm.SQUASH
    STR = cm.STRETCH
    flou = FLOU is not None and team
    if flou:
        ty1 = np.asarray(FLOU['typ'], np.int64) + 1
        NT = int(ty1.max(initial=0)) + 1
        fz = FLOU.get('mode') == 'z'
        trw = TWMAP[pre]
        tcl = TWMAP[post]
        okr = ty1[pre] > 0
        okc = ty1[post] > 0
        vr = okc & (trw >= 0) & (trw < N)
        vc = okr & (tcl >= 0) & (tcl < N)

        def _cpt(k, ok, q, okq):
            u = np.unique(k[ok])
            nu = len(u)
            ki = np.where(ok, np.minimum(np.searchsorted(u, k), max(nu - 1, 0)), nu + 1)
            qi = np.minimum(np.searchsorted(u, q), max(nu - 1, 0))
            qi = np.where(okq & (nu > 0) & (u[qi] == q) if nu else np.zeros(len(q), bool), qi, nu)
            ki = np.where(ok, ki, nu + 1)
            return (lv(ki), lv(np.where(ok, ki, nu)), lv(qi), nu + 2)
        kA = pre * NT + ty1[post]
        kB = post * NT + ty1[pre]
        aP, aQ, ajP, nA = _cpt(kA, okc, np.where(vr, trw, 0) * NT + ty1[post], vr)
        bP, bQ, bjP, nB = _cpt(kB, okr, np.where(vc, tcl, 0) * NT + ty1[pre], vc)
        del kA, kB, trw, tcl, okr, okc, vr, vc
        AS = np.zeros(nA, np.int64)
        AN = np.zeros(nA, np.int64)
        BS = np.zeros(nB, np.int64)
        BN = np.zeros(nB, np.int64)
        MOD += ['fArq', 'fAjw', 'fBcq', 'fBjw', 'fAB', 'fAj', 'fBj', 'fFjw', 'fFw1']
        SIZE_.update(fArq=17 * 16, fAjw=17 * 17, fBcq=17 * 17, fBjw=17 * 17, fAB=17 * 17, fAj=17 * 17, fBj=17 * 17, fFjw=17 * 17, fFw1=17 * 16)

        def _fq(S_, N_):
            if fz:
                return np.where(N_ > 0, 1 + np.clip(S_ // np.maximum(N_, 1) + 1024 >> 7, 0, 15), 0)
            return _rqv(S_, N_)
    d78 = W78 if C78 is not None else 0
    if d78:
        cp78 = np.asarray(C78['c'], np.int64)
        ep78 = np.asarray(C78['e'], np.int64)
        D78 = np.asarray(C78['D'], np.int64)
        cr_, cc_ = (cp78[pre], cp78[post])
        okd = (cr_ >= 0) & (cc_ >= 0)
        dd_ = 1 + np.minimum(D78[np.maximum(cr_, 0), np.maximum(cc_, 0)], RW78 - 3)
        dcl = np.where(okd, np.where(ep78[pre] == ep78[post], dd_, RW78 - 1), 0)
        dP = lv(dcl)
        del cr_, cc_, okd, dd_, dcl
    if d78 & 1:
        MOD += ['d78jw', 'd78cq', 'd78rq', 'd78w1', 'd78mu']
        SIZE_.update(d78jw=RW78 * 17, d78cq=RW78 * 17, d78rq=RW78 * 16, d78w1=RW78 * 16, d78mu=RW78 * 16)
        if d78 & 8:
            MOD += ['d78tq', 'd78pq', 'd78l2']
            SIZE_.update(d78tq=RW78 * 17, d78pq=RW78 * 17, d78l2=RW78 * 64)
    a8 = A8 if d78 and FLOU is not None else 0
    if a8:
        ty8 = np.asarray(TEAM['fam'] if a8 & 4 else FLOU['typ'], np.int64)
        tr8 = ty8[pre]
        ok8 = tr8 >= 0
        k8 = np.where(ok8, tr8, 0) * N + post
        _, inv8, cn8 = np.unique(k8, return_inverse=True, return_counts=True)
        c8 = cn8[inv8.reshape(-1)] - 1
        n8 = np.bincount(ty8[ty8 >= 0], minlength=int(ty8.max(initial=0)) + 1)[np.maximum(tr8, 0)] - 1
        q8 = 1000 * c8 // np.maximum(n8, 1)
        fc8 = np.where(c8 == 0, 1, np.where(q8 <= 100, 2, np.where(q8 <= 250, 3, np.where(q8 <= 500, 4, np.where(q8 <= 750, 5, np.where(q8 <= 900, 6, 7))))))
        fc8 = np.where(ok8 & (n8 > 0), fc8, 0)
        dP = dP + 7 * lv(fc8)
        del ty8, tr8, ok8, k8, inv8, cn8, c8, n8, q8, fc8
        if a8 & 1:
            d78 |= 16
            MOD += ['a8jw', 'a8cq', 'a8rq', 'a8w1', 'a8dc', 'a8mu']
            SIZE_.update(a8jw=8 * 17, a8cq=8 * 17, a8rq=8 * 16, a8w1=8 * 16, a8dc=8 * 7, a8mu=8 * 16)
        if a8 & 2:
            assert d78 & 4
            d78 |= 64
    bmu = [int(v) for v in CORR['bmu']]
    br = [int(v) for v in CORR['br']]
    assert len(bmu) == NFMU and len(br) == NFR
    keyR = pre * N + post
    rkq = post * N + pre
    ir = np.minimum(np.searchsorted(keyR, rkq), E - 1)
    re_ = np.where(keyR[ir] == rkq, ir, -1)
    del keyR, rkq, ir
    reP = lv(re_)
    rmP = lv(np.where(re_ >= 0, re_ % T, T + 1))
    del re_
    ldrP = lv(LG8(deg[pre] + 1))
    ldcP = lv(LG8(np.bincount(post, minlength=N)[post] + 1))
    rgP = lv(NB['rg'])
    TAB = NB['tab']
    NBP = NB['P']
    pws = np.zeros(L, np.int64)
    pws2 = np.zeros(L, np.int64)
    Wv = np.zeros(E + 1, np.int64)
    CS = np.zeros(N, np.int64)
    CC = np.zeros(N, np.int64)
    code = cm.code_uexp(6)
    nxt = code['nxt']
    cbits = code['bits']
    nn = code['nn']
    prm = dict(PRM)
    prm['w0'] = 65536 // len(MOD)
    prm['hmax'] = HMAX
    prm.update(PRMW)
    mx_ = (MixerA if nba else cm.Mixer)([SIZE_[m] for m in MOD], nn, 27, 16, L, prm, int(nbd))
    if d78 & 4:
        assert RW78 == 7
        mx_.AP2 = np.tile(mx_.AP2, RW78)
        mx_.AN2 = np.zeros(len(mx_.AP2), np.int64)
        mx_.taga2 = np.zeros(len(mx_.AP2), np.int64)
        if d78 & 64:
            mx_.AP2 = np.tile(mx_.AP2, 8)
            mx_.AN2 = np.zeros(len(mx_.AP2), np.int64)
            mx_.taga2 = np.zeros(len(mx_.AP2), np.int64)
    nmod = len(MOD)
    ssum = np.zeros(L, np.int64)
    kk = np.zeros(L, np.int64)
    w1s = np.zeros(L, np.int64)
    w2s = np.zeros(L, np.int64)
    out = np.zeros((T, L), np.int64)
    enc = ws_true is not None
    if enc:
        WT = lv(ws_true)
    MXQT = np.minimum(ilog2(np.arange(66) + 1), 5)
    KQT = np.minimum(ilog2(np.arange(int(deg.max()) + 3) + 1), 11)
    assert ex == set(('P41', 'P41b', 'P41c', 'P42p2', 'P42si', 'P42so', 'P42rp', 'P42n', 'P42x', 'P46', 'LAT', 'LAT2', 'REG', 'NBd', 'NBa')) and [k for k, _ in regs] == ['wreg'] and team and tctx and corr and nbd and nba
    z1 = np.zeros((1, 1), np.int64)
    z0 = np.zeros(1, np.int64)
    Pt = (iqP, rcP, ldP, lgP, lgnP, cnP, twP, tmP, colP, rowP, pid64, pid256, kRC, kCR, cnq['p2'], cnq['si'], cnq['so'], cnq['rp'], p2nP, p2rP, lqP, lq4P, pq2P, regP['wreg'], kfP, reP, rmP, ldrP, ldcP, rgP)
    Pt += (aP, aQ, ajP, bP, bQ, bjP) if flou else (z1,) * 6
    Pt += (WT,) if enc else (z1,)
    Pt += (dP,) if d78 else (z1,)
    Pt = tuple((np.ascontiguousarray(a_, np.int64) for a_ in Pt))
    St = (Wv, CS, CC, PS64, PC64, PS256, PC256, RCS, RCC, CRS, CRC, RS, RC, FZS, FZN, FZ2, TZS, TZN)
    St += (AS, AN, BS, BN) if flou else (z0.copy(), z0.copy(), z0.copy(), z0.copy())
    St += (ssum, kk, w1s, w2s, pws, pws2)
    nnw = _wstatic(N, E, T, pre, post) if G.NNET else None
    _weight_fast(T, E, enc, flou, flou and fz, d78, Pt, St, np.ascontiguousarray(sgP, np.bool_), np.ascontiguousarray(nbP, np.int64), nmod, MXQT, KQT, NB, NBP, TAB, bmu, br, nxt, cbits, code['root'], nn, mx_, ac, out, nnw)
    return (out.T.ravel()[:E], 0.0)
import fastw as FW
import nnet as NN
import hist100 as H100
import lm as LM

def _wstatic(N, E, T, pre, post):
    pre = np.asarray(pre, np.int64)
    post = np.asarray(post, np.int64)
    kout = np.bincount(pre, minlength=N)
    kin = np.bincount(post, minlength=N)
    key = pre * N + post
    rk = post * N + pre
    jr = np.minimum(np.searchsorted(key, rk), E - 1)
    jr = np.where(key[jr] == rk, jr, -1).astype(np.int32)
    del key, rk
    oc = np.lexsort((pre, post))
    posc = np.empty(E, np.int64)
    posc[oc] = np.arange(E)
    pce = oc[np.maximum(posc - 1, 0)]
    pce = np.where((posc > 0) & (post[pce] == post), pce, -1).astype(np.int32)
    del oc, posc
    return dict(N=N, pre=pre, post=post, rowstart=np.r_[0, np.cumsum(kout)], kin=kin, kout=kout, jr=jr, pce=pce, run=np.zeros(L, np.int64), h4=_h4b(pre, post), zrun=np.zeros(L, np.int64), czs=np.zeros(N, np.int64), czn=np.zeros(N, np.int64), rg8=np.asarray(G.NB['rg'], np.int64) >> 8)

def _h4b(pre, post):
    if FLOU is None:
        return None
    ty = np.asarray(FLOU['typ'], np.int64)
    tr = ty[pre]
    tc = ty[post]
    return np.stack([np.where(tr >= 0, tr % NN.N4H, NN.N4H), np.where(tc >= 0, tc % NN.N4H, NN.N4H)], 1)

def _wfeat(t, m_, T, D, Wv, cont):
    lg = NN.lg16
    pre, post = (D['pre'], D['post'])
    lt = np.arange(m_, dtype=np.int64) * T
    e = lt + t
    r = pre[e]
    c = post[e]
    rs = D['rowstart'][r]
    seg = np.maximum(rs, lt)
    k = e - seg
    gap = c - np.where(k >= 1, post[np.maximum(e - 1, 0)], -1) - 1
    jr = D['jr'][e].astype(np.int64)
    has = jr >= 0
    rkn = has & (jr % T < t)
    wr = np.where(rkn, Wv[np.maximum(jr, 0)], 0)
    wp = [np.where(k >= q, Wv[np.maximum(e - q, 0)], -1) for q in (1, 2, 3)]
    run = D['run']
    run[:m_][k == 0] = 0
    mlw = np.where(k > 0, run[:m_] / np.maximum(k, 1) / 256.0, -1.0 / 16)
    pc = D['pce'][e].astype(np.int64)
    cok = (pc >= 0) & (pc % T < t)
    wc = np.where(cok, Wv[np.maximum(pc, 0)], 0)
    v = np.stack([lg(gap), lg(D['kout'][r]), lg(D['kin'][c]), lg(D['kin'][r]), lg(D['kout'][c]), 16 * has, 16 * rkn, lg(wr), lg(wp[0]), lg(wp[1]), lg(wp[2]), np.zeros(m_, np.int64), lg(k), lg(wc), 16 * cok, lg(D['rowstart'][r + 1] - e)], 1).astype(np.float32) / np.float32(256)
    v[:, 11] = mlw.astype(np.float32)
    XTRA = []
    zr = D['zrun']
    zr[:m_][k == 0] = 0
    XTRA.append(np.where(k > 0, zr[:m_] / np.maximum(k, 1) / 64.0, 0.0))
    czn = D['czn'][c]
    XTRA.append(np.where(czn > 0, D['czs'][c] / np.maximum(czn, 1) / 64.0, 0.0))
    XTRA.append(lg(czn).astype(np.float32) / np.float32(256))
    if XTRA:
        v = np.concatenate([v] + [np.asarray(a, np.float32).reshape(m_, -1) for a in XTRA], 1)
    cont[:m_, :v.shape[1]] = v

def _wfeat_post(t, m_, T, D, Wv):
    e = np.arange(m_, dtype=np.int64) * T + t
    D['run'][:m_] += NN.lg16(Wv[e] - 1)
    z = NN.lg16(Wv[e] - 1) - D['rg8'][e]
    D['zrun'][:m_] += z
    np.add.at(D['czs'], D['post'][e], z)
    np.add.at(D['czn'], D['post'][e], 1)

def _weight_fast(T, E, enc, flou, fz, d78, Pt, St, sgP, nbP, nmod, MXQT, KQT, NB, NBP, TAB, bmu, br, nxt, cbits, root, nn, mx_, ac, out, nnw=None):

    def i64(a):
        return np.ascontiguousarray(a, np.int64)
    TAB = i64(TAB)
    assert TAB.ndim == 3 and TAB.shape[2] == nn
    A1, c1, A2, c2, A3, c3 = (i64(NBP[k]) for k in ('A1', 'c1', 'A2', 'c2', 'A3', 'c3'))
    SH = int(NBP['S'])
    TANH = i64(NBP['TANH'])
    MT = i64(NB['MT'])
    m = mx_
    G_, cW, cA, sA = m.kstate(L)
    cA2 = np.zeros(len(m.AP2), np.int64)
    sA2 = np.zeros(len(m.AP2), np.int64)
    hashed = np.ascontiguousarray(m.hashed, np.bool_)
    hsz = i64(m.hsz)
    off = i64(m.off)
    Xs = np.zeros((nmod, L), np.int64)
    TI = np.zeros((2, L), np.int64)
    ST = np.zeros((16, L), np.int64)
    fe = np.zeros((L, 2, 25), np.int64)
    h1 = np.zeros((L, A1.shape[0]), np.int64)
    h2 = np.zeros((L, A2.shape[0]), np.int64)
    o2 = np.zeros((L, 2), np.int64)
    ur = np.zeros(L, np.int64)
    dvu = np.zeros(L, np.int64)
    import os as _os
    import numba as _nb
    _nth0 = _nb.get_num_threads()
    _nb.set_num_threads(max(1, min(int(_os.environ.get('V19F_THREADS', '8')), _nb.config.NUMBA_NUM_THREADS)))
    idx = np.zeros((nmod, L), np.int64)
    xd = np.zeros((1, L), np.int64)
    x = np.zeros((m.ni, L), np.int64)
    q = np.zeros((nmod, L), np.int64)
    bufs = [np.zeros(L, np.int64) for _ in range(9)]
    if enc:
        X1, X2, X = (ac.x1, ac.x2, np.zeros(1, np.int64))
        abuf = ast = aln = aptr = np.zeros(1, np.int64)
        ol = np.zeros(L * 64, np.int64)
        ob = np.zeros(L * 64, np.int64)
    else:
        X1, X2, X = (ac.x1, ac.x2, ac.x)
        abuf, ast, aln, aptr = (i64(ac.buf), i64(ac.st), i64(ac.ln), ac.ptr)
        ol = ob = np.zeros(1, np.int64)
    z0 = np.zeros(1, np.int64)
    SQ, STR = (i64(cm.SQUASH), i64(cm.STRETCH))
    bmu = i64(bmu)
    br = i64(br)
    nxt = i64(nxt)
    cbits = i64(cbits)
    MXQT = i64(MXQT)
    KQT = i64(KQT)
    nnon = nnw is not None
    NWF = 16
    NWF += 3
    NETW = NN.make(m.ni + 1 + NWF + 2 * len(WLMRS) + H100.nhw(m.ni), 2, L)
    contW = np.zeros((L, NWF + 2 * len(WLMRS) + H100.nhw(m.ni)), np.float32)
    WMD, WMP = LM.make(L, len(WLMRS), m.ni)
    WLRS_ = np.array(WLMRS, np.int64)
    HW, HWP = H100.make_w(L, m.ni)
    nnlr = np.float32(NN.LR)
    H4 = nnw.get('h4') if nnw is not None else None
    C3W = np.zeros((L if H4 is not None else 1, 2), np.int64)
    for t in range(T):
        m_ = min(L, (E - t + T - 1) // T)
        if nnon:
            _wfeat(t, m_, T, nnw, St[0], contW)
        if H4 is not None:
            C3W[:m_] = H4[np.arange(m_, dtype=np.int64) * T + t]
        nab = FW.wstep(t, m_, T, E, enc, flou, fz, d78, Pt, sgP, nbP, St, Xs, fe, h1, h2, o2, z0, z0, TI, ST, MXQT, KQT, MT, TAB, A1, c1, A2, c2, A3, c3, SH, TANH, SQ, STR, bmu, br, nxt, cbits, int(root), int(nn), hashed, hsz, off, m.Q, m.W, m.AP, m.AN, G_, cW, cA, sA, m.lim_u, m.lr, m.mean, m.an0, m.alim, m.AP2, m.AN2, cA2, sA2, cm.SQUASH, cm.SQST, cm.STA, cm.ISQ, X1, X2, X, abuf, ast, aln, aptr, ol, ob, idx, xd, x, q, *bufs, out, ur, dvu, nnon, m.ni, contW, NETW, nnlr, C3W, HW, HWP, H100.WSH, WMD, WMP, WLRS_, NWF)
        if nnon:
            _wfeat_post(t, m_, T, nnw, St[0])
        if enc and nab:
            ac.ol.append(ol[:nab].copy())
            ac.ob.append(ob[:nab].astype(np.uint8))
    _nb.set_num_threads(_nth0)
