import decimal as dc
import numpy as np
import cm
MQ, RQN = (192, 40)
PK = ('A1', 'c1', 'A2', 'c2', 'A3', 'c3')
SH = {'A1': (32, 24), 'c1': (32,), 'A2': (32, 32), 'c2': (32,), 'A3': (2, 32), 'c3': (2,)}

def _c():
    return dc.Context(prec=60, rounding=dc.ROUND_HALF_EVEN, Emin=-999999, Emax=999999)

def _ri(c, x):
    return int(c.to_integral_value(x))

def small():
    with dc.localcontext(_c()) as c:
        l2 = c.ln(dc.Decimal(2))
        MT = [_ri(c, c.divide(c.multiply(256, c.ln(c.divide(256 + i, 256))), l2)) for i in range(256)]
        th = [_ri(c, c.multiply(4096, c.subtract(1, c.divide(2, c.add(c.exp(c.divide(2 * u, 256)), 1))))) for u in range(2048)]
    return (np.array(MT, np.int64), np.array([-v for v in th[:0:-1]] + th, np.int64))

def tab():
    code = cm.code_uexp(6)
    nxt = code['nxt']
    bits = code['bits']
    nn = code['nn']
    iv = {}
    for s in range(64):
        nd = code['root']
        for y in bits[s]:
            if y < 0:
                break
            lo, hi = iv.get((nd, int(y)), (s, s))
            iv[nd, int(y)] = (min(lo, s), max(hi, s))
            nd = nxt[nd, y]
    nodes = sorted({k[0] for k in iv})
    T = np.full((MQ, RQN, nn), cm.STRETCH[2048], np.int64)
    with dc.localcontext(_c()) as c:
        l2 = c.ln(dc.Decimal(2))
        D = dc.Decimal
        tiny = D('1e-45')
        mus = [c.exp(c.multiply(D(2 * i + 1) / 32 - 4, l2)) for i in range(MQ)]
        rs = [c.exp(c.multiply(D(2 * j + 1) / 8 - 4, l2)) for j in range(RQN)]
        for i, mu in enumerate(mus):
            for j, r in enumerate(rs):
                q = c.divide(mu, c.add(r, mu))
                v = c.exp(c.multiply(r, c.ln(c.divide(r, c.add(r, mu)))))
                P = []
                acc = v
                for k in range(1, 64):
                    v = c.multiply(v, c.divide(c.multiply(c.add(k - 1, r), q), k))
                    P.append(v)
                    acc = c.add(acc, v)
                if c.compare(q, D('0.5')) > 0:
                    tail = c.subtract(1, acc)
                else:
                    tail = D(0)
                    k = 64
                    while True:
                        v = c.multiply(v, c.divide(c.multiply(c.add(k - 1, r), q), k))
                        tail = c.add(tail, v)
                        k += 1
                        if c.compare(v, c.multiply(tail, tiny)) < 0:
                            break
                P.append(tail)
                row = T[i, j]
                for nd in nodes:
                    m0, m1 = (sum(P[a:b + 1], D(0)) for a, b in (iv[nd, 0], iv[nd, 1]))
                    p = _ri(c, c.divide(c.multiply(4096, m1), c.add(m0, m1)))
                    row[nd] = cm.STRETCH[min(max(p, 1), 4095)]
    return T

def pack(P):
    out = [int(P['S']).to_bytes(1, 'little')]
    bs = []
    for k in PK:
        u = np.asarray(P[k], np.int64).ravel()
        assert u.shape == (int(np.prod(SH[k])),)
        u = np.where(u >= 0, 2 * u, -2 * u - 1)
        kk = min(range(40), key=lambda b: int((u >> b).sum()) + len(u) * b)
        out.append(bytes([kk]))
        for x in u.tolist():
            bs += [1] * (x >> kk) + [0] + [x >> b & 1 for b in range(kk - 1, -1, -1)]
    return b''.join(out) + np.packbits(np.array(bs, np.uint8)).tobytes()

def unpack(b):
    P = {'S': b[0]}
    ks = b[1:1 + len(PK)]
    bits = np.unpackbits(np.frombuffer(b, np.uint8, len(b) - 1 - len(PK), 1 + len(PK))).tolist()
    p = 0
    for k, kk in zip(PK, ks):
        n = int(np.prod(SH[k]))
        v = []
        for _ in range(n):
            x = 0
            while bits[p]:
                x += 1
                p += 1
            p += 1
            for _ in range(kk):
                x = x * 2 + bits[p]
                p += 1
            v.append(x >> 1 if x % 2 == 0 else -(x + 1 >> 1))
        P[k] = np.array(v, np.int64).reshape(SH[k])
    return P
