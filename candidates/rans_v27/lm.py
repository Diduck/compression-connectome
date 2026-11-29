import numba as nb
import numpy as np

def make(L, ns, nx):
    return (np.zeros((L, ns, nx), np.int64), np.zeros((L, ns), np.int64))

@nb.njit(cache=True, nogil=True)
def lm_fill(m, lanes, p, x, D, PS, cont, STR, SQ):
    lm_fill_at(m, lanes, p, x, D, PS, cont, STR, SQ, cont.shape[1] - 2 * D.shape[1])

@nb.njit(cache=True, nogil=True)
def lm_fill_at(m, lanes, p, x, D, PS, cont, STR, SQ, c0):
    ns = D.shape[1]
    nx = D.shape[2]
    for i in range(m):
        l = lanes[i]
        st = STR[p[i]]
        for s_ in range(ns):
            acc = 0
            for j in range(nx):
                v = x[j, i]
                v = 32767 if v > 32767 else -32768 if v < -32768 else v
                acc += D[l, s_, j] * v
            dd = acc >> 16
            z = st + dd
            z = 2047 if z > 2047 else -2047 if z < -2047 else z
            PS[l, s_] = SQ[z + 2047]
            cont[l, c0 + 2 * s_] = np.float32((z - st) / 256.0)
            cont[l, c0 + 2 * s_ + 1] = np.float32(z / 256.0)

@nb.njit(cache=True, nogil=True)
def lm_upd(m, lanes, y, x, D, PS, LRS):
    ns = D.shape[1]
    nx = D.shape[2]
    for i in range(m):
        l = lanes[i]
        for s_ in range(ns):
            e = 4096 * y[i] - PS[l, s_]
            sh = LRS[s_]
            for j in range(nx):
                v = x[j, i]
                v = 32767 if v > 32767 else -32768 if v < -32768 else v
                w = D[l, s_, j] + (v * e >> sh)
                D[l, s_, j] = 4194304 if w > 4194304 else -4194304 if w < -4194304 else w
