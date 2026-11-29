import numba as nb
import numpy as np
FEATS = ['rs1', 'rs2', 'rs3', 'ss1', 'ss2', 'cr1', 'cr2', 'cs1', 'ems', 'ema', 'emad', 'rn1', 'mx']
NX = 64
O_RS, O_SS, O_CR, O_CS, O_EMS, O_EMA, O_EMAD, O_RN, O_PC = (0, 18, 30, 36, 42, 48, 49, 55, 214)
NCOL = 221

def width(feats, ns=2, nx=NX):
    return sum((nx * ns if f == 'mx' else 1 for f in feats))

def make(L, ns=2, nx=NX):
    return (np.zeros((L, NCOL), np.int64), np.zeros((L, ns, nx), np.int64))

@nb.njit(cache=True, nogil=True)
def fill(m, d, node, pc, x, HS, HM, cont, c0, fsel):
    for i in range(m):
        HS[i, O_PC] = pc[i]
        nd = node[i]
        c = c0
        for k in range(len(fsel)):
            f = fsel[k]
            if f == 12:
                for s_ in range(HM.shape[1]):
                    for j in range(HM.shape[2]):
                        cont[i, c] = np.float32(HM[i, s_, j] / 67108864.0)
                        c += 1
                continue
            if f == 0:
                v = HS[i, O_RS + 3 * d] / 4096.0
            elif f == 1:
                v = HS[i, O_RS + 3 * d + 1] / 4096.0
            elif f == 2:
                v = HS[i, O_RS + 3 * d + 2] / 4096.0
            elif f == 3:
                v = HS[i, O_SS + 2 * d] / 2048.0
            elif f == 4:
                v = HS[i, O_SS + 2 * d + 1] / 2048.0
            elif f == 5:
                v = HS[i, O_CR + d - 1] / 4096.0 if d >= 1 else 0.0
            elif f == 6:
                v = HS[i, O_CR + d - 2] / 4096.0 if d >= 2 else 0.0
            elif f == 7:
                v = HS[i, O_CS + d - 1] / 2048.0 if d >= 1 else 0.0
            elif f == 8:
                v = HS[i, O_EMS + d] / 65536.0
            elif f == 9:
                v = HS[i, O_EMA] / 65536.0
            elif f == 10:
                v = HS[i, O_EMAD + d] / 65536.0
            else:
                v = HS[i, O_RN + nd] / 4096.0
            cont[i, c] = np.float32(v)
            c += 1

@nb.njit(cache=True, nogil=True)
def upd(m, d, node, y, x, HS, HM, STR, shifts):
    for i in range(m):
        pc = HS[i, O_PC]
        yy = y[i]
        nd = node[i]
        r = 4096 * yy - pc
        s = STR[pc] * (2 * yy - 1)
        ar = r if r >= 0 else -r
        HS[i, O_CR + d] = r
        HS[i, O_CS + d] = s
        HS[i, O_EMS + d] += 16 * r - HS[i, O_EMS + d] >> 3
        HS[i, O_EMA] += 16 * ar - HS[i, O_EMA] >> 5
        HS[i, O_EMAD + d] += 16 * ar - HS[i, O_EMAD + d] >> 3
        HS[i, O_RN + nd] = r
        for j in range(HM.shape[2]):
            v = x[j, i]
            v = 32767 if v > 32767 else -32768 if v < -32768 else v
            for s_ in range(len(shifts)):
                HM[i, s_, j] += 16 * r * v - HM[i, s_, j] >> shifts[s_]
        if d == 5:
            for dd in range(6):
                HS[i, O_RS + 3 * dd + 2] = HS[i, O_RS + 3 * dd + 1]
                HS[i, O_RS + 3 * dd + 1] = HS[i, O_RS + 3 * dd]
                HS[i, O_RS + 3 * dd] = HS[i, O_CR + dd]
                HS[i, O_SS + 2 * dd + 1] = HS[i, O_SS + 2 * dd]
                HS[i, O_SS + 2 * dd] = HS[i, O_CS + dd]
SEL = FEATS
FSEL = np.arange(len(SEL), dtype=np.int64)
SHG = np.array([3, 6, 10], np.int64)

def nh(nx):
    return width(SEL, len(SHG), nx)

@nb.njit(cache=True, nogil=True)
def hist_fill(m, d, node, p, x, HS, HM, cont, fsel):
    fill(m, d, node, p, x, HS, HM, cont, 13, fsel)

@nb.njit(cache=True, nogil=True)
def hist_upd(m, d, node, y, p, x, HS, HM, STR, shg):
    upd(m, d, node, y, x, HS, HM, STR, shg)
WSH = np.array([5, 8], np.int64)

def nhw(nx):
    return nx * len(WSH)

def make_w(L, nx):
    return (np.zeros((L, len(WSH), nx), np.int64), np.zeros(L, np.int64))

@nb.njit(cache=True, nogil=True)
def w_fill(m, lanes, p, HW, HWP, cont, sh):
    for i in range(m):
        l = lanes[i]
        HWP[l] = p[i]
        c = cont.shape[1] - HW.shape[1] * HW.shape[2]
        for s_ in range(len(sh)):
            for j in range(HW.shape[2]):
                cont[l, c] = np.float32(HW[l, s_, j] / 67108864.0)
                c += 1

@nb.njit(cache=True, nogil=True)
def w_upd(m, lanes, y, x, HW, HWP, sh):
    for i in range(m):
        l = lanes[i]
        r = 4096 * y[i] - HWP[l]
        for j in range(HW.shape[2]):
            v = x[j, i]
            v = 32767 if v > 32767 else -32768 if v < -32768 else v
            for s_ in range(len(sh)):
                HW[l, s_, j] += 16 * r * v - HW[l, s_, j] >> sh[s_]
