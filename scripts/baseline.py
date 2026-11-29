"""Mesure du point de compression de référence (baseline) du connectome FlyWire v783
tel qu'utilisé par le modèle de Shiu et al. (2024).

Usage : python -I scripts/baseline.py data/raw
Sortie : tableau des tailles + bits par arête, et empreinte SHA-256 du contenu canonique.
"""
import hashlib
import io
import lzma
import math
import os
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "data/raw"


def canonical(df, ids):
    """Contenu informationnel minimal : liste des IDs de neurones, arêtes triées (pre, post, nb synapses),
    signe par neurone présynaptique. Toutes les autres colonnes s'en déduisent."""
    idx = {v: i for i, v in enumerate(ids)}
    pre = df["Presynaptic_ID"].map(idx).to_numpy(np.int64)
    post = df["Postsynaptic_ID"].map(idx).to_numpy(np.int64)
    w = df["Connectivity"].to_numpy(np.int64)
    order = np.lexsort((post, pre))
    pre, post, w = pre[order], post[order], w[order]
    sign = np.zeros(len(ids), np.int8)
    sign[pre] = df["Excitatory"].to_numpy(np.int8)[order]
    return pre, post, w, sign


def content_hash(ids, pre, post, w, sign):
    h = hashlib.sha256()
    for a in (np.asarray(ids, np.int64), pre, post, w, sign.astype(np.int64)):
        h.update(a.tobytes())
    return h.hexdigest()


def varint(arr):
    out = bytearray()
    for v in arr.tolist():
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
    return bytes(out)


def brotli_size(data):
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(data)
        p = f.name
    try:
        r = subprocess.run(["brotli", "-q", "11", "-c", p], capture_output=True)
        return len(r.stdout) if r.returncode == 0 else None
    finally:
        os.remove(p)


def main():
    df = pd.read_parquet(os.path.join(RAW, "Connectivity_783.parquet"))
    comp = pd.read_csv(os.path.join(RAW, "Completeness_783.csv"))
    ids = comp.iloc[:, 0].to_numpy(np.int64)
    N, E = len(ids), len(df)
    S = int(df["Connectivity"].sum())

    # Vérif : le signe est-il bien constant par neurone présynaptique ?
    nsign = df.groupby("Presynaptic_ID")["Excitatory"].nunique().max()
    assert nsign == 1, "signe non constant par neurone : le contenu canonique doit être revu"

    pre, post, w, sign = canonical(df, ids)
    H = content_hash(ids, pre, post, w, sign)

    rows = []
    rows.append(("Parquet distribué (7 colonnes, redondant)", os.path.getsize(os.path.join(RAW, "Connectivity_783.parquet"))))

    csv = pd.DataFrame({"pre": pre, "post": post, "w": w}).to_csv(index=False).encode()
    rows.append(("CSV canonique (pre,post,w) brut", len(csv)))
    rows.append(("CSV canonique + gzip -9", len(zlib.compress(csv, 9))))
    rows.append(("CSV canonique + xz -9e", len(lzma.compress(csv, preset=9 | lzma.PRESET_EXTREME))))

    # Binaire CSR : degrés sortants + deltas des cibles + poids, en varint
    deg = np.bincount(pre, minlength=N)
    starts = np.r_[0, np.cumsum(deg)[:-1]]
    first = np.zeros(E, bool)
    first[starts[deg > 0]] = True
    dpost = np.where(first, post, np.r_[0, np.diff(post)])
    blob = varint(deg) + varint(dpost) + varint(w - 1) + np.packbits(sign > 0).tobytes()
    rows.append(("Binaire CSR delta+varint", len(blob)))
    rows.append(("Binaire CSR + xz -9e", len(lzma.compress(blob, preset=9 | lzma.PRESET_EXTREME))))
    b = brotli_size(blob)
    if b:
        rows.append(("Binaire CSR + brotli -q11", b))

    # Planchers théoriques sous des modèles simples (références, pas des limites absolues)
    log2C = (math.lgamma(N * N + 1) - math.lgamma(E + 1) - math.lgamma(N * N - E + 1)) / math.log(2)
    _, cnt = np.unique(w, return_counts=True)
    p = cnt / E
    Hw = float(-(p * np.log2(p)).sum())
    floor_er = log2C / 8 + E * Hw / 8 + N / 8

    print(f"Neurones N = {N:,} | arêtes E = {E:,} | synapses totales = {S:,}")
    print(f"Empreinte SHA-256 du contenu canonique : {H}\n")
    print(f"{'Représentation':48s} {'octets':>14s} {'Mo':>8s} {'bits/arête':>11s}")
    for name, size in rows:
        print(f"{name:48s} {size:14,d} {size/1e6:8.2f} {8*size/E:11.2f}")
    print(f"{'Plancher graphe aléatoire (Erdos-Renyi) + H(w)':48s} {int(floor_er):14,d} {floor_er/1e6:8.2f} {8*floor_er/E:11.2f}")
    print(f"\n  dont structure (qui est connecté) : {log2C/E:.2f} bits/arête ; poids : {Hw:.2f} bits/arête")


if __name__ == "__main__":
    main()
