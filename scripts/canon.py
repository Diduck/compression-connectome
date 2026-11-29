"""Contenu canonique du connectome (FlyWire v783, entrée du modèle de Shiu).

C'est CE contenu qui doit être reconstruit bit à bit. Toutes les autres colonnes
du parquet (IDs dupliqués, Excitatory x Connectivity) s'en déduisent.

  ids  : int64[N]  IDs FlyWire des neurones, dans l'ordre de Completeness_783.csv
  pre  : int64[E]  index du neurone présynaptique   } arêtes triées par (pre, post)
  post : int64[E]  index du neurone postsynaptique  }
  w    : int64[E]  nombre de synapses de l'arête (>= 1)
  sign : int8[N]   +1 excitateur, -1 inhibiteur, 0 si le neurone n'a aucune sortie
"""
import hashlib
import os

import numpy as np

KEYS = ("ids", "pre", "post", "w", "sign")


def build(raw_dir):
    import pandas as pd

    df = pd.read_parquet(os.path.join(raw_dir, "Connectivity_783.parquet"),
                         columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity", "Excitatory"])
    ids = pd.read_csv(os.path.join(raw_dir, "Completeness_783.csv")).iloc[:, 0].to_numpy(np.int64)
    pos = pd.Index(ids)
    pre = pos.get_indexer(df["Presynaptic_ID"].to_numpy())
    post = pos.get_indexer(df["Postsynaptic_ID"].to_numpy())
    assert (pre >= 0).all() and (post >= 0).all(), "ID absent de Completeness_783.csv"
    w = df["Connectivity"].to_numpy(np.int64)
    exc = df["Excitatory"].to_numpy(np.int8)
    order = np.lexsort((post, pre))
    pre, post, w, exc = pre[order].astype(np.int64), post[order].astype(np.int64), w[order], exc[order]
    sign = np.zeros(len(ids), np.int8)
    sign[pre] = exc
    assert (sign[pre] == exc).all(), "signe non constant par neurone présynaptique"
    return dict(ids=ids, pre=pre, post=post, w=w, sign=sign)


def load(raw_dir="data/raw", cache="data/canon.npz"):
    if os.path.exists(cache):
        with np.load(cache) as z:
            return {k: z[k] for k in KEYS}
    c = build(raw_dir)
    np.savez(cache, **c)
    return c


def digest(c):
    h = hashlib.sha256()
    for k, dt in zip(KEYS, (np.int64, np.int64, np.int64, np.int64, np.int8)):
        a = np.ascontiguousarray(np.asarray(c[k]).astype(dt, copy=False))
        h.update(k.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
