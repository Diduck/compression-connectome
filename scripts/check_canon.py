"""Test T0 : le contenu canonique contient-il TOUTE l'information du fichier d'origine ?

On reconstruit les 7 colonnes de Connectivity_783.parquet à partir des 5 tableaux canoniques
et on compare valeur par valeur. Si l'ordre des lignes d'origine n'est pas (pre, post),
on le signale : l'ordre devient alors une information à stocker ou à déclarer non significative.

Usage : python -I scripts/check_canon.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
import canon  # noqa: E402

c = canon.load()
orig = pd.read_parquet("data/raw/Connectivity_783.parquet")
ids = c["ids"]
rebuilt = pd.DataFrame({
    "Presynaptic_ID": ids[c["pre"]],
    "Postsynaptic_ID": ids[c["post"]],
    "Presynaptic_Index": c["pre"],
    "Postsynaptic_Index": c["post"],
    "Connectivity": c["w"],
    "Excitatory": c["sign"][c["pre"]].astype(np.int64),
})
rebuilt["Excitatory x Connectivity"] = rebuilt["Excitatory"] * rebuilt["Connectivity"]

# Les colonnes *_Index du fichier d'origine utilisent-elles la même numérotation que Completeness_783.csv ?
idx_ok = np.array_equal(ids[orig["Presynaptic_Index"].to_numpy()], orig["Presynaptic_ID"].to_numpy()) and \
         np.array_equal(ids[orig["Postsynaptic_Index"].to_numpy()], orig["Postsynaptic_ID"].to_numpy())
print("Index d'origine = position dans Completeness_783.csv :", idx_ok)

key = ["Presynaptic_ID", "Postsynaptic_ID"]
pi, qi = orig["Presynaptic_Index"].to_numpy(), orig["Postsynaptic_Index"].to_numpy()
already_sorted = bool(np.all(np.diff(pi * (1 << 20) + qi) > 0))
print("Fichier d'origine déjà trié par (pre, post) :", already_sorted)
print("Doublons (pre, post) dans l'origine :", int(orig.duplicated(key).sum()))

o = orig.sort_values(key, kind="stable").reset_index(drop=True)
r = rebuilt.sort_values(key, kind="stable").reset_index(drop=True)
cols_ok = {col: bool(np.array_equal(o[col].to_numpy(), r[col].to_numpy())) for col in orig.columns}
for col, ok in cols_ok.items():
    print(f"  {col:28s} {'OK' if ok else 'DIFFÉRENT'}")
allok = all(cols_ok.values()) and idx_ok
print("\nT0", "RÉUSSI : aucune information du fichier n'est perdue (hors ordre des lignes)" if allok else "ÉCHEC")
sys.exit(0 if allok else 1)
