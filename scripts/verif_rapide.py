"""Vérifications allégées, qui réutilisent le fichier compressé conservé par le juge (data/blobs/<nom>.bin).

  T5 (déterminisme) : python -I scripts/verif_rapide.py enc candidates/<nom>
      Ré-encode UNE fois et compare l'empreinte au `sha256_blob` de results/<nom>.json.
  T6 (reproductibilité) : depuis un CLONE PROPRE du dépôt (avec data/raw et data/blobs/<nom>.bin copiés) :
      python -I scripts/verif_rapide.py dec candidates/<nom> [chemin_blob]
      Décode le fichier conservé dans un dossier isolé et compare l'empreinte du contenu à la référence.
      Si le décodeur a besoin d'un fichier non commité, ce test échoue.

Sortie : results/verif_rapide_<nom>_<mode>.json ; code de retour 0 si OK.
Ne modifie pas le juge, qui reste la référence : ce script réutilise ses gabarits ENC et DEC.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import canon  # noqa: E402
from evaluate import DEC, ENC  # noqa: E402


def main():
    mode, cand = sys.argv[1], os.path.abspath(sys.argv[2])
    name = os.path.basename(cand.rstrip("/\\"))
    codec = os.path.join(cand, "codec.py")
    os.chdir(ROOT)
    res = dict(candidat=name, mode=mode)
    t0 = time.time()
    if mode == "enc":
        with open(os.path.join("results", f"{name}.json"), encoding="utf-8") as f:
            ref_sha = json.load(f)["sha256_blob"]
        ref = canon.load()
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "canon.npz")
            np.savez(src, **ref)
            blob = os.path.join(d, "blob.bin")
            subprocess.run([sys.executable, "-I", "-c", ENC, codec, src, blob], check=True, cwd=d)
            with open(blob, "rb") as fb:
                sha = hashlib.sha256(fb.read()).hexdigest()
        res.update(sha256_attendu=ref_sha, sha256_obtenu=sha, ok=(sha == ref_sha))
    elif mode == "dec":
        src_blob = sys.argv[3] if len(sys.argv) > 3 else os.path.join("data", "blobs", f"{name}.bin")
        ref_hash = canon.digest(canon.load())
        with tempfile.TemporaryDirectory() as d:
            isolated = os.path.join(d, "blob.bin")
            shutil.copyfile(src_blob, isolated)
            out = os.path.join(d, "out.npz")
            subprocess.run([sys.executable, "-I", "-c", DEC, codec, isolated, out], check=True, cwd=d)
            with np.load(out) as z:
                got = {k: z[k] for k in z.files}
        got_hash = canon.digest(got) if all(k in got for k in canon.KEYS) else None
        res.update(sha256_attendu=ref_hash, sha256_obtenu=got_hash, ok=(got_hash == ref_hash))
    else:
        sys.exit("mode = enc ou dec")
    res["temps_s"] = round(time.time() - t0, 1)
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"verif_rapide_{name}_{mode}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
