"""LE JUGE. Note un codec candidat sur la piste A (compression sans perte).

Un candidat est un dossier candidates/<nom>/ contenant codec.py avec :
    def encode(c: dict) -> bytes      # c = contenu canonique (voir scripts/canon.py)
    def decode(data: bytes) -> dict   # doit rendre exactement les 5 tableaux

Règles anti-triche appliquées ici :
  1. encode et decode tournent dans deux processus séparés.
  2. decode ne reçoit QUE le fichier compressé, dans un dossier temporaire, sans chemin vers data/.
  3. Taille comptée = fichier compressé + code du décodeur (dossier du candidat compressé en xz),
     comme au prix Hutter : on ne peut pas cacher les données dans le code.
  4. Validation = empreinte SHA-256 identique ET égalité tableau par tableau.

Usage : python -I scripts/evaluate.py candidates/<nom> [--record OCTETS]
Écrit le résultat dans results/<nom>.json
"""
import hashlib
import io
import json
import lzma
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import canon  # noqa: E402

ENC = r"""
import sys, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("codec", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
z = np.load(sys.argv[2]); c = {k: z[k] for k in z.files}
open(sys.argv[3], "wb").write(m.encode(c))
"""
DEC = r"""
import sys, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("codec", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
c = m.decode(open(sys.argv[2], "rb").read())
np.savez(sys.argv[3], **{k: np.asarray(v) for k, v in c.items()})
"""


def code_size(cand_dir):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for r, _, fs in os.walk(cand_dir):
            for f in sorted(fs):
                if "__pycache__" in r:
                    continue
                p = os.path.join(r, f)
                t.add(p, arcname=os.path.relpath(p, cand_dir))
    return len(lzma.compress(buf.getvalue(), preset=9 | lzma.PRESET_EXTREME))


def main():
    cand = os.path.abspath(sys.argv[1])
    name = os.path.basename(cand.rstrip("/\\"))
    record = None
    if "--record" in sys.argv:
        record = int(sys.argv[sys.argv.index("--record") + 1])
    codec = os.path.join(cand, "codec.py")

    os.chdir(ROOT)
    ref = canon.load()
    ref_hash = canon.digest(ref)

    with tempfile.TemporaryDirectory() as enc_dir, tempfile.TemporaryDirectory() as dec_dir:
        src = os.path.join(enc_dir, "canon.npz")
        np.savez(src, **ref)
        blob = os.path.join(enc_dir, "blob.bin")
        t0 = time.time()
        subprocess.run([sys.executable, "-I", "-c", ENC, codec, src, blob], check=True, cwd=enc_dir)
        t_enc = time.time() - t0

        isolated = os.path.join(dec_dir, "blob.bin")
        os.replace(blob, isolated)
        out = os.path.join(dec_dir, "out.npz")
        t0 = time.time()
        subprocess.run([sys.executable, "-I", "-c", DEC, codec, isolated, out], check=True, cwd=dec_dir)
        t_dec = time.time() - t0

        data_bytes = os.path.getsize(isolated)
        # Conservation du fichier compressé et de son empreinte : sert à T5 (1 seul ré-encodage à comparer)
        # et à T6 (décoder ce fichier depuis un clone propre), sans relancer le juge entier.
        with open(isolated, "rb") as fb:
            blob_sha = hashlib.sha256(fb.read()).hexdigest()
        keep_dir = os.path.join(ROOT, "data", "blobs")
        os.makedirs(keep_dir, exist_ok=True)
        kept = os.path.join(keep_dir, f"{name}.bin")
        shutil.copyfile(isolated, kept)
        with np.load(out) as z:
            got = {k: z[k] for k in z.files}

    missing = [k for k in canon.KEYS if k not in got]
    equal = not missing and all(np.array_equal(np.asarray(ref[k]), np.asarray(got[k])) for k in canon.KEYS)
    got_hash = canon.digest(got) if not missing else None
    ok = equal and got_hash == ref_hash

    code_bytes = code_size(cand)
    total = data_bytes + code_bytes
    E = len(ref["pre"])
    res = dict(candidat=name, valide=ok, manquants=missing,
               octets_donnees=data_bytes, octets_code=code_bytes, octets_total=total,
               sha256_blob=blob_sha, blob_conserve=os.path.relpath(kept, ROOT).replace("\\", "/"),
               bits_par_arete=8 * total / E, sha256_attendu=ref_hash, sha256_obtenu=got_hash,
               temps_encodage_s=round(t_enc, 1), temps_decodage_s=round(t_dec, 1))
    if record:
        res["gain_vs_record"] = record / total
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
