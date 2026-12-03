"""Convert NIST BSSR1 Set 1 (fing_x_face) into data_bssr1/bssr1_set1_scores.npz.

Download bssr1.zip from https://www.nist.gov/itl/iad/btg/nist-biometric-scores-set-bssr1
(MD5 43f40a6383c8b7a485f17dcfc98ad7bb) and place it in data_bssr1/. The data are not redistributed here.
Each similarity file holds a header ("biometricscores.nist.gov 2004", N), N scores in enrollee order, and a trailer.
"""
import os
import re
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data_bssr1", "bssr1.zip")
z = zipfile.ZipFile(src)
R = "bssr1/fing_x_face/"


def rd(f):
    return re.findall(r'name="([^"]+)" subject_id="([^"]+)"', z.read(R + "sets/dos/" + f).decode())


E, U = rd("enrollees.xml"), rd("users.xml")
out = {}
for key, mod in [("faceC", "face/C"), ("faceG", "face/G"), ("fpL", "li/V"), ("fpR", "ri/V")]:
    M = np.zeros((len(U), len(E)), np.float32)
    for i, (name, _) in enumerate(U):
        tok = z.read(R + "sims/dos/" + mod + "/" + name).decode().split()
        assert int(tok[2]) == len(E) and len(tok) == 3 + len(E) + 2
        M[i] = [float(x) for x in tok[3:3 + len(E)]]
    out[key] = M
uid, eid = np.array([s for _, s in U]), np.array([s for _, s in E])
np.savez_compressed(os.path.join(ROOT, "data_bssr1", "bssr1_set1_scores.npz"), user_id=uid, enrollee_id=eid,
                    genuine=uid[:, None] == eid[None, :], **out)
print("written", {k: v.shape for k, v in out.items()})
