"""Run FingerNet (NumPy) on FVC2002 DB3_A, clean and partial-impression versions; save minutiae.
Output: results/deep/fingernet_{clean,partial}.npz  (mnt: object array of (N,4), quality fields)
Usage: python extract_fingernet.py clean|partial [n_workers]"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import degrade, fingernet_numpy as fn  # noqa: E402
FP_DIR = os.path.join(ROOT, "data", "fingerprint", "FVC2002_DB3_A")
OUT = os.path.join(ROOT, "results", "deep"); os.makedirs(OUT, exist_ok=True)
NET = None


def init():
    global NET
    NET = fn.FingerNet(os.path.join(ROOT, "models", "fingernet.pth"))


def work(arg):
    s, k, partial = arg
    img = cv2.imread(os.path.join(FP_DIR, f"{s}_{k}.tif"), cv2.IMREAD_GRAYSCALE)
    frac = 1.0
    if partial:
        img, frac = degrade.partial_fingerprint(img, np.random.default_rng(s * 100 + k))
    r = NET.extract(img)
    return s, k, r["mnt"], r["quality"], frac


if __name__ == "__main__":
    mode = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    args = [(s, k, mode == "partial") for s in range(1, 101) for k in range(1, 9)]
    t = time.time(); res = []
    with Pool(nw, initializer=init) as p:
        for i, r in enumerate(p.imap(work, args, chunksize=2)):
            res.append(r)
            if i % 80 == 0:
                print(f"[{mode}] {i}/{len(args)} {time.time() - t:.0f}s", flush=True)
    mnt = np.empty(len(res), object); mnt[:] = [r[2] for r in res]
    np.savez_compressed(os.path.join(OUT, f"fingernet_{mode}.npz"), mnt=mnt,
                        subject=np.array([r[0] for r in res]), sample=np.array([r[1] for r in res]),
                        fg_area=np.array([r[3]["fg_area"] for r in res]),
                        mnt_score=np.array([r[3]["mnt_score"] for r in res]),
                        n_mnt=np.array([r[3]["n_mnt"] for r in res]), area_frac=np.array([r[4] for r in res]))
    print(f"[{mode}] done {time.time() - t:.0f}s", flush=True)
