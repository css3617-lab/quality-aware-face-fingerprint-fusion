"""Compute full all-vs-all similarity matrices for both modalities.

Outputs (results/):
  scores_fingerprint.npz : S (800x800), subject (800,), sample (800,)   FVC2002 DB3_A
  scores_face.npz        : S (400x400), subject (400,), sample (400,)   ORL / AT&T
  scores_face_mask.npz            : same, each face image masked with prob. 0.5 (scenario S2)
  scores_fingerprint_partial.npz  : same, every fingerprint a random partial impression (scenario S3)
Usage: python compute_scores.py [face|fingerprint|face_mask|fingerprint_partial|all] [n_workers]
"""
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FP_DIR = os.path.join(ROOT, "data", "fingerprint", "FVC2002_DB3_A")
FACE_DIR = os.path.join(ROOT, "data", "face", "ORL")
OUT = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
import degrade  # noqa: E402
import face_matcher  # noqa: E402
import fingerprint_matcher as fpm  # noqa: E402

_FEATS = None


def _fp_extract(arg):
    path, partial_seed = arg
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    frac = 1.0
    if partial_seed is not None:
        img, frac = degrade.partial_fingerprint(img, np.random.default_rng(partial_seed))
    f = fpm.extract(img)
    f = {k: v for k, v in f.items() if not k.startswith("_")}
    f["frac"] = frac
    return f


def _fp_row(i):
    n = len(_FEATS)
    row = np.zeros(n, np.float32)
    for j in range(i + 1, n):
        row[j] = fpm.match(_FEATS[i], _FEATS[j])
    return i, row


def _init(feats):
    global _FEATS
    _FEATS = feats


def fingerprint(n_workers=2, partial=False):
    subj, samp, args = [], [], []
    for s in range(1, 101):
        for k in range(1, 9):
            subj.append(s), samp.append(k)
            args.append((os.path.join(FP_DIR, f"{s}_{k}.tif"), (s * 100 + k) if partial else None))
    t = time.time()
    with Pool(n_workers) as p:
        feats = p.map(_fp_extract, args)
    print(f"[fingerprint] features: {time.time() - t:.1f}s, mean minutiae {np.mean([len(f['pts']) for f in feats]):.1f}",
          flush=True)
    n = len(feats)
    S = np.zeros((n, n), np.float32)
    t = time.time()
    with Pool(n_workers, initializer=_init, initargs=(feats,)) as p:
        for c, (i, row) in enumerate(p.imap_unordered(_fp_row, range(n), chunksize=4)):
            S[i] = row
            if c % 100 == 0:
                print(f"[fingerprint] rows {c}/{n}  {time.time() - t:.0f}s", flush=True)
    # matcher is (near-)symmetric; symmetrize by averaging both directions where computed once
    S = S + S.T
    np.fill_diagonal(S, np.nan)
    name = "scores_fingerprint_partial.npz" if partial else "scores_fingerprint.npz"
    np.savez_compressed(os.path.join(OUT, name), S=S, subject=np.array(subj),
                        sample=np.array(samp), n_minutiae=np.array([len(f["pts"]) for f in feats]),
                        area_frac=np.array([f["frac"] for f in feats]))
    print(f"[fingerprint] done {time.time() - t:.0f}s", flush=True)


def face(mask=False):
    subj, samp, feats, qual = [], [], [], []
    for s in range(1, 41):
        for k in range(1, 11):
            img = cv2.imread(os.path.join(FACE_DIR, f"s{s}", f"{k}.pgm"), cv2.IMREAD_GRAYSCALE)
            rng = np.random.default_rng(s * 100 + k)
            if mask and rng.random() < 0.5:  # half of the captures are masked (mixed condition)
                img = degrade.face_mask(img, rng)
            feats.append(face_matcher.extract(img)), subj.append(s), samp.append(k)
            qual.append(face_matcher.quality(img))
    S = face_matcher.score_matrix(np.stack(feats))
    np.fill_diagonal(S, np.nan)
    name = "scores_face_mask.npz" if mask else "scores_face.npz"
    np.savez_compressed(os.path.join(OUT, name), S=S, subject=np.array(subj), sample=np.array(samp),
                        quality=np.array(qual))
    print("[face] done", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if what in ("face", "all"):
        face()
    if what in ("face_mask", "all"):
        face(mask=True)
    if what in ("fingerprint", "all"):
        fingerprint(nw)
    if what in ("fingerprint_partial", "all"):
        fingerprint(nw, partial=True)
