"""Deep-model score matrices.

  results/deep/scores_face.npz              ArcFace on ORL (clean)
  results/deep/scores_face_mask.npz         ArcFace on ORL, 50 % of captures masked (same seeds as classical)
  results/deep/scores_face_unc.npz          ArcFace on ORL, unconstrained captures (low-res p=.5, mask p=.3)
  results/deep/scores_fingerprint.npz       FingerNet minutiae + deep-minutiae matcher, FVC2002 DB3_A
  results/deep/scores_fingerprint_partial.npz   same on random partial impressions
Usage: python compute_scores_deep.py [face|face_unc|fingerprint|fingerprint_partial|all] [n_workers]
"""
import os, sys, time
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import degrade  # noqa: E402
OUT = os.path.join(ROOT, "results", "deep"); os.makedirs(OUT, exist_ok=True)
FACE_DIR = os.path.join(ROOT, "data", "face", "ORL")
FP_DIR = os.path.join(ROOT, "data", "fingerprint", "FVC2002_DB3_A")
N_FP = int(os.environ.get("N_FP", 40))


def face(mask, unc=False):
    import face_deep
    fd = face_deep.FaceDeep()
    fd.fallback_lmk = np.load(os.path.join(ROOT, "models", "orl_mean_landmarks.npy"))
    flags, qimg = [], []
    import face_matcher
    subj, samp, E, norm, dsc, crops = [], [], [], [], [], []
    t = time.time()
    for s in range(1, 41):
        for k in range(1, 11):
            img = cv2.imread(os.path.join(FACE_DIR, f"s{s}", f"{k}.pgm"), cv2.IMREAD_GRAYSCALE)
            rng = np.random.default_rng(s * 100 + k)
            fl = {"lowres": False, "mask": False, "face_px": 0}
            if unc:
                img, fl = degrade.face_unconstrained(img, rng)
            elif mask and rng.random() < 0.5:
                img = degrade.face_mask(img, rng)
                fl["mask"] = True
            flags.append(fl)
            r = fd.extract(img)
            qimg.append((face_matcher.sharpness(img), face_matcher.quality(img), face_matcher.quality_composite(img)))
            if not r["detected"]:
                print("not detected", s, k)
            E.append(r["emb"]), norm.append(r["norm"]), dsc.append(r["det_score"]), crops.append(r["crop"])
            subj.append(s), samp.append(k)
    E = np.stack(E)
    S = E @ E.T
    np.fill_diagonal(S, np.nan)
    name = "scores_face_unc.npz" if unc else ("scores_face_mask.npz" if mask else "scores_face.npz")
    np.savez_compressed(os.path.join(OUT, name), S=S.astype(np.float32), subject=np.array(subj),
                        sample=np.array(samp), quality=np.array([q[2] for q in qimg]), emb_norm=np.array(norm),
                        q_sharp=np.array([q[0] for q in qimg]), q_occl=np.array([q[1] for q in qimg]),
                        det_score=np.array(dsc),
                        lowres=np.array([f["lowres"] for f in flags]), masked=np.array([f["mask"] for f in flags]),
                        face_px=np.array([f["face_px"] for f in flags]))
    cv2.imwrite(os.path.join(OUT, name.replace(".npz", "_aligned_examples.png")),
                np.hstack([crops[i] for i in range(0, 40, 4)]))
    print(f"[{name}] {time.time() - t:.0f}s", flush=True)


FEATS = None


def _init(feats):
    global FEATS
    FEATS = feats


def _row(i):
    import fingerprint_deep_match as fdm
    row = np.zeros(len(FEATS), np.float32)
    for j in range(i + 1, len(FEATS)):
        row[j] = fdm.match(FEATS[i], FEATS[j])
    return i, row


def fingerprint(partial, nw=2):
    from multiprocessing import Pool
    import fingerprint_deep_match as fdm
    mode = "partial" if partial else "clean"
    d = np.load(os.path.join(OUT, f"fingernet_{mode}.npz"), allow_pickle=True)
    feats = [fdm.prepare(m) for m in d["mnt"]]
    n = len(feats)
    S = np.zeros((n, n), np.float32)
    t = time.time()
    with Pool(nw, initializer=_init, initargs=(feats,)) as p:
        for c, (i, row) in enumerate(p.imap_unordered(_row, range(n), chunksize=4)):
            S[i] = row
            if c % 100 == 0:
                print(f"[fp {mode}] rows {c}/{n} {time.time() - t:.0f}s", flush=True)
    S = S + S.T
    np.fill_diagonal(S, np.nan)
    name = "scores_fingerprint_partial.npz" if partial else "scores_fingerprint.npz"
    np.savez_compressed(os.path.join(OUT, name), S=S, subject=d["subject"], sample=d["sample"],
                        n_minutiae=np.array([len(f["pts"]) for f in feats]), fg_area=d["fg_area"],
                        mnt_score=d["mnt_score"], area_frac=d["area_frac"])
    print(f"[fp {mode}] done {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if what in ("face", "all"):
        face(False); face(True)
    if what in ("face_unc", "all"):
        face(False, unc=True)
    if what in ("fingerprint", "all"):
        fingerprint(False, nw)
    if what in ("fingerprint_partial", "all"):
        fingerprint(True, nw)
