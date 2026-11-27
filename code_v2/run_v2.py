"""v2 experiment, heavy stages - designed to run on the user's PC (Linux VM, 2 cores, NumPy/OpenCV/ONNX Runtime
only) in resumable time-boxed chunks: every call processes items until the time budget is used, caches each
result on disk and can simply be called again.

Data (relative to the project root, i.e. the parent of this folder)
  data_v2/face/LFW_deepfunneled/<identity>/*.jpg        152 identities with >= 6 images (1,173 images)
  data/fingerprint/FVC2002_DB3_A/{1..100}_{1..8}.tif     100 fingers (already processed in v1)
  data_v2/fingerprint/{FVC2000_DB1..3_B, FVC2002_DB3_B, FVC2004_DB1..4_B}/{101..110}_{1..8}.tif  80 fingers

Stages
  python run_v2.py face   [budget_s]   ArcFace embeddings, clean and unconstrained (low-res/mask) captures
  python run_v2.py fp     [budget_s]   FingerNet minutiae of the 640 new impressions, clean and partial
  python run_v2.py match  [budget_s]   minutiae matching of every pair involving a new impression
  python run_v2.py assemble            build results_v2/*.npz score matrices (re-uses the v1 DB3_A block)
  python run_v2.py status
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("ORT_THREADS", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(ROOT, "code"))
OUT = os.path.join(ROOT, "results_v2")
CACHE = os.path.join(OUT, "cache")
NEW_FP_DBS = ["FVC2002_DB3_B", "FVC2004_DB1_B", "FVC2004_DB2_B", "FVC2004_DB3_B", "FVC2004_DB4_B",
              "FVC2000_DB1_B", "FVC2000_DB2_B", "FVC2000_DB3_B"]
NW = 2


# ============================================================================ item lists
def face_items():
    base = os.path.join(ROOT, "data_v2", "face", "LFW_deepfunneled")
    ids = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    items = []
    for si, ident in enumerate(ids):
        for f in sorted(glob.glob(os.path.join(base, ident, "*.jpg"))):
            items.append((si, ident, f))
    return items


def fp_items():
    """All 1,440 impressions in a fixed order: DB3_A (v1 order) then the 8 B-sets."""
    items = []
    for s in range(1, 101):
        for k in range(1, 9):
            items.append(("FVC2002_DB3_A", s, k, os.path.join(ROOT, "data", "fingerprint", "FVC2002_DB3_A", f"{s}_{k}.tif")))
    for db in NEW_FP_DBS:
        for s in range(101, 111):
            for k in range(1, 9):
                items.append((db, s, k, os.path.join(ROOT, "data_v2", "fingerprint", db, f"{s}_{k}.tif")))
    return items


def fp_seed(db, s, k):
    if db == "FVC2002_DB3_A":
        return s * 100 + k  # identical to v1
    return (NEW_FP_DBS.index(db) + 1) * 100000 + s * 100 + k


def _save_npz(path, **kw):
    """atomic write: a job killed at the time limit never leaves a truncated cache file"""
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **kw)
    os.replace(tmp, path)


# ============================================================================ generic time-boxed runner
def run_boxed(func, todo, budget, init=None, initargs=(), chunk=2):
    t0 = time.time()
    done = 0
    if not todo:
        return 0
    with Pool(NW, initializer=init, initargs=initargs) as pool:
        it = pool.imap_unordered(func, todo, chunksize=chunk)
        try:
            for _ in it:
                done += 1
                if time.time() - t0 > budget:
                    break
        finally:
            pool.terminate()
    return done


# ============================================================================ face
_FD = None


def _face_init():
    global _FD
    import face_deep
    _FD = face_deep.FaceDeep()
    p = os.path.join(CACHE, "lfw_mean_landmarks.npy")
    _FD.fallback_lmk = np.load(p) if os.path.exists(p) else None


def detect_central(bgr_padded, center, size=640, thr=0.5):
    """SCRFD decoding that returns the detected face closest to `center` (LFW: the labelled person is
    the central face; other people in the background must not be picked)."""
    h, w = bgr_padded.shape[:2]
    scale = size / max(h, w)
    rs = cv2.resize(bgr_padded, (int(round(w * scale)), int(round(h * scale))))
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:rs.shape[0], :rs.shape[1]] = rs
    blob = cv2.dnn.blobFromImage(canvas, 1 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
    outs = _FD.det.run(None, {_FD.det_in: blob})
    cands = []
    for k, stride in enumerate((8, 16, 32)):
        sc, bb, kp = outs[k][:, 0], outs[k + 3] * stride, outs[k + 6] * stride
        g = size // stride
        yy, xx = np.mgrid[:g, :g]
        centers = np.repeat(np.stack([xx.ravel(), yy.ravel()], 1) * stride, 2, axis=0).astype(np.float32)
        for i in np.where(sc >= thr)[0]:
            box = np.r_[centers[i] - bb[i, :2], centers[i] + bb[i, 2:]] / scale
            lmk = (centers[i] + kp[i].reshape(5, 2)) / scale
            cands.append((float(sc[i]), box, lmk))
    if not cands:
        return None
    def key(c):  # distance of the box centre to the image centre, relative to box size; ties -> score
        bc = (c[1][:2] + c[1][2:]) / 2
        return np.linalg.norm(bc - center) / (c[1][2] - c[1][0] + 1e-6) - 0.1 * c[0]
    return min(cands, key=key)


def _face_one(bgr, lmk_fallback_abs=None, pad=0.2):
    import quality
    h, w = bgr.shape[:2]
    ph, pw = int(h * pad), int(w * pad)
    padded = cv2.copyMakeBorder(bgr, ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=0)
    d = detect_central(padded, np.array([pw + w / 2, ph + h / 2], np.float32))
    if d is not None:
        score, _, lmk = d
        detected = True
    else:
        score, detected = 0.0, False
        lmk = lmk_fallback_abs + np.array([pw, ph], np.float32)
    f, crop = _FD.embed_aligned(padded, lmk)
    n = float(np.linalg.norm(f))
    sharp, occl = quality.face_quality_components(crop)
    return dict(emb=(f / (n + 1e-9)).astype(np.float32), norm=n, det=score, detected=detected,
                lmk=(lmk - np.array([pw, ph], np.float32)).astype(np.float32), sharp=sharp, occl=occl), crop


def _face_job(arg):
    idx, si, ident, path = arg
    import degrade_v2
    out_c = os.path.join(CACHE, "face", f"{idx:05d}_clean.npz")
    out_u = os.path.join(CACHE, "face", f"{idx:05d}_unc.npz")
    bgr = cv2.imread(path)
    h, w = bgr.shape[:2]
    fb = _FD.fallback_lmk * np.array([w, h], np.float32) if _FD.fallback_lmk is not None else None
    if not os.path.exists(out_c):
        if fb is None:
            fb = np.array([[0.38, 0.45], [0.62, 0.45], [0.5, 0.56], [0.41, 0.66], [0.59, 0.66]], np.float32) * [w, h]
        r, _ = _face_one(bgr, fb)
        _save_npz(out_c, **r)
    rc = np.load(out_c)
    if not os.path.exists(out_u):
        rng = np.random.default_rng(10_000_000 + idx)
        img, fl = degrade_v2.face_unconstrained(bgr, rc["lmk"], rng)
        if fb is None:
            fb = rc["lmk"]
        r, crop = _face_one(img, fb)
        _save_npz(out_u, **r, lowres=fl["lowres"], mask=fl["mask"], face_px=fl["face_px"])
        if idx % 60 == 0:
            cv2.imwrite(os.path.join(CACHE, "face", f"example_{idx:05d}.jpg"), np.hstack([cv2.resize(img, (112, 112)), crop]))
    return idx


def stage_face(budget):
    os.makedirs(os.path.join(CACHE, "face"), exist_ok=True)
    items = face_items()
    # mean landmarks (relative) from the first 60 clean detections -> fallback for undetected faces
    p = os.path.join(CACHE, "lfw_mean_landmarks.npy")
    if not os.path.exists(p):
        _face_init()
        L = []
        for (_, _, path) in items[::20][:60]:
            bgr = cv2.imread(path)
            h, w = bgr.shape[:2]
            r, _ = _face_one(bgr, np.array([[0.38, 0.45], [0.62, 0.45], [0.5, 0.56], [0.41, 0.66], [0.59, 0.66]],
                                           np.float32) * [w, h])
            if r["detected"]:
                L.append(r["lmk"] / np.array([w, h], np.float32))
        np.save(p, np.mean(L, 0).astype(np.float32))
    todo = [(i, si, ident, path) for i, (si, ident, path) in enumerate(items)
            if not os.path.exists(os.path.join(CACHE, "face", f"{i:05d}_unc.npz"))]
    n = run_boxed(_face_job, todo, budget, init=_face_init, chunk=2)
    return f"face: processed {n}, remaining {len(todo) - n} of {len(items)}"


# ============================================================================ fingerprint (FingerNet)
_NET = None


def _fp_init():
    global _NET
    import fingernet_numpy as fn
    _NET = fn.FingerNet(os.path.join(ROOT, "models", "fingernet.pth"))


def _fp_job(arg):
    idx, db, s, k, path, cond = arg
    import degrade_v2
    out = os.path.join(CACHE, f"fp_{cond}", f"{idx:05d}.npz")
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    frac = 1.0
    if cond == "partial":
        img, frac = degrade_v2.partial_fingerprint(img, np.random.default_rng(fp_seed(db, s, k)))
    r = _NET.extract(img)
    _save_npz(out, mnt=r["mnt"], fg_area=r["quality"]["fg_area"], mnt_score=r["quality"]["mnt_score"],
              n_mnt=r["quality"]["n_mnt"], frac=frac)
    return idx


def stage_fp(budget):
    items = fp_items()
    todo = []
    for cond in ("clean", "partial"):
        os.makedirs(os.path.join(CACHE, f"fp_{cond}"), exist_ok=True)
        for i, (db, s, k, path) in enumerate(items):
            if db == "FVC2002_DB3_A":
                continue  # v1 results are re-used
            if not os.path.exists(os.path.join(CACHE, f"fp_{cond}", f"{i:05d}.npz")):
                todo.append((i, db, s, k, path, cond))
    # big images first so that the last chunks are short
    todo.sort(key=lambda a: -os.path.getsize(a[4]))
    n = run_boxed(_fp_job, todo, budget, init=_fp_init, chunk=1)
    return f"fp: processed {n}, remaining {len(todo) - n} of 1280"


# ============================================================================ matching
_FEATS = None


def _load_minutiae(cond):
    items = fp_items()
    v1 = np.load(os.path.join(ROOT, "results", "deep", f"fingernet_{cond}.npz"), allow_pickle=True)
    mnts = []
    for i, (db, s, k, _) in enumerate(items):
        if db == "FVC2002_DB3_A":
            mnts.append(v1["mnt"][i])
        else:
            mnts.append(np.load(os.path.join(CACHE, f"fp_{cond}", f"{i:05d}.npz"))["mnt"])
    return mnts


def _match_init(cond):
    global _FEATS
    import fingerprint_deep_match as fdm
    _FEATS = [fdm.prepare(m) for m in _load_minutiae(cond)]


def _match_job(arg):
    i, cond = arg
    import fingerprint_deep_match as fdm
    n = len(_FEATS)
    row = np.full(n, np.nan, np.float32)
    for j in range(i + 1, n):
        if i >= 800 or j >= 800:
            row[j] = fdm.match(_FEATS[i], _FEATS[j])
    path = os.path.join(CACHE, f"rows_{cond}", f"{i:05d}.npy")
    np.save(path[:-4] + ".tmp.npy", row)
    os.replace(path[:-4] + ".tmp.npy", path)
    return i


def stage_match(budget):
    t0 = time.time()
    msg = []
    for cond in ("clean", "partial"):
        d = os.path.join(CACHE, f"rows_{cond}")
        os.makedirs(d, exist_ok=True)
        # rows with the most work first (row i has 1439-i comparisons, rows >= 800 all need work)
        todo = [(i, cond) for i in range(1440) if not os.path.exists(os.path.join(d, f"{i:05d}.npy"))]
        if not todo:
            msg.append(f"{cond}: done")
            continue
        left = budget - (time.time() - t0)
        if left < 20:
            msg.append(f"{cond}: remaining {len(todo)}")
            continue
        n = run_boxed(_match_job, todo, left, init=_match_init, initargs=(cond,), chunk=1)
        msg.append(f"{cond}: processed {n}, remaining {len(todo) - n}")
    return "match: " + "; ".join(msg)


# ============================================================================ assemble
def stage_assemble():
    os.makedirs(OUT, exist_ok=True)
    import quality
    # ---------------- faces
    items = face_items()
    for cond in ("clean", "unc"):
        R = [np.load(os.path.join(CACHE, "face", f"{i:05d}_{cond}.npz")) for i in range(len(items))]
        E = np.stack([r["emb"] for r in R])
        S = (E @ E.T).astype(np.float32)
        np.fill_diagonal(S, np.nan)
        sharp = np.array([float(r["sharp"]) for r in R])
        occl = np.array([float(r["occl"]) for r in R])
        if cond == "clean":
            ref = (float(np.median(sharp)), float(np.median(occl)))
            json.dump({"ref_sharp": ref[0], "ref_occl": ref[1]}, open(os.path.join(OUT, "face_quality_ref.json"), "w"))
        extra = {}
        if cond == "unc":
            extra = dict(lowres=np.array([bool(r["lowres"]) for r in R]), masked=np.array([bool(r["mask"]) for r in R]),
                         face_px=np.array([int(r["face_px"]) for r in R]))
        np.savez_compressed(os.path.join(OUT, f"scores_face_{cond}.npz"), S=S,
                            subject=np.array([it[0] for it in items]), identity=np.array([it[1] for it in items]),
                            quality=quality.composite(sharp, occl, *ref), q_sharp=sharp, q_occl=occl,
                            emb_norm=np.array([float(r["norm"]) for r in R]),
                            detected=np.array([bool(r["detected"]) for r in R]), **extra)
    # ---------------- fingerprints
    items = fp_items()
    for cond in ("clean", "partial"):
        v1 = np.load(os.path.join(ROOT, "results", "deep",
                                  "scores_fingerprint.npz" if cond == "clean" else "scores_fingerprint_partial.npz"))
        n = len(items)
        S = np.zeros((n, n), np.float32)
        for i in range(n):
            row = np.load(os.path.join(CACHE, f"rows_{cond}", f"{i:05d}.npy"))
            S[i] = np.nan_to_num(row, nan=0.0)
        S = S + S.T
        S[:800, :800] = v1["S"]
        np.fill_diagonal(S, np.nan)
        import fingerprint_deep_match as fdm
        mn = _load_minutiae(cond)
        n_min = np.array([len(fdm.prepare(m)["pts"]) for m in mn])
        dbs = [it[0] for it in items]
        finger = np.array([NEW_FP_DBS.index(it[0]) * 1000 + 1000 + it[1] if it[0] != "FVC2002_DB3_A" else it[1]
                           for it in items])
        np.savez_compressed(os.path.join(OUT, f"scores_fingerprint_{cond}.npz"), S=S, subject=finger,
                            sample=np.array([it[2] for it in items]), database=np.array(dbs), n_minutiae=n_min)
    return "assembled -> " + OUT


def status():
    f = len(glob.glob(os.path.join(CACHE, "face", "*_unc.npz")))
    pc = len(glob.glob(os.path.join(CACHE, "fp_clean", "*.npz")))
    pp = len(glob.glob(os.path.join(CACHE, "fp_partial", "*.npz")))
    rc = len(glob.glob(os.path.join(CACHE, "rows_clean", "*.npy")))
    rp = len(glob.glob(os.path.join(CACHE, "rows_partial", "*.npy")))
    return f"status: face {f}/{len(face_items())} | fingernet clean {pc}/640 partial {pp}/640 | match rows clean {rc}/1440 partial {rp}/1440"


if __name__ == "__main__":
    stage = sys.argv[1]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 150
    t = time.time()
    if stage == "face":
        print(stage_face(budget))
    elif stage == "fp":
        print(stage_fp(budget))
    elif stage == "match":
        print(stage_match(budget))
    elif stage == "assemble":
        print(stage_assemble())
    print(status(), f"| {time.time() - t:.0f}s")
