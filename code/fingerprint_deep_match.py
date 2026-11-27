"""Matcher for FingerNet minutiae (directed minutiae: x, y, direction in [0, 2pi), score).

1. Local structure per minutia: its K nearest neighbours described by (distance, radial angle and
   direction difference, both relative to the minutia direction) - rotation/translation invariant.
2. The most similar local structures give candidate alignments (rotation from the two directions).
3. For each candidate, all minutiae are aligned, paired greedily (distance <= 15 px, direction <= 30 deg),
   the rigid transform is refined by least squares and pairing repeated.
4. Score = (sum of paired minutia confidences)^2 / (sum conf_A * sum conf_B) * 100   (larger = same finger)
"""
import cv2
import numpy as np

K = 5
TWO_PI = 2 * np.pi


def _ad(a, b):
    d = np.abs(a - b) % TWO_PI
    return np.minimum(d, TWO_PI - d)


def prepare(mnt, min_score=0.5):
    m = mnt[mnt[:, 3] >= min_score] if len(mnt) else mnt
    pts, ang, conf = m[:, :2].astype(np.float32), m[:, 2].astype(np.float32), m[:, 3].astype(np.float32)
    n = len(pts)
    desc = np.zeros((n, K, 3), np.float32)
    if n > K:
        d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        np.fill_diagonal(d, 1e9)
        nn = np.argsort(d, 1)[:, :K]
        v = pts[nn] - pts[:, None]
        desc[:, :, 0] = np.take_along_axis(d, nn, 1)
        desc[:, :, 1] = (np.arctan2(v[..., 1], v[..., 0]) - ang[:, None]) % TWO_PI
        desc[:, :, 2] = (ang[nn] - ang[:, None]) % TWO_PI
    return {"pts": pts, "ang": ang, "conf": conf, "desc": desc}


def _desc_cost(DA, DB):
    dd = np.abs(DA[:, None, :, None, 0] - DB[None, :, None, :, 0])
    a1 = _ad(DA[:, None, :, None, 1], DB[None, :, None, :, 1])
    a2 = _ad(DA[:, None, :, None, 2], DB[None, :, None, :, 2])
    return (dd / 8.0 + a1 / (np.pi / 12) + a2 / (np.pi / 12)).min(3).mean(2)


def _pair(pa, aa, pb, ab, dist_tol=15.0, ang_tol=np.pi / 6):
    d = np.linalg.norm(pa[:, None] - pb[None], axis=2)
    d = np.where((d < dist_tol) & (_ad(aa[:, None], ab[None]) < ang_tol), d, np.inf)
    pairs, ua, ub = [], set(), set()
    for idx in np.argsort(d, axis=None):
        i, j = divmod(int(idx), d.shape[1])
        if not np.isfinite(d[i, j]):
            break
        if i in ua or j in ub:
            continue
        ua.add(i), ub.add(j), pairs.append((i, j))
    return pairs


def match(A, B, n_candidates=10):
    na, nb = len(A["pts"]), len(B["pts"])
    if na <= K or nb <= K:
        return 0.0
    cost = _desc_cost(A["desc"], B["desc"])
    best, best_pairs = -1.0, []
    for idx in np.argsort(cost, axis=None)[:n_candidates]:
        i, j = divmod(int(idx), nb)
        rot = (B["ang"][j] - A["ang"][i]) % TWO_PI
        R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]], np.float32)
        t = B["pts"][j] - R @ A["pts"][i]
        pa, aa = A["pts"] @ R.T + t, (A["ang"] + rot) % TWO_PI
        pairs = _pair(pa, aa, B["pts"], B["ang"])
        if len(pairs) >= 3:
            ia, ib = np.array(pairs).T
            M, _ = cv2.estimateAffinePartial2D(A["pts"][ia], B["pts"][ib], method=cv2.LMEDS)
            if M is not None:
                s = np.hypot(M[0, 0], M[1, 0])
                if 0.85 < s < 1.18:
                    r2 = np.arctan2(M[1, 0], M[0, 0])
                    pa2 = A["pts"] @ (M[:, :2] / s).T + M[:, 2]
                    p2 = _pair(pa2, (A["ang"] + r2) % TWO_PI, B["pts"], B["ang"])
                    if len(p2) >= len(pairs):
                        pairs = p2
        sc = sum(A["conf"][a] * B["conf"][b] for a, b in pairs)
        if sc > best:
            best = sc
    return float(100.0 * best ** 2 / (A["conf"].sum() * B["conf"].sum() + 1e-9))
