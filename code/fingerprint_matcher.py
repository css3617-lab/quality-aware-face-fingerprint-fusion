"""Minutiae-based fingerprint matcher (classical, no deep learning).

Pipeline
  1. Normalization + CLAHE
  2. Orientation field (gradient, doubled-angle smoothing) and ridge coherence
  3. Orientation-adaptive Gabor enhancement (Hong, Wan & Jain, 1998 - simplified)
  4. Segmentation from Gabor energy (Otsu) -> foreground mask
  5. Binarization -> skeleton (thinning) -> minutiae by crossing number
     (ridge ending CN=1, bifurcation CN=3), spurious/border minutiae removed
  6. Matching: local neighbour-structure descriptor (Jiang & Yau, 2000 style) gives
     candidate correspondences; each candidate defines a rigid alignment, refined by
     least squares; score = n_paired^2 / (n_A * n_B) * 100

The score is a similarity: larger = more likely same finger.
"""
import cv2
import numpy as np
from skimage.morphology import skeletonize

# ----------------------------------------------------------------------------- preprocessing


def normalize(img):
    img = img.astype(np.float32)
    n = (img - img.mean()) / (img.std() + 1e-6)
    n = np.clip(n * 40 + 128, 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(n)


def orientation_field(img, block=15):
    img = img.astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    gxx = cv2.boxFilter(gx * gx, -1, (block, block))
    gyy = cv2.boxFilter(gy * gy, -1, (block, block))
    gxy = cv2.boxFilter(gx * gy, -1, (block, block))
    c = cv2.GaussianBlur(gxx - gyy, (0, 0), 5)
    s = cv2.GaussianBlur(2 * gxy, (0, 0), 5)
    theta = (0.5 * np.arctan2(s, c) + np.pi / 2) % np.pi  # ridge orientation in [0, pi)
    coh = np.sqrt(c ** 2 + s ** 2) / (cv2.GaussianBlur(gxx + gyy, (0, 0), 5) + 1e-6)
    return theta, coh


def gabor_enhance(img, theta, n_orient=16, wavelength=8.5):
    src = img.astype(np.float32) - img.mean()
    angles = np.arange(n_orient) * np.pi / n_orient
    resp = []
    for a in angles:
        k = cv2.getGaborKernel((19, 19), sigma=4.0, theta=a, lambd=wavelength, gamma=1.0, psi=0)
        k -= k.mean()
        resp.append(cv2.filter2D(src, cv2.CV_32F, k))
    resp = np.stack(resp, 0)
    # Gabor 'theta' is the stripe normal; the stripe normal is ridge orientation + pi/2
    idx = np.round(((theta + np.pi / 2) % np.pi) / (np.pi / n_orient)).astype(int) % n_orient
    return np.take_along_axis(resp, idx[None], 0)[0]


def segment(enh, coh):
    energy = cv2.GaussianBlur(np.abs(enh), (0, 0), 8)
    e8 = cv2.normalize(energy, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(e8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (m > 0) & (coh > 0.1)
    m = m.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:  # keep the largest component and take its convex hull (fills the core region)
        big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        m = (lab == big).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(np.vstack(cnts))
        m = cv2.fillConvexPoly(np.zeros_like(m), hull, 1)
    return m


# ----------------------------------------------------------------------------- minutiae


def extract_minutiae(skel, mask, theta, border=14):
    sk = skel.astype(np.uint8)
    p = np.pad(sk, 1)
    # 8-neighbours in circular order
    nb = [p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2], p[1:-1, 0:-2], p[0:-2, 0:-2]]
    cn = sum(np.abs(nb[i].astype(int) - nb[(i + 1) % 8].astype(int)) for i in range(8)) // 2
    inner = cv2.erode(mask, np.ones((2 * border + 1, 2 * border + 1), np.uint8))
    ys, xs = np.where((sk == 1) & ((cn == 1) | (cn == 3)) & (inner > 0))
    typ = cn[ys, xs]
    pts = np.stack([xs, ys], 1).astype(np.float32)
    # remove spurious clusters (short spurs, bridges, broken ridges): drop minutiae closer than 8 px
    keep = np.ones(len(pts), bool)
    if len(pts) > 1:
        d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        np.fill_diagonal(d, 1e9)
        keep = d.min(1) >= 8
    pts, typ = pts[keep], typ[keep]
    ang = theta[pts[:, 1].astype(int), pts[:, 0].astype(int)] if len(pts) else np.zeros(0)
    return pts, ang.astype(np.float32), typ


def extract(img):
    norm = normalize(img)
    theta, coh = orientation_field(norm)
    enh = gabor_enhance(norm, theta)
    mask = segment(enh, coh)
    binar = (enh < 0) & (mask > 0)  # ridges are dark -> negative response
    binar = cv2.morphologyEx(binar.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    skel = skeletonize(binar > 0)
    pts, ang, typ = extract_minutiae(skel, mask, theta)
    return {"pts": pts, "ang": ang, "typ": typ, "desc": local_descriptors(pts, ang),
            "_mask": mask, "_skel": skel, "_enh": enh}


# ----------------------------------------------------------------------------- matching

K_NN = 5


def _angdiff(a, b):
    """Difference of undirected orientations (period pi), result in [0, pi/2]."""
    d = np.abs((a - b) % np.pi)
    return np.minimum(d, np.pi - d)


def local_descriptors(pts, ang, k=K_NN):
    n = len(pts)
    if n <= k:
        return np.zeros((n, k, 3), np.float32)
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(d, 1e9)
    nn = np.argsort(d, 1)[:, :k]
    desc = np.zeros((n, k, 3), np.float32)
    for i in range(n):
        j = nn[i]
        v = pts[j] - pts[i]
        desc[i, :, 0] = d[i, j]
        desc[i, :, 1] = (np.arctan2(v[:, 1], v[:, 0]) - ang[i]) % np.pi  # radial angle rel. to ridge
        desc[i, :, 2] = (ang[j] - ang[i]) % np.pi  # relative ridge orientation
    return desc


def _desc_dist(DA, DB):
    """Pairwise distance between every local structure in A and in B (order-free, min over neighbours)."""
    # shapes: (na,k,3), (nb,k,3) -> (na,nb,k,k)
    dd = np.abs(DA[:, None, :, None, 0] - DB[None, :, None, :, 0])
    a1 = _angdiff(DA[:, None, :, None, 1], DB[None, :, None, :, 1])
    a2 = _angdiff(DA[:, None, :, None, 2], DB[None, :, None, :, 2])
    cost = dd / 8.0 + a1 / (np.pi / 12) + a2 / (np.pi / 12)
    return cost.min(3).mean(2)


def _pair(pa, aa, pb, ab, dist_tol=13.0, ang_tol=np.pi / 7):
    d = np.linalg.norm(pa[:, None] - pb[None], axis=2)
    ok = (d < dist_tol) & (_angdiff(aa[:, None], ab[None]) < ang_tol)
    d = np.where(ok, d, np.inf)
    pairs = []
    used_a, used_b = set(), set()
    for idx in np.argsort(d, axis=None):
        i, j = divmod(int(idx), d.shape[1])
        if not np.isfinite(d[i, j]):
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i), used_b.add(j), pairs.append((i, j))
    return pairs


def _transform(pts, ang, R, t, rot):
    return pts @ R.T + t, (ang + rot) % np.pi


def match(A, B, n_candidates=12):
    na, nb = len(A["pts"]), len(B["pts"])
    if na <= K_NN or nb <= K_NN:
        return 0.0
    cost = _desc_dist(A["desc"], B["desc"])
    best = 0
    flat = np.argsort(cost, axis=None)[:n_candidates]
    for idx in flat:
        i, j = divmod(int(idx), nb)
        for flip in (0.0, np.pi):  # undirected orientation -> two possible rotations
            rot = (B["ang"][j] - A["ang"][i] + flip) % (2 * np.pi)
            R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]], np.float32)
            t = B["pts"][j] - R @ A["pts"][i]
            pa, aa = _transform(A["pts"], A["ang"], R, t, rot)
            pairs = _pair(pa, aa, B["pts"], B["ang"])
            if len(pairs) >= 3:  # least-squares refinement of the rigid transform
                ia, ib = np.array(pairs).T
                M, _ = cv2.estimateAffinePartial2D(A["pts"][ia], B["pts"][ib], method=cv2.LMEDS)
                if M is not None:
                    s = np.hypot(M[0, 0], M[1, 0])
                    if 0.85 < s < 1.18:
                        rot2 = np.arctan2(M[1, 0], M[0, 0])
                        pa, aa = _transform(A["pts"], A["ang"], M[:, :2] / s, M[:, 2], rot2)
                        pairs = _pair(pa, aa, B["pts"], B["ang"])
            best = max(best, len(pairs))
    return 100.0 * best * best / (na * nb)
