"""Face matcher (classical, training-free): multi-scale uniform LBP histograms.

Pipeline (Ahonen, Hadid & Pietikainen, 2006)
  1. Photometric normalization: histogram equalization
  2. Uniform LBP codes at two scales (P=8,R=1) and (P=8,R=2)
  3. Image divided into a 7x6 grid; per-cell 59-bin histograms concatenated
  4. Similarity = -(chi-square distance)  (larger = more likely same person)
"""
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

GRID = (7, 6)  # rows, cols


def _lbp_hist(img, P, R):
    codes = local_binary_pattern(img, P, R, method="nri_uniform")  # 59 labels for P=8
    n_bins = P * (P - 1) + 3
    h, w = img.shape
    gy, gx = GRID
    feats = []
    for r in range(gy):
        for c in range(gx):
            cell = codes[r * h // gy:(r + 1) * h // gy, c * w // gx:(c + 1) * w // gx]
            hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            feats.append(hist / (hist.sum() + 1e-9))
    return np.concatenate(feats)


def extract(img):
    img = cv2.resize(img, (92, 112))
    img = cv2.equalizeHist(img)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.concatenate([_lbp_hist(img, 8, 1), _lbp_hist(img, 8, 2)]).astype(np.float32)


def quality(img):
    """No-reference face quality in [0, ~1]: gradient energy of the lower face (mouth/chin) relative to
    the upper face (eyes). Occlusions such as masks remove lower-face texture and lower this value."""
    img = cv2.resize(img, (92, 112)).astype(np.float32)
    g = np.hypot(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))
    upper = g[20:55, 10:82].mean()
    lower = g[70:105, 20:72].mean()
    return float(lower / (upper + 1e-6))


def sharpness(img):
    """log variance of the Laplacian over the eye region: drops for blurred / low-resolution captures."""
    g = cv2.resize(img, (92, 112)).astype(np.float32)
    return float(np.log(cv2.Laplacian(g[15:60, 10:82], cv2.CV_32F).var() + 1e-6))


# reference values = medians on clean (enrolment-condition) ORL images
REF_SHARP, REF_OCCL = 6.77, 1.00


def quality_composite(img):
    """Image-based face quality in ~[0, 1+]: the worst of resolution/sharpness and occlusion cues."""
    return float(min(sharpness(img) / REF_SHARP, quality(img) / REF_OCCL))


def score_matrix(F):
    """Pairwise similarity (negative chi-square distance) for a feature matrix F (n, d)."""
    n = len(F)
    S = np.zeros((n, n), np.float32)
    for i in range(n):
        num = (F[i] - F) ** 2
        den = F[i] + F + 1e-9
        S[i] = -(num / den).sum(1)
    return S
