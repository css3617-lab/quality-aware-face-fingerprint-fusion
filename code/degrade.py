"""Synthetic quality degradations used to build the 'quality-imbalance' scenarios.

face_mask(img, rng)        : surgical-mask style occlusion of the lower face (nose tip downward)
partial_fingerprint(img, rng): partial-contact fingerprint - random window keeping 30-100 % of the area,
                               the rest replaced by sensor background, plus mild sensor noise
"""
import cv2
import numpy as np


def face_mask(img, rng):
    h, w = img.shape
    out = img.copy()
    top = int(h * rng.uniform(0.56, 0.62))  # roughly at the nose
    pts = np.array([[int(w * 0.08), top + int(h * 0.05)], [int(w * 0.30), top], [int(w * 0.70), top],
                    [int(w * 0.92), top + int(h * 0.05)], [int(w * 0.85), h], [int(w * 0.15), h]], np.int32)
    tone = int(rng.uniform(170, 225))
    cv2.fillPoly(out, [pts], tone)
    noise = rng.normal(0, 4, out.shape)
    m = np.zeros_like(img)
    cv2.fillPoly(m, [pts], 1)
    out = np.where(m > 0, np.clip(out + noise, 0, 255), out).astype(np.uint8)
    return out


def partial_fingerprint(img, rng, min_frac=0.30):
    h, w = img.shape
    frac = rng.uniform(min_frac, 1.0)
    side = np.sqrt(frac)
    ch, cw = int(h * side), int(w * side)
    y0 = rng.integers(0, h - ch + 1)
    x0 = rng.integers(0, w - cw + 1)
    bg = int(np.median(img[:10, :]))  # sensor background tone
    out = np.full_like(img, bg)
    out[y0:y0 + ch, x0:x0 + cw] = img[y0:y0 + ch, x0:x0 + cw]
    out = np.clip(out.astype(np.float32) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return out, frac


def face_lowres(img, rng, wpx=None):
    """Long-distance / surveillance capture: optical blur, down-sampling to `wpx` pixels face width,
    sensor noise, then up-sampling back (what a recogniser receives)."""
    h, w = img.shape
    wpx = int(rng.uniform(10, 18)) if wpx is None else wpx
    blur = cv2.GaussianBlur(img, (0, 0), 0.4 * w / wpx)
    small = cv2.resize(blur, (wpx, int(round(wpx * h / w))), interpolation=cv2.INTER_AREA)
    small = np.clip(small + rng.normal(0, 4, small.shape), 0, 255).astype(np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), wpx


def face_unconstrained(img, rng, p_lowres=0.5, p_mask=0.3):
    """Mixed real-world capture condition used with deep models: each capture independently becomes
    low-resolution (p=0.5, face width 10-17 px) and/or masked (p=0.3). Returns image and flags."""
    lr = rng.random() < p_lowres
    mk = rng.random() < p_mask
    out = img
    if mk:
        out = face_mask(out, rng)
    wpx = 0
    if lr:
        out, wpx = face_lowres(out, rng)
    return out, {"lowres": lr, "mask": mk, "face_px": wpx}
