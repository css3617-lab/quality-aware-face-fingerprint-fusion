"""Synthetic degradations for in-the-wild face images (LFW) and multi-sensor fingerprints (NumPy/OpenCV only).

face_mask_lmk      : surgical-mask style occlusion placed with the 5 facial landmarks
face_lowres_scaled : long-distance capture - blur, down-sampling so that the FACE is `wpx` pixels wide,
                     sensor noise, bicubic up-sampling back to the original size
face_unconstrained : each capture independently low-res (p=0.5, face width 10-17 px) and/or masked (p=0.3)
partial_fingerprint: identical to degrade.partial_fingerprint (30-100 % of the area kept + noise)
"""
import cv2
import numpy as np


def face_mask_lmk(img, lmk, rng):
    """img: HxW(x3) uint8, lmk: 5x2 (left eye, right eye, nose, left mouth, right mouth)."""
    le, re, nose, lm, rm = lmk
    eye_d = np.linalg.norm(re - le)
    cx = (le[0] + re[0]) / 2
    top = nose[1] + rng.uniform(-0.05, 0.05) * eye_d
    bottom = (lm[1] + rm[1]) / 2 + 0.95 * eye_d
    half_top, half_bot = 1.15 * eye_d, 0.9 * eye_d
    pts = np.array([[cx - half_top * 1.05, top + 0.15 * eye_d], [cx - 0.45 * eye_d, top], [cx + 0.45 * eye_d, top],
                    [cx + half_top * 1.05, top + 0.15 * eye_d], [cx + half_bot, bottom], [cx - half_bot, bottom]],
                   np.int32)
    out = img.copy()
    tone = int(rng.uniform(170, 225))
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [pts], 1)
    noise = rng.normal(0, 4, img.shape[:2])
    shade = np.clip(tone + noise, 0, 255).astype(np.uint8)
    if out.ndim == 3:
        shade = shade[..., None].repeat(3, 2)
        out = np.where(m[..., None] > 0, shade, out)
    else:
        out = np.where(m > 0, shade, out)
    return out.astype(np.uint8)


def face_lowres_scaled(img, face_w, rng, wpx=None):
    wpx = int(rng.uniform(10, 18)) if wpx is None else wpx
    s = wpx / max(face_w, 1.0)
    h, w = img.shape[:2]
    blur = cv2.GaussianBlur(img, (0, 0), 0.4 / s)
    small = cv2.resize(blur, (max(2, int(round(w * s))), max(2, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    small = np.clip(small.astype(np.float32) + rng.normal(0, 4, small.shape), 0, 255).astype(np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), wpx


def face_unconstrained(img, lmk, rng, p_lowres=0.5, p_mask=0.3):
    lr = rng.random() < p_lowres
    mk = rng.random() < p_mask
    out, wpx = img, 0
    if mk:
        out = face_mask_lmk(out, lmk, rng)
    if lr:
        face_w = 2.3 * np.linalg.norm(lmk[1] - lmk[0])
        out, wpx = face_lowres_scaled(out, face_w, rng)
    return out, {"lowres": lr, "mask": mk, "face_px": wpx}


def partial_fingerprint(img, rng, min_frac=0.30):
    h, w = img.shape
    frac = rng.uniform(min_frac, 1.0)
    side = np.sqrt(frac)
    ch, cw = int(h * side), int(w * side)
    y0 = rng.integers(0, h - ch + 1)
    x0 = rng.integers(0, w - cw + 1)
    bg = int(np.median(img[:10, :]))
    out = np.full_like(img, bg)
    out[y0:y0 + ch, x0:x0 + cw] = img[y0:y0 + ch, x0:x0 + cw]
    out = np.clip(out.astype(np.float32) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return out, frac
