"""Deep face recognition: SCRFD face detector + ArcFace (ResNet-50, WebFace600K) embeddings.

Models: InsightFace 'buffalo_l' pack (ONNX, run with onnxruntime on CPU)
  det_10g.onnx   - SCRFD-10GF detector, 5 facial landmarks       (Guo et al., ICLR 2022)
  w600k_r50.onnx - ArcFace ResNet-50 trained on WebFace600K       (Deng et al., CVPR 2019; Zhu et al., CVPR 2021)

Pipeline: pad + detect -> 5-point similarity alignment to the 112x112 ArcFace template -> 512-d embedding.
Score  : cosine similarity of L2-normalised embeddings.
Quality: L2 norm of the un-normalised embedding (feature-norm quality, as used by MagFace/AdaFace)
         and the detector confidence.
"""
import os

import cv2
import numpy as np
import onnxruntime as ort

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                     "models"))
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def _session(name):
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", 2))
    return ort.InferenceSession(os.path.join(MODEL_DIR, name), so, providers=["CPUExecutionProvider"])


class FaceDeep:
    def __init__(self):
        self.det = _session(os.path.join("insightface", "det_10g.onnx"))
        self.rec = _session(os.path.join("insightface", "w600k_r50.onnx"))
        self.det_in = self.det.get_inputs()[0].name
        self.rec_in = self.rec.get_inputs()[0].name
        self.fallback_lmk = None  # mean landmarks (relative), used when detection fails

    # ------------------------------------------------------------------ SCRFD
    def detect(self, bgr, size=640, thr=0.3):
        h, w = bgr.shape[:2]
        scale = size / max(h, w)
        rs = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))))
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[:rs.shape[0], :rs.shape[1]] = rs
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.det.run(None, {self.det_in: blob})
        best = None
        for k, stride in enumerate((8, 16, 32)):
            sc, bb, kp = outs[k][:, 0], outs[k + 3] * stride, outs[k + 6] * stride
            g = size // stride
            yy, xx = np.mgrid[:g, :g]
            centers = np.repeat(np.stack([xx.ravel(), yy.ravel()], 1) * stride, 2, axis=0).astype(np.float32)
            i = int(np.argmax(sc))
            if sc[i] >= thr and (best is None or sc[i] > best[0]):
                box = np.r_[centers[i] - bb[i, :2], centers[i] + bb[i, 2:]]
                lmk = centers[i] + kp[i].reshape(5, 2)
                best = (float(sc[i]), box / scale, lmk / scale)
        return best

    # ------------------------------------------------------------------ ArcFace
    def embed_aligned(self, bgr, lmk):
        M, _ = cv2.estimateAffinePartial2D(lmk.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
        crop = cv2.warpAffine(bgr, M, (112, 112), borderValue=0)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        f = self.rec.run(None, {self.rec_in: blob})[0][0]
        return f, crop

    def extract(self, gray, pad=0.5):
        """gray: face image (ORL style, tightly cropped). Returns dict(emb, norm, det_score, detected)."""
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        h, w = gray.shape
        ph, pw = int(h * pad), int(w * pad)
        padded = cv2.copyMakeBorder(bgr, ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=0)
        d = self.detect(padded)
        if d is not None:
            score, box, lmk = d
            detected = True
        else:
            score, detected = 0.0, False
            lmk = self.fallback_lmk * np.array([w, h], np.float32) + np.array([pw, ph], np.float32)
        f, crop = self.embed_aligned(padded, lmk)
        n = float(np.linalg.norm(f))
        rel = (lmk - np.array([pw, ph], np.float32)) / np.array([w, h], np.float32)
        return {"emb": f / (n + 1e-9), "norm": n, "det_score": score, "detected": detected, "lmk_rel": rel,
                "crop": crop}


def score_matrix(E):
    S = (E @ E.T).astype(np.float32)
    return S
