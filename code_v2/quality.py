"""No-reference quality measures computed on the 112x112 ArcFace-aligned face crop (NumPy/OpenCV only).

sharpness : log-variance of the Laplacian over the eye band  -> drops with blur / low resolution
occlusion : mean gradient energy of the lower face (mouth/chin) / upper face (eyes) -> drops under a mask
The composite face quality is min(sharpness/ref_s, occlusion/ref_o), the references being the medians on
enrolment-condition (clean) images.
"""
import cv2
import numpy as np


def face_quality_components(crop_bgr):
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sharp = float(np.log(cv2.Laplacian(g[36:64, 20:92], cv2.CV_32F).var() + 1e-6))
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    occl = float(grad[78:108, 30:82].mean() / (grad[36:64, 20:92].mean() + 1e-6))
    return sharp, occl


def composite(sharp, occl, ref_s, ref_o):
    return np.minimum(np.asarray(sharp) / ref_s, np.asarray(occl) / ref_o)
