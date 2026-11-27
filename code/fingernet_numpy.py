"""FingerNet (Tang, Gao, Feng & Liu, IJCB 2017) - pure NumPy inference.

FingerNet is a deep multi-task ConvNet that predicts, from a raw fingerprint image, the orientation
field, the segmentation mask, an enhanced image and the minutiae (location, direction, score).
This file re-implements the deploy-time forward pass in NumPy so it runs without PyTorch/TensorFlow,
using the released pre-trained weights (PyTorch port: github.com/andreigor/FingerNet-Pytorch-Tensorflow,
original: github.com/592692070/FingerNet). The .pth checkpoint is read directly from its zip/pickle format.

extract(gray_uint8) -> dict(mnt=(N,4) [x, y, direction(rad, 0..2pi), score], seg=mask, ori=..., quality=...)
"""
import os
import pickle
import zipfile

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
try:
    from scipy.signal.windows import gaussian
except ImportError:  # NumPy-only environments
    def gaussian(M, std):
        n = np.arange(M) - (M - 1) / 2.0
        return np.exp(-0.5 * (n / std) ** 2)

DT = np.float32


# ----------------------------------------------------------------------------- checkpoint loading
def load_pth(path):
    """Read a PyTorch state_dict (.pth, zip format) into {name: np.ndarray} without torch."""
    zf = zipfile.ZipFile(path)
    root = [n for n in zf.namelist() if n.endswith("data.pkl")][0].rsplit("/", 1)[0]
    dmap = {"DoubleStorage": np.float64, "FloatStorage": np.float32, "LongStorage": np.int64,
            "IntStorage": np.int32, "HalfStorage": np.float16, "BoolStorage": np.bool_}

    class Storage:
        def __init__(self, dtype, key):
            self.dtype, self.key = dtype, key

    def rebuild_tensor(storage, offset, size, stride, *args):
        buf = np.frombuffer(zf.read(f"{root}/data/{storage.key}"), dtype=storage.dtype)
        if len(size) == 0:
            return buf[offset].copy()
        item = buf.itemsize
        return np.lib.stride_tricks.as_strided(buf[offset:], shape=size,
                                               strides=[s * item for s in stride]).copy()

    def rebuild_parameter(data, *args):
        return data

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                return rebuild_tensor
            if name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
                return rebuild_parameter
            if name == "OrderedDict":
                import collections
                return collections.OrderedDict
            if name in dmap:
                return name
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, stype, key, _loc, _n = pid
            return Storage(dmap[stype if isinstance(stype, str) else stype], key)

    return U(zf.open(f"{root}/data.pkl")).load()


# ----------------------------------------------------------------------------- layers
def conv2d(x, w, b=None, dil=1):
    """'same' convolution, stride 1. x: (C,H,W), w: (O,C,kh,kw)."""
    o, c, kh, kw = w.shape
    if kh == 1 and kw == 1:
        y = np.tensordot(w[:, :, 0, 0], x, axes=(1, 0))
    else:
        eh, ew = (kh - 1) * dil + 1, (kw - 1) * dil + 1
        ph, pw = (eh - 1) // 2, (ew - 1) // 2
        xp = np.pad(x, ((0, 0), (ph, eh - 1 - ph), (pw, ew - 1 - pw)))
        win = sliding_window_view(xp, (eh, ew), axis=(1, 2))[:, :, :, ::dil, ::dil]  # C,H,W,kh,kw
        H, W = x.shape[1:]
        y = np.zeros((o, H, W), DT)
        # chunk over rows to bound memory
        step = max(1, int(2.5e7 // (c * kh * kw * W)))
        wm = w.reshape(o, -1)
        for r in range(0, H, step):
            col = win[:, r:r + step].transpose(1, 2, 0, 3, 4).reshape(-1, c * kh * kw)
            y[:, r:r + step] = (col @ wm.T).T.reshape(o, -1, W)
    if b is not None:
        y += b[:, None, None]
    return y.astype(DT, copy=False)


def maxpool2(x):
    c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, :h2 * 2, :w2 * 2].reshape(c, h2, 2, w2, 2).max(axis=(2, 4))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class FingerNet:
    def __init__(self, pth):
        sd = load_pth(pth)
        self.p = {k: np.asarray(v).astype(DT) for k, v in sd.items() if np.asarray(v).dtype != np.int64}
        g = gaussian(181, 3)
        lab = np.arange(1, 180, 2)
        delta = np.abs(lab[:, None] - lab[None, :]).astype(int)
        delta = (np.minimum(delta, 180 - delta) + 90).astype(int)
        self.glabel = g[delta].astype(DT)  # (90 in, 90 out), symmetric

    def cbp(self, name, x, dil=1):
        p = self.p
        y = conv2d(x, p[f"{name}.conv2d.weight"], p[f"{name}.conv2d.bias"], dil)
        m, v = p[f"{name}.bn.running_mean"], p[f"{name}.bn.running_var"]
        y = (y - m[:, None, None]) / np.sqrt(v[:, None, None] + 1e-3) * p[f"{name}.bn.weight"][:, None, None] \
            + p[f"{name}.bn.bias"][:, None, None]
        a = p[f"{name}.prelu.weight"][:, None, None]
        return np.maximum(y, 0) + a * np.minimum(y, 0)

    def conv(self, name, x):
        return conv2d(x, self.p[f"{name}.weight"], self.p[f"{name}.bias"])

    def forward(self, x):
        """x: (H,W) float in [0,1], H and W multiples of 8."""
        m, var = x.mean(), x.var(ddof=1)
        bn = np.where(x > m, 1, -1) * np.sqrt((x - m) ** 2 / var)
        c = bn[None].astype(DT)
        c = self.cbp("conv1_1", c); c = self.cbp("conv1_2", c); c = maxpool2(c)
        c = self.cbp("conv2_1", c); c = self.cbp("conv2_2", c); c = maxpool2(c)
        c = self.cbp("conv3_1", c); c = self.cbp("conv3_2", c); c = self.cbp("conv3_3", c); c = maxpool2(c)
        ori, seg = 0, 0
        for i, d in ((1, 1), (2, 4), (3, 8)):
            s = self.cbp(f"conv4_{i}", c, dil=d)
            ori = ori + self.conv(f"ori_{i}_2", self.cbp(f"convori_{i}_1", s))
            seg = seg + self.conv(f"seg_{i}_2", self.cbp(f"convseg_{i}_1", s))
        ori1 = sigmoid(ori)
        seg = sigmoid(seg)
        # enhancement: orientation-selected Gabor responses
        peak = np.tensordot(self.glabel.T, ori1, axes=(1, 0))
        peak = peak / (peak.max(0, keepdims=True) + 1e-7)
        peak = np.where(peak > 0.999, peak, 0)
        peak = peak / (peak.sum(0, keepdims=True) + 1e-7)
        up_ori = peak.repeat(8, 1).repeat(8, 2)
        up_seg = (seg / (1 + np.abs(seg))).repeat(8, 1).repeat(8, 2)
        xin = x[None].astype(DT)
        real = (self.conv("enh_img_real_1", xin) * up_ori).sum(0, keepdims=True)
        imag = (self.conv("enh_img_imag_1", xin) * up_ori).sum(0, keepdims=True)
        enh = np.arctan2(imag, real + 1e-7)
        mc = np.concatenate([enh, up_seg], 0).astype(DT)
        mc = maxpool2(self.cbp("convmnt_1_1", mc))
        mc = maxpool2(self.cbp("convmnt_2_1", mc))
        mc = maxpool2(self.cbp("convmnt_3_1", mc))
        mo = sigmoid(self.conv("mnt_o_1_2", self.cbp("convmnt_o_1_1", np.concatenate([mc, ori1], 0))))
        mw = sigmoid(self.conv("mnt_w_1_2", self.cbp("convmnt_w_1_1", mc)))
        mh = sigmoid(self.conv("mnt_h_1_2", self.cbp("convmnt_h_1_1", mc)))
        ms = sigmoid(self.conv("mnt_s_1_2", self.cbp("convmnt_s_1_1", mc)))
        return dict(real=real[0], ori=ori1, seg=seg[0], mo=mo, mw=mw, mh=mh, ms=ms[0])

    def extract(self, gray, thresh=0.5):
        h, w = gray.shape
        py, px = 8 - h % 8, 8 - w % 8
        img = np.pad(gray, ((py, 0), (px, 0)), constant_values=255).astype(DT) / 255.0
        o = self.forward(img)
        seg = cv2.morphologyEx(np.round(o["seg"]).astype(np.uint8), cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        s = o["ms"] * seg
        rr, cc = np.where(s > thresh)
        mnt = np.zeros((len(rr), 4), np.float32)
        if len(rr):
            mnt[:, 0] = cc * 8 + o["mw"].argmax(0)[rr, cc] - px
            mnt[:, 1] = rr * 8 + o["mh"].argmax(0)[rr, cc] - py
            ang = (o["mo"].argmax(0)[rr, cc] * 2 - 89.0) / 180 * np.pi
            mnt[:, 2] = np.where(ang < 0, ang + 2 * np.pi, ang)
            mnt[:, 3] = s[rr, cc]
            mnt = nms(mnt)
        quality = {"fg_area": float(seg.mean()), "mnt_score": float(mnt[:, 3].mean()) if len(mnt) else 0.0,
                   "n_mnt": int(len(mnt))}
        return {"mnt": mnt, "seg": seg, "quality": quality, "enh": o["real"][py:, px:]}


def _angd(a, b, period=2 * np.pi):
    d = np.abs(a - b) % period
    return np.minimum(d, period - d)


def nms(mnt, max_d=16, max_o=np.pi / 6):
    order = np.argsort(-mnt[:, 3])
    m = mnt[order]
    d = np.linalg.norm(m[:, None, :2] - m[None, :, :2], axis=2)
    close = (d <= max_d) & (_angd(m[:, None, 2], m[None, :, 2]) <= max_o)
    keep = np.ones(len(m), bool)
    for i in range(len(m)):
        if keep[i]:
            keep[i + 1:] &= ~close[i, i + 1:]
    return m[keep]
