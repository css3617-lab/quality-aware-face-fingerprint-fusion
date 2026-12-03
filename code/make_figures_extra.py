"""Figures for the additional experiments (results_extra/ and pooled TEST scores). Output: results_extra/figures/"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RX = os.path.join(ROOT, "results_extra")
FIG = os.path.join(RX, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False, "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "grid.color": "#e4e3df",
                     "grid.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight"})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#8a8984"
COL = {"Face only": C[0], "Fingerprint only": C[1], "SUM (w=0.5)": C[3], "SUM (Z)": C[3], "Logistic Reg.": C[5],
       "GMM-LR": C[6], "OPT-W": GREY, "QCN-W": C[4], "QAG-W (proposed)": C[2], "QAG-W": C[2]}
LBL = {"Face only": "Face only", "Fingerprint only": "Fingerprint only", "SUM (w=0.5)": "Sum rule", "SUM (Z)": "Sum rule",
       "Logistic Reg.": "Logistic reg.", "GMM-LR": "GMM-LR", "OPT-W": "OPT-W", "QCN-W": "QCN-W",
       "QAG-W (proposed)": "QAG-W", "QAG-W": "QAG-W"}
PANELS = [("results", "D2_deep_face_unc", "A2 Degraded face"), ("results", "D4_deep_both", "A4 Both degraded"),
          ("results_v2", "V3_fp_partial", "B3 Partial fingerprint"), ("results_v2", "V4_both", "B4 Both degraded")]
TICKS = [0.0001, 0.001, 0.01, 0.05, 0.2, 0.4]
TLAB = ["0.01", "0.1", "1", "5", "20", "40"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def fig_det():
    """DET curves averaged over repetitions at fixed FAR values (FRR averaged across the 30 TEST sets)."""
    meths = ["Face only", "Fingerprint only", "SUM (w=0.5)", "Logistic Reg.", "GMM-LR", "OPT-W", "QAG-W (proposed)"]
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.9), sharey=True)
    lo, hi = norm.ppf(5e-5), norm.ppf(0.5)
    far_grid = np.logspace(np.log10(5e-5), np.log10(0.5), 120)
    for a, (base, sc, title) in zip(axs, PANELS):
        d = np.load(os.path.join(ROOT, base, sc, "pooled_test_scores_zscore.npz"))
        for m in meths:
            y, s = d[f"{m}__y"].astype(bool), d[f"{m}__s"]
            n = len(y) // 30
            frr = []
            for r in range(30):
                fpr, tpr, _ = roc_curve(y[r * n:(r + 1) * n], s[r * n:(r + 1) * n])
                frr.append(np.interp(far_grid, fpr, 1 - tpr))
            f = np.mean(frr, 0)
            k = (f > 0)
            a.plot(norm.ppf(far_grid[k]), norm.ppf(np.clip(f[k], 1e-6, 1)), color=COL[m], lw=2.2 if "QAG" in m else 1.5,
                   ls="--" if m in ("Face only", "Fingerprint only") else "-", label=LBL[m])
        a.plot([lo, hi], [lo, hi], color="#d0cfca", lw=0.8, zorder=0)
        a.set_xlim(lo, hi), a.set_ylim(norm.ppf(1e-4), hi)
        a.set_xticks(norm.ppf(TICKS)), a.set_xticklabels(TLAB)
        a.set_yticks(norm.ppf(TICKS)), a.set_yticklabels(TLAB)
        a.grid(True), a.set_title(title, fontsize=10)
        a.set_xlabel("FAR (%)")
    axs[0].set_ylabel("FRR (%), mean over 30 TEST sets")
    axs[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "Fig_DET.png")


def fig_devsize():
    d = pd.read_csv(os.path.join(RX, "e2_devsize_all.csv")).drop_duplicates(["scenario", "rep", "dev_subjects", "method"])
    meths = ["SUM (Z)", "OPT-W", "Logistic Reg.", "GMM-LR", "QCN-W", "QAG-W"]
    order = [("A2", "A2 Degraded face"), ("A4", "A4 Both degraded"), ("B3", "B3 Partial fingerprint"),
             ("B4", "B4 Both degraded")]
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.6))
    for a, (key, title) in zip(axs, order):
        g = d[d.scenario == key]
        for m in meths:
            h = g[g.method == m].groupby("dev_subjects").EER.agg(["mean", "std", "count"])
            se = h["std"] / np.sqrt(h["count"])
            a.plot(h.index, h["mean"], marker="o", ms=4, color=COL[m], lw=2.2 if m == "QAG-W" else 1.4, label=LBL[m])
            a.fill_between(h.index, h["mean"] - se, h["mean"] + se, color=COL[m], alpha=0.12, lw=0)
        a.set_title(title, fontsize=10), a.grid(True)
        a.set_xlabel("DEV subjects")
    axs[0].set_ylabel("TEST EER (%)")
    axs[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "Fig_devsize.png")


def fig_strata():
    d = pd.read_csv(os.path.join(RX, "e3_strata_all.csv"))
    meths = ["SUM (Z)", "OPT-W", "Logistic Reg.", "QAG-W"]
    panels = [("A2", "face", "A2: face-quality stratum"), ("A4", "fingerprint", "A4: minutia-count stratum"),
              ("B3", "fingerprint", "B3: minutia-count stratum"), ("B4", "fingerprint", "B4: minutia-count stratum")]
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.5))
    w = 0.19
    for a, (key, axis, title) in zip(axs, panels):
        g = d[(d.scenario == key) & (d.axis == axis)]
        for k, m in enumerate(meths):
            h = g[g.method == m].groupby("stratum").EER.agg(["mean", "std", "count"])
            xs = np.arange(3) + (k - 1.5) * w
            a.bar(xs, h["mean"], w * 0.92, color=COL[m], edgecolor="white", lw=0.8,
                  yerr=h["std"] / np.sqrt(h["count"]), error_kw=dict(lw=0.8, capsize=1.5, ecolor="#52514e"),
                  label=LBL[m])
        a.set_xticks(range(3)), a.set_xticklabels(["low", "medium", "high"])
        a.set_title(title, fontsize=10), a.grid(True, axis="y"), a.set_axisbelow(True)
        a.set_xlabel("Pair quality (DEV tertiles)")
    axs[0].set_ylabel("TEST EER within stratum (%)")
    axs[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "Fig_strata.png")



def fig_l2():
    import json
    X = json.load(open(os.path.join(RX, "extra_numbers.json")))
    lams = ["0.0", "0.001", "0.01", "0.1", "1.0"]
    labs = ["0", "10⁻³", "10⁻²", "10⁻¹", "1"]
    sc = [("A2", C[0]), ("A4", C[6]), ("B3", C[1]), ("B4", C[2])]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for key, cl in sc:
        ref = X["ablation"][key]["Z + OPT-W"]["mean"]
        rel = [100 * (X["l2"][key][l]["EER"] / ref - 1) for l in lams]
        sd = [X["l2"][key][l]["w_std"] for l in lams]
        axs[0].plot(range(5), rel, marker="o", ms=4.5, color=cl, lw=1.8, label=key)
        axs[1].plot(range(5), sd, marker="o", ms=4.5, color=cl, lw=1.8, label=key)
    axs[0].axhline(0, color="#8a8984", lw=0.9, ls="--")
    axs[0].text(4.05, 0.6, "OPT-W level", fontsize=8, color="#52514e", ha="right", va="bottom")
    axs[0].set_ylabel("EER change vs. OPT-W (%)")
    axs[1].set_ylabel("s.d. of per-comparison weight")
    for a, t in zip(axs, ["(a) TEST EER relative to the best fixed weight", "(b) Spread of the learned gate weights"]):
        a.set_xticks(range(5)), a.set_xticklabels(labs), a.set_xlabel("Gate regularization λ")
        a.grid(True), a.set_title(t, fontsize=10), a.axvline(2, color="#d0cfca", lw=4, zorder=0)
    axs[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "Fig_l2.png")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["det", "devsize", "strata", "l2"]:
        globals()[f"fig_{name}"]()
        print("done", name)
