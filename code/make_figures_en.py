"""Figures for the paper (PNG, 300 dpi). Run after compute_scores*.py and fusion_experiment.py.
Output: results/figures/"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures_en")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, HERE)

for fam in ["DejaVu Sans"]:
    if any(fam in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "grid.color": "#e4e3df",
                     "grid.linewidth": 0.6, "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
# validated categorical order: blue, orange, aqua, yellow, magenta, green, violet, red
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GREY = "#0b0b0b", "#52514e", "#b7b6b0"
SCN_KO = {"S1_baseline": "S1 Clean", "S2_face_mask": "S2 Masked face", "S3_fp_partial": "S3 Partial fp.",
          "S4_both": "S4 Both", "D1_deep_clean": "D1 Clean", "D2_deep_face_unc": "D2 Degraded face",
          "D3_deep_fp_partial": "D3 Partial fp.", "D4_deep_both": "D4 Both degraded"}
KO = {"Face only": "Face only", "Fingerprint only": "Fingerprint only", "SUM (w=0.5)": "SUM", "MAX": "MAX",
      "MIN": "MIN", "PRODUCT": "PRODUCT", "EER-weighted": "EER-weighted", "d'-weighted": "d'-weighted",
      "FDR-weighted": "FDR-weighted", "Logistic Reg.": "Logistic reg.", "GMM-LR": "GMM-LR",
      "Quality-MLP": "Quality-MLP", "OPT-W": "OPT-W", "QCN-W": "QCN-W", "QAG-W (proposed)": "QAG-W (proposed)"}
DEEP = ["D1_deep_clean", "D2_deep_face_unc", "D3_deep_fp_partial", "D4_deep_both"]
CLAS = ["S1_baseline", "S2_face_mask", "S3_fp_partial", "S4_both"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def exists(sc):
    return os.path.exists(os.path.join(RES, sc, "per_repetition_results.csv"))


def gen_imp(path):
    d = np.load(os.path.join(RES, path))
    S, s = d["S"], d["subject"]
    iu = np.triu_indices(len(s), 1)
    y = (s[:, None] == s[None])[iu]
    return S[iu][y], S[iu][~y]


# ---------------------------------------------------------------------------- 1. samples
def fig_samples():
    import cv2
    import degrade
    fpd = os.path.join(ROOT, "data", "fingerprint", "FVC2002_DB3_A")
    fcd = os.path.join(ROOT, "data", "face", "ORL")
    mnt_c = np.load(os.path.join(RES, "deep", "fingernet_clean.npz"), allow_pickle=True)
    mnt_p = np.load(os.path.join(RES, "deep", "fingernet_partial.npz"), allow_pickle=True)
    fig, ax = plt.subplots(2, 4, figsize=(9.5, 5))
    face = cv2.imread(os.path.join(fcd, "s1", "1.pgm"), 0)
    lr, _ = degrade.face_lowres(face, np.random.default_rng(3), wpx=12)
    imgs = [face, degrade.face_mask(face, np.random.default_rng(1)), lr,
            degrade.face_lowres(degrade.face_mask(face, np.random.default_rng(2)), np.random.default_rng(4), 14)[0]]
    titles = ["Face: clean", "Synthetic mask", "Low resolution (12-px face)", "Mask + low resolution"]
    for a, im, t in zip(ax[0], imgs, titles):
        a.imshow(im, cmap="gray", vmin=0, vmax=255), a.set_title(t, loc="left", fontsize=9), a.axis("off")
    for a, (k, mset, partial, t) in zip(ax[1], [(1, mnt_c, False, "Clean + FingerNet minutiae"),
                                                (2, mnt_c, False, "Other impression"),
                                                (1, mnt_p, True, "Partial + minutiae"),
                                                (3, mnt_p, True, "Partial + minutiae")]):
        im = cv2.imread(os.path.join(fpd, f"1_{k}.tif"), 0)
        if partial:
            im = degrade.partial_fingerprint(im, np.random.default_rng(100 + k))[0]
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        m = mset["mnt"][k - 1]
        m = m[m[:, 3] >= 0.5]
        a.scatter(m[:, 0], m[:, 1], s=14, facecolors="none", edgecolors=C[7], linewidths=0.9)
        for x, y, o, _ in m:
            a.plot([x, x + 11 * np.cos(o)], [y, y + 11 * np.sin(o)], color=C[7], lw=0.9)
        a.set_title(t, loc="left", fontsize=9), a.axis("off")
    fig.tight_layout()
    save(fig, "fig1_samples.png")


# ---------------------------------------------------------------------------- 2. score distributions
def fig_distributions():
    panels = [("deep/scores_face.npz", "(a) ArcFace — clean", "Cosine similarity"),
              ("deep/scores_face_unc.npz", "(b) ArcFace — low-resolution/mask mix", "Cosine similarity"),
              ("deep/scores_fingerprint.npz", "(c) FingerNet — clean", "Minutiae matching score"),
              ("deep/scores_fingerprint_partial.npz", "(d) FingerNet — partial impressions", "Minutiae matching score")]
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.8))
    for a, (f, title, xl) in zip(ax.ravel(), panels):
        g, i = gen_imp(f)
        hi = np.percentile(np.r_[g, i], 99.7)
        bins = np.linspace(min(g.min(), i.min()), hi, 60)
        a.hist(i, bins=bins, density=True, color=C[1], alpha=0.75, label="Impostor", edgecolor="white",
               linewidth=0.4)
        a.hist(g, bins=bins, density=True, color=C[0], alpha=0.75, label="Genuine", edgecolor="white",
               linewidth=0.4)
        a.set_title(title, loc="left", fontsize=10)
        a.set_xlabel(xl, fontsize=9), a.set_ylabel("Density", fontsize=9)
        a.grid(axis="y")
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "fig2_score_distributions.png")


# ---------------------------------------------------------------------------- 3. EER vs weight
def fig_eer_vs_weight(scs=("D2_deep_face_unc", "D4_deep_both"), norm="zscore"):
    scs = [s for s in scs if exists(s)]
    fig, axs = plt.subplots(1, len(scs), figsize=(5 * len(scs), 3.6))
    axs = np.atleast_1d(axs)
    for a, sc in zip(axs, scs):
        J = json.load(open(os.path.join(RES, sc, "eer_vs_weight_curves.json")))
        w = np.array(J["w_grid"])
        cur = [c for c in J["curves"] if c["norm"] == norm]
        dev = np.array([c["dev"] for c in cur]) * 100
        tst = np.array([c["test"] for c in cur]) * 100
        wl = pd.read_csv(os.path.join(RES, sc, "learned_weights.csv"))
        wl = wl[wl.norm == norm]
        for arr, col, lab in [(dev, C[6], "DEV (training)"), (tst, C[2], "TEST (evaluation)")]:
            m, s = arr.mean(0), arr.std(0)
            a.fill_between(w, m - s, m + s, color=col, alpha=0.15, linewidth=0)
            a.plot(w, m, color=col, lw=2, label=lab)
        a.set_ylim(0, min(35, a.get_ylim()[1]))
        top = a.get_ylim()[1]
        a.axvline(0.5, color=INK2, lw=1, ls=":")
        a.text(0.5, top * 0.97, " SUM", color=INK2, fontsize=8, va="top")
        wo = wl.w_fp_opt.mean()
        a.axvline(wo, color=C[2], lw=1, ls="--")
        a.text(wo, top * 0.86, f" optimal w*={wo:.2f}", color=INK, fontsize=8, va="top")
        a.set_xlabel("Fingerprint weight $w_p$  (face weight = 1 − $w_p$)")
        a.set_ylabel("EER (%)")
        a.set_title(f"{SCN_KO[sc]} — EER vs. fixed weight", loc="left", fontsize=10)
        a.grid(axis="y")
        a.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "fig3_eer_vs_weight.png")


# ---------------------------------------------------------------------------- 4. ROC
def fig_roc(scs=DEEP, fname="fig4_roc_deep.png"):
    scs = [s for s in scs if exists(s)]
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 7.2), sharey=True)
    axs = axs.ravel()
    for a, sc in zip(axs, scs):
        z = np.load(os.path.join(RES, sc, "pooled_test_scores_zscore.npz"))
        for name, col, ls in [("Face only", C[0], "-"), ("Fingerprint only", C[1], "-"),
                              ("SUM (w=0.5)", C[3], "--"), ("Quality-MLP", C[4], "--"),
                              ("QAG-W (proposed)", C[2], "-")]:
            # pooled over repetitions: each repetition's scores are on its own scale, so the pooled curve
            # is a conservative summary; per-repetition metrics are in the tables
            fpr, tpr, _ = roc_curve(z[f"{name}__y"], z[f"{name}__s"])
            a.plot(np.maximum(fpr, 1e-5) * 100, tpr * 100, color=col, lw=1.8, ls=ls, label=KO[name])
        a.set_xscale("log")
        a.set_xlim(1e-2, 100), a.set_ylim(30, 100.5)
        a.set_xlabel("FAR (%)")
        a.set_title(SCN_KO[sc], loc="left", fontsize=10)
        a.grid(True)
    axs[0].set_ylabel("GAR (%)"), axs[2].set_ylabel("GAR (%)")
    axs[-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, fname)


# ---------------------------------------------------------------------------- 5. method comparison
def fig_methods(sc, fname, norm="zscore"):
    df = pd.read_csv(os.path.join(RES, sc, "per_repetition_results.csv"))
    df = df[df.norm == norm]
    order = [m for m in KO if m in set(df.method)]
    g = df.groupby("method").EER.agg(["mean", "std"]).reindex(order)
    cols = {"Face only": C[0], "Fingerprint only": C[1], "Quality-MLP": C[4], "QAG-W (proposed)": C[2]}
    cl = [cols.get(o, GREY) for o in order]
    fig, a = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(order))
    a.bar(x, g["mean"], width=0.62, color=cl, edgecolor="white", linewidth=2, yerr=g["std"],
          error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    for xi, m, s in zip(x, g["mean"], g["std"]):
        a.text(xi, m + s + 0.25, f"{m:.2f}", ha="center", fontsize=7.5, color=INK)
    a.set_xticks(x, [KO[o] for o in order], rotation=35, ha="right", fontsize=8.5)
    a.set_ylabel("EER (%)  ↓")
    a.set_title(f"{SCN_KO[sc]} — EER by method (TEST, mean ± 1 s.d.)", loc="left", fontsize=10.5)
    a.grid(axis="y")
    save(fig, fname)


# ---------------------------------------------------------------------------- 6. scenario summary
def fig_scenarios(scs=DEEP, fname="fig6_scenarios_deep.png", norm="zscore"):
    scs = [s for s in scs if exists(s)]
    meths = ["Face only", "Fingerprint only", "SUM (w=0.5)", "GMM-LR", "Quality-MLP", "QAG-W (proposed)"]
    cols = [C[0], C[1], C[3], C[6], C[4], C[2]]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    for a, metric, yl in [(axs[0], "EER", "EER (%)  ↓"), (axs[1], "Rank1", "Rank-1 identification rate (%)  ↑")]:
        width = 0.13
        for k, (m, col) in enumerate(zip(meths, cols)):
            vals, errs = [], []
            for sc in scs:
                d = pd.read_csv(os.path.join(RES, sc, "per_repetition_results.csv"))
                d = d[(d.norm == norm) & (d.method == m)][metric]
                vals.append(d.mean()), errs.append(d.std())
            xs = np.arange(len(scs)) + (k - (len(meths) - 1) / 2) * width
            a.bar(xs, vals, width=width * 0.92, color=col, edgecolor="white", linewidth=1, yerr=errs,
                  error_kw=dict(ecolor=INK2, lw=0.6, capsize=1.5), label=KO[m])
        a.set_xticks(np.arange(len(scs)), [SCN_KO[s] for s in scs], fontsize=9)
        a.set_ylabel(yl)
        a.grid(axis="y")
        if metric == "Rank1":
            a.set_ylim(40, 101)
    axs[0].set_title("EER per scenario", loc="left", fontsize=10.5)
    axs[1].set_title("Rank-1 identification per scenario", loc="left", fontsize=10.5)
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=6, frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, fname)


# ---------------------------------------------------------------------------- 7. classical vs deep
def fig_classical_vs_deep(norm="zscore"):
    pairs = [(c, d) for c, d in zip(CLAS, DEEP) if exists(c) and exists(d)]
    if not pairs:
        return
    fig, a = plt.subplots(figsize=(8.5, 3.6))
    labs = ["Fingerprint only", "Face only", "QAG-W fusion"]
    x = np.arange(len(pairs))
    width = 0.13
    k = 0
    for gen, scs_idx, alpha in [("Classical", 0, 0.45), ("Deep", 1, 1.0)]:
        for m, col, lab in [("Fingerprint only", C[1], labs[0]), ("Face only", C[0], labs[1]),
                            ("QAG-W (proposed)", C[2], labs[2])]:
            vals = []
            for p in pairs:
                d = pd.read_csv(os.path.join(RES, p[scs_idx], "per_repetition_results.csv"))
                vals.append(d[(d.norm == norm) & (d.method == m)].EER.mean())
            a.bar(x + (k - 2.5) * width, vals, width * 0.92, color=col, alpha=alpha, edgecolor="white",
                  label=f"{gen}: {lab}")
            k += 1
    a.set_xticks(x, [f"{SCN_KO[c][:2]}/{SCN_KO[d][:2]}" for c, d in pairs])
    a.set_ylabel("EER (%)  ↓")
    a.set_title("Classical vs. deep recognizers (light = classical, dark = deep)", loc="left", fontsize=10.5)
    a.grid(axis="y")
    a.set_ylim(0, 30)
    a.text(0.995, 0.97, "D1, D3: deep face-only and fused EER = 0%", transform=a.transAxes, ha="right", va="top",
           fontsize=8, color=INK2)
    a.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig7_classical_vs_deep.png")


# ---------------------------------------------------------------------------- 8. quality gating
def fig_gating(sc="D4_deep_both"):
    path = os.path.join(RES, sc, "qag_gating_rep0.npz")
    if not os.path.exists(path):
        return
    z = np.load(path)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(z["w"]), min(4000, len(z["w"])), replace=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7))
    sca = axs[0].scatter(z["q_face_min"][idx], z["q_fp"][idx], c=z["w"][idx], cmap="viridis", s=7, vmin=0, vmax=1)
    axs[0].set_xlabel("Face quality $q_f$ (pair minimum)"), axs[0].set_ylabel("Fingerprint quality $q_p$ (#minutiae, pair min.)")
    axs[0].set_title("Learned fingerprint weight $w_p$ vs. quality", loc="left", fontsize=10)
    cb = fig.colorbar(sca, ax=axs[0])
    cb.set_label("$w_p$")
    axs[1].hist(z["w"], bins=40, color=C[2], edgecolor="white", linewidth=0.4)
    axs[1].set_xlabel("$w_p$ (per-comparison weight)"), axs[1].set_ylabel("Number of comparisons")
    axs[1].set_title("Distribution of per-comparison weights (TEST, rep. 1)", loc="left", fontsize=10)
    axs[1].grid(axis="y")
    fig.tight_layout()
    save(fig, "fig8_quality_gating.png")


if __name__ == "__main__":
    fig_samples()
    fig_distributions()
    fig_eer_vs_weight()
    fig_roc(DEEP, "fig4_roc_deep.png")
    fig_methods("D2_deep_face_unc", "fig5a_methods_D2.png")
    fig_methods("D4_deep_both", "fig5b_methods_D4.png")
    fig_scenarios(DEEP, "fig6_scenarios_deep.png")
    fig_scenarios(CLAS, "figS1_scenarios_classical.png")
    fig_classical_vs_deep()
    fig_gating()
    print("figures ->", FIG)
