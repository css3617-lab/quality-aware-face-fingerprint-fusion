"""English figures for the revised manuscript (v1 = ORL/FVC2002 DB3_A, 40 subjects; v2 = LFW/multi-sensor FVC,
150 subjects). Output: results_v2/figures_en/"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R1, R2 = os.path.join(ROOT, "results"), os.path.join(ROOT, "results_v2")
FIG = os.path.join(R2, "figures_en")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False, "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "grid.color": "#e4e3df",
                     "grid.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight"})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GREY = "#0b0b0b", "#52514e", "#b7b6b0"
LBL = {"Face only": "Face only", "Fingerprint only": "Fingerprint only", "SUM (w=0.5)": "Sum rule",
       "Logistic Reg.": "Logistic reg.", "GMM-LR": "GMM-LR", "Quality-MLP": "Quality-MLP", "OPT-W": "OPT-W",
       "QCN-W": "QCN-W", "QAG-W (proposed)": "QAG-W"}
SC1 = {"D1_deep_clean": "A1 Clean", "D2_deep_face_unc": "A2 Degraded face", "D3_deep_fp_partial": "A3 Partial fp.",
       "D4_deep_both": "A4 Both degraded"}
SC2 = {"V1_clean": "B1 Clean", "V2_face_degraded": "B2 Degraded face", "V3_fp_partial": "B3 Partial fp.",
       "V4_both": "B4 Both degraded"}


def per_rep(base, sc):
    d = pd.read_csv(os.path.join(base, sc, "per_repetition_results.csv"))
    return d[d.norm == "zscore"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# ---------------------------------------------------------------- scenario summary for both datasets
def fig_scenarios():
    meths = ["Face only", "Fingerprint only", "SUM (w=0.5)", "GMM-LR", "OPT-W", "QCN-W", "QAG-W (proposed)"]
    cols = [C[0], C[1], C[3], C[6], GREY, C[4], C[2]]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for row, (base, scs, tag) in enumerate([(R1, SC1, "Dataset A (ORL + FVC2002 DB3_A, 40 subjects)"),
                                            (R2, SC2, "Dataset B (LFW + multi-sensor FVC, 150 subjects)")]):
        for col, (metric, yl) in enumerate([("EER", "EER (%)  ↓"), ("Rank1", "Rank-1 identification (%)  ↑")]):
            a = axs[row, col]
            width = 0.12
            for k, (m, cl) in enumerate(zip(meths, cols)):
                vals, errs = [], []
                for sc in scs:
                    d = per_rep(base, sc)
                    v = d[d.method == m][metric]
                    vals.append(v.mean()), errs.append(v.std())
                xs = np.arange(len(scs)) + (k - (len(meths) - 1) / 2) * width
                a.bar(xs, vals, width * 0.92, color=cl, edgecolor="white", linewidth=0.8, yerr=errs,
                      error_kw=dict(ecolor=INK2, lw=0.5, capsize=1.2), label=LBL[m])
            a.set_xticks(np.arange(len(scs)), list(scs.values()))
            a.set_ylabel(yl)
            a.grid(axis="y")
            if metric == "Rank1":
                a.set_ylim(40, 101)
            a.set_title(tag if col == 0 else "", loc="left", fontsize=10)
    h, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=7, frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "Fig_scenarios_both.png")


# ---------------------------------------------------------------- decomposition of the gain
def fig_gain_vs_imbalance():
    """(a) static re-weighting gain (OPT-W vs sum rule) against reliability imbalance;
    (b) additional gain of quality adaptation (QCN-W, QAG-W) over the best static weight (OPT-W)."""
    rows = []
    for base, scs, ds in [(R1, SC1, "A"), (R2, SC2, "B")]:
        for sc, name in scs.items():
            d = per_rep(base, sc)
            g = d.groupby("method").EER.mean()
            if g["SUM (w=0.5)"] < 0.05:
                continue  # saturated (all fusions at 0 % EER)
            sig = pd.read_csv(os.path.join(base, sc, "significance_wilcoxon.csv"))
            sig = sig[(sig.norm == "zscore") & (sig.proposed == "QAG-W (proposed)")].set_index("baseline")
            rows.append(dict(ds=ds, sc=name, ratio=np.log10(g["Face only"] / g["Fingerprint only"]),
                             sum=g["SUM (w=0.5)"], opt=g["OPT-W"], qcn=g["QCN-W"], qag=g["QAG-W (proposed)"],
                             static_gain=100 * (g["SUM (w=0.5)"] - g["OPT-W"]) / g["SUM (w=0.5)"],
                             qcn_gain=100 * (g["OPT-W"] - g["QCN-W"]) / g["OPT-W"],
                             qag_gain=100 * (g["OPT-W"] - g["QAG-W (proposed)"]) / g["OPT-W"],
                             p_qag_vs_opt=sig.loc["OPT-W", "p_value"], p_qag_vs_sum=sig.loc["SUM (w=0.5)", "p_value"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R2, "gain_decomposition.csv"), index=False)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
    a = axs[0]
    for ds, mk in (("A", "o"), ("B", "s")):
        s_ = df[df.ds == ds]
        a.scatter(s_.ratio, s_.static_gain, s=60, marker=mk, color=C[0] if ds == "A" else C[1], edgecolor="white",
                  label=f"Dataset {ds}")
        for _, r in s_.iterrows():
            a.annotate(r.sc.split()[0], (r.ratio, r.static_gain), textcoords="offset points",
                       xytext=(-16, 4) if r.sc.startswith("A4") else (6, -3), fontsize=8, color=INK2)
    a.axhline(0, color=INK2, lw=0.8)
    a.set_xlabel("Reliability imbalance  log10(EER_face / EER_fingerprint)")
    a.set_ylabel("EER reduction of OPT-W vs. sum rule (%)")
    a.set_title("(a) Gain from a static weight", loc="left", fontsize=10)
    a.grid(True)
    a.legend(frameon=False, fontsize=8)
    b = axs[1]
    x = np.arange(len(df))
    b.bar(x - 0.18, df.qcn_gain, 0.34, color=C[4], label="QCN-W vs. OPT-W", edgecolor="white")
    b.bar(x + 0.18, df.qag_gain, 0.34, color=C[2], label="QAG-W vs. OPT-W", edgecolor="white")
    for xi, (g_, p_) in enumerate(zip(df.qag_gain, df.p_qag_vs_opt)):
        star = "**" if p_ < 0.01 else ("*" if p_ < 0.05 else "n.s.")
        b.text(xi + 0.18, g_ + (0.4 if g_ >= 0 else -0.4), star, ha="center", va="bottom" if g_ >= 0 else "top",
               fontsize=8, color=INK)
    b.axhline(0, color=INK2, lw=0.8)
    b.set_xticks(x, [r.sc.split()[0] for _, r in df.iterrows()])
    b.set_ylabel("Additional EER reduction (%)")
    b.set_title("(b) Extra gain from quality adaptation (QAG-W vs. OPT-W: ** p<0.01, * p<0.05)", loc="left",
                fontsize=9.5)
    b.grid(axis="y")
    b.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "Fig_gain_decomposition.png")
    return df


# ---------------------------------------------------------------- EER vs fixed weight (dataset B)
def fig_weight_curves():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, sc in zip(axs, ["V2_face_degraded", "V4_both"]):
        J = json.load(open(os.path.join(R2, sc, "eer_vs_weight_curves.json")))
        w = np.array(J["w_grid"])
        cur = [c for c in J["curves"] if c["norm"] == "zscore"]
        for key, cl, lab in [("dev", C[6], "DEV (training)"), ("test", C[2], "TEST (evaluation)")]:
            arr = np.array([c[key] for c in cur]) * 100
            m, s = arr.mean(0), arr.std(0)
            a.fill_between(w, m - s, m + s, color=cl, alpha=0.15, linewidth=0)
            a.plot(w, m, color=cl, lw=2, label=lab)
        a.set_ylim(0, min(12, a.get_ylim()[1]))
        a.axvline(0.5, color=INK2, lw=1, ls=":")
        a.set_xlabel("Fingerprint weight $w_p$  (face weight = 1 − $w_p$)")
        a.set_ylabel("EER (%)")
        a.set_title(f"{SC2[sc]} — EER vs. fixed weight", loc="left", fontsize=10)
        a.grid(axis="y")
        a.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "Fig_weight_curves_B.png")


# ---------------------------------------------------------------- score distributions (dataset B)
def fig_distributions():
    panels = [("scores_face_clean.npz", "(a) ArcFace — LFW, clean", "Cosine similarity"),
              ("scores_face_unc.npz", "(b) ArcFace — LFW, low-res/mask mix", "Cosine similarity"),
              ("scores_fingerprint_clean.npz", "(c) FingerNet — multi-sensor FVC", "Minutiae matching score"),
              ("scores_fingerprint_partial.npz", "(d) FingerNet — partial impressions", "Minutiae matching score")]
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.8))
    for a, (f, title, xl) in zip(ax.ravel(), panels):
        d = np.load(os.path.join(R2, f))
        S, s = d["S"], d["subject"]
        iu = np.triu_indices(len(s), 1)
        y = (s[:, None] == s[None])[iu]
        g, i = S[iu][y], S[iu][~y]
        bins = np.linspace(min(g.min(), i.min()), np.percentile(np.r_[g, i], 99.7), 60)
        a.hist(i, bins=bins, density=True, color=C[1], alpha=0.75, label="Impostor", edgecolor="white", lw=0.3)
        a.hist(g, bins=bins, density=True, color=C[0], alpha=0.75, label="Genuine", edgecolor="white", lw=0.3)
        a.set_title(title, loc="left", fontsize=10)
        a.set_xlabel(xl, fontsize=9), a.set_ylabel("Density", fontsize=9)
        a.grid(axis="y")
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "Fig_distributions_B.png")


# ---------------------------------------------------------------- sample images (dataset B)
def fig_samples():
    import sys
    import cv2
    sys.path.insert(0, os.path.join(ROOT, "code_v2"))
    import degrade_v2
    base = os.path.join(ROOT, "data_v2", "face", "LFW_deepfunneled")
    ident = sorted(os.listdir(base))[0]
    f = sorted(os.listdir(os.path.join(base, ident)))[0]
    img = cv2.imread(os.path.join(base, ident, f))
    import face_deep
    lmk = face_deep.FaceDeep().detect(img)[2].astype(np.float32)
    rng = np.random.default_rng(1)
    face_w = 2.3 * np.linalg.norm(lmk[1] - lmk[0])
    ims = [img, degrade_v2.face_mask_lmk(img, lmk, rng), degrade_v2.face_lowres_scaled(img, face_w, rng, 12)[0],
           degrade_v2.face_lowres_scaled(degrade_v2.face_mask_lmk(img, lmk, rng), face_w, rng, 14)[0]]
    fps = []
    for db in ["FVC2000_DB1_B", "FVC2000_DB3_B", "FVC2004_DB1_B", "FVC2004_DB2_B", "FVC2004_DB3_B", "FVC2004_DB4_B"]:
        fps.append((db, cv2.imread(os.path.join(ROOT, "data_v2", "fingerprint", db, "101_1.tif"), 0)))
    fig, ax = plt.subplots(2, 6, figsize=(12, 4.4))
    titles = ["LFW clean", "Synthetic mask", "Low-res (12-px face)", "Mask + low-res"]
    for k in range(6):
        if k < 4:
            ax[0, k].imshow(cv2.cvtColor(ims[k], cv2.COLOR_BGR2RGB))
            ax[0, k].set_title(titles[k], loc="left", fontsize=8.5)
        ax[0, k].axis("off")
        ax[1, k].imshow(fps[k][1], cmap="gray", vmin=0, vmax=255)
        ax[1, k].set_title(fps[k][0].replace("_", " "), loc="left", fontsize=8.5)
        ax[1, k].axis("off")
    fig.tight_layout()
    save(fig, "Fig_samples_B.png")


if __name__ == "__main__":
    fig_scenarios()
    print(fig_gain_vs_imbalance())
    fig_weight_curves()
    fig_distributions()
    fig_samples()
    print("->", FIG)
