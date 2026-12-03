"""Further analyses of the main 30-repetition results (no new matching):
normalization x method EER, rank-1 identification, learned gate coefficients, paired per-repetition differences.
Adds keys 'norm', 'rank1', 'theta' to results_extra/extra_numbers.json and writes results_extra/figures/Fig_paired.png."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RX = os.path.join(ROOT, "results_extra")
SCN = {"A2": ("results", "D2_deep_face_unc"), "A4": ("results", "D4_deep_both"), "B1": ("results_v2", "V1_clean"),
       "B2": ("results_v2", "V2_face_degraded"), "B3": ("results_v2", "V3_fp_partial"), "B4": ("results_v2", "V4_both")}
X = json.load(open(os.path.join(RX, "extra_numbers.json")))


def per_rep(key):
    base, sc = SCN[key]
    return pd.read_csv(os.path.join(ROOT, base, sc, "per_repetition_results.csv"))


X["norm"], X["rank1"], X["theta"], X["gar1"] = {}, {}, {}, {}
for key in SCN:
    d = per_rep(key)
    X["norm"][key] = {m: {n: float(d[(d.method == m) & (d.norm == n)].EER.mean()) for n in ("minmax", "zscore", "tanh")}
                      for m in ["SUM (w=0.5)", "EER-weighted", "Logistic Reg.", "OPT-W", "QAG-W (proposed)"]}
    z = d[d.norm == "zscore"]
    X["rank1"][key] = {m: [float(g.Rank1.mean()), float(g.Rank1.std())] for m, g in z.groupby("method")}
    X["gar1"][key] = {m: float(g.GAR_FAR1.mean()) for m, g in z.groupby("method")}
    piv = z.pivot(index="rep", columns="method", values="Rank1")
    X["rank1"][key]["_p_qag_vs_optw"] = float(wilcoxon(piv["QAG-W (proposed)"], piv["OPT-W"]).pvalue) \
        if np.any(piv["QAG-W (proposed)"] != piv["OPT-W"]) else 1.0
    X["rank1"][key]["_p_qag_vs_sum"] = float(wilcoxon(piv["QAG-W (proposed)"], piv["SUM (w=0.5)"]).pvalue) \
        if np.any(piv["QAG-W (proposed)"] != piv["SUM (w=0.5)"]) else 1.0
    base, sc = SCN[key]
    w = pd.read_csv(os.path.join(ROOT, base, sc, "learned_weights.csv"))
    w = w[w.norm == "zscore"]
    th = np.array([[float(v) for v in t.split(",")] for t in w.qag_theta])
    X["theta"][key] = {"mean": th.mean(0).tolist(), "std": th.std(0, ddof=1).tolist(), "pos_frac": (th > 0).mean(0).tolist(),
                       "w_mean": float(w.qag_w_test_mean.mean()), "w_sd": float(w.qag_w_test_std.mean()),
                       "w_opt": float(w.w_fp_opt.mean()), "w_qcn": float(w.w_fp_qcn.mean())}
json.dump(X, open(os.path.join(RX, "extra_numbers.json"), "w"), indent=1)

# paired per-repetition differences ------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#52514e", "grid.color": "#e4e3df",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for a, (base_m, title) in zip(axs, [("SUM (w=0.5)", "QAG-W − sum rule"), ("OPT-W", "QAG-W − OPT-W"),
                                    ("GMM-LR", "QAG-W − GMM-LR")]):
    data, labs = [], []
    for key in [k for k in SCN if k != "B1"]:
        z = per_rep(key)
        z = z[z.norm == "zscore"].pivot(index="rep", columns="method", values="EER")
        diff = z["QAG-W (proposed)"] - z[base_m]
        v = (diff / z[base_m].mean() * 100).values
        data.append(np.clip(v, -100, 100))
        labs.append(key + ("*" if np.any(np.abs(v) > 100) else ""))
    a.axhline(0, color="#8a8984", lw=0.9, ls="--")
    bp = a.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                   medianprops=dict(color="#0b0b0b", lw=1.2), boxprops=dict(facecolor="#d6efe6", edgecolor="#52514e"),
                   whiskerprops=dict(color="#52514e"), capprops=dict(color="#52514e"))
    rng = np.random.default_rng(0)
    for k, v in enumerate(data):
        a.scatter(k + 1 + rng.uniform(-0.12, 0.12, len(v)), v, s=9, color="#1baf7a", alpha=0.75, lw=0, zorder=3)
    a.set_xticks(range(1, len(labs) + 1)), a.set_xticklabels(labs)
    a.set_ylim(-105, 105)
    a.set_title(title, fontsize=10), a.grid(True, axis="y"), a.set_axisbelow(True)
axs[0].set_ylabel("Relative EER difference (%)\n(negative favours QAG-W)")
fig.tight_layout()
fig.savefig(os.path.join(RX, "figures", "Fig_paired.png"))
print(json.dumps({k: X[k] for k in ("norm", "theta")}, indent=0)[:3000])
print({k: {m: round(v[0], 2) for m, v in X["rank1"][k].items() if not m.startswith("_")} for k in X["rank1"]})
print({k: (X["rank1"][k]["_p_qag_vs_optw"], X["rank1"][k]["_p_qag_vs_sum"]) for k in X["rank1"]})
