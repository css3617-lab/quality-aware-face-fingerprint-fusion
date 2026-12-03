"""Significance tests that account for the dependence between repetitions (shared subjects).

Corrected resampled t-test (Nadeau & Bengio, Machine Learning 52:239-281, 2003):
    t = mean(d) / sqrt((1/J + n_test/n_train) * var(d)),  df = J - 1,
where d are the J paired per-repetition differences. With subject-disjoint halves n_test/n_train = 1.
Holm correction is applied within each family of comparisons. Writes results_extra/stats_corrected.json.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RX = os.path.join(ROOT, "results_extra")
SCN = {"A2": ("results", "D2_deep_face_unc"), "A4": ("results", "D4_deep_both"), "B1": ("results_v2", "V1_clean"),
       "B2": ("results_v2", "V2_face_degraded"), "B3": ("results_v2", "V3_fp_partial"), "B4": ("results_v2", "V4_both")}


def corrected_t(x, y, ratio=1.0):
    d = np.asarray(x, float) - np.asarray(y, float)
    J = len(d)
    v = d.var(ddof=1)
    if v == 0:
        return float(d.mean()), 1.0
    t = d.mean() / np.sqrt((1 / J + ratio) * v)
    return float(t), float(2 * tdist.sf(abs(t), J - 1))


def wil(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    m = len(ps)
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj.tolist()


def family(rows):
    """rows: list of dicts with keys x, y, ratio, label -> adds p_corr, p_corr_holm, p_wil, diff."""
    out = []
    for r in rows:
        t, p = corrected_t(r["x"], r["y"], r.get("ratio", 1.0))
        out.append(dict(label=r["label"], diff=float(np.mean(np.asarray(r["x"]) - np.asarray(r["y"]))), t=t, p_corr=p,
                        p_wil=wil(r["x"], r["y"])))
    adj = holm([o["p_corr"] for o in out])
    for o, a in zip(out, adj):
        o["p_corr_holm"] = a
    return out


S = {}
# ---- Section 5: QAG-W vs main baselines, family = 5 baselines per scenario -------------------------------
S["main"] = {}
for key, (base, sc) in SCN.items():
    d = pd.read_csv(os.path.join(ROOT, base, sc, "per_repetition_results.csv"))
    z = d[d.norm == "zscore"].pivot(index="rep", columns="method", values="EER")
    S["main"][key] = family([dict(label=b, x=z["QAG-W (proposed)"], y=z[b])
                             for b in ["SUM (w=0.5)", "Logistic Reg.", "GMM-LR", "OPT-W", "QCN-W"]])
    # GAR at FAR = 0.1 % and rank-1 vs OPT-W and GMM-LR (separate families)
    for metric in ("GAR_FAR01", "Rank1"):
        zz = d[d.norm == "zscore"].pivot(index="rep", columns="method", values=metric)
        S.setdefault(metric, {})[key] = family([dict(label=b, x=zz["QAG-W (proposed)"], y=zz[b])
                                                for b in ["SUM (w=0.5)", "Logistic Reg.", "GMM-LR", "OPT-W", "QCN-W"]])

# ---- 6.1 ablation: each variant vs full QAG-W; and Z+gate / QCN-W vs Z+OPT-W -----------------------------
ab = pd.read_csv(os.path.join(RX, "e1_ablation_all.csv"))
S["ablation"] = {}
for key in ["A2", "A4", "B1", "B2", "B3", "B4"]:
    pv = ab[ab.scenario == key].pivot(index="rep", columns="variant", values="EER")
    full = pv["QCN + gate (all q) = QAG-W"]
    rows = [dict(label=v, x=pv[v], y=full) for v in pv.columns if v != "QCN + gate (all q) = QAG-W"]
    rows += [dict(label="Z-gate vs Z-OPT-W", x=pv["Z + gate (all q)"], y=pv["Z + OPT-W"]),
             dict(label="QCN-W vs Z-OPT-W", x=pv["QCN + OPT-W (QCN-W)"], y=pv["Z + OPT-W"])]
    S["ablation"][key] = family(rows)

# ---- 6.3 DEV size: QAG-W vs OPT-W and vs GMM-LR at each size (ratio = n_test / n_train) -------------------
dv = pd.read_csv(os.path.join(RX, "e2_devsize_all.csv")).drop_duplicates(["scenario", "rep", "dev_subjects", "method"])
n_test = {"A2": 20, "A4": 20, "B3": 75, "B4": 75}
S["devsize"] = {}
for key, g in dv.groupby("scenario"):
    rows = []
    for k, h in g.groupby("dev_subjects"):
        pv = h.pivot(index="rep", columns="method", values="EER")
        for b in ("OPT-W", "GMM-LR"):
            rows.append(dict(label=f"{int(k)}|{b}", x=pv["QAG-W"], y=pv[b], ratio=n_test[key] / k))
    S["devsize"][key] = family(rows)

# ---- 6.4 strata: QAG-W vs OPT-W per stratum ------------------------------------------------------------------
st = pd.read_csv(os.path.join(RX, "e3_strata_all.csv"))
S["strata"] = {}
for (key, axis), g in st.groupby(["scenario", "axis"]):
    rows = []
    for k in range(3):
        pv = g[g.stratum == k].pivot(index="rep", columns="method", values="EER").dropna()
        rows.append(dict(label=str(k), x=pv["QAG-W"], y=pv["OPT-W"]))
    S["strata"][f"{key}|{axis}"] = family(rows)

# ---- 6.5 transfer -------------------------------------------------------------------------------------------
tr = pd.read_csv(os.path.join(RX, "e4_transfer_all.csv"))
SC_OF = {"A1": SCN.get("A1", ("results", "D1_deep_clean")), "A3": ("results", "D3_deep_fp_partial")}
S["transfer"] = {}
for (src, tgt), g in tr.groupby(["source", "target"]):
    base, sc = SCN.get(tgt) or SC_OF[tgt]
    ind = pd.read_csv(os.path.join(ROOT, base, sc, "per_repetition_results.csv"))
    ind = ind[ind.norm == "zscore"].pivot(index="rep", columns="method", values="EER")
    pv = g.pivot(index="rep", columns="method", values="EER")
    S["transfer"][f"{src}->{tgt}"] = family([
        dict(label="trQAG vs indQAG", x=pv["QAG-W (transferred)"], y=ind["QAG-W (proposed)"].loc[pv.index]),
        dict(label="trQAG vs trOPT", x=pv["QAG-W (transferred)"], y=pv["OPT-W (transferred)"]),
        dict(label="trQAG vs indOPT", x=pv["QAG-W (transferred)"], y=ind["OPT-W"].loc[pv.index])])

# ---- BSSR1 (if available) ------------------------------------------------------------------------------------
fb = os.path.join(RX, "e7_bssr1_all.csv")
if os.path.exists(fb):
    b = pd.read_csv(fb)
    S["bssr1"] = {}
    for (pair, mode), g in b.groupby(["pair", "mode"]):
        pv = g.pivot(index="rep", columns="method", values="EER")
        S["bssr1"][f"{pair}|{mode}"] = family([dict(label=m, x=pv[m], y=pv["SUM (Z)"])
                                                for m in ["SUM (tanh)", "EER-weighted", "OPT-W", "Logistic Reg.", "GMM-LR"]])
    S["bssr1_realvschim"] = {}
    for pair, g in b.groupby("pair"):
        rows = []
        for m, h in g.groupby("method"):
            pv = h.pivot(index="rep", columns="mode", values="EER")
            rows.append(dict(label=m, x=pv["chimeric"], y=pv["real"]))
        S["bssr1_realvschim"][pair] = family(rows)

json.dump(S, open(os.path.join(RX, "stats_corrected.json"), "w"), indent=1)


def show(fam, name):
    print(f"== {name}")
    for k, v in fam.items():
        print(" ", k, "; ".join(f"{o['label']}: d={o['diff']:+.3f} pc={o['p_corr']:.3g} pH={o['p_corr_holm']:.3g} pw={o['p_wil']:.2g}" for o in v))


if __name__ == "__main__":
    for k in ("main", "GAR_FAR01", "Rank1", "ablation", "transfer"):
        show(S[k], k)
