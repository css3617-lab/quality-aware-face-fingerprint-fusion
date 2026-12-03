"""Summarise results_extra/*_all.csv into results_extra/extra_numbers.json (numbers quoted in the manuscript)."""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RX = os.path.join(ROOT, "results_extra")
SCN = {"A1": ("results", "D1_deep_clean"), "A2": ("results", "D2_deep_face_unc"), "A3": ("results", "D3_deep_fp_partial"),
       "A4": ("results", "D4_deep_both"), "B1": ("results_v2", "V1_clean"), "B2": ("results_v2", "V2_face_degraded"),
       "B3": ("results_v2", "V3_fp_partial"), "B4": ("results_v2", "V4_both")}


def wp(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0


out = {}
# E1 ablation -----------------------------------------------------------------
d = pd.read_csv(os.path.join(RX, "e1_ablation_all.csv"))
out["ablation"] = {}
for sc, g in d.groupby("scenario"):
    pv = g.pivot(index="rep", columns="variant", values="EER")
    full = pv["QCN + gate (all q) = QAG-W"]
    out["ablation"][sc] = {v: {"mean": float(pv[v].mean()), "std": float(pv[v].std()),
                               "p_vs_full": wp(pv[v], full) if v != "QCN + gate (all q) = QAG-W" else None,
                               "gar01": float(g[g.variant == v].GAR_FAR01.mean())}
                           for v in pv.columns}
    out["ablation"][sc]["_p_zgate_vs_zopt"] = wp(pv["Z + gate (all q)"], pv["Z + OPT-W"])
    out["ablation"][sc]["_p_qcn_vs_zopt"] = wp(pv["QCN + OPT-W (QCN-W)"], pv["Z + OPT-W"])
# E3 strata --------------------------------------------------------------------
s = pd.read_csv(os.path.join(RX, "e3_strata_all.csv"))
out["strata"] = {}
for (sc, axis, m), g in s.groupby(["scenario", "axis", "method"]):
    out["strata"].setdefault(sc, {}).setdefault(axis, {})[m] = [float(g[g.stratum == k].EER.mean()) for k in range(3)]
# per-stratum significance QAG-W vs OPT-W
out["strata_p"] = {}
for (sc, axis), g in s.groupby(["scenario", "axis"]):
    for k in range(3):
        h = g[g.stratum == k].pivot(index="rep", columns="method", values="EER").dropna()
        out["strata_p"].setdefault(sc, {}).setdefault(axis, []).append(wp(h["QAG-W"], h["OPT-W"]) if len(h) > 5 else None)
# E5 L2 ------------------------------------------------------------------------
l = pd.read_csv(os.path.join(RX, "e5_l2_all.csv"))
out["l2"] = {sc: {str(k): {"EER": float(h.EER.mean()), "w_std": float(h.w_std.mean())} for k, h in g.groupby("l2")}
             for sc, g in l.groupby("scenario")}
# E2 DEV size --------------------------------------------------------------------
if os.path.exists(os.path.join(RX, "e2_devsize_all.csv")):
    e = pd.read_csv(os.path.join(RX, "e2_devsize_all.csv")).drop_duplicates(["scenario", "rep", "dev_subjects", "method"])
    out["devsize"] = {}
    for sc, g in e.groupby("scenario"):
        out["devsize"][sc] = {}
        for k, h in g.groupby("dev_subjects"):
            pv = h.pivot(index="rep", columns="method", values="EER")
            out["devsize"][sc][str(int(k))] = {m: float(pv[m].mean()) for m in pv.columns}
            out["devsize"][sc][str(int(k))]["_p_qag_vs_optw"] = wp(pv["QAG-W"], pv["OPT-W"])
            out["devsize"][sc][str(int(k))]["_p_qag_vs_gmm"] = wp(pv["QAG-W"], pv["GMM-LR"])
            out["devsize"][sc][str(int(k))]["_n_dev_genuine"] = float(h.n_dev_genuine.mean())
# E4 transfer -------------------------------------------------------------------
if os.path.exists(os.path.join(RX, "e4_transfer_all.csv")):
    t = pd.read_csv(os.path.join(RX, "e4_transfer_all.csv"))
    out["transfer"] = {}
    for (src, tgt), g in t.groupby(["source", "target"]):
        base, sc = SCN[tgt]
        ind = pd.read_csv(os.path.join(ROOT, base, sc, "per_repetition_results.csv"))
        ind = ind[ind.norm == "zscore"].pivot(index="rep", columns="method", values="EER")
        pv = g.pivot(index="rep", columns="method", values="EER")
        r = {m: float(pv[m].mean()) for m in pv.columns}
        r["in-domain OPT-W"] = float(ind["OPT-W"].mean())
        r["in-domain QAG-W"] = float(ind["QAG-W (proposed)"].mean())
        r["in-domain SUM"] = float(ind["SUM (w=0.5)"].mean())
        r["_p_tr_qag_vs_ind_qag"] = wp(pv["QAG-W (transferred)"], ind["QAG-W (proposed)"].loc[pv.index])
        r["_p_tr_qag_vs_tr_optw"] = wp(pv["QAG-W (transferred)"], pv["OPT-W (transferred)"])
        r["_p_tr_qag_vs_ind_optw"] = wp(pv["QAG-W (transferred)"], ind["OPT-W"].loc[pv.index])
        out["transfer"][f"{src}->{tgt}"] = r
# E6 cost ------------------------------------------------------------------------
if os.path.exists(os.path.join(RX, "e6_cost_B4.csv")):
    c = pd.read_csv(os.path.join(RX, "e6_cost_B4.csv"))
    out["cost"] = c.set_index("method").to_dict(orient="index")

with open(os.path.join(RX, "extra_numbers.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1)[:6000])
