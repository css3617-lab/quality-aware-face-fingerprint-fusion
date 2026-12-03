"""Summaries for the revision experiments -> results_extra/rev_numbers.json (E7 BSSR1, E8 baselines, E9 selection)."""
import json
import os

import numpy as np
import pandas as pd

from stats_corrected import corrected_t, wil, holm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RX = os.path.join(ROOT, "results_extra")
OUT = {}


def cat(pat):
    import glob
    fs = sorted(f for f in glob.glob(os.path.join(RX, pat)) if not f.endswith("_all.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs])
    d.to_csv(os.path.join(RX, pat.replace("*", "all")), index=False)
    return d


# ---- E8
e8 = cat("e8_qbaselines_*.csv")
OUT["e8"] = {}
for sc, g in e8.groupby("scenario"):
    pv = g.pivot(index="rep", columns="method", values="EER")
    pg = g.pivot(index="rep", columns="method", values="GAR_FAR01")
    r = {m: {"EER": float(pv[m].mean()), "GAR01": float(pg[m].mean())} for m in pv.columns}
    fam = []
    for m in ["Q-LR-prod", "LR-QI", "QAG-W (emb. norm)", "Z-gate (emb. norm)"]:
        for ref in ["QAG-W", "Logistic Reg."]:
            t, pc = corrected_t(pv[m], pv[ref])
            fam.append(dict(m=m, ref=ref, diff=float((pv[m] - pv[ref]).mean()), p_W=wil(pv[m], pv[ref]), p_C=pc,
                            wins=int(((pv[m] - pv[ref]) < 0).sum())))
    r["_tests"] = fam
    OUT["e8"][sc] = r
# ---- E9
e9 = cat("e9_selection_*.csv")
OUT["e9"] = {}
for sc, g in e9.groupby("scenario"):
    g = g.set_index("rep").sort_index()
    pv = e8[e8.scenario == sc].pivot(index="rep", columns="method", values="EER").loc[g.index]
    cands = ["SUM (Z)", "OPT-W", "Logistic Reg.", "GMM-LR", "Z-gate", "QAG-W"]
    means = {c: float(pv[c].mean()) for c in cands}
    oracle = min(cands, key=lambda c: means[c])
    r = {"selected": float(g.EER.mean()), "oracle_method": oracle, "oracle": means[oracle], "means": means,
         "choices": g.choice.value_counts().to_dict()}
    for ref in [oracle, "QAG-W", "Logistic Reg.", "SUM (Z)"]:
        t, pc = corrected_t(g.EER, pv[ref])
        r[f"vs_{ref}"] = dict(diff=float((g.EER - pv[ref]).mean()), p_W=wil(g.EER, pv[ref]), p_C=pc)
    OUT["e9"][sc] = r
# ---- E7 BSSR1
b = pd.read_csv(os.path.join(RX, "e7_bssr1_all.csv"))
OUT["bssr1"] = {}
for (pair, mode), g in b.groupby(["pair", "mode"]):
    pv = g.pivot(index="rep", columns="method", values="EER")
    pr = g.pivot(index="rep", columns="method", values="Rank1")
    OUT["bssr1"].setdefault(pair, {})[mode] = {m: {"EER": float(pv[m].mean()), "Rank1": float(pr[m].mean())} for m in pv.columns}
    OUT["bssr1"][pair]["dev_eer_face"] = float(g.dev_eer_face.mean())
    OUT["bssr1"][pair]["dev_eer_fp"] = float(g.dev_eer_fp.mean())
    OUT["bssr1"][pair]["w_opt"] = float(g.w_opt.mean())
# rank agreement real vs chimeric (Kendall tau over the fused schemes)
from scipy.stats import kendalltau  # noqa: E402
fused = ["SUM (Z)", "SUM (tanh)", "EER-weighted", "OPT-W", "Logistic Reg.", "GMM-LR"]
for pair, v in OUT["bssr1"].items():
    a = [v["real"][m]["EER"] for m in fused]
    c = [v["chimeric"][m]["EER"] for m in fused]
    v["kendall_tau"] = float(kendalltau(a, c).statistic)
    v["chim_over_real_mean"] = float(np.mean([c[i] / a[i] for i in range(len(fused))]))
S = json.load(open(os.path.join(RX, "stats_corrected.json")))
OUT["bssr1_tests"] = S.get("bssr1", {})
json.dump(OUT, open(os.path.join(RX, "rev_numbers.json"), "w"), indent=1)
for sc, r in OUT["e8"].items():
    print(sc, {m: round(r[m]["EER"], 3) for m in r if not m.startswith("_")})
for sc, r in OUT["e9"].items():
    print(sc, round(r["selected"], 3), r["oracle_method"], round(r["oracle"], 3), r["choices"])
for p, v in OUT["bssr1"].items():
    print(p, round(v["kendall_tau"], 2), round(v["chim_over_real_mean"], 2))
