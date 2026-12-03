"""Revision experiments (reviewer comments).

E8  Quality-based baselines and a learned face-quality cue (8 scenarios, 30 repetitions):
      * Q-LR-prod : quality-based likelihood-ratio fusion in the spirit of Nandakumar et al. (TPAMI 2008):
                    per modality a GMM of (score, quality) for genuine and impostor pairs, product of the LRs
      * LR-QI     : logistic regression on scores, qualities and score x quality interactions
      * QAG-W(EN) : QAG-W with the ArcFace embedding norm as face quality instead of the hand-designed cue
E9  DEV-only selection: for every repetition, a scheme is chosen among {Sum, OPT-W, LR, GMM-LR, Z-gate, QAG-W}
      by 2-fold cross-validation over DEV subjects (TEST is never used), refitted on all DEV, evaluated on TEST.

usage: python code/revision_experiments.py A|B rep_from rep_to
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extra_experiments as X  # noqa: E402
import fusion_experiment as fe  # noqa: E402

OUT = X.OUT
CANDS = ["SUM (Z)", "OPT-W", "Logistic Reg.", "GMM-LR", "Z-gate", "QAG-W"]


def gmm2(y, Z, k=3):
    g = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, random_state=0).fit(Z[y])
    i = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, random_state=0).fit(Z[~y])
    return lambda W: g.score_samples(W) - i.score_samples(W)


def fit_cands(m):
    """fit the candidate schemes on the DEV quantities of fit_side(); returns appliers on apply_side() output."""
    yd = m["yd"]
    Xd = np.c_[m["nfd"], m["npd"]]
    lr = LogisticRegression(class_weight="balanced").fit(Xd, yd)
    gmm = fe.gmm_lr_fit(yd, Xd)
    th_z = fe.qag_fit(yd, m["nfd"], m["npd"], m["Qd"], m["w_opt"])
    th_q = fe.qag_fit(yd, m["zfd"], m["zpd"], m["Qd"], m["w_q"])
    w = m["w_opt"]
    return {"SUM (Z)": lambda t: 0.5 * t["nft"] + 0.5 * t["npt"],
            "OPT-W": lambda t: (1 - w) * t["nft"] + w * t["npt"],
            "Logistic Reg.": lambda t: lr.decision_function(np.c_[t["nft"], t["npt"]]),
            "GMM-LR": lambda t: gmm(np.c_[t["nft"], t["npt"]]),
            "Z-gate": lambda t: fe.qag_apply(th_z, t["nft"], t["npt"], t["Qt"])[0],
            "QAG-W": lambda t: fe.qag_apply(th_q, t["zft"], t["zpt"], t["Qt"])[0]}


def run(ds, r0, r1):
    X.use(ds)
    keys = X.SC_A if ds == "A" else X.SC_B
    rows, sel = [], []
    for key, sc in keys.items():
        face, fp = fe.load(sc)
        face_en = dict(face, quality=face["emb_norm"].astype(float))
        for rep in range(r0, r1):
            rd = fe.build_rep(rep, face, fp)
            m = X.fit_side(rd, face, fp)
            t = X.apply_side(m, rd, face, fp)
            yd, yt = m["yd"], t["yt"]
            Qd, Qt = m["Qd"], t["Qt"]
            # ---- E8 quality-based baselines
            Zf_d, Zf_t = np.c_[m["nfd"], Qd[:, 1:]], np.c_[t["nft"], Qt[:, 1:]]
            Zp_d, Zp_t = np.c_[m["npd"], Qd[:, :1]], np.c_[t["npt"], Qt[:, :1]]
            lf, lp = gmm2(yd, Zf_d), gmm2(yd, Zp_d)
            s_qlr = lf(Zf_t) + lp(Zp_t)
            Fd = np.c_[m["nfd"], m["npd"], Qd, m["nfd"][:, None] * Qd, m["npd"][:, None] * Qd]
            Ft = np.c_[t["nft"], t["npt"], Qt, t["nft"][:, None] * Qt, t["npt"][:, None] * Qt]
            lrqi = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Fd, yd)
            s_lrqi = lrqi.decision_function(Ft)
            me = X.fit_side(rd, face_en, fp)
            te = X.apply_side(me, rd, face_en, fp)
            th_en = fe.qag_fit(me["yd"], me["zfd"], me["zpd"], me["Qd"], me["w_q"])
            s_en = fe.qag_apply(th_en, te["zft"], te["zpt"], te["Qt"])[0]
            th_zen = fe.qag_fit(me["yd"], me["nfd"], me["npd"], me["Qd"], me["w_opt"])
            s_zen = fe.qag_apply(th_zen, te["nft"], te["npt"], te["Qt"])[0]
            ap = fit_cands(m)
            full = {c: ap[c](t) for c in CANDS}
            for name, sv in {**full, "Q-LR-prod": s_qlr, "LR-QI": s_lrqi, "QAG-W (emb. norm)": s_en,
                             "Z-gate (emb. norm)": s_zen}.items():
                rows.append(dict(scenario=key, rep=rep, method=name, EER=fe.eer(yt, sv) * 100,
                                 GAR_FAR01=fe.gar_at(yt, sv, 0.001) * 100))
            # ---- E9 DEV-only selection by 2-fold CV over DEV subjects
            rng = np.random.default_rng(9000 + rep)
            dv = rng.permutation(rd["dev"])
            halves = [dv[: len(dv) // 2], dv[len(dv) // 2:]]
            cv = {c: [] for c in CANDS}
            for a, b in ((0, 1), (1, 0)):
                rin = dict(rd, dev=halves[a], test=halves[b])
                mi = X.fit_side(rin, face, fp)
                ti = X.apply_side(mi, rin, face, fp)
                api = fit_cands(mi)
                for c in CANDS:
                    cv[c].append(fe.eer(ti["yt"], api[c](ti)))
            cvm = {c: float(np.mean(v)) for c, v in cv.items()}
            choice = min(CANDS, key=lambda c: cvm[c])
            sel.append(dict(scenario=key, rep=rep, choice=choice, EER=fe.eer(yt, full[choice]) * 100,
                            **{f"cv_{c}": cvm[c] * 100 for c in CANDS}))
            print(f"[E8/E9 {key}] rep {rep} -> {choice}", flush=True)
    tag = f"{ds}_{r0}_{r1}"
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"e8_qbaselines_{tag}.csv"), index=False)
    pd.DataFrame(sel).to_csv(os.path.join(OUT, f"e9_selection_{tag}.csv"), index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
