"""Additional experiments for the revised manuscript (all run on the cached score matrices).

E1  ablation of QAG-W components        (8 scenarios, 30 repetitions)
E2  DEV-size learning curves             (A2, A4, B3, B4; 30 repetitions)
E3  quality-stratified TEST EER          (computed inside E1)
E4  cross-dataset transfer of the fusion (A <-> B, matched scenarios; 30 repetitions)
E5  gate regularisation sensitivity      (computed inside E1 for A2, A4, B3, B4)
E6  computational cost                   (B4, repetition 0)

usage:  python code/extra_experiments.py e1 A|B [rep_from rep_to]
        python code/extra_experiments.py e2 <scenario> [rep_from rep_to]
        python code/extra_experiments.py e4 [rep_from rep_to]
        python code/extra_experiments.py e6
        python code/extra_experiments.py merge
Results are written to results_extra/ (one CSV per job chunk, merged by `merge`).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fusion_experiment as fe  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_extra")
os.makedirs(OUT, exist_ok=True)
_build_rep_A = fe.build_rep

SC_A = {"A1": "D1_deep_clean", "A2": "D2_deep_face_unc", "A3": "D3_deep_fp_partial", "A4": "D4_deep_both"}
SC_B = {"B1": "V1_clean", "B2": "V2_face_degraded", "B3": "V3_fp_partial", "B4": "V4_both"}
FILES_B = {"V1_clean": ("scores_face_clean.npz", "scores_fingerprint_clean.npz"),
           "V2_face_degraded": ("scores_face_unc.npz", "scores_fingerprint_clean.npz"),
           "V3_fp_partial": ("scores_face_clean.npz", "scores_fingerprint_partial.npz"),
           "V4_both": ("scores_face_unc.npz", "scores_fingerprint_partial.npz")}
L2_GRID = [0.0, 1e-3, 1e-2, 1e-1, 1.0]


def build_rep_B(rep, face, fp):
    rng = np.random.default_rng(5000 + rep)
    f_sel = rng.choice(np.unique(face["subject"]), fe.N_SUBJ, replace=False)
    p_sel = rng.choice(np.unique(fp["subject"]), fe.N_SUBJ, replace=False)
    face_idx, fp_idx, subj = [], [], []
    for v in range(fe.N_SUBJ):
        fi = rng.choice(np.where(face["subject"] == f_sel[v])[0], fe.N_SAMP, replace=False)
        pi = rng.choice(np.where(fp["subject"] == p_sel[v])[0], fe.N_SAMP, replace=False)
        face_idx.extend(fi), fp_idx.extend(pi), subj.extend([v] * fe.N_SAMP)
    perm = rng.permutation(fe.N_SUBJ)
    return dict(face_idx=np.array(face_idx), fp_idx=np.array(fp_idx), subj=np.array(subj),
                dev=perm[:fe.N_SUBJ // 2], test=perm[fe.N_SUBJ // 2:], fingers=p_sel, face_subj=f_sel)


def use(ds):
    """switch the fusion module between Dataset A (ORL x FVC2002) and Dataset B (LFW x FVC2000-04)."""
    if ds == "A":
        fe.RES, fe.N_SUBJ, fe.N_SAMP, fe.build_rep = os.path.join(ROOT, "results"), 40, 8, _build_rep_A
    else:
        fe.RES, fe.N_SUBJ, fe.N_SAMP, fe.build_rep = os.path.join(ROOT, "results_v2"), 150, 6, build_rep_B
        fe.SCENARIOS.update(FILES_B)


def ds_of(key):
    return key[0]


def scen(key):
    return SC_A.get(key) or SC_B[key]


# ----------------------------------------------------------------------------- shared preparation
def fit_side(rd, face, fp):
    """everything estimated on DEV of one repetition (identical to fusion_experiment.run)."""
    yd, fd, pd_, qd = fe.pairs_for(rd, rd["dev"], face, fp)
    dev_imgs = np.where(np.isin(rd["subj"], rd["dev"]))[0]
    fq_dev = face["quality"][rd["face_idx"][dev_imgs]]
    tau = fe.two_means_threshold(fq_dev)
    qpar = {"tau_face": tau, "fp_tertiles": np.percentile(qd[0], [100 / 3, 200 / 3]),
            "face_split": fe.ashman_d(fq_dev, tau) > fe.ASHMAN_D, "fp_split": fe.FP_SPLIT}
    fcd, pcd = fe.conditions(qd, qpar)
    qf_par, qp_par = fe.qcn_fit(yd, fd, fcd), fe.qcn_fit(yd, pd_, pcd)
    zfd, zpd = fe.qcn_apply(fd, fcd, qf_par), fe.qcn_apply(pd_, pcd, qp_par)
    w_q, _ = fe.best_weight(yd, zfd, zpd)
    qst = [(float(qd[i].mean()), float(qd[i].std())) for i in range(3)]
    Qd = fe.qfeat(qd, qst)
    pfz, ppz = fe.fit_norm("zscore", yd, fd), fe.fit_norm("zscore", yd, pd_)
    nfd, npd = fe.apply_norm("zscore", pfz, fd), fe.apply_norm("zscore", ppz, pd_)
    w_opt, _ = fe.best_weight(yd, nfd, npd)
    return dict(yd=yd, qd=qd, qpar=qpar, qf_par=qf_par, qp_par=qp_par, zfd=zfd, zpd=zpd, w_q=w_q, qst=qst,
                Qd=Qd, pfz=pfz, ppz=ppz, nfd=nfd, npd=npd, w_opt=w_opt, fq_dev_lo=float(np.mean(fq_dev < tau)))


def apply_side(m, rd, face, fp):
    """TEST quantities of a repetition under a fitted model `m` (possibly fitted on another dataset)."""
    yt, ft, pt, qt = fe.pairs_for(rd, rd["test"], face, fp)
    fct, pct = fe.conditions(qt, m["qpar"])
    zft, zpt = fe.qcn_apply(ft, fct, m["qf_par"]), fe.qcn_apply(pt, pct, m["qp_par"])
    Qt = fe.qfeat(qt, m["qst"])
    nft, npt = fe.apply_norm("zscore", m["pfz"], ft), fe.apply_norm("zscore", m["ppz"], pt)
    return dict(yt=yt, qt=qt, zft=zft, zpt=zpt, Qt=Qt, nft=nft, npt=npt)


def stratum_eer(y, s, bins, nb=3):
    out = []
    for b in range(nb):
        k = bins == b
        out.append(fe.eer(y[k], s[k]) * 100 if y[k].sum() >= 20 and (~y[k]).sum() >= 20 else np.nan)
    return out


# ----------------------------------------------------------------------------- E1 (+E3, E5)
def e1(ds, r0=0, r1=30):
    use(ds)
    keys = SC_A if ds == "A" else SC_B
    rows, strat, l2rows = [], [], []
    for key, sc in keys.items():
        face, fp = fe.load(sc)
        for rep in range(r0, r1):
            rd = fe.build_rep(rep, face, fp)
            m = fit_side(rd, face, fp)
            t = apply_side(m, rd, face, fp)
            yd, yt = m["yd"], t["yt"]
            th_full = fe.qag_fit(yd, m["zfd"], m["zpd"], m["Qd"], m["w_q"])
            th_zg = fe.qag_fit(yd, m["nfd"], m["npd"], m["Qd"], m["w_opt"])
            th_face = fe.qag_fit(yd, m["zfd"], m["zpd"], m["Qd"][:, 1:], m["w_q"])
            th_fp = fe.qag_fit(yd, m["zfd"], m["zpd"], m["Qd"][:, :1], m["w_q"])
            s = {
                "SUM (Z)": 0.5 * t["nft"] + 0.5 * t["npt"],
                "Z + OPT-W": (1 - m["w_opt"]) * t["nft"] + m["w_opt"] * t["npt"],
                "QCN + OPT-W (QCN-W)": (1 - m["w_q"]) * t["zft"] + m["w_q"] * t["zpt"],
                "Z + gate (all q)": fe.qag_apply(th_zg, t["nft"], t["npt"], t["Qt"])[0],
                "QCN + gate (face q)": fe.qag_apply(th_face, t["zft"], t["zpt"], t["Qt"][:, 1:])[0],
                "QCN + gate (fp q)": fe.qag_apply(th_fp, t["zft"], t["zpt"], t["Qt"][:, :1])[0],
                "QCN + gate (all q) = QAG-W": fe.qag_apply(th_full, t["zft"], t["zpt"], t["Qt"])[0],
            }
            for name, sv in s.items():
                rows.append(dict(scenario=key, rep=rep, variant=name, EER=fe.eer(yt, sv) * 100,
                                 GAR_FAR01=fe.gar_at(yt, sv, 0.001) * 100))
            # E3: TEST strata by DEV tertiles of pair quality
            fpb = np.digitize(t["qt"][0], m["qpar"]["fp_tertiles"])
            fab = np.digitize(t["qt"][1], np.percentile(m["qd"][1], [100 / 3, 200 / 3]))
            lr = LogisticRegression(class_weight="balanced").fit(np.c_[m["nfd"], m["npd"]], yd)
            s_lr = lr.decision_function(np.c_[t["nft"], t["npt"]])
            for name, sv in [("SUM (Z)", s["SUM (Z)"]), ("OPT-W", s["Z + OPT-W"]), ("Logistic Reg.", s_lr),
                             ("QAG-W", s["QCN + gate (all q) = QAG-W"])]:
                for axis, bins in (("fingerprint", fpb), ("face", fab)):
                    for b, e in enumerate(stratum_eer(yt, sv, bins)):
                        strat.append(dict(scenario=key, rep=rep, method=name, axis=axis, stratum=b, EER=e))
            # E5: L2 strength of the gate
            if key in ("A2", "A4", "B3", "B4"):
                for l2 in L2_GRID:
                    th = th_full if l2 == 1e-2 else fe.qag_fit(yd, m["zfd"], m["zpd"], m["Qd"], m["w_q"], l2=l2)
                    sv, w = fe.qag_apply(th, t["zft"], t["zpt"], t["Qt"])
                    l2rows.append(dict(scenario=key, rep=rep, l2=l2, EER=fe.eer(yt, sv) * 100,
                                       w_std=float(w.std())))
            print(f"[E1 {key}] rep {rep} done", flush=True)
    tag = f"{ds}_{r0}_{r1}"
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"e1_ablation_{tag}.csv"), index=False)
    pd.DataFrame(strat).to_csv(os.path.join(OUT, f"e3_strata_{tag}.csv"), index=False)
    pd.DataFrame(l2rows).to_csv(os.path.join(OUT, f"e5_l2_{tag}.csv"), index=False)


# ----------------------------------------------------------------------------- E2
FRACS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


def e2(key, r0=0, r1=30):
    use(ds_of(key))
    face, fp = fe.load(scen(key))
    rows = []
    for rep in range(r0, r1):
        rd0 = fe.build_rep(rep, face, fp)
        for frac in FRACS:
            k = max(4, int(round(frac * len(rd0["dev"]))))
            rd = dict(rd0, dev=rd0["dev"][:k])
            m = fit_side(rd, face, fp)
            t = apply_side(m, rd, face, fp)
            yd, yt = m["yd"], t["yt"]
            Xd, Xt = np.c_[m["nfd"], m["npd"]], np.c_[t["nft"], t["npt"]]
            lr = LogisticRegression(class_weight="balanced").fit(Xd, yd)
            gmm = fe.gmm_lr_fit(yd, Xd)
            th = fe.qag_fit(yd, m["zfd"], m["zpd"], m["Qd"], m["w_q"])
            s = {"SUM (Z)": 0.5 * t["nft"] + 0.5 * t["npt"],
                 "OPT-W": (1 - m["w_opt"]) * t["nft"] + m["w_opt"] * t["npt"],
                 "Logistic Reg.": lr.decision_function(Xt), "GMM-LR": gmm(Xt),
                 "QCN-W": (1 - m["w_q"]) * t["zft"] + m["w_q"] * t["zpt"],
                 "QAG-W": fe.qag_apply(th, t["zft"], t["zpt"], t["Qt"])[0]}
            for name, sv in s.items():
                rows.append(dict(scenario=key, rep=rep, dev_subjects=k, frac=frac, method=name,
                                 EER=fe.eer(yt, sv) * 100, n_dev_genuine=int(yd.sum())))
        print(f"[E2 {key}] rep {rep} done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"e2_devsize_{key}_{r0}_{r1}.csv"), index=False)


# ----------------------------------------------------------------------------- E4
def e4(r0=0, r1=30):
    rows = []
    pairs = [("A1", "B1"), ("A2", "B2"), ("A3", "B3"), ("A4", "B4")]
    for a, b in pairs:
        use("A"); fA, pA = fe.load(scen(a))
        use("B"); fB, pB = fe.load(scen(b))
        for rep in range(r0, r1):
            use("A"); rdA = fe.build_rep(rep, fA, pA); mA = fit_side(rdA, fA, pA)
            use("B"); rdB = fe.build_rep(rep, fB, pB); mB = fit_side(rdB, fB, pB)
            for (src, m, tgt, rdT, fT, pT) in ((a, mA, b, rdB, fB, pB), (b, mB, a, rdA, fA, pA)):
                use(ds_of(tgt))
                th = fe.qag_fit(m["yd"], m["zfd"], m["zpd"], m["Qd"], m["w_q"])
                t = apply_side(m, rdT, fT, pT)
                yt = t["yt"]
                s = {"SUM (Z, source stats)": 0.5 * t["nft"] + 0.5 * t["npt"],
                     "OPT-W (transferred)": (1 - m["w_opt"]) * t["nft"] + m["w_opt"] * t["npt"],
                     "QAG-W (transferred)": fe.qag_apply(th, t["zft"], t["zpt"], t["Qt"])[0]}
                for name, sv in s.items():
                    rows.append(dict(source=src, target=tgt, rep=rep, method=name, EER=fe.eer(yt, sv) * 100))
            print(f"[E4 {a}<->{b}] rep {rep} done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"e4_transfer_{r0}_{r1}.csv"), index=False)


# ----------------------------------------------------------------------------- E6
def e6(n=5):
    use("B")
    face, fp = fe.load(scen("B4"))
    rd = fe.build_rep(0, face, fp)
    m = fit_side(rd, face, fp)
    t = apply_side(m, rd, face, fp)
    yd = m["yd"]
    Xd, Xt = np.c_[m["nfd"], m["npd"]], np.c_[t["nft"], t["npt"]]
    nt = len(t["yt"])

    def timeit(f):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts)), r

    rows = []
    fits = {
        "SUM": (lambda: None, lambda _: 0.5 * t["nft"] + 0.5 * t["npt"]),
        "OPT-W": (lambda: fe.best_weight(yd, m["nfd"], m["npd"])[0],
                  lambda w: (1 - w) * t["nft"] + w * t["npt"]),
        "Logistic Reg.": (lambda: LogisticRegression(class_weight="balanced").fit(Xd, yd),
                          lambda lr: lr.decision_function(Xt)),
        "GMM-LR": (lambda: fe.gmm_lr_fit(yd, Xd), lambda g: g(Xt)),
        "Quality-MLP": (lambda: fe.qmlp_fit(yd, np.c_[Xd, m["Qd"]]), lambda g: g(np.c_[Xt, t["Qt"]])),
        "QCN-W": (lambda: fe.best_weight(yd, m["zfd"], m["zpd"])[0],
                  lambda w: (1 - w) * t["zft"] + w * t["zpt"]),
        "QAG-W": (lambda: fe.qag_fit(yd, m["zfd"], m["zpd"], m["Qd"], m["w_q"]),
                  lambda th: fe.qag_apply(th, t["zft"], t["zpt"], t["Qt"])[0]),
    }
    for name, (fit, app) in fits.items():
        tf, model = timeit(fit)
        ta, _ = timeit(lambda: app(model))
        rows.append(dict(method=name, fit_s=tf, apply_us_per_comparison=ta / nt * 1e6,
                         n_dev_pairs=len(yd), n_test_pairs=nt))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "e6_cost_B4.csv"), index=False)


def merge():
    import glob
    for pat in ("e1_ablation", "e3_strata", "e5_l2", "e2_devsize", "e4_transfer"):
        fs = sorted(f for f in glob.glob(os.path.join(OUT, f"{pat}_*.csv")) if not f.endswith("_all.csv"))
        if fs:
            pd.concat([pd.read_csv(f) for f in fs]).to_csv(os.path.join(OUT, f"{pat}_all.csv"), index=False)
            print(pat, len(fs), "chunks")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "e1":
        e1(args[0], *(int(a) for a in args[1:3]))
    elif cmd == "e2":
        e2(args[0], *(int(a) for a in args[1:3]))
    elif cmd == "e4":
        e4(*(int(a) for a in args[0:2]))
    elif cmd == "e6":
        e6()
    elif cmd == "merge":
        merge()
