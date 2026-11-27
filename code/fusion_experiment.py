"""Weighted score-level fusion of fingerprint + face: experiment driver.

Virtual (chimeric) multimodal database
  * Face   : ORL / AT&T (40 subjects x 10 images)                -> 8 images/subject drawn at random
  * Finger : FVC2002 DB3_A (100 fingers x 8 impressions)          -> 40 fingers drawn at random
  * Each virtual subject = one ORL subject + one FVC finger (random pairing, re-drawn every repetition);
    sample k of the face is paired with impression k of the finger. Face and fingerprint of
    different people are statistically independent, the standard assumption for chimeric sets.

Protocol (per repetition, R repetitions)
  * 40 virtual subjects split 20 / 20 (subject-disjoint) into DEV and TEST.
  * All normalisation parameters, weights and classifiers are estimated on DEV only.
  * Verification: all pairs inside the TEST subset (560 genuine, 12,160 impostor).
  * Identification: TEST gallery = first sample of each subject, probes = the other 7 (140 probes).

Methods
  single modality (face, fingerprint);
  fixed rules: SUM (equal weights), MAX, MIN, PRODUCT;
  weighted SUM with weights from  EER (w ~ 1/EER),  d-prime (w ~ d'),  Fisher ratio (w ~ FDR);
  Logistic Regression (learned linear fusion);
  PROPOSED  : OPT-W  - weight chosen by grid search minimising DEV EER (centre of the optimal plateau);
  PROPOSED+ : QCN-W  - quality-conditioned normalisation + optimal weight. Every comparison is assigned a
                       quality condition per modality and its score is Z-normalised with the DEV impostor
                       statistics of that condition; the optimal weight is then searched as in OPT-W.
                         face condition  = number of low-quality images in the pair (0, 1, 2); an image is
                                           low-quality when its lower/upper-face gradient-energy ratio is below
                                           a threshold found by 1-D 2-means on DEV images (detects occlusion)
                         finger condition= tertile of min(minutiae count) of the pair (DEV tertiles)

Scenarios (quality imbalance)
  S1_baseline : clean face + clean fingerprint
  S2_face_mask: 50 % of face captures wear a (synthetic) mask, clean fingerprint
  S3_fp_partial: clean face, every fingerprint a random partial impression (30-100 % of the area)
  S4_both     : masked faces + partial fingerprints
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

N_SUBJ, N_SAMP, R = 40, 8, 30
SCENARIOS = {"S1_baseline": ("scores_face.npz", "scores_fingerprint.npz"),
             "S2_face_mask": ("scores_face_mask.npz", "scores_fingerprint.npz"),
             "S3_fp_partial": ("scores_face.npz", "scores_fingerprint_partial.npz"),
             "S4_both": ("scores_face_mask.npz", "scores_fingerprint_partial.npz"),
             # deep models: ArcFace (face) + FingerNet minutiae (fingerprint)
             "D1_deep_clean": ("deep/scores_face.npz", "deep/scores_fingerprint.npz"),
             "D2_deep_face_unc": ("deep/scores_face_unc.npz", "deep/scores_fingerprint.npz"),
             "D3_deep_fp_partial": ("deep/scores_face.npz", "deep/scores_fingerprint_partial.npz"),
             "D4_deep_both": ("deep/scores_face_unc.npz", "deep/scores_fingerprint_partial.npz")}
SEED_METHODS = 0
W_GRID = np.round(np.arange(0, 1.0001, 0.01), 2)
MIN_IMP = 30  # minimum DEV impostor scores to estimate a condition's statistics
ASHMAN_D = float(os.environ.get("ASHMAN_D", 2.0))
FP_SPLIT = os.environ.get("FP_SPLIT", "1") == "1"
NORMS = ["minmax", "zscore", "tanh"]


# ----------------------------------------------------------------------------- metrics
def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    # linear interpolation between the two closest operating points
    j = i + 1 if i + 1 < len(fpr) and (fnr[i] - fpr[i]) > 0 else max(i - 1, 0)
    d1, d2 = fnr[i] - fpr[i], fnr[j] - fpr[j]
    if d1 != d2 and np.sign(d1) != np.sign(d2):
        a = d1 / (d1 - d2)
        return float(fpr[i] + a * (fpr[j] - fpr[i]))
    return float((fpr[i] + fnr[i]) / 2)


def gar_at(y, s, far):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= far].max())


def dprime(y, s):
    g, i = s[y], s[~y]
    return float(abs(g.mean() - i.mean()) / np.sqrt((g.var() + i.var()) / 2 + 1e-12))


def fdr(y, s):
    g, i = s[y], s[~y]
    return float((g.mean() - i.mean()) ** 2 / (g.var() + i.var() + 1e-12))


# ----------------------------------------------------------------------------- normalisation
def fit_norm(kind, y, s):
    if kind == "minmax":
        return {"a": float(s.min()), "b": float(s.max())}
    if kind == "zscore":
        return {"a": float(s.mean()), "b": float(s.std())}
    if kind == "tanh":  # Jain, Nandakumar & Ross (2005): genuine-score statistics
        return {"a": float(s[y].mean()), "b": float(s[y].std())}
    raise ValueError(kind)


def apply_norm(kind, p, s):
    if kind == "minmax":
        return (s - p["a"]) / (p["b"] - p["a"] + 1e-12)
    if kind == "zscore":
        return (s - p["a"]) / (p["b"] + 1e-12)
    return 0.5 * (np.tanh(0.01 * (s - p["a"]) / (p["b"] + 1e-12)) + 1)


# ----------------------------------------------------------------------------- data
def load(scenario="S1_baseline"):
    ff, pf = SCENARIOS[scenario]
    f = dict(np.load(os.path.join(RES, ff)))
    p = dict(np.load(os.path.join(RES, pf)))
    return f, p


def build_rep(rep, face, fp):
    rng = np.random.default_rng(1000 + rep)
    fingers = rng.choice(100, N_SUBJ, replace=False)            # finger id (0-based)
    face_subj = rng.permutation(N_SUBJ)                         # ORL subject (0-based)
    face_idx, fp_idx, subj = [], [], []
    for v in range(N_SUBJ):
        fsamp = rng.choice(10, N_SAMP, replace=False)
        psamp = rng.permutation(8)
        for k in range(N_SAMP):
            face_idx.append(face_subj[v] * 10 + fsamp[k])
            fp_idx.append(fingers[v] * 8 + psamp[k])
            subj.append(v)
    face_idx, fp_idx, subj = map(np.array, (face_idx, fp_idx, subj))
    perm = rng.permutation(N_SUBJ)
    dev_s, test_s = perm[:N_SUBJ // 2], perm[N_SUBJ // 2:]
    return dict(face_idx=face_idx, fp_idx=fp_idx, subj=subj, dev=dev_s, test=test_s,
                fingers=fingers + 1, face_subj=face_subj + 1)


def pairs_for(rd, subjects, face, fp):
    sel = np.where(np.isin(rd["subj"], subjects))[0]
    iu = np.triu_indices(len(sel), 1)
    a, b = sel[iu[0]], sel[iu[1]]
    y = rd["subj"][a] == rd["subj"][b]
    sf = face["S"][rd["face_idx"][a], rd["face_idx"][b]]
    sp = fp["S"][rd["fp_idx"][a], rd["fp_idx"][b]]
    nm, fq = fp["n_minutiae"], face["quality"]
    qa_, qb_ = fq[rd["face_idx"][a]], fq[rd["face_idx"][b]]
    q = (np.minimum(nm[rd["fp_idx"][a]], nm[rd["fp_idx"][b]]).astype(float),
         np.minimum(qa_, qb_).astype(float), np.maximum(qa_, qb_).astype(float))
    return y, sf, sp, q


def ident_pairs(rd, subjects, face, fp):
    """probe x gallery score matrices for closed-set identification on `subjects`."""
    subjects = np.sort(subjects)
    gal, prb, prb_lab = [], [], []
    for s in subjects:
        idx = np.where(rd["subj"] == s)[0]
        gal.append(idx[0])
        prb.extend(idx[1:]), prb_lab.extend([s] * (len(idx) - 1))
    gal, prb, prb_lab = np.array(gal), np.array(prb), np.array(prb_lab)
    sf = face["S"][np.ix_(rd["face_idx"][prb], rd["face_idx"][gal])]
    sp = fp["S"][np.ix_(rd["fp_idx"][prb], rd["fp_idx"][gal])]
    nm, fq = fp["n_minutiae"], face["quality"]
    qp_, qg_ = fq[rd["face_idx"][prb]][:, None], fq[rd["face_idx"][gal]][None, :]
    q = (np.minimum(nm[rd["fp_idx"][prb]][:, None], nm[rd["fp_idx"][gal]][None, :]).astype(float),
         np.minimum(qp_, qg_).astype(float), np.maximum(qp_, qg_).astype(float))
    return sf, sp, q, prb_lab, subjects


def rank1(S, prb_lab, gal_lab):
    return float(np.mean(gal_lab[np.argmax(S, 1)] == prb_lab))


# ----------------------------------------------------------------------------- weight selection
def best_weight(y, nf, np_):
    eers = np.array([eer(y, (1 - w) * nf + w * np_) for w in W_GRID])
    m = eers.min()
    opt = W_GRID[np.isclose(eers, m, atol=1e-9)]
    # centre of the optimal plateau -> more stable than the first minimum
    return float(np.median(opt)), eers


def two_means_threshold(x, iters=50):
    lo, hi = np.percentile(x, 10), np.percentile(x, 90)
    t = (lo + hi) / 2
    for _ in range(iters):
        a, b = x[x < t], x[x >= t]
        if len(a) == 0 or len(b) == 0:
            break
        t_new = (a.mean() + b.mean()) / 2
        if abs(t_new - t) < 1e-6:
            break
        t = t_new
    return float(t)


def ashman_d(x, t):
    a, b = x[x < t], x[x >= t]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    return float(np.sqrt(2) * abs(a.mean() - b.mean()) / np.sqrt(a.var() + b.var() + 1e-12))


def conditions(q, qp):
    """q = (fp_min, face_min, face_max) -> (face condition, fingerprint condition), each in {0,1,2}."""
    fcond = (q[1] < qp["tau_face"]).astype(int) + (q[2] < qp["tau_face"]).astype(int)
    if not qp["face_split"]:
        fcond = np.zeros_like(fcond)
    pcond = np.digitize(q[0], qp["fp_tertiles"]) if qp["fp_split"] else np.zeros(q[0].shape, int)
    return fcond, pcond


def qcn_fit(y, s, cond):
    imp_all = s[~y]
    g = (float(imp_all.mean()), float(imp_all.std()))
    par = {}
    for c in (0, 1, 2):
        imp = s[(~y) & (cond == c)]
        par[c] = (float(imp.mean()), float(imp.std())) if len(imp) >= MIN_IMP else g
    return par


def qcn_apply(s, cond, par):
    out = np.empty_like(s, dtype=float)
    for c, (m, sd) in par.items():
        k = cond == c
        out[k] = (s[k] - m) / (sd + 1e-12)
    return out


# ----------------------------------------------------------------------------- modern fusion baselines
def gmm_lr_fit(y, X, k=3):
    """Likelihood-ratio fusion with Gaussian mixtures (Nandakumar, Chen, Dass & Jain, TPAMI 2008)."""
    gg = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, random_state=SEED_METHODS).fit(X[y])
    gi = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, random_state=SEED_METHODS).fit(X[~y])
    return lambda Z: gg.score_samples(Z) - gi.score_samples(Z)


def qmlp_fit(y, X):
    """Quality-aware neural fusion: MLP on [scores, qualities] (balanced by impostor sub-sampling)."""
    rng = np.random.default_rng(SEED_METHODS)
    gi, ii = np.where(y)[0], np.where(~y)[0]
    ii = rng.choice(ii, min(len(ii), 4 * len(gi)), replace=False)
    idx = np.r_[gi, ii]
    mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-9
    m = MLPClassifier((16, 8), alpha=1e-3, max_iter=600, early_stopping=True, random_state=SEED_METHODS)
    m.fit((X[idx] - mu) / sd, y[idx])
    return lambda Z: m.predict_proba((Z - mu) / sd)[:, 1]


# ----------------------------------------------------------------------------- proposed: quality-aware gating
def _gate(theta, Q):
    return 1 / (1 + np.exp(-(theta[0] + Q @ theta[1:])))


def qag_fit(y, zf, zp, Q, w_init, l2=1e-2):
    """Learn a per-comparison fingerprint weight w(q) = sigmoid(t0 + t . q) on DEV.
    Fused score  s = (1 - w(q)) * zf + w(q) * zp ; trained end-to-end with a class-balanced logistic loss
    on a * s + b  (a, b learned).  Q: standardised pair-quality features."""
    nq = Q.shape[1]
    wpos = 0.5 / max(y.mean(), 1e-9)
    wneg = 0.5 / max(1 - y.mean(), 1e-9)
    sw = np.where(y, wpos, wneg)
    t0 = np.log(np.clip(w_init, 0.02, 0.98) / (1 - np.clip(w_init, 0.02, 0.98)))

    def loss(par):
        th, a, b = par[:nq + 1], par[nq + 1], par[nq + 2]
        w = _gate(th, Q)
        s = (1 - w) * zf + w * zp
        z = a * s + b
        ll = np.where(y, np.logaddexp(0, -z), np.logaddexp(0, z))
        return float((sw * ll).mean() + l2 * np.sum(th[1:] ** 2))

    x0 = np.r_[t0, np.zeros(nq), 1.0, 0.0]
    res = minimize(loss, x0, method="L-BFGS-B")
    return res.x[:nq + 1]


def qag_apply(theta, zf, zp, Q):
    w = _gate(theta, Q.reshape(-1, Q.shape[-1])).reshape(zf.shape)
    return (1 - w) * zf + w * zp, w


def qfeat(q, st):
    """standardised pair-quality features [fp_min, face_min, face_max] (stats from DEV)."""
    return np.stack([(q[i] - st[i][0]) / (st[i][1] + 1e-9) for i in range(3)], -1)


# ----------------------------------------------------------------------------- main
def run(scenario):
    out = os.path.join(RES, scenario)
    os.makedirs(out, exist_ok=True)
    face, fp = load(scenario)
    rows, curves, weights_log, pooled = [], [], [], {}
    for rep in range(R):
        rd = build_rep(rep, face, fp)
        yd, fd, pd_, qd = pairs_for(rd, rd["dev"], face, fp)
        yt, ft, pt, qt = pairs_for(rd, rd["test"], face, fp)
        isf, isp, iq, plab, glab = ident_pairs(rd, rd["test"], face, fp)
        # quality conditions (thresholds from DEV only)
        dev_imgs = np.where(np.isin(rd["subj"], rd["dev"]))[0]
        fq_dev = face["quality"][rd["face_idx"][dev_imgs]]
        tau = two_means_threshold(fq_dev)
        qpar = {"tau_face": tau, "fp_tertiles": np.percentile(qd[0], [100 / 3, 200 / 3]),
                # only split when DEV qualities are clearly bimodal (Ashman's D > 2): no effect on clean data
                "face_split": ashman_d(fq_dev, tau) > ASHMAN_D, "fp_split": FP_SPLIT}
        fcd, pcd = conditions(qd, qpar)
        fct, pct = conditions(qt, qpar)
        fci, pci = conditions(iq, qpar)
        qf_par, qp_par = qcn_fit(yd, fd, fcd), qcn_fit(yd, pd_, pcd)
        zfd, zpd = qcn_apply(fd, fcd, qf_par), qcn_apply(pd_, pcd, qp_par)
        w_q, _ = best_weight(yd, zfd, zpd)
        zft, zpt = qcn_apply(ft, fct, qf_par), qcn_apply(pt, pct, qp_par)
        zfi, zpi = qcn_apply(isf, fci, qf_par), qcn_apply(isp, pci, qp_par)
        # proposed QAG-W: QCN-normalised scores + quality-aware gating weight
        qst = [(float(qd[i].mean()), float(qd[i].std())) for i in range(3)]
        Qd, Qt, Qi = qfeat(qd, qst), qfeat(qt, qst), qfeat(iq, qst)
        theta = qag_fit(yd, zfd, zpd, Qd, w_q)
        s_qag_t, w_t = qag_apply(theta, zft, zpt, Qt)
        s_qag_i, _ = qag_apply(theta, zfi, zpi, Qi)
        if rep == 0:
            np.savez_compressed(os.path.join(out, "qag_gating_rep0.npz"), w=w_t, y=yt, q_fp=qt[0], q_face_min=qt[1],
                                q_face_max=qt[2], theta=theta, zf=zft, zp=zpt)
        # modern learned fusion baselines (on z-score normalised scores, + qualities for the MLP)
        pfz, ppz = fit_norm("zscore", yd, fd), fit_norm("zscore", yd, pd_)
        Xd = np.c_[apply_norm("zscore", pfz, fd), apply_norm("zscore", ppz, pd_)]
        Xt = np.c_[apply_norm("zscore", pfz, ft), apply_norm("zscore", ppz, pt)]
        Xi = np.c_[apply_norm("zscore", pfz, isf).ravel(), apply_norm("zscore", ppz, isp).ravel()]
        gmm = gmm_lr_fit(yd, Xd)
        s_gmm_t, s_gmm_i = gmm(Xt), gmm(Xi).reshape(isf.shape)
        mlp = qmlp_fit(yd, np.c_[Xd, Qd])
        s_mlp_t, s_mlp_i = mlp(np.c_[Xt, Qt]), mlp(np.c_[Xi, Qi.reshape(-1, 3)]).reshape(isf.shape)

        for norm in NORMS:
            pf, pp = fit_norm(norm, yd, fd), fit_norm(norm, yd, pd_)
            nfd, npd = apply_norm(norm, pf, fd), apply_norm(norm, pp, pd_)
            nft, npt = apply_norm(norm, pf, ft), apply_norm(norm, pp, pt)
            infs, inps = apply_norm(norm, pf, isf), apply_norm(norm, pp, isp)

            e_f, e_p = max(eer(yd, nfd), 1e-4), max(eer(yd, npd), 1e-4)  # floor: a perfect DEV modality
            dp_f, dp_p = dprime(yd, nfd), dprime(yd, npd)
            fr_f, fr_p = fdr(yd, nfd), fdr(yd, npd)
            w_eer = (1 / e_p) / (1 / e_f + 1 / e_p)
            w_dp = dp_p / (dp_f + dp_p)
            w_fdr = fr_p / (fr_f + fr_p)
            w_opt, dev_curve = best_weight(yd, nfd, npd)
            lr = LogisticRegression(class_weight="balanced").fit(np.c_[nfd, npd], yd)

            mm = lambda s, p_: apply_norm("minmax", p_, s)  # noqa: E731  (rules needing [0,1])
            pfm, ppm = fit_norm("minmax", yd, fd), fit_norm("minmax", yd, pd_)

            fused = {
                "Face only": (nft, infs),
                "Fingerprint only": (npt, inps),
                "SUM (w=0.5)": (0.5 * nft + 0.5 * npt, 0.5 * infs + 0.5 * inps),
                "MAX": (np.maximum(nft, npt), np.maximum(infs, inps)),
                "MIN": (np.minimum(nft, npt), np.minimum(infs, inps)),
                "PRODUCT": (np.clip(mm(ft, pfm), 0, None) * np.clip(mm(pt, ppm), 0, None),
                            np.clip(mm(isf, pfm), 0, None) * np.clip(mm(isp, ppm), 0, None)),
                "EER-weighted": ((1 - w_eer) * nft + w_eer * npt, (1 - w_eer) * infs + w_eer * inps),
                "d'-weighted": ((1 - w_dp) * nft + w_dp * npt, (1 - w_dp) * infs + w_dp * inps),
                "FDR-weighted": ((1 - w_fdr) * nft + w_fdr * npt, (1 - w_fdr) * infs + w_fdr * inps),
                "Logistic Reg.": (lr.decision_function(np.c_[nft, npt]),
                                  lr.decision_function(np.c_[infs.ravel(), inps.ravel()]).reshape(infs.shape)),
                "GMM-LR": (s_gmm_t, s_gmm_i),
                "Quality-MLP": (s_mlp_t, s_mlp_i),
                "OPT-W": ((1 - w_opt) * nft + w_opt * npt, (1 - w_opt) * infs + w_opt * inps),
                # QCN-W / QAG-W use their own (quality-conditioned) normalisation -> same in every `norm` block
                "QCN-W": ((1 - w_q) * zft + w_q * zpt, (1 - w_q) * zfi + w_q * zpi),
                "QAG-W (proposed)": (s_qag_t, s_qag_i),
            }
            for name, (sv, si) in fused.items():
                rows.append(dict(rep=rep, norm=norm, method=name, EER=eer(yt, sv) * 100,
                                 GAR_FAR1=gar_at(yt, sv, 0.01) * 100, GAR_FAR01=gar_at(yt, sv, 0.001) * 100,
                                 AUC=roc_auc_score(yt, sv) * 100, Rank1=rank1(si, plab, glab) * 100,
                                 dprime=dprime(yt, sv)))
                if norm == "zscore":
                    pooled.setdefault(name, ([], []))
                    pooled[name][0].append(yt), pooled[name][1].append(sv)
            test_curve = np.array([eer(yt, (1 - w) * nft + w * npt) for w in W_GRID])
            curves.append(dict(rep=rep, norm=norm, dev=dev_curve.tolist(), test=test_curve.tolist()))
            weights_log.append(dict(rep=rep, norm=norm, w_fp_eer=w_eer, w_fp_dprime=w_dp, w_fp_fdr=w_fdr,
                                    w_fp_opt=w_opt, w_fp_qcn=w_q, tau_face=qpar["tau_face"],
                                    qag_theta=",".join(f"{v:.4f}" for v in theta), qag_w_test_mean=float(w_t.mean()),
                                    qag_w_test_std=float(w_t.std()),
                                    face_split=bool(qpar["face_split"]), ashman_d=ashman_d(fq_dev, tau),
                                    frac_lowq_face_dev=float(np.mean(face["quality"][rd["face_idx"][dev_imgs]] < qpar["tau_face"])), lr_coef_face=float(lr.coef_[0, 0]),
                                    lr_coef_fp=float(lr.coef_[0, 1]), dev_eer_face=e_f * 100, dev_eer_fp=e_p * 100,
                                    fingers=",".join(map(str, rd["fingers"])),
                                    face_subjects=",".join(map(str, rd["face_subj"]))))
        print(f"[{scenario}] rep {rep + 1}/{R} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "per_repetition_results.csv"), index=False)
    pd.DataFrame(weights_log).to_csv(os.path.join(out, "learned_weights.csv"), index=False)
    with open(os.path.join(out, "eer_vs_weight_curves.json"), "w") as fh:
        json.dump({"w_grid": W_GRID.tolist(), "curves": curves}, fh)
    np.savez_compressed(os.path.join(out, "pooled_test_scores_zscore.npz"),
                        **{f"{k}__y": np.concatenate(v[0]) for k, v in pooled.items()},
                        **{f"{k}__s": np.concatenate(v[1]) for k, v in pooled.items()})

    # summary tables ---------------------------------------------------------------
    order = list(dict.fromkeys(df["method"]))
    agg = df.groupby(["norm", "method"]).agg(["mean", "std"]).drop(columns="rep")
    agg.to_csv(os.path.join(out, "summary_all_normalisations.csv"))

    # significance: proposed vs. SUM and vs. best single modality (paired over repetitions, z-score norm)
    sig = []
    for norm in NORMS:
        d = df[df.norm == norm].pivot(index="rep", columns="method", values="EER")
        for prop in ["QAG-W (proposed)", "QCN-W", "OPT-W"]:
            for base in ["Face only", "Fingerprint only", "SUM (w=0.5)", "EER-weighted", "Logistic Reg.",
                         "GMM-LR", "Quality-MLP", "OPT-W", "QCN-W"]:
                if base == prop:
                    continue
                diff = d[prop] - d[base]
                p = wilcoxon(d[prop], d[base]).pvalue if np.any(diff != 0) else 1.0
                sig.append(dict(norm=norm, proposed=prop, baseline=base, mean_EER_diff=diff.mean(),
                                wins=int((diff < 0).sum()), ties=int((diff == 0).sum()), losses=int((diff > 0).sum()),
                                p_value=p))
    pd.DataFrame(sig).to_csv(os.path.join(out, "significance_wilcoxon.csv"), index=False)

    md = ["# [%s] results summary (TEST set, mean ± s.d. over %d repetitions)\n" % (scenario, R)]
    for norm in NORMS:
        md.append(f"\n## Normalization: {norm}\n")
        md.append("| Method | EER (%) ↓ | GAR@FAR=1% ↑ | GAR@FAR=0.1% ↑ | AUC (%) ↑ | Rank-1 (%) ↑ |")
        md.append("|---|---|---|---|---|---|")
        for m in order:
            r = agg.loc[(norm, m)]
            md.append(f"| {m} | {r[('EER', 'mean')]:.2f} ± {r[('EER', 'std')]:.2f} | "
                      f"{r[('GAR_FAR1', 'mean')]:.2f} ± {r[('GAR_FAR1', 'std')]:.2f} | "
                      f"{r[('GAR_FAR01', 'mean')]:.2f} ± {r[('GAR_FAR01', 'std')]:.2f} | "
                      f"{r[('AUC', 'mean')]:.2f} | {r[('Rank1', 'mean')]:.2f} ± {r[('Rank1', 'std')]:.2f} |")
    wl = pd.DataFrame(weights_log)
    md.append("\n## Learned fingerprint weight w_fp (estimated on DEV, mean ± s.d.)\n")
    md.append("| Normalization | EER-based | d'-based | FDR-based | OPT-W | QCN-W |")
    md.append("|---|---|---|---|---|---|")
    for norm in NORMS:
        g = wl[wl.norm == norm]
        md.append(f"| {norm} | {g.w_fp_eer.mean():.3f} ± {g.w_fp_eer.std():.3f} | {g.w_fp_dprime.mean():.3f} ± "
                  f"{g.w_fp_dprime.std():.3f} | {g.w_fp_fdr.mean():.3f} ± {g.w_fp_fdr.std():.3f} | "
                  f"{g.w_fp_opt.mean():.3f} ± {g.w_fp_opt.std():.3f} | {g.w_fp_qcn.mean():.3f} ± {g.w_fp_qcn.std():.3f} |")
    md.append(f"\nQAG-W adaptive weight (per-comparison w_fp on TEST): mean {wl.qag_w_test_mean.mean():.3f}, "
              f"s.d. across comparisons {wl.qag_w_test_std.mean():.3f}")
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    which = sys.argv[1:] or list(SCENARIOS)
    for sc in which:
        run(sc)
