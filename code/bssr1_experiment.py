"""Real multimodal validation on NIST BSSR1 Set 1 (face and fingerprint scores of the same 517 people).

Data: bssr1.zip from https://www.nist.gov/itl/iad/btg/nist-biometric-scores-set-bssr1 (MD5 43f40a6383c8b7a485f17dcfc98ad7bb),
converted to data_bssr1/bssr1_set1_scores.npz (one 517 x 517 similarity matrix per matcher: face C, face G,
left index, right index; rows = users, columns = enrollees). One user without face-C scores is removed.

Protocol: 30 repetitions, subject-disjoint DEV/TEST halves. Verification uses all user x enrollee scores of
the TEST subjects; identification is closed-set (each TEST user against all TEST enrollees).
For every repetition the same split is also evaluated on a *chimeric* version in which the fingerprint
identities are randomly re-paired with the face identities (within DEV and within TEST), to test whether the
chimeric assumption changes fusion results.
BSSR1 has no quality measures, so only static fusion schemes are evaluated.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fusion_experiment as fe  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results_extra")
R = 30
PAIRS = [("faceC", "fpR"), ("faceC", "fpL"), ("faceG", "fpR"), ("faceG", "fpL")]


def load():
    d = np.load(os.path.join(ROOT, "data_bssr1", "bssr1_set1_scores.npz"))
    bad = np.where((d["faceC"] < 0).all(1))[0]
    keep_u = np.setdiff1d(np.arange(d["faceC"].shape[0]), bad)
    uid, eid = d["user_id"][keep_u], d["enrollee_id"]
    keep_e = np.where(np.isin(eid, uid))[0]
    eid = eid[keep_e]
    order = np.array([np.where(eid == u)[0][0] for u in uid])        # enrollee column of each user's subject
    M = {k: d[k][np.ix_(keep_u, keep_e)][:, order] for k in ("faceC", "faceG", "fpL", "fpR")}
    return M                                                          # square: row i and column i = subject i


def tanh_fit(y, s):
    return {"a": float(s[y].mean()), "b": float(s[y].std())}


def run():
    M = load()
    n = M["faceC"].shape[0]
    rows = []
    for rep in range(R):
        rng = np.random.default_rng(7000 + rep)
        perm = rng.permutation(n)
        dev, test = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])
        # chimeric re-pairing of fingerprint identities inside each half
        chim = np.arange(n)
        chim[dev] = rng.permutation(dev)
        chim[test] = rng.permutation(test)
        for fk, pk in PAIRS:
            for mode in ("real", "chimeric"):
                F = M[fk]
                P = M[pk] if mode == "real" else M[pk][np.ix_(chim, chim)]

                def block(idx):
                    sf, sp = F[np.ix_(idx, idx)], P[np.ix_(idx, idx)]
                    y = np.eye(len(idx), dtype=bool)
                    return y.ravel(), sf.ravel(), sp.ravel(), sf, sp

                yd, fd, pd_, _, _ = block(dev)
                yt, ft, pt, SFt, SPt = block(test)
                pfz, ppz = fe.fit_norm("zscore", yd, fd), fe.fit_norm("zscore", yd, pd_)
                nfd, npd = fe.apply_norm("zscore", pfz, fd), fe.apply_norm("zscore", ppz, pd_)
                nft, npt = fe.apply_norm("zscore", pfz, ft), fe.apply_norm("zscore", ppz, pt)
                tf, tp = tanh_fit(yd, fd), tanh_fit(yd, pd_)
                hft, hpt = fe.apply_norm("tanh", tf, ft), fe.apply_norm("tanh", tp, pt)
                e_f, e_p = max(fe.eer(yd, nfd), 1e-4), max(fe.eer(yd, npd), 1e-4)
                w_eer = (1 / e_p) / (1 / e_f + 1 / e_p)
                w_opt, _ = fe.best_weight(yd, nfd, npd)
                lr = LogisticRegression(class_weight="balanced").fit(np.c_[nfd, npd], yd)
                gmm = fe.gmm_lr_fit(yd, np.c_[nfd, npd])
                s = {"Face only": nft, "Fingerprint only": npt, "SUM (Z)": 0.5 * nft + 0.5 * npt,
                     "SUM (tanh)": 0.5 * hft + 0.5 * hpt, "EER-weighted": (1 - w_eer) * nft + w_eer * npt,
                     "OPT-W": (1 - w_opt) * nft + w_opt * npt, "Logistic Reg.": lr.decision_function(np.c_[nft, npt]),
                     "GMM-LR": gmm(np.c_[nft, npt])}
                k = len(test)
                for name, sv in s.items():
                    S = sv.reshape(k, k)
                    rows.append(dict(rep=rep, pair=f"{fk}+{pk}", mode=mode, method=name, EER=fe.eer(yt, sv) * 100,
                                     GAR_FAR01=fe.gar_at(yt, sv, 0.001) * 100, GAR_FAR1=fe.gar_at(yt, sv, 0.01) * 100,
                                     Rank1=float(np.mean(np.argmax(S, 1) == np.arange(k))) * 100, w_opt=w_opt,
                                     dev_eer_face=e_f * 100, dev_eer_fp=e_p * 100))
        print(f"[BSSR1] rep {rep} done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "e7_bssr1_all.csv"), index=False)


if __name__ == "__main__":
    run()
