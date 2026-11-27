"""v2 fusion experiment: 150 chimeric subjects (LFW faces x multi-sensor FVC fingerprints), 6 samples each,
75/75 subject-disjoint DEV/TEST split, 30 repetitions. Re-uses every method of fusion_experiment.py
unchanged; only the database construction differs.

Inputs : results_v2/scores_face_{clean,unc}.npz, results_v2/scores_fingerprint_{clean,partial}.npz
Outputs: results_v2/<scenario>/...  (same files as v1)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fusion_experiment as fe  # noqa: E402

fe.RES = os.path.join(os.path.dirname(HERE), "results_v2")
fe.N_SUBJ, fe.N_SAMP, fe.R = 150, 6, 30
fe.SCENARIOS = {
    "V1_clean": ("scores_face_clean.npz", "scores_fingerprint_clean.npz"),
    "V2_face_degraded": ("scores_face_unc.npz", "scores_fingerprint_clean.npz"),
    "V3_fp_partial": ("scores_face_clean.npz", "scores_fingerprint_partial.npz"),
    "V4_both": ("scores_face_unc.npz", "scores_fingerprint_partial.npz"),
}


def build_rep_v2(rep, face, fp):
    rng = np.random.default_rng(5000 + rep)
    f_ids = np.unique(face["subject"])
    p_ids = np.unique(fp["subject"])
    f_sel = rng.choice(f_ids, fe.N_SUBJ, replace=False)
    p_sel = rng.choice(p_ids, fe.N_SUBJ, replace=False)
    face_idx, fp_idx, subj = [], [], []
    for v in range(fe.N_SUBJ):
        fi = rng.choice(np.where(face["subject"] == f_sel[v])[0], fe.N_SAMP, replace=False)
        pi = rng.choice(np.where(fp["subject"] == p_sel[v])[0], fe.N_SAMP, replace=False)
        face_idx.extend(fi), fp_idx.extend(pi), subj.extend([v] * fe.N_SAMP)
    perm = rng.permutation(fe.N_SUBJ)
    return dict(face_idx=np.array(face_idx), fp_idx=np.array(fp_idx), subj=np.array(subj),
                dev=perm[:fe.N_SUBJ // 2], test=perm[fe.N_SUBJ // 2:], fingers=p_sel, face_subj=f_sel)


fe.build_rep = build_rep_v2

if __name__ == "__main__":
    for sc in (sys.argv[1:] or list(fe.SCENARIOS)):
        fe.run(sc)
