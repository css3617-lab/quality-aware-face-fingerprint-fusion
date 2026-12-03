# Quality-Aware Weighting in Score-Level Fusion of Deep Face and Fingerprint Recognizers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24769841.svg)](https://doi.org/10.5281/zenodo.24769841)

Code, score matrices and results for the paper

> S. Cho and J.-I. Kong, "Conditions for Effective Quality-Aware Weighting in Score-Level Fusion of Deep Face and
> Fingerprint Recognizers under Degraded Acquisition," submitted to *IEEE Access*, 2026.

The study fuses an ArcFace face recognizer (SCRFD detection + ArcFace R50) with a FingerNet-based minutiae matcher
at score level, and compares fifteen fusion schemes on two chimeric databases under four acquisition scenarios
(30 subject-disjoint DEV/TEST repetitions each). The proposed **QAG-W** (quality-aware gated weighting) combines
quality-conditioned Z-normalization with a logistic gate on pair-level sample quality.

## Repository layout

| Path | Contents |
|---|---|
| `code/` | Matchers, degradations and the fusion/evaluation framework (Dataset A). `fusion_experiment.py` holds every fusion scheme and the protocol; `fusion_v2.py` re-runs it on Dataset B. `fingernet_numpy.py` is a NumPy-only FingerNet forward pass. |
| `code_v2/` | Dataset B pipeline: in-the-wild faces (LFW) and multi-sensor fingerprints (`run_v2.py`), degradations (`degrade_v2.py`), quality measures (`quality.py`). |
| `results/` | Dataset A (ORL x FVC2002 DB3_A, 40 subjects). `scores_*.npz` and `deep/scores_*.npz` are the full score matrices; scenario folders `D1`–`D4` (deep recognizers, paper A1–A4) and `S1`–`S4` (classical matchers, paper Appendix A). |
| `results_v2/` | Dataset B (LFW x FVC2000/2002/2004, 150 subjects). Score matrices plus scenario folders `V1`–`V4` (paper B1–B4), gain decomposition tables and English figures. |
| `results_extra/` | Further experiments of Section 6 of the paper: ablation (`e1_ablation_all.csv`), DEV-size learning curves (`e2_devsize_all.csv`), quality strata (`e3_strata_all.csv`), cross-database transfer (`e4_transfer_all.csv`), gate regularization (`e5_l2_all.csv`), fusion cost (`e6_cost_B4.csv`), all quoted numbers (`extra_numbers.json`) and figures. |
| `results_extra/` (revision) | `e7_bssr1_all.csv` (real multimodal scores, NIST BSSR1), `e8_qbaselines_all.csv` (quality-based likelihood-ratio fusion, logistic regression with quality interactions, embedding-norm face quality), `e9_selection_all.csv` (scheme selection by cross-validation on DEV), `stats_corrected.json` (Wilcoxon and corrected resampled t-test with Holm correction). |
| `paper/` | LaTeX source of the manuscript (`main.tex`) and its figures. Compile with the official IEEE Access template (`ieeeaccess.cls`), which is not redistributed here. |
| `models/orl_mean_landmarks.npy` | Mean 5-point landmarks used when SCRFD finds no face on an ORL image. |

Each scenario folder contains `summary.md` (all methods, all normalizations), `per_repetition_results.csv`
(raw results of the 30 repetitions), `significance_wilcoxon.csv` (paired Wilcoxon tests), `learned_weights.csv`,
`eer_vs_weight_curves.json` and `qag_gating_rep0.npz` (per-comparison gate weights of repetition 0).
The pooled per-comparison TEST scores (about 190 MB per scenario) are not included; `fusion_experiment.py`
regenerates them.

## Main results (TEST EER %, Z-normalization, mean over 30 repetitions)

| Scenario | Sum rule | Best fixed weight (OPT-W) | QAG-W |
|---|---|---|---|
| A2: degraded face | 2.82 | 2.36 | **2.05** |
| A4: both degraded | 5.81 | 5.91 | **5.26** |
| B3: partial fingerprint | 0.133 | 0.060 | **0.051** |
| B4: both degraded | 1.804 | 1.582 | **1.528** |

Quality adaptation helps when degradation moves one matcher's score distribution in a way that pair-level quality
can predict; when the stronger matcher is robust to the degradation (B2, ArcFace on LFW), the plain sum rule is best.
See Section VI of the paper for the decision guide.

## Reproducing the experiments

Requirements: Python 3.10+, `pip install -r requirements.txt`. No GPU and no PyTorch/TensorFlow are needed.

**Fusion only (from the included score matrices, minutes on a laptop):**

```bash
python code/fusion_experiment.py D1_deep_clean D2_deep_face_unc D3_deep_fp_partial D4_deep_both   # Dataset A
python code/fusion_v2.py                                                                         # Dataset B
python code/make_figures_v2.py                                                                   # figures
```

**Full pipeline (from images):** download the public data and models listed below into `data/`, `data_v2/` and
`models/`, then

```bash
python code/extract_fingernet.py clean 2 && python code/extract_fingernet.py partial 2
python code/compute_scores_deep.py all 2                 # Dataset A score matrices
python code_v2/run_v2.py face 150                        # Dataset B: resumable, time-boxed stages;
python code_v2/run_v2.py fp 150                          # call each one repeatedly until
python code_v2/run_v2.py match 150                       # `python code_v2/run_v2.py status` reports done
python code_v2/run_v2.py assemble
```

All random choices (chimeric pairing, DEV/TEST split, degradations) are seeded.

**Further experiments (Section 6, from the included score matrices, about 1.5 h on two CPU cores):**

```bash
bash code/run_extra.sh 1 & bash code/run_extra.sh 2   # resumable; each job writes its own CSV
python code/extra_experiments.py merge
python code/summarize_extra.py
python code/analysis_existing.py
python code/make_figures_extra.py
```

**Revision experiments (real multimodal scores, new baselines, corrected statistics):**

```bash
python code/convert_bssr1.py data_bssr1/bssr1.zip        # NIST BSSR1, see the table below
python code/bssr1_experiment.py
bash code/run_rev.sh 1 & bash code/run_rev.sh 2           # quality-based baselines + DEV-only selection
python code/stats_corrected.py && python code/rev_summary.py
```

## Third-party data and models (not redistributed)

The databases and pre-trained weights are subject to their providers' licences and must be obtained from them.

| Item | Expected location | Source |
|---|---|---|
| ORL / AT&T Database of Faces | `data/face/ORL/s1..s40/*.pgm` | AT&T Laboratories Cambridge (F. Samaria and A. Harter, 1994) |
| FVC2002 DB3_A | `data/fingerprint/FVC2002_DB3_A/{1..100}_{1..8}.tif` | http://bias.csr.unibo.it/fvc2002/ |
| LFW (deep-funneled) | `data_v2/face/LFW_deepfunneled/<identity>/*.jpg` | http://vis-www.cs.umass.edu/lfw/ |
| FVC2000 DB1–3_B, FVC2002 DB3_B, FVC2004 DB1–4_B | `data_v2/fingerprint/<DB>/{101..110}_{1..8}.tif` | http://bias.csr.unibo.it/fvc2000/ , /fvc2002/ , /fvc2004/ |
| NIST BSSR1 (Set 1, face and fingerprint scores of the same 517 people) | `data_bssr1/bssr1.zip` | https://www.nist.gov/itl/iad/btg/nist-biometric-scores-set-bssr1 (MD5 43f40a6383c8b7a485f17dcfc98ad7bb) |
| InsightFace `buffalo_l` (SCRFD `det_10g.onnx`, ArcFace `w600k_r50.onnx`) | `models/insightface/` | https://github.com/deepinsight/insightface (non-commercial research use) |
| FingerNet weights (`fingernet.pth`) | `models/` | https://github.com/592692070/FingerNet (original), PyTorch port: https://github.com/andreigor/FingerNet-Pytorch-Tensorflow |

## Licence

Code: MIT (see `LICENSE`). Score matrices, results and figures: CC BY 4.0. The licences above do not extend to the
third-party databases and models.

## Citation

If you use this repository, please cite the paper (see `CITATION.cff`) and the archived release:

> S. Cho and J.-I. Kong, *Quality-aware weighting in score-level fusion of deep face and fingerprint recognizers: code, score matrices and results*, version 1.2.0, Zenodo, 2026. doi: [10.5281/zenodo.24769841](https://doi.org/10.5281/zenodo.24769841)
