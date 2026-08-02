# COMP9417 — Replication of *"Can I Speak to the Manager?"*

Reproduction of the group report's experiments on the 28-class customer-feedback
dataset (10,000 × 300 NLP features, imbalance ratio 746.5), plus three checks the
original report did not run.

---

## 1. Setup

```bash
python3 -m venv .venv && source .venv/bin/activate    # optional but recommended
pip install -r requirements.txt
```

Python 3.10+ is fine. Versions used for the results in `outputs/`:
numpy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0, scipy 1.17.1, xgboost 3.3.0,
imbalanced-learn 0.14.2, matplotlib.

### Data — already included

The six CSVs ship inside this archive under `data/`, and `common.py` finds them
automatically. **Nothing to configure.**

```
data/
  X_train.csv              10000 x 300
  y_train.csv              10000 x 1   (column: label)
  X_test_1.csv              1000 x 300
  X_test_2.csv              2020 x 300
  y_test_2_reduced.csv       202 x 1   (labels for the FIRST 202 rows of X_test_2)
  predictions_test1_svm.csv 1000 x 1   (the group's submission; used by 06 for
                                        an agreement check)
```

To point the scripts at data somewhere else, set an environment variable —
no code edit needed:

```bash
export COMP9417_DATA=/path/to/your/csvs
```

`common.py` resolves the directory in this order: `$COMP9417_DATA`, then the
bundled `./data`, then `/mnt/user-data/uploads`.

---

## 2. Running

Everything writes to `outputs/` (already present with my results; scripts overwrite). Create it if missing:

```bash
mkdir -p outputs
```

Run in order, or just `bash run_all.sh`:

```bash
python3 01_data_analysis.py       > outputs/log_01.txt 2>&1   #  ~5 s
python3 02_model_benchmark.py     > outputs/log_02.txt 2>&1   #  ~7 min
python3 03_resampling.py          > outputs/log_03.txt 2>&1   # ~30 min
python3 04_distribution_shift.py  > outputs/log_04.txt 2>&1   #  ~2 min
python3 05_feature_importance.py  > outputs/log_05.txt 2>&1   # ~13 min
python3 06_final_model.py         > outputs/log_06.txt 2>&1   #  ~3 min
```

Timings are for a **single CPU core**. On 4+ cores expect roughly 3–4× faster —
`n_jobs=-1` is already set where scikit-learn supports it. The scripts are
independent apart from `common.py`, so you can run any subset.

If you are on a machine that kills long foreground jobs, detach them:

```bash
setsid nohup bash run_all.sh > outputs/run_all.log 2>&1 < /dev/null &
tail -f outputs/run_all.log
```

### What's slow, and why

- `02` and `03` — `SVC(probability=True)` fits 5-fold internal Platt scaling, so
  each SVM fit costs ~5× a plain one. ~50 s per fit on 8,000 rows, single core.
- `03` — full-balance SMOTE inflates the training set to **100,324 rows**. SVC is
  O(n²)–O(n³) and is genuinely intractable at that size, so that one cell is
  **skipped and reported as skipped** rather than filled in. Everything else runs.
- `05` — uses `SVC(probability=False)`, since those tables only need
  accuracy/precision/recall/F1. Much faster.

---

## 3. What each script does

| Script | Report section | Produces |
|---|---|---|
| `common.py` | — | data loading, 80/20 split, metrics (three weighted-log-loss variants), SMOTE + cluster-centroid balancing, the seven models at report defaults |
| `01_data_analysis.py` | III | imbalance statistics, majority-class baseline, `fig_class_distribution.png` |
| `02_model_benchmark.py` | Appendix | 7 models × {scaled, unscaled} → `table_model_benchmark.csv` |
| `03_resampling.py` | V | 6 balancing methods × {kNN, SVM, XGBoost} → `table_resampling.csv` |
| `04_distribution_shift.py` | VI | KS covariate scan, χ² label shift, performance drop → `table_distribution_shift.csv`, `fig_distribution_shift.png` |
| `05_feature_importance.py` | III / Appendix | importances + ablation with a random-drop control → `table_feature_ablation.csv`, `fig_feature_importance.png` |
| `06_final_model.py` | VI / VIII | final SVM, EM prior correction for label shift, test predictions |

### A note on the metric

The report's "weighted entropy" column could not be reproduced directly: its own
tables use at least three mutually inconsistent scalings (values in the 0.005,
0.34 and 2.6 ranges for the same models). `common.weighted_log_loss()` therefore
implements clearly-defined variants and every table reports all of them:

- `wll_balanced` — macro-average of per-class mean cross-entropy, weights
  `N/(K·n_c)`, probability floor 1e-6. **This is the headline metric.**
- `wll_balanced_e15` — same with scikit-learn's 1e-15 floor.
- `wll_inverse` — `(1/N)·Σ (1/n_yi)·loss_i`, which reproduces the small
  0.005-range numbers in the report's Results table.

The floor matters a lot. Decision Tree, kNN and Random Forest emit hard 0/1
probabilities, so every minority-class miss costs exactly `-log(eps)` and their
weighted log loss is essentially determined by that constant. This is the real
reason SVM and XGBoost dominate that column — not better calibration per se.

---

## 4. Results

### Replicates cleanly

Validation accuracy on the 20% holdout, defaults, mine vs report:

| Model | Mine | Report |
|---|---|---|
| Naive Bayes | 0.6045 | 0.5765 |
| Decision Tree | 0.5325 | 0.5300 |
| SGD | 0.6945 | 0.6875 |
| kNN | 0.7330 | 0.7285 |
| **SVM** | **0.7940** | 0.7895 |
| Random Forest | 0.6980 | 0.6970 |
| XGBoost | 0.7620 | 0.7660 |

Class statistics match exactly (class 5 = 4,479; class 16 = 6; IR = 746.5).

The core claim about balancing also holds — weighted log loss (lower is better):

| Method | SVM | XGBoost | kNN |
|---|---|---|---|
| Neither | 1.9135 | 2.7363 | 6.5105 |
| SMOTE (cap 300/class) | 2.6573 | 2.8153 | 6.0572 |
| SMOTE (full balance) | *skipped* | 2.9212 | 6.9094 |
| **Clustering (median=104)** | **1.6683** | **1.9132** | 6.2782 |
| Clustering_NN (median=104) | 1.6892 | 1.9690 | 5.9959 |
| Clustering (Lin, k=5) | 2.8341 | 2.2969 | 4.6835 |

Cluster-centroid undersampling beats both SMOTE and no balancing, exactly as the
report argues. Note the trade-off the report doesn't mention: clustering *lowers*
raw accuracy (SVM 0.794 → 0.566) while raising macro-F1 (0.449 → 0.420 at
median, 0.431 for Centers_NN) and weighted log loss. It buys minority-class
performance with majority-class performance.

### Diverges from the report

1. **XGBoost is not the best model.** SVM wins on accuracy, weighted F1, log loss
   *and* macro-F1 (0.449 vs 0.389) in the report's own comparison, and has the
   best weighted log loss under clustering too. Nothing in the tables supports
   selecting XGBoost.

2. **The feature-importance conclusion doesn't survive a control.** The report
   says dropping low-importance features "significantly lowered performance."
   Adding a random-drop control (`05`):

   | Model | All 300 | Drop 20 least | Drop 20 **random** | Drop 100 least |
   |---|---|---|---|---|
   | SVM | 0.7940 | 0.7895 | 0.7935 | 0.7855 |
   | kNN | 0.7330 | 0.7350 | 0.7330 | 0.7305 |
   | Naive Bayes | 0.6045 | 0.6045 | 0.6060 | 0.6140 |
   | Random Forest | 0.6980 | 0.6900 | 0.6940 | 0.6960 |

   Dropping the 20 weakest features costs SVM 0.0045; dropping 20 at random costs
   0.0005. Both are within noise, kNN and Naive Bayes improve, and removing 100
   features barely registers. RF importances are near-uniform (max/min = 17.9,
   mean ≈ 1/300), as expected for dense embedding dimensions.

3. **The distribution shift is far larger than reported, and X_test_1 is clean.**
   The report says KS flagged ~100 features (⅓). Actual: **224/300 under
   Bonferroni**, 268 under BH-FDR. A train-vs-itself negative control flags only
   4/300, so these are not multiple-testing artefacts. Critically, `X_test_1`
   shows almost no shift (8 features under FDR) — the problem is specific to
   `X_test_2`, a distinction the report never draws. Label shift is severe
   (χ² = 538, p ≈ 2×10⁻⁹⁶): class 5 falls from 44.8% of training to 4.5% of the
   test labels while class 12 rises from 4.6% to 21.3%. SVM accuracy drops
   0.794 → 0.614 and mean top-class confidence 0.784 → 0.639.

4. **Minor:** 12 classes hold <1% of the data, not 11. And the 300 features are
   already standardised (per-feature mean ∈ [−0.13, 0.12], std ∈ [0.96, 1.04]),
   which is why the report's "with scaling" and "without scaling" tables are
   nearly identical — `StandardScaler` is close to a no-op on this data.

### Added: an attempted fix for the shift — which fails, informatively

The report's remedy is "retrain on the new data", but only 202 of 2,020
`X_test_2` rows are labelled. *If* the problem were pure label shift, `p(x|y)`
would be unchanged, only the prior would move, and it could be corrected with
**no labels at all** — so `06_final_model.py` estimates the target prior by EM on
the unlabelled test features (Saerens, Latinne & Decaestecker 2002) and rescales:

```
p_adj(c|x) ∝ p(c|x) · π_target(c) / π_source(c)
```

The 202 labels are held out and used only for scoring. **It makes things much
worse:**

| | Accuracy | Weighted F1 | Macro F1 | Weighted log loss |
|---|---|---|---|---|
| Uncorrected | 0.6733 | 0.6663 | 0.4510 | 1.6797 |
| EM prior-corrected | 0.3317 | 0.4004 | 0.2388 | 3.4698 |

The diagnostic is in the estimated prior itself: total variation distance to the
true test prior barely moves (0.577 → 0.575), i.e. EM does not recover the target
prior at all. Class 12 is estimated at 0.095 against an actual 0.213; class 8 is
pushed the wrong way entirely (0.052 → 0.027, actual 0.144).

That is exactly what you expect when the label-shift assumption is violated — and
`04` already showed it is: 224/300 features shift, so `p(x|y)` has moved too.
This is a **mixed covariate-and-label shift**, and prior correction is only valid
under the pure-label case. The negative result is worth keeping in the write-up,
because it converts the report's assertion ("retraining is the appropriate
solution") into something demonstrated rather than asserted: the cheap
label-free correction is available, was tried, and is invalid here.

### Added: the submitted predictions don't come from the described model

`06` compares against the group's `predictions_test1_svm.csv`. Agreement is only
**50.7%**, and the reason is visible in the distributions:

| | class 5 share | distinct classes predicted |
|---|---|---|
| SVM trained on raw `X_train` (this repo) | 0.426 | 19 |
| `predictions_test1_svm.csv` (submitted) | 0.209 | 28 |

Training prior for class 5 is 0.448. A plain SVM on the unbalanced data inherits
that prior and never predicts 9 of the 28 classes; the submitted file predicts
all 28 and suppresses class 5 to roughly half. So the submission was produced by
an SVM trained on **balanced** (SMOTE or cluster-centroid) data, not the plain
SVM the methodology section describes. Worth reconciling before resubmission —
the file and the write-up currently describe different models.

---

## 5. Outputs

```
outputs/
  table_model_benchmark.csv       7 models × 2 scaling settings, all metrics
  table_resampling.csv            6 balancing methods × 3 classifiers
  table_distribution_shift.csv    same SVM evaluated on 4 different sets
  table_feature_importance.csv    per-feature RF / DT / SGD importance
  table_feature_ablation.csv      5 feature subsets × 6 models
  table_shift_correction.csv      before/after EM prior correction
  fig_class_distribution.png
  fig_distribution_shift.png      KS p-values, label priors, confidence histograms
  fig_feature_importance.png
  predictions_test1_svm_replication.csv
  predictions_test2_svm_corrected.csv
  proba_test{1,2}_*.csv           full 28-column probability matrices
  log_0*.txt                      stdout from each script
```

## 6. Reproducibility

`SEED = 42` throughout (`common.py`). The 80/20 split is stratified where
possible; classes with a single member cannot be stratified and fall back to a
random split, which is handled in `common.split()`. Results should reproduce
exactly on the same library versions; small drifts across scikit-learn versions
are normal and, given the ±0.005 effect sizes in the ablation, are the reason
that section needs a control group to interpret at all.
