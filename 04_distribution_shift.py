"""Section VI - unexpected performance on X_test_2, and why.

Three questions:
  1. Does the feature distribution differ?      (two-sample KS per feature)
  2. Does the label distribution differ?        (chi-square goodness of fit)
  3. How much performance is actually lost?     (same model, three eval sets)
"""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.svm import SVC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_data, split, evaluate, predict_full, SEED, N_CLASSES

X, y, X1, X2, y2 = load_data()
Xtr, Xva, ytr, yva = split(X, y)
n_lab = len(y2)
X2_lab = X2[:n_lab]                     # y_test_2_reduced labels the first 202 rows

# ---------------------------------------------------------------- 1. covariate shift
def ks_scan(A, B, alpha=0.05, name=""):
    p = np.array([stats.ks_2samp(A[:, j], B[:, j]).pvalue for j in range(A.shape[1])])
    # Bonferroni + Benjamini-Hochberg, because 300 tests at alpha=.05 yield ~15
    # false positives by construction
    bonf = (p < alpha / len(p)).sum()
    order = np.sort(p)
    bh = (order <= alpha * np.arange(1, len(p) + 1) / len(p))
    bh_n = np.max(np.nonzero(bh)[0]) + 1 if bh.any() else 0
    print(f"{name:<22} raw p<{alpha}: {(p < alpha).sum():3d}/300   "
          f"Bonferroni: {bonf:3d}   BH-FDR: {bh_n:3d}")
    return p

print("Two-sample KS test per feature")
p_t2 = ks_scan(X, X2, name="X_train vs X_test_2")
p_t1 = ks_scan(X, X1, name="X_train vs X_test_1")
p_ctl = ks_scan(*np.split(np.random.default_rng(0).permutation(X), 2),
                name="X_train vs itself")   # negative control
p_lab = ks_scan(X, X2_lab, name="X_train vs X_test_2[:202]")

# --------------------------------------------------------------------- 2. label shift
train_prop = np.bincount(ytr, minlength=N_CLASSES) / len(ytr)
obs = np.bincount(y2, minlength=N_CLASSES)
exp = train_prop * obs.sum()
keep = exp >= 1e-9
chi2, pv = stats.chisquare(obs[keep], exp[keep] * obs[keep].sum() / exp[keep].sum())
print(f"\nLabel shift chi-square: chi2={chi2:.1f}, df={keep.sum()-1}, p={pv:.3e}")
print("  training top-3 classes:", np.argsort(-train_prop)[:3],
      np.round(np.sort(train_prop)[::-1][:3], 3))
print("  y_test_2 top-3 classes:", np.argsort(-obs)[:3],
      np.round(np.sort(obs)[::-1][:3] / obs.sum(), 3))
print(f"  class 5 share: train {train_prop[5]:.3f} -> test_2 {obs[5]/obs.sum():.3f}")

# ------------------------------------------------------------------- 3. actual damage
print("\nTraining SVM (rbf, probability=True) on the 80% split ...", flush=True)
svm = SVC(C=1.0, kernel="rbf", gamma="scale", probability=True,
          random_state=SEED).fit(Xtr, ytr)

rows = []
for name, Xe, ye in [("X_train (in-sample)", Xtr, ytr),
                     ("Validation (20%)", Xva, yva),
                     ("Validation subset n=202", Xva[:n_lab], yva[:n_lab]),
                     ("X_test_2 (labelled 202)", X2_lab, y2)]:
    m = evaluate(ye, svm.predict(Xe), predict_full(svm, Xe))
    m["dataset"], m["n"] = name, len(ye)
    rows.append(m)
    print(f"{name:<26} n={len(ye):5d} acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
          f"prec={m['precision']:.4f} rec={m['recall']:.4f} "
          f"wll={m['wll_balanced']:.4f} wll_inv={m['wll_inverse']:.5f}")

pd.DataFrame(rows).to_csv("outputs/table_distribution_shift.csv", index=False)

# ------------------------------------------------------- confidence / calibration gap
pv_val = predict_full(svm, Xva).max(1)
pv_t2 = predict_full(svm, X2_lab).max(1)
print(f"\nMean top-class confidence: validation {pv_val.mean():.3f} vs "
      f"X_test_2 {pv_t2.mean():.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(p_t2, bins=40, color="crimson", alpha=.7, label="X_test_2")
ax[0].hist(p_ctl, bins=40, color="steelblue", alpha=.5, label="train vs train")
ax[0].set(title="KS p-values across 300 features", xlabel="p-value", ylabel="features")
ax[0].legend()
w = 0.42
ax[1].bar(np.arange(N_CLASSES) - w/2, train_prop, w, label="train")
ax[1].bar(np.arange(N_CLASSES) + w/2, obs / obs.sum(), w, label="y_test_2")
ax[1].set(title="Label distribution", xlabel="class", ylabel="proportion")
ax[1].legend()
ax[2].hist(pv_val, bins=30, alpha=.6, density=True, label="validation")
ax[2].hist(pv_t2, bins=30, alpha=.6, density=True, label="X_test_2")
ax[2].set(title="SVM top-class confidence", xlabel="max predicted probability")
ax[2].legend()
plt.tight_layout(); plt.savefig("outputs/fig_distribution_shift.png", dpi=140)
print("saved outputs/fig_distribution_shift.png")
