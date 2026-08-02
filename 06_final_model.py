"""Final model + a fix for the X_test_2 shift the report only diagnoses.

The report's remedy for the distribution shift is "retrain on the new data",
but only 202 of the 2020 X_test_2 rows are labelled. Under *label* shift the
class-conditional densities p(x|y) are unchanged and only the prior p(y)
moves, which can be corrected without any labels at all:

    p_adj(c|x)  proportional to  p(c|x) * pi_target(c) / pi_source(c)

with pi_target estimated by EM on the unlabelled test features
(Saerens, Latinne & Decaestecker, 2002). The 202 labels are held out and used
only to score the result.
"""
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from common import (load_data, split, evaluate, predict_full, UPLOADS,
                    cluster_centroid_balance, SEED, N_CLASSES)

X, y, X1, X2, y2 = load_data()
Xtr, Xva, ytr, yva = split(X, y)
n_lab = len(y2)


def sld_em(proba, prior_src, n_iter=100, tol=1e-8):
    """Estimate the target prior from unlabelled predictions."""
    pi = prior_src.copy()
    for _ in range(n_iter):
        w = proba * (pi / np.maximum(prior_src, 1e-12))
        w /= np.maximum(w.sum(1, keepdims=True), 1e-300)
        new = w.mean(0)
        if np.abs(new - pi).max() < tol:
            break
        pi = new
    return pi


def reprior(proba, prior_src, prior_tgt):
    q = proba * (prior_tgt / np.maximum(prior_src, 1e-12))
    return q / np.maximum(q.sum(1, keepdims=True), 1e-300)


print("Training final SVM on the full 10,000-row training set ...", flush=True)
svm = SVC(C=1.0, kernel="rbf", gamma="scale", probability=True,
          random_state=SEED).fit(X, y)
prior_src = np.bincount(y, minlength=N_CLASSES) / len(y)

P2 = predict_full(svm, X2)                       # all 2020 rows, unlabelled
pi_hat = sld_em(P2, prior_src)
P2_adj = reprior(P2, prior_src, pi_hat)

true_pi = np.bincount(y2, minlength=N_CLASSES) / len(y2)
print(f"\nEstimated vs true target prior (on the 202 labelled rows):")
for c in np.argsort(-true_pi)[:6]:
    print(f"  class {c:>2}: source {prior_src[c]:.3f} | EM estimate "
          f"{pi_hat[c]:.3f} | actual {true_pi[c]:.3f}")
print(f"  total variation distance to source prior: "
      f"{0.5*np.abs(true_pi-prior_src).sum():.3f} -> after EM "
      f"{0.5*np.abs(true_pi-pi_hat).sum():.3f}")

rows = []
for tag, P in [("uncorrected", P2[:n_lab]), ("EM prior-corrected", P2_adj[:n_lab])]:
    m = evaluate(y2, P.argmax(1), P)
    m["setting"] = tag
    rows.append(m)
    print(f"\n{tag:<20} acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
          f"f1_macro={m['f1_macro']:.4f} wll={m['wll_balanced']:.4f} "
          f"logloss={m['log_loss']:.4f}")

pd.DataFrame(rows).to_csv("outputs/table_shift_correction.csv", index=False)

# ------------------------------------------------------------------- predictions out
pd.DataFrame({"label": svm.predict(X1)}).to_csv(
    "outputs/predictions_test1_svm_replication.csv", index=False)
pd.DataFrame({"label": P2_adj.argmax(1)}).to_csv(
    "outputs/predictions_test2_svm_corrected.csv", index=False)
np.savetxt("outputs/proba_test1_svm.csv", predict_full(svm, X1),
           delimiter=",", fmt="%.6f")
np.savetxt("outputs/proba_test2_svm_corrected.csv", P2_adj, delimiter=",", fmt="%.6f")

orig = pd.read_csv(f"{UPLOADS}/predictions_test1_svm.csv")["label"].to_numpy()
mine = svm.predict(X1)
print(f"\nAgreement with the group's submitted X_test_1 predictions: "
      f"{(orig == mine).mean():.3%}")
print("wrote outputs/predictions_test1_svm_replication.csv, "
      "outputs/predictions_test2_svm_corrected.csv (+ probability matrices)")
