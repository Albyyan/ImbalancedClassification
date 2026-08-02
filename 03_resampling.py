"""Section V - resampling comparison.

Balancing is fitted on the training fold only; the validation fold keeps its
original (imbalanced) distribution so the metrics stay honest.
"""
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from common import (load_data, split, fit_score, smote_balance,
                    cluster_centroid_balance, cluster_centroid_nn_balance, SEED)

X, y, *_ = load_data()
Xtr, Xva, ytr, yva = split(X, y)
counts = pd.Series(ytr).value_counts()
median_sz, min_sz = int(np.median(counts.values)), int(counts.min())


def smote_capped(cap):
    def f(Xa, ya):
        from imblearn.over_sampling import SMOTE
        c = pd.Series(ya).value_counts()
        strat = {k: max(v, cap) for k, v in c.items() if v >= 2}
        k = min(5, int(c[c >= 2].min()) - 1)
        sm = SMOTE(random_state=SEED, sampling_strategy=strat, k_neighbors=max(k, 1))
        keep = np.isin(ya, list(strat))
        Xr, yr = sm.fit_resample(Xa[keep], ya[keep])
        if (~keep).any():
            Xr, yr = np.vstack([Xr, Xa[~keep]]), np.concatenate([yr, ya[~keep]])
        return Xr, yr
    return f


METHODS = {
    "Neither":                    None,
    "SMOTE (full balance)":       smote_balance,
    "SMOTE (cap 300/class)":      smote_capped(300),
    f"Clustering (median={median_sz})":  lambda a, b: cluster_centroid_balance(a, b, median_sz),
    f"Clustering_NN (median={median_sz})": lambda a, b: cluster_centroid_nn_balance(a, b, median_sz),
    f"Clustering (Lin, k={min_sz})":      lambda a, b: cluster_centroid_balance(a, b, min_sz),
}

MODELS = {
    "kNN":     lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "SVM":     lambda: SVC(C=1.0, kernel="rbf", gamma="scale",
                           probability=True, random_state=SEED),
    "XGBoost": lambda: XGBClassifier(eval_metric="mlogloss", random_state=SEED,
                                     tree_method="hist", n_jobs=-1),
}

# SVC is O(n^2)+ ; full-balance SMOTE inflates the training set to ~100k rows,
# which is not tractable here. That cell is reported as skipped, not faked.
SKIP = {("SVM", "SMOTE (full balance)")}

rows = []
for mname, mfun in METHODS.items():
    A, b = (Xtr, ytr) if mfun is None else mfun(Xtr, ytr)
    print(f"\n=== {mname}: train {A.shape[0]} rows, "
          f"{pd.Series(b).value_counts().max()}/{pd.Series(b).value_counts().min()} "
          f"max/min per class", flush=True)
    for cname, cfun in MODELS.items():
        if (cname, mname) in SKIP:
            print(f"    {cname:<8} skipped (intractable)", flush=True)
            continue
        m, _ = fit_score(cfun(), A, b, Xva, yva)
        m.update(method=mname, model=cname, n_train=A.shape[0])
        rows.append(m)
        print(f"    {cname:<8} acc={m['accuracy']:.4f} f1M={m['f1_macro']:.4f} "
              f"wll={m['wll_balanced']:.4f} wll_inv={m['wll_inverse']:.5f} "
              f"t={m['time_s']:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv("outputs/table_resampling.csv", index=False)

df = pd.DataFrame(rows)
print("\n\nWeighted log loss (balanced weights, eps=1e-6) - lower is better")
print(df.pivot(index="method", columns="model", values="wll_balanced").round(4).to_string())
print("\nWeighted log loss, report's inverse-frequency scaling")
print(df.pivot(index="method", columns="model", values="wll_inverse").round(5).to_string())
print("\nMacro F1")
print(df.pivot(index="method", columns="model", values="f1_macro").round(4).to_string())
print("\nAccuracy")
print(df.pivot(index="method", columns="model", values="accuracy").round(4).to_string())
