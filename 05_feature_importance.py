"""Section III (feature importance) + Appendix ablation.

The report drops the 20 least-important features and finds performance falls.
With 300 features and only 20 removed, the effect size is tiny, so we add a
random-20 control and a larger sweep to see whether the effect is real.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_data, split, SEED

X, y, *_ = load_data()
Xtr, Xva, ytr, yva = split(X, y)

rf = RandomForestClassifier(random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
dt = DecisionTreeClassifier(random_state=SEED).fit(Xtr, ytr)
sgd = SGDClassifier(loss="log_loss", random_state=SEED, n_jobs=-1).fit(Xtr, ytr)

imp = pd.DataFrame({
    "random_forest": rf.feature_importances_,
    "decision_tree": dt.feature_importances_,
    "sgd_abs_coef":  np.abs(sgd.coef_).mean(0),
})
imp["rf_rank"] = imp.random_forest.rank(ascending=False)
imp.to_csv("outputs/table_feature_importance.csv", index_label="feature")
print("Top 10 features by Random Forest importance:")
print(imp.sort_values("random_forest", ascending=False).head(10).round(5).to_string())
print(f"\nRF importance: min={imp.random_forest.min():.6f} "
      f"max={imp.random_forest.max():.6f} "
      f"ratio={imp.random_forest.max()/imp.random_forest.min():.1f}")
print("Rank correlation RF vs DT: "
      f"{imp.random_forest.corr(imp.decision_tree, method='spearman'):.3f}, "
      f"RF vs SGD: {imp.random_forest.corr(imp.sgd_abs_coef, method='spearman'):.3f}")

order = np.argsort(rf.feature_importances_)           # ascending = least useful first
rng = np.random.default_rng(SEED)


def bench(cols, tag):
    A, B = Xtr[:, cols], Xva[:, cols]
    out = []
    models = {
        "Naive Bayes":    GaussianNB(),
        "Decision Tree":  DecisionTreeClassifier(random_state=SEED),
        "SGD Classifier": SGDClassifier(loss="log_loss", random_state=SEED, n_jobs=-1),
        "kNN":            KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "SVM":            SVC(C=1.0, kernel="rbf", gamma="scale", random_state=SEED),
        "Random Forest":  RandomForestClassifier(random_state=SEED, n_jobs=-1),
    }
    for name, m in models.items():
        m.fit(A, ytr)
        p = m.predict(B)
        out.append({"setting": tag, "n_features": len(cols), "model": name,
                    "accuracy": accuracy_score(yva, p),
                    "precision": precision_score(yva, p, average="weighted", zero_division=0),
                    "recall": recall_score(yva, p, average="weighted", zero_division=0),
                    "f1": f1_score(yva, p, average="weighted", zero_division=0)})
        print(f"  {tag:<26} {name:<15} acc={out[-1]['accuracy']:.4f} "
              f"f1={out[-1]['f1']:.4f}", flush=True)
    return out


rows = bench(np.arange(300), "all 300 features")
for d in (20, 50, 100):
    rows += bench(np.sort(order[d:]), f"drop {d} least important")
rows += bench(np.sort(rng.choice(300, 280, replace=False)), "drop 20 at random (control)")

df = pd.DataFrame(rows)
df.to_csv("outputs/table_feature_ablation.csv", index=False)
print("\nAccuracy by setting")
print(df.pivot(index="model", columns="setting", values="accuracy").round(4).to_string())
print("\nWeighted F1 by setting")
print(df.pivot(index="model", columns="setting", values="f1").round(4).to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(range(300), np.sort(rf.feature_importances_)[::-1], color="steelblue")
ax[0].set(title="Random Forest feature importance (sorted)",
          xlabel="feature rank", ylabel="importance")
piv = df.pivot(index="model", columns="setting", values="accuracy")
piv.plot.bar(ax=ax[1], rot=30)
ax[1].set(title="Accuracy after removing features", ylabel="accuracy")
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("outputs/fig_feature_importance.png", dpi=140)
print("saved outputs/fig_feature_importance.png")
