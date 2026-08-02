"""Section III - Data Analysis: class imbalance, feature scale, sanity checks."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_data, N_CLASSES

X, y, X1, X2, y2 = load_data()
counts = pd.Series(y).value_counts().sort_values(ascending=False)

print(f"X_train {X.shape} | X_test_1 {X1.shape} | X_test_2 {X2.shape} "
      f"| y_test_2_reduced {y2.shape}")
print(f"classes: {y.min()}..{y.max()}  ({len(counts)} present)")
print(f"majority: class {counts.index[0]} = {counts.iloc[0]} "
      f"({counts.iloc[0]/len(y):.1%})")
print(f"minority: class {counts.index[-1]} = {counts.iloc[-1]}")
print(f"imbalance ratio = {counts.iloc[0]/counts.iloc[-1]:.1f}")
print(f"classes with <1% of data: {(counts/len(y) < 0.01).sum()}")
print(f"\nmissing values: {np.isnan(X).sum()}   "
      f"feature range: [{X.min():.3f}, {X.max():.3f}]")
print(f"per-feature mean in [{X.mean(0).min():.3f}, {X.mean(0).max():.3f}], "
      f"std in [{X.std(0).min():.3f}, {X.std(0).max():.3f}]")

# majority-class baseline: high accuracy, useless model
maj = counts.index[0]
print(f"\nalways-predict-{maj} baseline accuracy = {(y == maj).mean():.4f}")

print("\nfull class distribution")
print(pd.DataFrame({"count": counts, "pct": (counts/len(y)*100).round(2)}).to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(counts.index.astype(str), counts.values, color="steelblue")
ax[0].set(title="Class distribution (X_train)", xlabel="class", ylabel="samples")
ax[1].bar(counts.index.astype(str), counts.values, color="steelblue")
ax[1].set_yscale("log")
ax[1].set(title="Class distribution (log scale)", xlabel="class", ylabel="samples")
ax[1].axhline(len(y)*0.01, color="crimson", ls="--", label="1% of data")
ax[1].legend()
plt.tight_layout()
plt.savefig("outputs/fig_class_distribution.png", dpi=140)
print("\nsaved outputs/fig_class_distribution.png")
