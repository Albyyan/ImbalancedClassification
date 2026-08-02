"""Appendix tables - seven models on the raw (unbalanced) 80/20 split,
with and without StandardScaler."""
import sys, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from common import load_data, split, make_models, fit_score

X, y, *_ = load_data()
Xtr, Xva, ytr, yva = split(X, y)
print(f"train {Xtr.shape}  val {Xva.shape}", flush=True)

rows = []
for scaled in (False, True):
    if scaled:
        sc = StandardScaler().fit(Xtr)
        A, B = sc.transform(Xtr), sc.transform(Xva)
    else:
        A, B = Xtr, Xva
    for name, model in make_models().items():
        m, _ = fit_score(model, A, ytr, B, yva)
        m.update(model=name, scaling=scaled)
        rows.append(m)
        print(f"[{'scaled ' if scaled else 'raw    '}] {name:<15} "
              f"acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
              f"wll={m['wll_balanced']:.4f} t={m['time_s']:.1f}s", flush=True)

df = pd.DataFrame(rows)[["model", "scaling", "accuracy", "precision", "recall",
                         "f1", "f1_macro", "time_s", "log_loss",
                         "wll_balanced", "wll_balanced_e15", "wll_inverse"]]
df.to_csv("outputs/table_model_benchmark.csv", index=False)
print("\n", df.round(4).to_string(index=False))
