"""Shared helpers for the COMP9417 customer-feedback replication."""
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, log_loss)

# Data directory. Resolution order:
#   1. the COMP9417_DATA environment variable, if set
#   2. the ./data folder shipped alongside these scripts  <- default
#   3. /mnt/user-data/uploads (the original environment)
_HERE = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.environ.get("COMP9417_DATA") or (
    os.path.join(_HERE, "data")
    if os.path.isfile(os.path.join(_HERE, "data", "X_train.csv"))
    else "/mnt/user-data/uploads"
)

SEED = 42
N_CLASSES = 28


# ----------------------------------------------------------------------------- data
def load_data():
    X = pd.read_csv(f"{UPLOADS}/X_train.csv").to_numpy(dtype=np.float64)
    y = pd.read_csv(f"{UPLOADS}/y_train.csv")["label"].to_numpy()
    X1 = pd.read_csv(f"{UPLOADS}/X_test_1.csv").to_numpy(dtype=np.float64)
    X2 = pd.read_csv(f"{UPLOADS}/X_test_2.csv").to_numpy(dtype=np.float64)
    y2 = pd.read_csv(f"{UPLOADS}/y_test_2_reduced.csv")["label"].to_numpy()
    return X, y, X1, X2, y2


def split(X, y, test_size=0.2):
    """80/20 stratified-where-possible split. Classes with <2 members cannot be
    stratified, so we fall back to a plain random split in that case."""
    counts = np.bincount(y, minlength=N_CLASSES)
    strat = y if counts[counts > 0].min() >= 2 else None
    return train_test_split(X, y, test_size=test_size, random_state=SEED,
                            stratify=strat)


# --------------------------------------------------------------------------- metrics
def class_weights(y_true, scheme="balanced"):
    """Per-sample weights derived from the *training* class frequencies."""
    counts = np.bincount(y_true, minlength=N_CLASSES).astype(float)
    counts[counts == 0] = np.nan
    if scheme == "balanced":            # N / (K * n_c)  -> mean weight 1
        w = len(y_true) / (np.count_nonzero(~np.isnan(counts)) * counts)
    elif scheme == "inverse":           # 1 / n_c        -> tiny weights
        w = 1.0 / counts
    else:
        raise ValueError(scheme)
    return np.nan_to_num(w)[y_true]


def weighted_log_loss(y_true, proba, scheme="balanced", normalise=True, eps=1e-6):
    """Weighted cross-entropy.

    scheme='balanced', normalise=True  -> macro-average of per-class mean loss
                                          (the headline metric; ~0-5 range)
    scheme='inverse',  normalise=False -> (1/N) * sum_i (1/n_{y_i}) * loss_i
                                          (reproduces the small numbers in the
                                          report's Results table, ~0.005 range)

    `eps` is the probability floor. Models that emit hard 0/1 probabilities
    (Decision Tree, kNN, Random Forest) are extremely sensitive to it: every
    minority-class miss costs -log(eps). Reported at 1e-6 and 1e-15 so the
    dependence is visible rather than hidden.
    """
    w = class_weights(y_true, scheme)
    ll = -np.log(np.clip(proba[np.arange(len(y_true)), y_true], eps, 1.0))
    return float(np.sum(w * ll) / (np.sum(w) if normalise else len(y_true)))


def evaluate(y_true, y_pred, proba=None, fit_time=np.nan):
    out = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1":        f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro":  f1_score(y_true, y_pred, average="macro", zero_division=0),
        "time_s":    fit_time,
    }
    if proba is not None:
        proba = align_proba(proba)
        out["log_loss"] = log_loss(y_true, proba, labels=list(range(N_CLASSES)))
        out["wll_balanced"] = weighted_log_loss(y_true, proba, "balanced", True, 1e-6)
        out["wll_balanced_e15"] = weighted_log_loss(y_true, proba, "balanced", True, 1e-15)
        out["wll_inverse"] = weighted_log_loss(y_true, proba, "inverse", False, 1e-6)
    return out


def align_proba(proba, classes=None):
    """Expand a (n, k) probability matrix to (n, 28) columns indexed by label."""
    if proba.shape[1] == N_CLASSES and classes is None:
        return proba
    full = np.zeros((proba.shape[0], N_CLASSES))
    full[:, np.asarray(classes)] = proba
    return full


def predict_full(model, X):
    """predict_proba re-indexed onto the full 0..27 label space."""
    p = model.predict_proba(X)
    return align_proba(p, model.classes_)


# ------------------------------------------------------------------------- balancing
def smote_balance(X, y, k_neighbors=5):
    """SMOTE, with k adapted per class (classes with <2 members are left alone)."""
    from imblearn.over_sampling import SMOTE
    counts = pd.Series(y).value_counts()
    usable = counts[counts >= 2].index
    mask = np.isin(y, usable)
    k = min(k_neighbors, int(counts[usable].min()) - 1)
    sm = SMOTE(random_state=SEED, k_neighbors=max(k, 1))
    Xr, yr = sm.fit_resample(X[mask], y[mask])
    if (~mask).any():                      # re-attach singleton classes untouched
        Xr, yr = np.vstack([Xr, X[~mask]]), np.concatenate([yr, y[~mask]])
    return Xr, yr


def cluster_centroid_balance(X, y, target=None):
    """Cluster-centroid undersampling (Lin et al. 2017, 'Centers').

    Every class larger than `target` is replaced by `target` KMeans centroids;
    smaller classes are kept in full. Default target = median class size.
    """
    from sklearn.cluster import KMeans
    counts = pd.Series(y).value_counts()
    if target is None:
        target = int(np.median(counts.values))
    Xs, ys = [], []
    for c, n in counts.items():
        Xc = X[y == c]
        if n > target:
            km = KMeans(n_clusters=target, random_state=SEED, n_init=3).fit(Xc)
            Xs.append(km.cluster_centers_)
            ys.append(np.full(target, c))
        else:
            Xs.append(Xc)
            ys.append(np.full(n, c))
    return np.vstack(Xs), np.concatenate(ys)


def cluster_centroid_nn_balance(X, y, target=None):
    """'Centers_NN' variant: keep the real sample nearest each centroid."""
    from sklearn.cluster import KMeans
    from sklearn.neighbors import NearestNeighbors
    counts = pd.Series(y).value_counts()
    if target is None:
        target = int(np.median(counts.values))
    Xs, ys = [], []
    for c, n in counts.items():
        Xc = X[y == c]
        if n > target:
            km = KMeans(n_clusters=target, random_state=SEED, n_init=3).fit(Xc)
            nn = NearestNeighbors(n_neighbors=1).fit(Xc)
            idx = np.unique(nn.kneighbors(km.cluster_centers_,
                                          return_distance=False).ravel())
            Xs.append(Xc[idx]); ys.append(np.full(len(idx), c))
        else:
            Xs.append(Xc); ys.append(np.full(n, c))
    return np.vstack(Xs), np.concatenate(ys)


# ---------------------------------------------------------------------------- models
def make_models(seed=SEED):
    """The seven candidate models, at the report's default hyper-parameters."""
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.linear_model import SGDClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    return {
        "Naive Bayes":    GaussianNB(),
        "Decision Tree":  DecisionTreeClassifier(random_state=seed),
        "SGD Classifier": SGDClassifier(loss="log_loss", random_state=seed, n_jobs=-1),
        "kNN":            KNeighborsClassifier(n_neighbors=5, weights="uniform",
                                               algorithm="auto", leaf_size=30, p=2,
                                               metric="minkowski", n_jobs=-1),
        "SVM":            SVC(C=1.0, kernel="rbf", gamma="scale",
                              probability=True, random_state=seed),
        "Random Forest":  RandomForestClassifier(random_state=seed, n_jobs=-1),
        "XGBoost":        XGBClassifier(eval_metric="mlogloss", random_state=seed,
                                        n_estimators=100, max_depth=6,
                                        learning_rate=0.3, subsample=1.0,
                                        colsample_bytree=1.0, gamma=0,
                                        tree_method="hist", n_jobs=-1),
    }


def fit_score(model, Xtr, ytr, Xva, yva):
    t0 = time.time()
    model.fit(Xtr, ytr)
    t = time.time() - t0
    return evaluate(yva, model.predict(Xva), predict_full(model, Xva), t), model
