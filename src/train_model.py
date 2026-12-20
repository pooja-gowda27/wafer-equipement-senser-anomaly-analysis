"""Leakage-safe training of Logistic Regression, Random Forest and XGBoost.

Everything that is *fitted* (feature selection, imputation, scaling, hyper-parameters, decision
threshold) uses TRAIN and VALIDATION rows only. The TEST period is touched once, at the very end.
"""
import itertools
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED, TARGET


def select_features(X_train, y_train, feature_cols, corr_thr=0.95, top_k=40, seed=SEED):
    """Train-only feature selection: (1) drop constant columns, (2) drop one of each highly
    correlated pair (|r| > corr_thr), (3) keep the top_k by Random-Forest importance."""
    X = X_train[feature_cols]
    cols = [c for c in feature_cols if X[c].nunique(dropna=True) > 1]
    corr = X[cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    drop = [c for c in upper.columns if (upper[c] > corr_thr).any()]
    cols = [c for c in cols if c not in drop]
    imp = SimpleImputer(strategy="median").fit(X[cols])
    rf = RandomForestClassifier(n_estimators=120, max_depth=8, min_samples_leaf=20,
                                class_weight="balanced_subsample", n_jobs=1, random_state=seed)
    rf.fit(imp.transform(X[cols]), y_train)
    order = np.argsort(rf.feature_importances_)[::-1][:top_k]
    return [cols[i] for i in order], dict(n_start=len(feature_cols), n_after_corr=len(cols),
                                          n_final=len(order))


def best_threshold(y, proba):
    """Probability threshold that maximises F1 on the VALIDATION set."""
    grid = np.unique(np.quantile(proba, np.linspace(0.5, 0.999, 300)))
    f1s = [f1_score(y, proba >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def metrics_at(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, proba), pr_auc=average_precision_score(y, proba),
                threshold=float(thr), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def _logreg(C, seed):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000,
                                                random_state=seed))])


def _rf(p, seed):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                                    n_jobs=1, random_state=seed, **p))])


def _xgb(p, spw, seed, early=None):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("clf", xgb.XGBClassifier(objective="binary:logistic", tree_method="hist",
                                               scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
                                               eval_metric="aucpr", n_jobs=1, random_state=seed,
                                               early_stopping_rounds=early, **p))])


def tune_and_fit(Xtr, ytr, Xva, yva, seed=SEED, log=print):
    """Grid / small random search scored by validation PR-AUC. Returns fitted models + best params."""
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    res, best = {}, {}

    # Logistic Regression
    scores = {C: average_precision_score(yva, _logreg(C, seed).fit(Xtr, ytr).predict_proba(Xva)[:, 1])
              for C in [0.01, 0.1, 1, 10]}
    best["Logistic Regression"] = {"C": max(scores, key=scores.get)}
    res["Logistic Regression"] = _logreg(best["Logistic Regression"]["C"], seed).fit(Xtr, ytr)
    log(f"  LR tuned: {best['Logistic Regression']}")

    # Random Forest
    grid = [dict(max_depth=d, min_samples_leaf=l, max_features="sqrt")
            for d, l in itertools.product([8, 12], [5, 20])]
    sc = [average_precision_score(yva, _rf(p, seed).fit(Xtr, ytr).predict_proba(Xva)[:, 1]) for p in grid]
    best["Random Forest"] = grid[int(np.argmax(sc))]
    res["Random Forest"] = _rf(best["Random Forest"], seed).fit(Xtr, ytr)
    log(f"  RF tuned: {best['Random Forest']}")

    # XGBoost (early stopping on the validation set)
    rng = np.random.default_rng(seed)
    cand = [dict(max_depth=int(rng.choice([3, 4, 5, 6])), learning_rate=float(rng.choice([0.03, 0.05, 0.1])),
                 min_child_weight=int(rng.choice([1, 5, 10])), n_estimators=600) for _ in range(8)]
    best_sc, best_p, best_n = -1, None, None
    imp = SimpleImputer(strategy="median").fit(Xtr)
    for p in cand:
        m = _xgb(p, spw, seed, early=40)[-1]
        m.fit(imp.transform(Xtr), ytr, eval_set=[(imp.transform(Xva), yva)], verbose=False)
        s = average_precision_score(yva, m.predict_proba(imp.transform(Xva))[:, 1])
        if s > best_sc:
            best_sc, best_p, best_n = s, p, m.best_iteration + 1
    best_p = {**best_p, "n_estimators": int(best_n)}
    best["XGBoost"] = best_p
    res["XGBoost"] = _xgb(best_p, spw, seed).fit(Xtr, ytr)
    log(f"  XGB tuned: {best_p}")
    return res, best
