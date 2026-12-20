"""Two anomaly-detection approaches: (1) statistical rules, (2) Isolation Forest.

Both are UNSUPERVISED: labels are only used afterwards to evaluate (and, for one clearly marked
variant, to calibrate a threshold on the validation period).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SENSORS, SEED


# ------------------------------------------------------------------ statistical approach ----
def rolling_zscore_flags(df, window=96, thr=3.5):
    """Causal rolling z-score. Mean/std come from the previous `window` readings (24 h) and
    EXCLUDE the current one, so a spike cannot hide itself. Good for sudden spikes."""
    g = df.groupby("unit_id", sort=False)
    z = pd.DataFrame(index=df.index)
    for s in SENSORS:
        prev = g[s].shift(1)
        grp = prev.groupby(df["unit_id"], sort=False)
        mu = grp.rolling(window, min_periods=24).mean().reset_index(level=0, drop=True)
        sd = grp.rolling(window, min_periods=24).std().reset_index(level=0, drop=True)
        z[s] = (df[s] - mu) / sd
    return (z.abs() > thr), z


def fit_baseline(df_train):
    """Per-unit, per-sensor robust baseline (median, scaled MAD, quartiles) from TRAIN data,
    excluding maintenance rows."""
    base = {}
    ok = df_train[df_train["maintenance_flag"] == 0]
    for u, d in ok.groupby("unit_id"):
        b = {}
        for s in SENSORS:
            x = d[s].dropna()
            q1, q3 = x.quantile([0.25, 0.75])
            med = x.median()
            mad = 1.4826 * (x - med).abs().median()
            xbar_sd = x.rolling(6).mean().dropna().std()      # empirical sd of a 6-reading mean
            b[s] = dict(q1=q1, q3=q3, med=med, mad=mad, xbar_sd=xbar_sd)
        base[u] = b
    return base


def iqr_flags(df, base, k=3.0):
    """Flag readings outside [Q1 - k*IQR, Q3 + k*IQR] of the unit's baseline (k=3: 'extreme' outliers)."""
    out = pd.DataFrame(False, index=df.index, columns=SENSORS)
    for u, idx in df.groupby("unit_id").groups.items():
        for s in SENSORS:
            b = base[u][s]
            iqr = b["q3"] - b["q1"]
            x = df.loc[idx, s]
            out.loc[idx, s] = (x < b["q1"] - k * iqr) | (x > b["q3"] + k * iqr)
    return out


def control_chart_flags(df, base, n=6, sigmas=3.0):
    """Shewhart-style chart on the mean of the last `n` readings vs baseline +/- sigmas * sd(mean).
    The limits are estimated empirically so autocorrelated noise does not cause constant alarms.
    Good for gradual shifts that single readings hide."""
    g = df.groupby("unit_id", sort=False)
    out = pd.DataFrame(False, index=df.index, columns=SENSORS)
    for s in SENSORS:
        xbar = g[s].rolling(n, min_periods=3).mean().reset_index(level=0, drop=True)
        med = df["unit_id"].map({u: base[u][s]["med"] for u in base})
        sd = df["unit_id"].map({u: base[u][s]["xbar_sd"] for u in base})
        out[s] = ((xbar - med).abs() > sigmas * sd)
    return out


def statistical_detectors(df, base):
    """Run all statistical detectors. Returns a DataFrame of boolean flags (maintenance rows are
    never flagged because maintenance is a known, expected state)."""
    zf, _ = rolling_zscore_flags(df)
    f = pd.DataFrame(index=df.index)
    f["zscore"] = zf.any(axis=1)
    f["iqr"] = iqr_flags(df, base).any(axis=1)
    f["control_chart"] = control_chart_flags(df, base).any(axis=1)
    f["vote_2_of_3"] = f[["zscore", "iqr", "control_chart"]].sum(axis=1) >= 2
    f = f.mul((df["maintenance_flag"] == 0).to_numpy(), axis=0).astype(bool)
    return f


# ------------------------------------------------------------------ Isolation Forest -------
def add_baseline_deviation(df_feat, base):
    """Per-unit standardised sensor values: (reading - unit baseline median) / baseline MAD, for the
    raw reading and its 3-hour rolling mean. Removes unit-to-unit offsets so Isolation Forest sees
    'how far from this unit's normal', not 'which unit is this'. Baseline comes from TRAIN data."""
    out = df_feat.copy()
    for s in SENSORS:
        med = out["unit_id"].map({u: base[u][s]["med"] for u in base})
        mad = out["unit_id"].map({u: base[u][s]["mad"] for u in base})
        out[f"{s}_dev"] = (out[s] - med) / mad
        out[f"{s}_roll12_dev"] = (out[f"{s}_roll12_mean"] - med) / mad
    return out


def isolation_forest_columns(df_feat=None):
    cols = [f"{s}_dev" for s in SENSORS] + [f"{s}_roll12_dev" for s in SENSORS]
    cols += [f"{s}_roll12_std" for s in SENSORS]
    cols += [f"{s}_short_trend" for s in SENSORS]
    return cols


def fit_isolation_forest(df_train_feat, cols, seed=SEED):
    """Fit on TRAIN rows only (maintenance rows removed). No labels are used."""
    X = df_train_feat.loc[df_train_feat["maintenance_flag"] == 0, cols]
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("if", IsolationForest(n_estimators=300, max_samples=512, random_state=seed,
                                            n_jobs=1))])
    return pipe.fit(X)


def anomaly_score(pipe, df_feat, cols):
    """Higher = more anomalous."""
    Xt = pipe[:-1].transform(df_feat[cols])
    return -pipe.named_steps["if"].score_samples(Xt)


# ------------------------------------------------------------------ evaluation -------------
def evaluate_flags(y_true, flags):
    y, p = np.asarray(y_true).astype(int), np.asarray(flags).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(precision=precision_score(y, p, zero_division=0),
                recall=recall_score(y, p, zero_division=0),
                f1=f1_score(y, p, zero_division=0),
                flagged_pct=100 * p.mean(), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def best_f1_threshold(y_true, scores):
    qs = np.unique(np.quantile(scores, np.linspace(0.80, 0.999, 150)))
    f1s = [f1_score(y_true, scores >= q, zero_division=0) for q in qs]
    return float(qs[int(np.argmax(f1s))])
