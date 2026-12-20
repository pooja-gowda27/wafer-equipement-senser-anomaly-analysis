"""Load the trained bundle and score new readings (used by the Streamlit app)."""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from .config import MODEL_PATH
from .feature_engineering import build_features

MIN_HISTORY = 49   # the longest look-back window is 48 readings (+1 for the current one)


def load_bundle(path=MODEL_PATH):
    return joblib.load(path)


def predict_from_history(history, bundle, model_name="XGBoost"):
    """Score the LAST row of `history` (cleaned readings of ONE unit, oldest -> newest).

    Features are rebuilt from the look-back window with exactly the same code used in training,
    so a what-if edit of the latest sensor values also changes its rolling/trend features.
    Returns (probability, predicted_class, threshold)."""
    if len(history) < MIN_HISTORY:
        raise ValueError(f"need at least {MIN_HISTORY} readings of history")
    feats = build_features(history).iloc[[-1]]
    X = feats[bundle["features"]]
    proba = float(bundle["models"][model_name].predict_proba(X)[:, 1][0])
    thr = bundle["thresholds"][model_name]
    return proba, int(proba >= thr), thr, X


def top_contributions(X, bundle, k=8):
    """Per-prediction TreeSHAP contributions from XGBoost (`pred_contribs`), in log-odds units.
    Positive = pushes towards 'anomalous'."""
    pipe = bundle["models"]["XGBoost"]
    Xi = pipe[:-1].transform(X)
    booster = pipe.named_steps["clf"].get_booster()
    contrib = booster.predict(xgb.DMatrix(Xi, feature_names=list(bundle["features"])), pred_contribs=True)[0]
    s = pd.Series(contrib[:-1], index=bundle["features"])
    out = s.reindex(s.abs().sort_values(ascending=False).index).head(k)
    return pd.DataFrame({"feature": out.index, "contribution": out.values,
                         "value": X.iloc[0][out.index].values})
