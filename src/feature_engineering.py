"""Causal (look-back only) time-series feature engineering.

Every feature at time t is computed from readings at times <= t of the SAME equipment/chamber
(`unit_id`). Nothing looks forward, so features are safe for time-based validation.
`verify_no_lookahead` proves this by recomputing features on truncated data.
"""
import numpy as np
import pandas as pd

from .config import SENSORS, KEY_SENSORS, STEPS_PER_HOUR

LAGS = [1, 3, 6, 12, 24]          # 15 min, 45 min, 1.5 h, 3 h, 6 h  (sampling = 15 min)
ROLL_SHORT, ROLL_LONG = 12, 48    # 3 h and 12 h windows
STATIC_INPUTS = SENSORS + ["maintenance_flag", "wafer_count", "process_duration"]
TIME_FEATURES = ["hour", "day_of_week"]   # meaningful here: daily cycle & weekly pattern


def add_calendar_features(df):
    """hour/day/day_of_week/week/month, used for EDA. Only `hour` and `day_of_week` go to the model:
    in a 90-day window `day`, `week` and `month` just encode calendar position (they would let a
    model memorise 'when' instead of learning sensor behaviour), so they are NOT model inputs."""
    ts = df["timestamp"]
    out = df.copy()
    out["hour"], out["day"], out["day_of_week"] = ts.dt.hour, ts.dt.day, ts.dt.dayofweek
    out["week"], out["month"] = ts.dt.isocalendar().week.astype(int), ts.dt.month
    return out


def _roll(g, col, window, how, min_periods):
    r = g[col].rolling(window, min_periods=min_periods)
    return getattr(r, how)().reset_index(level=0, drop=True)


def build_features(df):
    """Return `df` (sorted by unit/time) plus engineered feature columns."""
    df = add_calendar_features(df.sort_values(["unit_id", "timestamp"]).reset_index(drop=True))
    g = df.groupby("unit_id", sort=False)
    new = {}
    for s in SENSORS:
        # -- lag features (only for the key sensors) --
        if s in KEY_SENSORS:
            for k in LAGS:
                new[f"{s}_lag_{k}"] = g[s].shift(k)
        # -- rolling statistics over the last ROLL_SHORT readings --
        for how in ["mean", "std", "min", "max", "median"]:
            new[f"{s}_roll{ROLL_SHORT}_{how}"] = _roll(g, s, ROLL_SHORT, how, 3)
        m_long = _roll(g, s, ROLL_LONG, "mean", 12)
        s_long = _roll(g, s, ROLL_LONG, "std", 12)
        new[f"{s}_roll{ROLL_LONG}_mean"], new[f"{s}_roll{ROLL_LONG}_std"] = m_long, s_long
        # -- trend features --
        new[f"{s}_diff_1"] = g[s].diff()                                      # change vs previous reading
        new[f"{s}_pct_change_1"] = g[s].pct_change(fill_method=None)          # % change vs previous reading
        new[f"{s}_rate_of_change_1h"] = (df[s] - g[s].shift(STEPS_PER_HOUR))  # change per hour
        m6, m24 = _roll(g, s, 6, "mean", 3), _roll(g, s, 24, "mean", 6)
        new[f"{s}_short_trend"] = m6 - m6.groupby(df["unit_id"]).shift(6)      # last 1.5 h vs previous 1.5 h
        new[f"{s}_long_trend"] = m24 - m24.groupby(df["unit_id"]).shift(24)    # last 6 h vs previous 6 h
        new[f"{s}_zscore_{ROLL_LONG}"] = (df[s] - m_long) / s_long             # deviation from recent normal
    feats = pd.DataFrame(new, index=df.index).replace([np.inf, -np.inf], np.nan)
    return pd.concat([df, feats], axis=1)


def get_feature_columns(df_feat):
    """All model-input columns. Excludes labels and consequence columns (alarm, status, health, defects)."""
    engineered = [c for c in df_feat.columns
                  if any(tag in c for tag in ["_lag_", "_roll", "_diff_", "_pct_change_",
                                              "_rate_of_change_", "_trend", "_zscore_"])]
    return STATIC_INPUTS + TIME_FEATURES + engineered


def verify_no_lookahead(df, n_units=2, n_rows=1500, seed=0):
    """Leakage test: features at time <= T must be identical whether or not data after T exist."""
    units = sorted(df["unit_id"].unique())[:n_units]
    sub = df[df["unit_id"].isin(units)].sort_values(["unit_id", "timestamp"])
    sub = sub.groupby("unit_id").head(n_rows)
    cutoff = sub["timestamp"].sort_values().iloc[int(len(sub) * 0.5)]
    full = build_features(sub)
    trunc = build_features(sub[sub["timestamp"] <= cutoff])
    cols = get_feature_columns(full)
    a = full[full["timestamp"] <= cutoff].reset_index(drop=True)[cols].to_numpy(float)
    b = trunc.reset_index(drop=True)[cols].to_numpy(float)
    ok = np.allclose(a, b, equal_nan=True)
    return ok, int(np.isnan(a).sum())
