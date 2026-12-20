"""Streamlit dashboard - Equipment Sensor Trend & Anomaly Analysis (SIMULATED data).

Run:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import visualization as viz
from src.config import METRICS_PATH, SCORED_PATH, SENSORS
from src.predict import MIN_HISTORY, load_bundle, predict_from_history, top_contributions

st.set_page_config(page_title="Equipment Sensor Anomaly Analysis", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(SCORED_PATH, parse_dates=["timestamp"])


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def load_metrics():
    return json.loads(Path(METRICS_PATH).read_text())


if not Path(SCORED_PATH).exists():
    st.error("Data not found. Run `python run_pipeline.py` first.")
    st.stop()

df, bundle, metrics = load_data(), get_bundle(), load_metrics()
MODEL_COL = {"Logistic Regression": "proba_lr", "Random Forest": "proba_rf", "XGBoost": "proba_xgb"}

st.sidebar.title("Sensor Anomaly Analysis")
page = st.sidebar.radio("Page", ["Overview", "Sensor Monitoring", "Anomaly Detection",
                                 "Model Prediction", "Model Performance"])
st.sidebar.warning("All data are **simulated** (inspired by generic industrial process-chamber monitoring). "
                   "Not real semiconductor or Applied Materials data.")

# ------------------------------------------------------------------------------ Overview ----
if page == "Overview":
    st.title("Equipment Sensor Trend & Anomaly Analysis")
    n_anom = int(df["anomaly_label"].sum())
    c = st.columns(5)
    c[0].metric("Observations", f"{len(df):,}")
    c[1].metric("Equipment / chambers", f"{df['equipment_id'].nunique()} / {df['unit_id'].nunique()} units")
    c[2].metric("Labelled anomalies", f"{n_anom:,}")
    c[3].metric("Anomaly rate", f"{100 * n_anom / len(df):.2f}%")
    c[4].metric("Mean health index", f"{df['equipment_health'].mean():.1f}")

    st.subheader("Current equipment health (latest reading per unit)")
    last = df.sort_values("timestamp").groupby("unit_id").tail(1).set_index("unit_id")
    cur = pd.DataFrame({"latest timestamp": last["timestamp"], "health index": last["equipment_health"].round(1),
                        "wafers since maintenance": last["wafer_count"],
                        "XGBoost anomaly risk": last["proba_xgb"].round(3),
                        "defect rate": last["defect_rate"].round(2)})
    st.dataframe(cur, width='stretch')
    a, b = st.columns(2)
    a.pyplot(viz.plot_anomaly_distribution(df))
    b.pyplot(viz.plot_maintenance_timeline(df))

# ------------------------------------------------------------------- Sensor Monitoring ----
elif page == "Sensor Monitoring":
    st.title("Sensor Monitoring")
    c = st.columns(4)
    eq = c[0].selectbox("Equipment", sorted(df["equipment_id"].unique()))
    ch = c[1].selectbox("Chamber", sorted(df[df["equipment_id"] == eq]["chamber_id"].unique()))
    sensor = c[2].selectbox("Sensor", SENSORS)
    roll = c[3].slider("Rolling-mean window (readings, 15 min each)", 4, 96, 12)
    d = df[(df["equipment_id"] == eq) & (df["chamber_id"] == ch)].sort_values("timestamp")
    t0, t1 = d["timestamp"].min().date(), d["timestamp"].max().date()
    rng_ = st.slider("Date range", t0, t1, (t0, t1))
    d = d[(d["timestamp"].dt.date >= rng_[0]) & (d["timestamp"].dt.date <= rng_[1])]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(d["timestamp"], d[sensor], lw=0.7, alpha=0.7, label=sensor)
    ax.plot(d["timestamp"], d[sensor].rolling(roll, min_periods=1).mean(), lw=1.6, color="black", label=f"rolling mean ({roll})")
    a = d[d["anomaly_label"] == 1]
    ax.scatter(a["timestamp"], a[sensor], s=12, color="#E4572E", label="labelled anomaly", zorder=3)
    starts = d.loc[(d["maintenance_flag"] == 1) & (d["maintenance_flag"].shift(1, fill_value=0) == 0), "timestamp"]
    for i, t in enumerate(starts):
        ax.axvline(t, color="#2E933C", ls="--", label="maintenance" if i == 0 else None)
    ax.set(ylabel=sensor, title=f"{eq} / {ch} - {sensor}")
    ax.legend(loc="upper right")
    st.pyplot(fig)
    st.caption(f"{len(a)} labelled anomalous readings and {len(starts)} maintenance event(s) in the selected range.")

# ------------------------------------------------------------------ Anomaly Detection ----
elif page == "Anomaly Detection":
    st.title("Anomaly Detection")
    methods = {"Isolation Forest (train 95th-pct threshold)": "if_flag",
               "Isolation Forest (val-calibrated threshold)": "if_flag_calibrated",
               "Control chart (statistical)": "control_chart", "IQR fences (statistical)": "iqr",
               "Rolling z-score (statistical)": "zscore", "Statistical vote (>=2 of 3)": "vote_2_of_3"}
    c = st.columns(3)
    m = c[0].selectbox("Detection method", list(methods))
    units = ["All"] + sorted(df["unit_id"].unique())
    u = c[1].selectbox("Unit", units)
    scope = c[2].selectbox("Period", ["test", "val", "train", "all"])
    d = df.copy()
    if u != "All":
        d = d[d["unit_id"] == u]
    if scope != "all":
        d = d[d["split"] == scope]
    flag = d[methods[m]].astype(bool)
    tp, fp, fn = int((flag & (d.anomaly_label == 1)).sum()), int((flag & (d.anomaly_label == 0)).sum()), int((~flag & (d.anomaly_label == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    k = st.columns(4)
    k[0].metric("Flagged readings", f"{int(flag.sum()):,}")
    k[1].metric("Precision", f"{prec:.2f}")
    k[2].metric("Recall", f"{rec:.2f}")
    k[3].metric("F1", f"{2 * prec * rec / max(prec + rec, 1e-9):.2f}")
    if scope == "train":
        st.info("Training-period scores are in-sample (the detector's baseline was fitted on these rows).")
    show = d[flag].sort_values("if_score", ascending=False)[["timestamp", "equipment_id", "chamber_id", "if_score"] + SENSORS + ["anomaly_label"]]
    show = show.rename(columns={"if_score": "anomaly score (IF)", "anomaly_label": "true label"})
    num = show.select_dtypes("number").columns
    show[num] = show[num].round(3)
    st.dataframe(show.head(500), width='stretch', height=380)
    st.caption("'anomaly score (IF)' is the Isolation Forest score (higher = more unusual); it is shown for every method.")

# ------------------------------------------------------------------- Model Prediction ----
elif page == "Model Prediction":
    st.title("Model Prediction (what-if)")
    st.write("Pick a reading from the test period, optionally change the latest sensor values, and see the "
             "predicted risk. Rolling/lag/trend features are rebuilt from the preceding readings of that unit.")
    c = st.columns(3)
    model_name = c[0].selectbox("Model", list(MODEL_COL), index=1)
    u = c[1].selectbox("Unit", sorted(df["unit_id"].unique()))
    du = df[df["unit_id"] == u].sort_values("timestamp").reset_index(drop=True)
    test_rows = du[du["split"] == "test"]
    ts = c[2].selectbox("Timestamp (test period)", test_rows["timestamp"].iloc[::24].tolist(), index=20)
    pos = int(du.index[du["timestamp"] == ts][0])
    hist = du.iloc[max(0, pos - MIN_HISTORY - 20): pos + 1].copy()
    last = hist.iloc[-1]
    st.markdown("**Latest sensor values (editable)**")
    cols = st.columns(4)
    new_vals = {}
    for i, s in enumerate(SENSORS):
        new_vals[s] = cols[i % 4].number_input(s, value=float(round(last[s], 3)), format="%.3f", key=f"{u}{ts}{s}")
    for s, v in new_vals.items():
        hist.iloc[-1, hist.columns.get_loc(s)] = v
    proba, pred, thr, X = predict_from_history(hist, bundle, model_name)
    k = st.columns(4)
    k[0].metric("Anomaly risk score", f"{proba:.3f}")
    k[1].metric("Decision threshold", f"{thr:.3f}")
    k[2].metric("Predicted condition", "ANOMALOUS" if pred else "Normal")
    k[3].metric("True label (simulated)", "Anomalous" if last["anomaly_label"] == 1 else "Normal")
    st.progress(float(min(proba, 1.0)))
    st.markdown("**Features pushing the XGBoost risk up or down** (SHAP values, log-odds)")
    contrib = top_contributions(X, bundle)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(contrib["feature"][::-1], contrib["contribution"][::-1],
            color=["#E4572E" if v > 0 else "#4C78A8" for v in contrib["contribution"][::-1]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("contribution to anomaly risk (red = increases)")
    st.pyplot(fig)
    st.dataframe(contrib.round(3), width='stretch')

# ------------------------------------------------------------------ Model Performance ----
else:
    st.title("Model Performance (test period)")
    st.caption("Chronological split: train -> validation -> test, with a 6-hour purge gap. Thresholds were tuned on "
               "the validation period only.")
    comp = pd.DataFrame(metrics["supervised_test"]).T[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    st.dataframe(comp.round(3), width='stretch')
    st.info(f"Predicting 'normal' for every row would already score {metrics['naive_all_normal_accuracy_test']:.3f} "
            "accuracy - that is why precision, recall, F1 and ROC/PR-AUC matter.")
    te = df[df["split"] == "test"]
    y = te["anomaly_label"].values
    probas = {n: te[c].values for n, c in MODEL_COL.items()}
    thr = {n: metrics["supervised_test"][n]["threshold"] for n in MODEL_COL}
    st.pyplot(viz.plot_confusion_matrices(y, probas, thr))
    st.pyplot(viz.plot_roc_pr(y, probas))
    a, b = st.columns(2)
    a.image(str(ROOT / "reports" / "figures" / "11_xgb_importance.png"))
    b.image(str(ROOT / "reports" / "figures" / "12_xgb_shap.png"))
