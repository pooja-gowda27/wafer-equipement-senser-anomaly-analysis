"""Plot helpers shared by the notebooks, the pipeline and the Streamlit dashboard."""
import sys
import matplotlib
if "ipykernel" not in sys.modules:      # headless (pipeline / Streamlit); notebooks keep the inline backend
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from .config import FIG_DIR, SENSORS

sns.set_theme(style="whitegrid", context="notebook")
COL = {"normal": "#4C78A8", "anomaly": "#E4572E", "maint": "#2E933C"}


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    return fig


def plot_sensor_trends(df, unit, start=None, days=14, sensors=("temperature", "pressure", "vibration", "rf_power")):
    d = df[df["unit_id"] == unit].sort_values("timestamp")
    start = start or d["timestamp"].min() + pd.Timedelta(days=30)
    d = d[(d["timestamp"] >= start) & (d["timestamp"] < start + pd.Timedelta(days=days))]
    fig, axes = plt.subplots(len(sensors), 1, figsize=(12, 2.4 * len(sensors)), sharex=True)
    for ax, s in zip(np.atleast_1d(axes), sensors):
        ax.plot(d["timestamp"], d[s], lw=0.8, color=COL["normal"])
        a = d[d["anomaly_label"] == 1]
        ax.scatter(a["timestamp"], a[s], s=10, color=COL["anomaly"], label="anomaly", zorder=3)
        for t in d.loc[(d["maintenance_flag"] == 1) & (d["maintenance_flag"].shift(1, fill_value=0) == 0), "timestamp"]:
            ax.axvline(t, color=COL["maint"], ls="--", lw=1)
        ax.set_ylabel(s)
    np.atleast_1d(axes)[0].set_title(f"Sensor trends - {unit} (red = labelled anomaly, green dashed = maintenance)")
    np.atleast_1d(axes)[0].legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_temp_vs_pressure(df, n=8000, seed=0):
    d = df[df["maintenance_flag"] == 0].sample(min(n, len(df)), random_state=seed)
    fig, ax = plt.subplots(figsize=(7, 5))
    for lab, c, name in [(0, COL["normal"], "normal"), (1, COL["anomaly"], "anomaly")]:
        x = d[d["anomaly_label"] == lab]
        ax.scatter(x["temperature"], x["pressure"], s=6, alpha=0.4 if lab == 0 else 0.8, color=c, label=name)
    ax.set(xlabel="temperature", ylabel="pressure", title="Temperature vs pressure (maintenance rows removed)")
    ax.legend()
    return fig


def plot_corr_heatmap(df):
    cols = SENSORS + ["wafer_count", "process_duration", "defect_rate", "equipment_health", "anomaly_label"]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Correlation heatmap")
    return fig


def plot_health_distribution(df):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="equipment_health", hue=df["anomaly_label"].map({0: "normal", 1: "anomaly"}),
                 bins=40, stat="density", common_norm=False, palette=[COL["normal"], COL["anomaly"]], ax=ax)
    ax.set_title("Equipment health index distribution")
    return fig


def plot_anomaly_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    rate = df.groupby("unit_id")["anomaly_label"].mean() * 100
    rate.plot.bar(ax=axes[0], color=COL["anomaly"])
    axes[0].set(title="Anomaly rate by equipment/chamber", ylabel="% of readings", xlabel="")
    wk = df.set_index("timestamp")["anomaly_label"].resample("W").mean() * 100
    wk.plot(ax=axes[1], marker="o", color=COL["anomaly"])
    axes[1].set(title="Weekly anomaly rate (all units)", ylabel="%", xlabel="")
    fig.tight_layout()
    return fig


def plot_sensor_distributions(df):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6))
    d = df[df["maintenance_flag"] == 0]
    for ax, s in zip(axes.ravel(), SENSORS):
        for lab, c in [(0, COL["normal"]), (1, COL["anomaly"])]:
            sns.kdeplot(d.loc[d["anomaly_label"] == lab, s].dropna(), ax=ax, color=c, fill=True, alpha=0.3,
                        label=["normal", "anomaly"][lab], warn_singular=False)
        ax.set_title(s)
        ax.set_xlabel("")
    axes[0, 0].legend()
    fig.tight_layout()
    return fig


def plot_maintenance_timeline(df):
    units = sorted(df["unit_id"].unique())
    fig, axes = plt.subplots(len(units), 1, figsize=(12, 1.8 * len(units)), sharex=True)
    for ax, u in zip(axes, units):
        d = df[df["unit_id"] == u].sort_values("timestamp")
        ax.plot(d["timestamp"], d["equipment_health"].rolling(8, min_periods=1).mean(), lw=0.8, color=COL["normal"])
        for t in d.loc[(d["maintenance_flag"] == 1) & (d["maintenance_flag"].shift(1, fill_value=0) == 0), "timestamp"]:
            ax.axvline(t, color=COL["maint"], ls="--")
        ax.set_ylabel(u, rotation=0, labelpad=40, fontsize=8)
    axes[0].set_title("Equipment health index with maintenance events (green dashed)")
    fig.tight_layout()
    return fig


def plot_defect_trends(df):
    fig, ax = plt.subplots(figsize=(11, 4))
    for u, d in df.groupby("unit_id"):
        d.set_index("timestamp")["defect_rate"].resample("D").mean().plot(ax=ax, label=u, lw=1.2)
    ax.set(title="Daily mean defect rate (simulated)", ylabel="defect rate", xlabel="")
    ax.legend(ncol=3, fontsize=8)
    return fig


def plot_missing(df):
    m = df[SENSORS].isna().mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    m.plot.barh(ax=ax, color=COL["normal"])
    ax.set(title="Missing values per sensor (raw data, %)")
    return fig


# ------------------------------------------------------------ model / anomaly plots -------
def plot_confusion_matrices(y, probas, thresholds):
    fig, axes = plt.subplots(1, len(probas), figsize=(4.2 * len(probas), 3.8))
    for ax, (name, p) in zip(np.atleast_1d(axes), probas.items()):
        cm = confusion_matrix(y, (p >= thresholds[name]).astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["normal", "anomaly"], yticklabels=["normal", "anomaly"])
        ax.set(title=name, xlabel="predicted", ylabel="actual")
    fig.tight_layout()
    return fig


def plot_roc_pr(y, probas):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(rc, pr, label=name)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="ROC curve (test period)", xlabel="false positive rate", ylabel="true positive rate")
    axes[1].axhline(np.mean(y), color="k", ls="--", lw=0.8, label="no-skill")
    axes[1].set(title="Precision-recall curve (test period)", xlabel="recall", ylabel="precision")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    return fig


def plot_importance(series, title, top=15):
    s = series.sort_values(ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(8, 0.34 * top + 1.2))
    s.plot.barh(ax=ax, color=COL["normal"])
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_detection_window(d, flags, title, days=10):
    """True labels vs detector flags for one unit over a window (shows what each method catches)."""
    d = d.sort_values("timestamp")
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1.4]})
    axes[0].plot(d["timestamp"], d["temperature"], lw=0.8, color=COL["normal"])
    a = d[d["anomaly_label"] == 1]
    axes[0].scatter(a["timestamp"], a["temperature"], s=12, color=COL["anomaly"], label="true anomaly")
    axes[0].set(ylabel="temperature", title=title)
    axes[0].legend(loc="upper right")
    for i, (name, f) in enumerate(flags.items()):
        axes[1].scatter(d["timestamp"][f.loc[d.index]], np.full(int(f.loc[d.index].sum()), i), s=8, label=name)
    axes[1].scatter(a["timestamp"], np.full(len(a), len(flags)), s=8, color=COL["anomaly"])
    axes[1].set_yticks(range(len(flags) + 1))
    axes[1].set_yticklabels(list(flags) + ["TRUE"])
    fig.tight_layout()
    return fig
