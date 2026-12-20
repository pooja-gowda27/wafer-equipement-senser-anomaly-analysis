"""End-to-end pipeline: simulate -> clean -> features -> anomaly detection -> models -> figures.

Run:  python run_pipeline.py
"""
import json
import time

import numpy as np
import pandas as pd

from src import visualization as viz
from src.anomaly_detection import (add_baseline_deviation, anomaly_score, best_f1_threshold, evaluate_flags,
                                   fit_baseline, fit_isolation_forest, isolation_forest_columns,
                                   statistical_detectors)
from src.config import (CLEAN_PATH, METRICS_PATH, MODEL_PATH, RAW_PATH, SCORED_PATH, SEED, SENSORS, TARGET)
from src.data_processing import clean_data, generate_dataset, time_based_split
from src.feature_engineering import build_features, get_feature_columns, verify_no_lookahead
from src.train_model import best_threshold, metrics_at, select_features, tune_and_fit
import joblib
import xgboost as xgb


def main():
    t0 = time.time()
    log = print
    out = {}
    for p in [RAW_PATH.parent, CLEAN_PATH.parent, MODEL_PATH.parent, METRICS_PATH.parent]:
        p.mkdir(parents=True, exist_ok=True)

    log("[1/7] Simulating raw data (SIMULATED - not real equipment data)")
    raw = generate_dataset(seed=SEED)
    raw.to_csv(RAW_PATH, index=False)
    out["raw_shape"] = list(raw.shape)
    out["raw_duplicates"] = int(raw.duplicated().sum())
    out["raw_missing_pct"] = (raw[SENSORS].isna().mean() * 100).round(3).to_dict()

    log("[2/7] Cleaning")
    df = clean_data(raw)
    df.to_csv(CLEAN_PATH, index=False)
    out["clean_shape"] = list(df.shape)
    out["anomaly_rate_pct"] = round(100 * df[TARGET].mean(), 2)

    log("[3/7] Time-series features + leakage test")
    ok, n_nan = verify_no_lookahead(df)
    out["lookahead_test_passed"] = bool(ok)
    log(f"  look-ahead test passed: {ok}")
    assert ok, "feature engineering uses future data!"
    f = build_features(df)
    f["split"] = time_based_split(f)
    cols_all = get_feature_columns(f)
    out["n_candidate_features"] = len(cols_all)
    out["split_rows"] = f["split"].value_counts().to_dict()
    out["split_anomaly_rate_pct"] = (f.groupby("split")[TARGET].mean() * 100).round(2).to_dict()
    out["split_periods"] = {s: [str(g["timestamp"].min()), str(g["timestamp"].max())] for s, g in f.groupby("split")}

    log("[4/7] Anomaly detection (statistical + Isolation Forest)")
    tr, va, te = (f[f.split == s] for s in ("train", "val", "test"))
    base = fit_baseline(tr)
    stat = statistical_detectors(f, base)
    f = add_baseline_deviation(f, base)
    icols = isolation_forest_columns()
    iforest = fit_isolation_forest(f[f.split == "train"], icols)
    f["if_score"] = anomaly_score(iforest, f, icols)
    not_maint = f["maintenance_flag"] == 0
    thr_unsup = float(np.quantile(f.loc[(f.split == "train") & not_maint, "if_score"], 0.95))
    va_ = f[f.split == "val"]
    thr_cal = best_f1_threshold(va_[TARGET].values, va_["if_score"].values)
    f["if_flag"] = (f["if_score"] >= thr_unsup) & not_maint
    f["if_flag_calibrated"] = (f["if_score"] >= thr_cal) & not_maint
    for c in stat.columns:
        f[c] = stat[c]
    det_names = {"zscore": "Rolling z-score (z > 3.5)", "iqr": "IQR fences (k=3)",
                 "control_chart": "Control chart (6-reading mean, 3 sd)", "vote_2_of_3": "Statistical vote (>=2 of 3)",
                 "if_flag": "Isolation Forest (train 95th-pct threshold)",
                 "if_flag_calibrated": "Isolation Forest (val-calibrated threshold)"}
    det = {}
    for split in ("val", "test"):
        d = f[f.split == split]
        det[split] = {det_names[c]: evaluate_flags(d[TARGET], d[c]) for c in det_names}
    out["anomaly_detection"] = det
    out["isolation_forest_thresholds"] = dict(train_95th_percentile=thr_unsup, val_calibrated=thr_cal)

    log("[5/7] Supervised models (time-based validation)")
    feat_cols, fs_info = select_features(tr, tr[TARGET], cols_all)
    out["feature_selection"] = fs_info
    out["selected_features"] = feat_cols
    Xtr, ytr = tr[feat_cols], tr[TARGET].values
    Xva, yva = va[feat_cols], va[TARGET].values
    Xte, yte = te[feat_cols], te[TARGET].values
    models, best = tune_and_fit(Xtr, ytr, Xva, yva, log=log)
    out["best_params"] = best
    thresholds, res_val, res_test, probas_te = {}, {}, {}, {}
    for name, m in models.items():
        pv = m.predict_proba(Xva)[:, 1]
        thresholds[name] = best_threshold(yva, pv)
        res_val[name] = metrics_at(yva, pv, thresholds[name])
        pt = m.predict_proba(Xte)[:, 1]
        probas_te[name] = pt
        res_test[name] = metrics_at(yte, pt, thresholds[name])
        log(f"  {name}: test F1={res_test[name]['f1']:.3f} AUC={res_test[name]['roc_auc']:.3f}")
    out["supervised_val"], out["supervised_test"] = res_val, res_test
    out["naive_all_normal_accuracy_test"] = float((yte == 0).mean())
    comp = pd.DataFrame(res_test).T[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    comp.round(4).to_csv(METRICS_PATH.parent / "model_comparison.csv")

    log("[6/7] Explainability")
    xg = models["XGBoost"]
    gain = pd.Series(xg.named_steps["clf"].feature_importances_, index=feat_cols)
    rf_imp = pd.Series(models["Random Forest"].named_steps["clf"].feature_importances_, index=feat_cols)
    samp = Xte.sample(min(3000, len(Xte)), random_state=SEED)
    contrib = xg.named_steps["clf"].get_booster().predict(
        xgb.DMatrix(xg[:-1].transform(samp), feature_names=feat_cols), pred_contribs=True)[:, :-1]
    shap_abs = pd.Series(np.abs(contrib).mean(0), index=feat_cols)
    out["xgb_gain_importance_top15"] = gain.sort_values(ascending=False).head(15).round(4).to_dict()
    out["xgb_mean_abs_shap_top15"] = shap_abs.sort_values(ascending=False).head(15).round(4).to_dict()
    out["rf_importance_top15"] = rf_imp.sort_values(ascending=False).head(15).round(4).to_dict()

    log("[7/7] Saving models, scored data and figures")
    joblib.dump(dict(models=models, features=feat_cols, thresholds=thresholds, iforest=iforest,
                     iforest_cols=icols, baseline=base, iforest_threshold=thr_unsup), MODEL_PATH)
    for name, key in [("Logistic Regression", "proba_lr"), ("Random Forest", "proba_rf"), ("XGBoost", "proba_xgb")]:
        f[key] = models[name].predict_proba(f[feat_cols])[:, 1]
    keep = (["timestamp", "unit_id", "equipment_id", "chamber_id"] + SENSORS +
            ["chamber_status", "alarm_status", "maintenance_flag", "wafer_count", "process_duration",
             "defect_rate", "equipment_health", "anomaly_label", "anomaly_type", "split", "if_score",
             "if_flag", "if_flag_calibrated", "zscore", "iqr", "control_chart", "vote_2_of_3",
             "proba_lr", "proba_rf", "proba_xgb"])
    f[keep].to_csv(SCORED_PATH, index=False)

    fe = f[f["maintenance_flag"] == 0]
    viz.save(viz.plot_missing(raw), "00_missing_values")
    viz.save(viz.plot_sensor_trends(df, "EQ01_CH-A"), "01_sensor_trends")
    viz.save(viz.plot_temp_vs_pressure(df), "02_temp_vs_pressure")
    viz.save(viz.plot_corr_heatmap(df), "03_correlation_heatmap")
    viz.save(viz.plot_health_distribution(df), "04_health_distribution")
    viz.save(viz.plot_anomaly_distribution(df), "05_anomaly_distribution")
    viz.save(viz.plot_sensor_distributions(df), "06_sensor_distributions")
    viz.save(viz.plot_maintenance_timeline(df), "07_maintenance_timeline")
    viz.save(viz.plot_defect_trends(df), "08_defect_trends")
    viz.save(viz.plot_confusion_matrices(yte, probas_te, thresholds), "09_confusion_matrices")
    viz.save(viz.plot_roc_pr(yte, probas_te), "10_roc_pr_curves")
    viz.save(viz.plot_importance(gain, "XGBoost feature importance (gain)"), "11_xgb_importance")
    viz.save(viz.plot_importance(shap_abs, "XGBoost mean |SHAP| value (test sample)"), "12_xgb_shap")
    t_unit = f[(f.split == "test") & (f.unit_id == f.loc[f.split == "test"].groupby("unit_id")[TARGET].sum().idxmax())]
    win = t_unit[t_unit["timestamp"] < t_unit["timestamp"].min() + pd.Timedelta(days=10)]
    viz.save(viz.plot_detection_window(
        t_unit, {"control chart": f["control_chart"], "z-score": f["zscore"], "Isolation Forest": f["if_flag"],
                 "XGBoost": f["proba_xgb"] >= thresholds["XGBoost"]},
        f"Detection vs truth - {t_unit['unit_id'].iloc[0]} (test period)"), "13_detection_comparison")
    out["runtime_sec"] = round(time.time() - t0, 1)
    METRICS_PATH.write_text(json.dumps(out, indent=2, default=float))
    log(f"Done in {out['runtime_sec']}s")


if __name__ == "__main__":
    main()
