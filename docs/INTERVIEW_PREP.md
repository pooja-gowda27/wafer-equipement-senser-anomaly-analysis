# Interview preparation - Equipment Sensor Trend & Anomaly Analysis

**Say this first:** "The data are simulated - I built the simulator myself to mimic generic industrial equipment monitoring.
I haven't worked with real semiconductor tools or data."

Key numbers (test period, 17 anomaly episodes / 274 anomalous readings of 10,224): Random Forest F1 0.612 (precision 0.808, recall 0.493, ROC-AUC 0.962);
XGBoost F1 0.522 (precision 0.672, recall 0.427, ROC-AUC 0.942); Logistic Regression F1 0.007 (ROC-AUC 0.747);
control chart F1 0.568; Isolation Forest F1 0.292. "Predict normal always" = 97.3% accuracy.

## 10 technical questions

1. **Which time-series features did you build and why?**
   Lags (1, 3, 6, 12, 24 readings = 15 min-6 h) for the five key sensors, rolling mean/std/min/max/median over 3 h and mean/std over 12 h, differences, % change, 1-hour rate of change, short/long trend (last window vs the one before), and a rolling z-score. Each captures a different failure signature: lags and differences catch sudden events, rolling means and trends catch slow drift, rolling std catches growing variability (e.g. `vibration_roll48_std` was the top driver).
2. **Why lag features, and how did you choose the lags?**
   They give the model the recent past as inputs so it can compare "now" with 15 min / 45 min / 1.5 h / 3 h / 6 h ago. Sampling is 15 min, so these span from immediate changes to a shift-length history. I did not tune them; with more time I'd test importance by lag.
3. **How did you make sure rolling features don't leak the future?**
   Rolling windows only look backwards and are computed per equipment/chamber. I wrote a test that recomputes all features on data truncated at a cut-off and asserts they equal the full-data features (it passes). Forward-fill is past-only, and imputation/scaling/selection are fitted on train only.
4. **Why a time-based split instead of a random split?**
   Neighbouring readings and their rolling features are almost identical, and anomalies come in episodes. A random split puts parts of the same episode in train and test, so the model "recognises" them and scores inflate. I split chronologically (60/20/20) with a 6-hour purge gap, matching deployment: train on the past, predict the future.
5. **What is data leakage and where did you find it in this project?**
   Information in training that would not be available at prediction time. I excluded alarm status, chamber status, health index and defect rate because they are consequences of an anomaly. I also found a bug in my own simulator - `process_duration` depended on the label - which inflated XGBoost's test F1 to 0.74; after fixing it the true figure was 0.52. It showed me why I check feature importances for suspicious dominance.
6. **How does Isolation Forest work, and how did it do?**
   It builds random trees; anomalies are isolated with fewer splits, so a short average path means a high anomaly score. It is unsupervised: I fit it on training rows only and set the threshold at the 95th percentile of training scores. Test F1 was 0.29 (precision 0.26, recall 0.34) - modest, because healthy degradation and precursor drift also look unusual and there are no labels telling it what matters.
7. **Why did a control chart beat single-reading z-score/IQR rules?**
   Drift anomalies shift sensors by only 2.5-5 noise sigmas, so single readings stay inside the normal range. Averaging 6 readings shrinks noise, so the control chart reached recall 0.73 and F1 0.57 (at precision 0.47), while z-score F1 was 0.12. Its downside is more false alarms (about 4% of rows flagged).
8. **Why Random Forest/XGBoost over Logistic Regression, and which is better here?**
   The relationship between window features and anomalies is non-linear and depends on degradation. Logistic Regression had ROC-AUC 0.75 and F1 about 0.01 on test. RF (F1 0.61) beat XGBoost (0.52) on test, but XGBoost was ahead on validation (0.71 vs 0.68). With only 17 test episodes I wouldn't call either better; I'd need repeated time-series CV (rolling-origin) to decide.
9. **Why not rely on accuracy? How did you handle the imbalance?**
   Predicting "normal" always gives 97.3% accuracy. I report precision, recall, F1, ROC-AUC and PR-AUC, used class weights / `scale_pos_weight`, tuned on validation PR-AUC, and chose the probability threshold that maximises validation F1.
10. **What is sensor drift, how did you simulate/detect it, and how would you improve the system?**
    Slow, persistent shifts in a sensor away from its baseline, often caused by wear. I simulated a ramp (un-labelled precursor), a labelled plateau and a decay. It's detected via rolling-mean deviation, trend and control-chart features. Improvements: real data, rolling-origin CV, calibrated probabilities and cost-based thresholds, change-point detection, sequence models, and alert de-duplication per episode.

## 60-90 second project explanation

"I built an end-to-end project on equipment sensor data to practise time-series ML. Since I didn't have access to real plant data, I wrote a simulator for six equipment/chamber units with temperature, pressure, power, gas flow and vibration readings every 15 minutes for 90 days. It includes noise, missing values, maintenance events, gradual drift and sudden spikes, and a hidden degradation that makes anomalies more likely over time. I engineered about 140 look-back-only features - lags, rolling statistics, trends and z-scores - and wrote a test proving they never use future data. I compared statistical detectors and an Isolation Forest, then trained Logistic Regression, Random Forest and XGBoost to predict anomalous readings, with a chronological train/validation/test split, so nothing from the future leaks into training. Random Forest reached F1 0.61 with precision 0.81 on the held-out period and XGBoost 0.52, while a simple control chart was a surprisingly strong baseline at 0.57. Logistic Regression failed, which showed the problem is non-linear. I used SHAP to explain that vibration and temperature variability and usage since maintenance drive the risk, and built a Streamlit dashboard with monitoring, anomaly views and a what-if predictor. The data are simulated, so I treat it as a demonstration of method, and it also taught me to hunt for leakage - I found and fixed one in my own simulator."

## Resume bullets (truthful)

- Built an end-to-end ML pipeline on simulated multi-sensor equipment time-series data (6 units, 51K readings): engineered ~140 causal lag, rolling-statistic, trend and z-score features and validated them with an automated no-look-ahead test.
- Trained and compared Logistic Regression, Random Forest and XGBoost for anomaly prediction using chronological train/validation/test splits with a purge gap; evaluated with precision, recall, F1, ROC-AUC and PR-AUC under ~3% class imbalance (best test F1 0.61, ROC-AUC 0.96) and benchmarked against control-chart and Isolation Forest detectors.
- Developed a Streamlit dashboard for sensor monitoring, anomaly detection and what-if risk scoring with XGBoost SHAP explanations (Python, Pandas, scikit-learn, XGBoost).
