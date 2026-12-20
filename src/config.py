"""Shared constants for the sensor anomaly project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "sensor_data.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_data.csv"
SCORED_PATH = ROOT / "data" / "processed" / "scored_data.csv"
MODEL_PATH = ROOT / "models" / "model_bundle.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
FIG_DIR = ROOT / "reports" / "figures"

SEED = 42
FREQ_MINUTES = 15                      # sampling interval of the simulated sensors
STEPS_PER_HOUR = 60 // FREQ_MINUTES

SENSORS = ["temperature", "pressure", "rf_power", "gas_flow",
           "vibration", "humidity", "sensor_current", "sensor_voltage"]
KEY_SENSORS = ["temperature", "pressure", "rf_power", "gas_flow", "vibration"]
TARGET = "anomaly_label"

# Columns that are CONSEQUENCES of an anomaly / health state (or the label itself).
# They are kept in the dataset for EDA and the dashboard but are NEVER model inputs,
# because using them would leak the answer (e.g. an alarm is raised *because* of an anomaly).
LEAKY_COLUMNS = ["alarm_status", "chamber_status", "equipment_health",
                 "defect_rate", "anomaly_label", "anomaly_type"]
