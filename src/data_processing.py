"""Simulation, cleaning and chronological splitting of the equipment sensor data.

IMPORTANT: the data are SIMULATED. They are inspired by generic industrial process-chamber
monitoring and are NOT real semiconductor / Applied Materials / fab data.
"""
import numpy as np
import pandas as pd

from .config import (SENSORS, SEED, FREQ_MINUTES, STEPS_PER_HOUR, RAW_PATH, CLEAN_PATH)

# nominal value and noise standard deviation of each simulated sensor
BASE = dict(temperature=350.0, pressure=150.0, rf_power=800.0, gas_flow=120.0,
            vibration=1.2, humidity=35.0, sensor_current=12.0, sensor_voltage=220.0)
NOISE = dict(temperature=1.6, pressure=2.2, rf_power=12.0, gas_flow=1.8,
             vibration=0.09, humidity=1.0, sensor_current=0.25, sensor_voltage=2.0)

# groups of sensors that tend to drift together during a "drift" anomaly
DRIFT_GROUPS = [("temperature", "pressure"), ("vibration", "sensor_current"),
                ("rf_power", "gas_flow", "sensor_current"), ("pressure", "gas_flow"),
                ("temperature", "vibration")]


def _ar1(n, phi, rng):
    """Unit-variance AR(1) noise: realistic, autocorrelated sensor noise."""
    e = rng.normal(0, 1, n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + np.sqrt(1 - phi ** 2) * e[i]
    return x


def _simulate_unit(eq, ch, n, start, rng):
    t = pd.date_range(start, periods=n, freq=f"{FREQ_MINUTES}min")
    spd = 24 * STEPS_PER_HOUR
    hour = t.hour.values + t.minute.values / 60
    day = np.sin(2 * np.pi * hour / 24)

    # ---- maintenance schedule (preventive, every ~24-34 days) and degradation -----------
    maint_len, settle_len = 8, 16
    maint = np.zeros(n, dtype=int)
    starts, pos = [], int(rng.integers(8 * spd, 20 * spd))
    while pos < n - maint_len:
        starts.append(pos)
        pos += int(rng.integers(24 * spd, 34 * spd))
    for s in starts:
        maint[s:s + maint_len] = 1
    since = np.zeros(n)                      # steps since last maintenance finished
    cur = int(rng.integers(0, 20 * spd))     # unit already mid-cycle at t=0
    for i in range(n):
        since[i] = cur
        cur = 0 if (maint[i] == 1 and (i + 1 >= n or maint[i + 1] == 0)) else cur + 1
    cycle = 30 * spd * rng.uniform(0.9, 1.1)
    d = np.clip((since / cycle) ** 1.6, 0, 1.2)          # latent degradation 0..~1

    # wafers processed since last maintenance (usage counter)
    inc = (rng.random(n) < 0.28) & (maint == 0)
    wafer = np.zeros(n, dtype=int)
    c = 0
    for i in range(n):
        if maint[i] == 1:
            c = 0
        c += int(inc[i])
        wafer[i] = c

    # ---- healthy sensor behaviour --------------------------------------------------------
    off = {k: rng.normal(0, 1.5 * v) for k, v in NOISE.items()}   # unit-level offsets
    gas = BASE["gas_flow"] + off["gas_flow"] + NOISE["gas_flow"] * _ar1(n, 0.6, rng)
    rf = BASE["rf_power"] + off["rf_power"] - 15 * d + NOISE["rf_power"] * _ar1(n, 0.6, rng)
    pres = (BASE["pressure"] + off["pressure"] + 0.35 * (gas - BASE["gas_flow"]) + 4 * d
            + NOISE["pressure"] * _ar1(n, 0.6, rng))
    temp = (BASE["temperature"] + off["temperature"] + 0.02 * (rf - BASE["rf_power"]) + 0.8 * day
            + 3 * d + NOISE["temperature"] * (1 + 0.6 * d) * _ar1(n, 0.6, rng))
    vib = np.abs(BASE["vibration"] + off["vibration"] * 0.3 + 0.45 * d
                 + NOISE["vibration"] * (1 + d) * _ar1(n, 0.5, rng))
    hum = BASE["humidity"] + off["humidity"] + 4 * day + NOISE["humidity"] * _ar1(n, 0.8, rng)
    volt = BASE["sensor_voltage"] + off["sensor_voltage"] + NOISE["sensor_voltage"] * _ar1(n, 0.5, rng)
    cur = (BASE["sensor_current"] * (rf / BASE["rf_power"]) * (1 + 0.1 * d)
           + NOISE["sensor_current"] * _ar1(n, 0.5, rng))
    S = dict(temperature=temp, pressure=pres, rf_power=rf, gas_flow=gas, vibration=vib,
             humidity=hum, sensor_current=cur, sensor_voltage=volt)

    # ---- anomaly episodes: hazard grows with degradation ---------------------------------
    hazard = 0.0016 + 0.0065 * np.clip(d, 0, 1) ** 2
    label = np.zeros(n, dtype=int)
    atype = np.array(["none"] * n, dtype=object)
    blocked_until = 0
    for i in np.where(rng.random(n) < hazard)[0]:
        if i < max(60, blocked_until) or maint[max(0, i - 40):i + 60].any():
            continue
        if rng.random() < 0.6:                                   # gradual drift episode
            grp = DRIFT_GROUPS[rng.integers(len(DRIFT_GROUPS))]
            ramp, plateau, decay = int(rng.integers(12, 37)), int(rng.integers(10, 49)), 6
            prof = np.zeros(n)
            a, b, c2 = i - ramp, i, i + plateau
            prof[a:b] = np.linspace(0, 1, ramp, endpoint=False)  # un-labelled precursor drift
            prof[b:c2] = 1.0
            prof[c2:c2 + decay] = np.linspace(1, 0, decay, endpoint=False)[:max(0, min(decay, n - c2))]
            for s in grp:
                amp = rng.uniform(2.5, 5.0) * NOISE[s] * rng.choice([-1, 1])
                S[s] = S[s] + amp * prof
            label[b:c2] = 1
            atype[b:c2] = "drift"
            blocked_until = c2 + decay + 24
        else:                                                      # sudden spike episode
            dur = int(rng.integers(1, 5))
            for s in rng.choice(SENSORS, size=int(rng.integers(1, 4)), replace=False):
                S[s][i:i + dur] += rng.uniform(5, 9) * NOISE[s] * rng.choice([-1, 1])
            label[i:i + dur] = 1
            atype[i:i + dur] = "spike"
            blocked_until = i + dur + 24

    # ---- maintenance effects (temporarily abnormal readings that are NOT anomalies) -------
    m = maint == 1
    S["rf_power"][m] *= 0.3
    S["gas_flow"][m] *= 0.4
    S["temperature"][m] -= 40
    S["pressure"][m] += 15
    S["vibration"][m] *= 0.5
    for s in starts:
        e = s + maint_len
        j = np.arange(min(settle_len, n - e))
        S["temperature"][e:e + len(j)] -= 6 * np.exp(-j / 6)
        S["pressure"][e:e + len(j)] += 3 * np.exp(-j / 6)

    # ---- outputs / consequences -----------------------------------------------------------
    rand = rng.random(n)
    first = (label == 1) & (np.r_[0, label[:-1]] == 0)
    alarm = ((label == 1) & (rand < np.where(first, 0.7, 0.1))) | ((label == 0) & (rand < 0.0012))
    alarm = (alarm & ~m).astype(int)
    status = np.where(m, "maintenance", np.where(alarm == 1, "fault", "running"))
    health = np.clip(100 * (1 - np.clip(d, 0, 1)) - 12 * label + rng.normal(0, 3, n), 0, 100)
    defect = np.clip(0.5 + 2.0 * np.clip(d, 0, 1) ** 2 + 4 * label + rng.normal(0, 0.3, n), 0, None)
    duration = 55 + 6 * d + rng.normal(0, 2, n)      # depends on degradation only (NOT on the label)

    df = pd.DataFrame(dict(timestamp=t, equipment_id=eq, chamber_id=ch, **S,
                           chamber_status=status, alarm_status=alarm, maintenance_flag=maint,
                           wafer_count=wafer, process_duration=duration, defect_rate=defect,
                           equipment_health=health, anomaly_label=label, anomaly_type=atype))
    return df


def _add_data_problems(df, rng):
    """Make the data imperfect: random glitches (outliers), missing values, dropout bursts."""
    df = df.copy()
    n = len(df)
    for s in SENSORS:
        g = rng.random(n) < 0.0008                                  # isolated sensor glitches
        df.loc[g, s] += rng.choice([-1, 1], g.sum()) * rng.uniform(8, 12, g.sum()) * NOISE[s]
        df.loc[rng.random(n) < 0.012, s] = np.nan                   # random missing readings
    for _ in range(6):                                              # sensor dropout bursts
        s, a, ln = rng.choice(SENSORS), int(rng.integers(0, n - 15)), int(rng.integers(3, 13))
        df.loc[df.index[a:a + ln], s] = np.nan
    return df


def generate_dataset(seed=SEED, n_days=90, equipment=("EQ01", "EQ02", "EQ03"),
                     chambers=("CH-A", "CH-B"), start="2026-01-01"):
    """Generate the full SIMULATED dataset (3 equipment x 2 chambers, 15-minute sampling)."""
    n = n_days * 24 * STEPS_PER_HOUR
    parts = []
    for k, (eq, ch) in enumerate([(e, c) for e in equipment for c in chambers]):
        rng = np.random.default_rng(seed + k)
        parts.append(_add_data_problems(_simulate_unit(eq, ch, n, start, rng), rng))
    df = pd.concat(parts, ignore_index=True)
    rng = np.random.default_rng(seed + 999)
    df = pd.concat([df, df.sample(30, random_state=seed)], ignore_index=True)   # exact duplicates
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)         # unordered, like a raw export


def clean_data(df):
    """Parse, de-duplicate, sort and causally forward-fill short sensor gaps.

    Forward-fill only ever uses PAST readings, so it cannot leak future information.
    Remaining gaps (long dropouts) are imputed later with TRAIN-only medians.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates().sort_values(["equipment_id", "chamber_id", "timestamp"])
    df["unit_id"] = df["equipment_id"] + "_" + df["chamber_id"]
    df[SENSORS] = df.groupby("unit_id")[SENSORS].ffill(limit=4)
    return df.reset_index(drop=True)


def time_based_split(df, train_frac=0.6, val_frac=0.2, gap_steps=24):
    """Chronological train / validation / test split with a purge gap.

    Cut-offs are timestamps shared by all units. `gap_steps` readings (default 6 h) right after
    each cut-off are dropped ('gap') so rolling/lag windows and anomaly episodes that straddle
    a boundary cannot connect training and evaluation rows.
    """
    ts = np.sort(df["timestamp"].unique())
    t1, t2 = ts[int(len(ts) * train_frac)], ts[int(len(ts) * (train_frac + val_frac))]
    gap = pd.Timedelta(minutes=FREQ_MINUTES * gap_steps)
    split = np.where(df["timestamp"] < t1, "train",
             np.where(df["timestamp"] < t1 + gap, "gap",
              np.where(df["timestamp"] < t2, "val",
               np.where(df["timestamp"] < t2 + gap, "gap", "test"))))
    return pd.Series(split, index=df.index, name="split")


if __name__ == "__main__":
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = generate_dataset()
    raw.to_csv(RAW_PATH, index=False)
    clean_data(raw).to_csv(CLEAN_PATH, index=False)
    print(raw.shape)
