"""ADS-B დამუშავების ჯაჭვი (ნოუთბუქის ლოგიკა): წაკითხვა → ფრენები → დინამიკა → ფაზები → Isolation Forest."""
import csv
import io
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

GAP_MINUTES = 20
SEED = 42
R_KM = 6371.0088
FEATURES = ["altitude_ft", "ground_speed_kt", "vertical_rate_fpm"]
RAW_COLS = ["icao", "time", "latitude", "longitude", "altitude_ft"]

# CSV სვეტების პოზიციები (როგორც ნოუთბუქში): timestamp=6, latitude=8, longitude=9, altitude=10, icao=2
_I_ICAO, _I_TS, _I_LAT, _I_LON, _I_ALT = 2, 6, 8, 9, 10


def load_csv(src):
    """src: ფაილის მისამართი ან ბაიტური ბუფერი (Streamlit uploader). iq/magnitudes/phases მასივებს არ ტვირთავს."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    close = False
    if isinstance(src, (str, bytes)) or hasattr(src, "__fspath__"):
        f = open(src, "r", encoding="utf-8", errors="ignore", newline="")
        close = True
    else:
        f = io.TextIOWrapper(src, encoding="utf-8", errors="ignore", newline="")
    rows = []
    try:
        reader = csv.reader(f)
        next(reader, None)  # სათაური
        for row in reader:
            if len(row) <= _I_ALT:
                continue
            rows.append((row[_I_ICAO], row[_I_TS], row[_I_LAT], row[_I_LON], row[_I_ALT]))
    finally:
        if close:
            f.close()
    df = pd.DataFrame(rows, columns=RAW_COLS)
    return _clean(df)


def _clean(df):
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    for c in ("latitude", "longitude", "altitude_ft"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["icao"] = df["icao"].astype(str).str.strip().str.upper()
    return df.dropna(subset=["time", "latitude", "longitude", "altitude_ft"]).reset_index(drop=True)


def demo_data(n_aircraft=60, seed=SEED):
    """სინთეზური მონაცემები (არა რეალური ADS-B): შემთხვევითი დაღმავალი/აღმავალი ფრენები + რამდენიმე ხელოვნური გადახრა."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2023-06-10 07:00:00")
    for i in range(n_aircraft):
        icao = f"D{i:05X}"
        for _ in range(rng.integers(1, 4)):  # 1–3 ფრენა ხომალდზე
            start = t0 + pd.Timedelta(minutes=float(rng.uniform(0, 600)))
            lat, lon = rng.uniform(43.5, 46.5), rng.uniform(9, 13)
            hdg, spd = rng.uniform(0, 360), rng.uniform(220, 470)
            alt, vr = rng.uniform(4000, 38000), rng.choice([-1800, -900, 0, 1500, 2200])
            t = start
            for _k in range(int(rng.integers(5, 14))):
                dt = float(rng.uniform(15, 150))
                t = t + pd.Timedelta(seconds=dt)
                step = spd * 1.852 * dt / 3600
                lat += step * np.cos(np.radians(hdg)) / 111.2
                lon += step * np.sin(np.radians(hdg)) / (111.2 * np.cos(np.radians(lat)))
                alt = float(np.clip(alt + (vr + rng.normal(0, 150)) * dt / 60, 1500, 43000))
                a_alt = round(alt / 25) * 25
                if rng.random() < 0.03:  # ხელოვნური გადახრა
                    a_alt += int(rng.choice([-8000, 9000]))
                rows.append((icao, t, lat, lon, a_alt))
    return _clean(pd.DataFrame(rows, columns=RAW_COLS))


def _dynamics(df):
    g = df.groupby(["icao", "flight_id"], sort=False)
    dt = g["time"].diff().dt.total_seconds()
    la1 = np.radians(g["latitude"].shift().to_numpy(dtype=float)); lo1 = np.radians(g["longitude"].shift().to_numpy(dtype=float))
    la2 = np.radians(df["latitude"].to_numpy(dtype=float)); lo2 = np.radians(df["longitude"].to_numpy(dtype=float))
    dlat, dlon = la2 - la1, lo2 - lo1
    a = np.clip(np.sin(dlat / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon / 2) ** 2, 0, 1)
    ok = (dt > 0).to_numpy()
    dist = np.where(ok, 2 * R_KM * np.arcsin(np.sqrt(a)), np.nan)
    dts = dt.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        gs = np.where(ok, dist / (dts / 3600) / 1.852, np.nan)
        y = np.sin(dlon) * np.cos(la2)
        x = np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(dlon)
        trk = np.where(ok, (np.degrees(np.arctan2(y, x)) + 360) % 360, np.nan)
        vr = np.where(ok, (df["altitude_ft"] - g["altitude_ft"].shift()).to_numpy(dtype=float) / (dts / 60), np.nan)
    df["dt_sec"], df["dist_km"], df["ground_speed_kt"], df["track_deg"], df["vertical_rate_fpm"] = dts, dist, gs, trk, vr
    return df


def classify_phase(vr):
    return np.select([pd.isna(vr), vr > 300, vr < -300], ["Unknown", "Climb", "Descent"], default="Level/Cruise")


def run_pipeline(raw, gap_min=GAP_MINUTES, contamination=0.05):
    df = raw.sort_values(["icao", "time"], kind="stable").reset_index(drop=True)
    gap = df.groupby("icao", sort=False)["time"].diff().dt.total_seconds() / 60
    df["flight_id"] = gap.gt(gap_min).groupby(df["icao"], sort=False).cumsum().astype(int)
    df = _dynamics(df)
    df["phase"] = classify_phase(df["vertical_rate_fpm"].to_numpy(dtype=float))
    df["evaluable"] = np.isfinite(df[FEATURES]).all(axis=1)
    df["anomaly"] = False
    df["anomaly_score"] = np.nan
    ml = df[df["evaluable"]]
    if len(ml) >= 5:
        X = RobustScaler().fit_transform(ml[FEATURES])
        iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=SEED).fit(X)
        df.loc[ml.index, "anomaly"] = iso.predict(X) == -1
        df.loc[ml.index, "anomaly_score"] = iso.decision_function(X)
    return df


def summary(d):
    return dict(records=len(d), icao=int(d["icao"].nunique()), flights=int(d.groupby(["icao", "flight_id"]).ngroups),
                evaluable=int(d["evaluable"].sum()), not_evaluable=int((~d["evaluable"]).sum()), anomalies=int(d["anomaly"].sum()))
