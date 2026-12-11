import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import pipeline as P

st.set_page_config(page_title="ADS-B ანომალიების გამოვლენა", page_icon="✈️", layout="wide")
ASSETS = os.path.join(os.path.dirname(__file__), "assets")
REPO_CSV = os.path.join(os.path.dirname(__file__), "data", "adsb_hexagon_data.csv")
MAP_STYLE = "carto-darkmatter"


def fig_img(name, caption):
    st.image(os.path.join(ASSETS, name), caption=caption, use_container_width=True)


@st.cache_data(show_spinner="მონაცემები მუშავდება…")
def process(kind, payload, gap, cont):
    if kind == "upload":
        import io
        raw = P.load_csv(io.BytesIO(payload))
    elif kind == "repo":
        raw = P.load_csv(REPO_CSV)
    else:
        raw = P.demo_data()
    return P.run_pipeline(raw, gap, cont)


def map_view(df):
    lat, lon = df["latitude"], df["longitude"]
    span = max(lat.max() - lat.min(), (lon.max() - lon.min()) * np.cos(np.radians(lat.mean())), 0.01)
    zoom = float(np.clip(np.log2(360 / span) - 1.2, 1, 12))
    return dict(style=MAP_STYLE, center=dict(lat=float(lat.mean()), lon=float(lon.mean())), zoom=zoom)


def scatter_map(df, title):
    n, a = df[~df["anomaly"]], df[df["anomaly"]]
    fig = go.Figure()
    fig.add_trace(go.Scattermap(lat=n["latitude"], lon=n["longitude"], mode="markers",
                                marker=dict(size=4, color="#2ecc71"), name="ნორმალური / შეუფასებელი",
                                text=n["icao"], hoverinfo="text"))
    fig.add_trace(go.Scattermap(lat=a["latitude"], lon=a["longitude"], mode="markers",
                                marker=dict(size=7, color="#ff3b6b"), name="ანომალიის კანდიდატი",
                                text=a["icao"] + " · " + a["altitude_ft"].round().astype(int).astype(str) + " ft",
                                hoverinfo="text"))
    fig.update_layout(title=title, map=map_view(df), height=620, margin=dict(l=0, r=0, t=40, b=0),
                      legend=dict(orientation="h", y=0.02))
    return fig


def flight_map(f):
    fig = go.Figure(go.Scattermap(lat=f["latitude"], lon=f["longitude"], mode="lines", line=dict(width=3, color="#3498db"), name="ტრაექტორია"))
    n, a = f[~f["anomaly"]], f[f["anomaly"]]
    fig.add_trace(go.Scattermap(lat=n["latitude"], lon=n["longitude"], mode="markers", marker=dict(size=9, color="#2ecc71"), name="ნორმალური"))
    fig.add_trace(go.Scattermap(lat=a["latitude"], lon=a["longitude"], mode="markers", marker=dict(size=13, color="#ff3b6b"), name="ანომალიის კანდიდატი"))
    fig.update_layout(map=map_view(f), height=480, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
    return fig


def flight_3d(f):
    fig = go.Figure(go.Scatter3d(x=f["longitude"], y=f["latitude"], z=f["altitude_ft"], mode="lines", line=dict(width=5, color="#3498db"), name="ტრაექტორია"))
    n, a = f[~f["anomaly"]], f[f["anomaly"]]
    fig.add_trace(go.Scatter3d(x=n["longitude"], y=n["latitude"], z=n["altitude_ft"], mode="markers", marker=dict(size=4, color="#2ecc71"), name="ნორმალური"))
    fig.add_trace(go.Scatter3d(x=a["longitude"], y=a["latitude"], z=a["altitude_ft"], mode="markers", marker=dict(size=7, color="#ff3b6b", symbol="diamond"), name="ანომალია"))
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0),
                      scene=dict(xaxis_title="Longitude", yaxis_title="Latitude", zaxis_title="Altitude (ft)"))
    return fig


def profiles(f):
    fig = make_subplots(rows=2, cols=2, subplot_titles=("სიმაღლე (ft)", "მიწისპირა სიჩქარე (kt)", "კურსი (°)", "ვერტიკალური სიჩქარე (ft/min)"))
    for (r, c), col, color in [((1, 1), "altitude_ft", "#6c7bff"), ((1, 2), "ground_speed_kt", "#ff6b4a"),
                               ((2, 1), "track_deg", "#1abc9c"), ((2, 2), "vertical_rate_fpm", "#a55eea")]:
        fig.add_trace(go.Scatter(x=f["time"], y=f[col], mode="lines+markers", line=dict(color=color), showlegend=False), row=r, col=c)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def phases_fig(f):
    colors = {"Climb": "#2ecc71", "Level/Cruise": "#f1c40f", "Descent": "#e74c3c", "Unknown": "#95a5a6"}
    fig = go.Figure(go.Scatter(x=f["time"], y=f["altitude_ft"], mode="lines", line=dict(color="#7f8c8d"), name="სიმაღლე"))
    for ph, col in colors.items():
        s = f[f["phase"] == ph]
        if len(s):
            fig.add_trace(go.Scatter(x=s["time"], y=s["altitude_ft"], mode="markers", marker=dict(size=10, color=col), name=ph))
    fig.update_layout(height=380, yaxis_title="Altitude (ft)", margin=dict(l=10, r=10, t=10, b=10))
    return fig


# ================================================================ LIVE (ონლაინ) ანომალიების გამოვლენა
import time as _time

import requests
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

LIVE_FEATURES = ["altitude_ft", "ground_speed_kt", "vertical_rate_fpm"]
LIVE_COLS = ["icao", "callsign", "time", "latitude", "longitude", "altitude_ft", "ground_speed_kt",
             "track_deg", "vertical_rate_fpm", "squawk"]
OPENSKY_URL = "https://opensky-network.org/api/states/all"
OPENSKY_TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
EMERGENCY_SQUAWK = {"7500": "გატაცების კოდი (7500)", "7600": "კავშირის დაკარგვა (7600)", "7700": "საგანგებო სიტუაცია (7700)"}
LIVE_REGIONS = {  # (lamin, lamax, lomin, lomax)
    "ჩრდილოეთ იტალია (ნაშრომის არე)": (43.0, 47.0, 8.0, 14.0),
    "ცენტრალური ევროპა": (45.0, 55.0, 5.0, 20.0),
    "საქართველო და კავკასია": (40.5, 44.5, 39.5, 47.5),
    "ხელით შეყვანა": None,
}
MAX_SPEED_KT, MAX_VR_FPM, MAX_JUMP_KT = 700.0, 8000.0, 900.0  # ფიზიკური დამაჯერებლობის ზღვრები
LIVE_BUF_MAX = 60_000


def opensky_token(client_id, client_secret):
    r = requests.post(OPENSKY_TOKEN_URL, data={"grant_type": "client_credentials", "client_id": client_id,
                                               "client_secret": client_secret}, timeout=15)
    r.raise_for_status()
    return r.json()["access_token"]


def fetch_opensky(bbox, token=None):
    """OpenSky /states/all → DataFrame (მხოლოდ საჰაერო, სრული მონაცემების მქონე ხომალდები)."""
    lamin, lamax, lomin, lomax = bbox
    r = requests.get(OPENSKY_URL, params=dict(lamin=lamin, lamax=lamax, lomin=lomin, lomax=lomax),
                     headers={"Authorization": f"Bearer {token}"} if token else {}, timeout=20)
    if r.status_code == 429:
        raise RuntimeError("OpenSky: მოთხოვნების ლიმიტი ამოიწურა (429). გაზარდე ინტერვალი ან გამოიყენე ანგარიში.")
    r.raise_for_status()
    js = r.json()
    rows = []
    for s in js.get("states") or []:
        if s[8] or s[5] is None or s[6] is None or s[7] is None or s[9] is None:
            continue  # მიწაზეა ან არასრული მონაცემია
        rows.append(dict(icao=str(s[0]).upper(), callsign=(s[1] or "").strip(),
                         time=pd.to_datetime(s[3] or s[4] or js["time"], unit="s"),
                         latitude=float(s[6]), longitude=float(s[5]), altitude_ft=float(s[7]) * 3.28084,
                         ground_speed_kt=float(s[9]) * 1.943844,
                         track_deg=float(s[10]) if s[10] is not None else np.nan,
                         vertical_rate_fpm=float(s[11]) * 196.8504 if s[11] is not None else np.nan,
                         squawk=str(s[14] or "")))
    return pd.DataFrame(rows, columns=LIVE_COLS)


def fetch_simulated(bbox, state, step_s):
    """სასწავლო სიმულაცია (ინტერნეტის გარეშე): შემთხვევითი ხომალდები + დროდადრო ხელოვნური ანომალიები."""
    lamin, lamax, lomin, lomax = bbox
    rng = state.setdefault("rng", np.random.default_rng(42))
    if "ac" not in state:
        n = 40
        state["ac"] = pd.DataFrame({
            "icao": [f"SIM{i:03d}" for i in range(n)], "callsign": [f"SIM{i:03d}" for i in range(n)],
            "latitude": rng.uniform(lamin, lamax, n), "longitude": rng.uniform(lomin, lomax, n),
            "altitude_ft": rng.uniform(4000, 38000, n), "ground_speed_kt": rng.uniform(230, 480, n),
            "track_deg": rng.uniform(0, 360, n), "vertical_rate_fpm": rng.normal(0, 400, n), "squawk": "1000"})
    ac = state["ac"]
    ac["vertical_rate_fpm"] = rng.normal(0, 350, len(ac))
    ac["altitude_ft"] = (ac["altitude_ft"] + ac["vertical_rate_fpm"] * step_s / 60).clip(1500, 43000)
    d_km = ac["ground_speed_kt"] * 1.852 * step_s / 3600
    th = np.radians(ac["track_deg"])
    ac["latitude"] += d_km * np.cos(th) / 111.2
    ac["longitude"] += d_km * np.sin(th) / (111.2 * np.cos(np.radians(ac["latitude"])))
    out = ac.copy()
    out["time"] = pd.Timestamp.now("UTC").tz_localize(None)
    for i in np.flatnonzero(rng.random(len(out)) < 0.04):  # ~4% ანომალიური წერტილი თითო განახლებაზე
        kind = rng.integers(0, 3)
        if kind == 0: out.iloc[i, out.columns.get_loc("vertical_rate_fpm")] = -rng.uniform(9000, 12000)
        elif kind == 1: out.iloc[i, out.columns.get_loc("ground_speed_kt")] = rng.uniform(800, 1000)
        else: out.iloc[i, out.columns.get_loc("squawk")] = "7700"
    return out[LIVE_COLS].reset_index(drop=True)


def jump_speed_kt(buf):
    """ერთი ხომალდის ორ მომდევნო პოზიციას შორის გამოთვლილი სიჩქარე (ნახტომების/სპუფინგის შემოწმება)."""
    b = buf.sort_values(["icao", "time"])
    g = b.groupby("icao", sort=False)
    dt = g["time"].diff().dt.total_seconds().to_numpy(dtype=float)
    la1 = np.radians(g["latitude"].shift().to_numpy(dtype=float)); lo1 = np.radians(g["longitude"].shift().to_numpy(dtype=float))
    la2 = np.radians(b["latitude"].to_numpy(dtype=float)); lo2 = np.radians(b["longitude"].to_numpy(dtype=float))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    d = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(dt > 0, d / (dt / 3600) / 1.852, np.nan)
    return pd.Series(v, index=b.index).reindex(buf.index)


def fit_live_model(train, contamination, seed=42):
    x = train[LIVE_FEATURES].replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) > 20_000:
        x = x.sample(20_000, random_state=seed)
    sc = RobustScaler().fit(x)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed).fit(sc.transform(x))
    return sc, iso


def detect_live(buf, model, min_rows=30):
    """ML (Isolation Forest) + წესები. აბრუნებს buf-ს სვეტებით: ml_flag, ml_score, rules, anomaly, reason."""
    df = buf.copy()
    df["jump_kt"] = jump_speed_kt(df)
    ok = np.isfinite(df[LIVE_FEATURES]).all(axis=1)
    df["ml_flag"] = False
    df["ml_score"] = np.nan
    if model is not None and ok.sum() >= min_rows:
        sc, iso = model
        X = sc.transform(df.loc[ok, LIVE_FEATURES])
        df.loc[ok, "ml_score"] = iso.decision_function(X)
        df.loc[ok, "ml_flag"] = iso.predict(X) == -1
    reasons = [[] for _ in range(len(df))]
    def add(mask, text):
        for k in np.flatnonzero(mask.to_numpy()):
            reasons[k].append(text)
    add(df["ground_speed_kt"] > MAX_SPEED_KT, f"სიჩქარე > {MAX_SPEED_KT:.0f} kt")
    add(df["vertical_rate_fpm"].abs() > MAX_VR_FPM, f"|VR| > {MAX_VR_FPM:.0f} ft/min")
    add(df["jump_kt"] > MAX_JUMP_KT, f"პოზიციის ნახტომი (≈{MAX_JUMP_KT:.0f}+ kt)")
    for code, label in EMERGENCY_SQUAWK.items():
        add(df["squawk"].eq(code), label)
    add(df["ml_flag"], "Isolation Forest")
    df["reason"] = ["; ".join(r) for r in reasons]
    df["anomaly"] = df["reason"].ne("")
    return df


def live_update_buffer(buf, new, window_min):
    if new is None or new.empty:
        return buf
    buf = pd.concat([buf if len(buf) else None, new], ignore_index=True).drop_duplicates(["icao", "time"], keep="last")
    buf["time"] = pd.to_datetime(buf["time"])
    buf = buf[buf["time"] >= buf["time"].max() - pd.Timedelta(minutes=window_min)]
    return buf.tail(LIVE_BUF_MAX).reset_index(drop=True)
# ================================================================ /LIVE helpers


# ---------------------------------------------------------------- sidebar
st.sidebar.title("✈️ ADS-B ანალიზი")
options = ["CSV-ის ატვირთვა", "სადემონსტრაციო მონაცემები (სინთეზური)"]
if os.path.exists(REPO_CSV):
    options.insert(0, "data/adsb_hexagon_data.csv")
src = st.sidebar.radio("მონაცემთა წყარო", options)
gap = st.sidebar.slider("ფრენის გამყოფი ზღვარი (წუთი)", 5, 60, P.GAP_MINUTES)
cont = st.sidebar.slider("contamination (Isolation Forest)", 0.01, 0.20, 0.05, 0.01)
st.sidebar.caption("ნაშრომში: ზღვარი = 20 წთ, contamination = 0.05, n_estimators = 300, random_state = 42.")

data = None
if src.startswith("data/"):
    data = process("repo", None, gap, cont)
elif src.startswith("CSV"):
    up = st.sidebar.file_uploader("ატვირთე adsb_hexagon_data.csv", type=["csv"])
    if up is not None:
        try:
            data = process("upload", up.getvalue(), gap, cont)
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"ფაილის წაკითხვა ვერ მოხერხდა: {e}")
else:
    data = process("demo", None, gap, cont)
    st.sidebar.warning("ნაჩვენებია სინთეზური მონაცემები და არა რეალური ADS-B ჩანაწერები.")

# ---------------------------------------------------------------- header
st.title("საჰაერო ხომალდების ფრენის ტრაექტორიებში ანომალიების გამოვლენა მანქანური სწავლების მეთოდებით")
st.caption("საბაკალავრო პროექტი · ლუკა გვირჯიშვილი · ხელმძღვანელი: სოფიო ბარნოვი · საქართველოს საავიაციო უნივერსიტეტი · 2025")

tabs = st.tabs(["მიმოხილვა", "მეთოდოლოგია", "მონაცემები და შედეგები", "ფრენის ანალიზი", "გლობალური რუკა", "ლაივ ანომალიები", "ნაშრომის ნახაზები", "დასკვნა"])

with tabs[0]:
    st.subheader("კვლევის მიზანი")
    st.write("ADS-B მონაცემებზე დაფუძნებული პროგრამული პროტოტიპის შემუშავება, რომელიც აღადგენს ფრენის ტრაექტორიებს, "
             "ითვლის დინამიკურ მახასიათებლებს, Isolation Forest-ით ავლენს სტატისტიკურად უჩვეულო დაკვირვებებს და ვიზუალიზებს შედეგებს.")
    c = st.columns(4)
    for col, (v, l) in zip(c, [("39,820", "ADS-B ჩანაწერი"), ("4,481", "უნიკალური ICAO"), ("11,809", "ფრენის სეგმენტი"), ("1,401 / 28,006", "მონიშნული / შეფასებადი")]):
        col.metric(l, v)
    st.caption("ზემოთ — ნაშრომში მიღებული შედეგები (adsb_hexagon_data.csv).")
    st.subheader("საკვლევი კითხვები")
    st.markdown("- **RQ1.** რამდენად შესაძლებელია ADS-B მონაცემებიდან ტრაექტორიებისა და დინამიკური მახასიათებლების აღდგენა?\n"
                "- **RQ2.** როგორ გამოიყენება Isolation Forest სტატისტიკურად უჩვეულო დაკვირვებების გამოსავლენად და რა შეზღუდვები აქვს?\n"
                "- **RQ3.** როგორ უწყობს ხელს ვიზუალიზაცია ტრაექტორიებისა და ანომალიების ინტერპრეტაციას?")
    st.info("გამოვლენილი წერტილები არის შემდგომი შესწავლის კანდიდატები და არა დადასტურებული საავიაციო ინციდენტები.")

with tabs[1]:
    fig_img("fig1_workflow.png", "ნახ. 1. ADS-B მონაცემთა დამუშავებისა და ანომალიების გამოვლენის სამუშაო პროცესი")
    st.markdown("""
1. **ჩატვირთვა და გაწმენდა** — `csv.reader`, საჭირო სვეტები, დროისა და რიცხვითი ტიპების გარდაქმნა, დალაგება `icao` + დროით.
2. **ფრენებად სეგმენტაცია** — ერთი ICAO-ს მიმდევრულ ჩანაწერებს შორის დროითი შუალედი >20 წთ ნიშნავს ახალ ფრენას.
3. **დინამიკური მახასიათებლები** — haversine მანძილი, მიწისპირა სიჩქარე (kt), კურსი, ვერტიკალური სიჩქარე (ft/min); მხოლოდ ერთი `icao`+`flight_id`-ის ფარგლებში.
4. **ფრენის ფაზები** — >+300 ft/min: Climb · <−300 ft/min: Descent · სხვა: Level/Cruise · პირველი წერტილი: Unknown.
5. **Isolation Forest** — ნიშნები: სიმაღლე, მიწისპირა სიჩქარე, ვერტიკალური სიჩქარე; `RobustScaler`, `n_estimators=300`, `contamination=0.05`, `random_state=42`.
6. **ვიზუალიზაცია** — 2D/3D რუკები და დროითი პროფილები (Plotly).
""")
    st.warning("სიჩქარეები ორ მიმდევრულ დაკვირვებას შორის საშუალო მნიშვნელობებია და არა მყისიერი ინსტრუმენტული გაზომვა. 20-წუთიანი ზღვარი პროექტის პრაქტიკული არჩევანია.")

with tabs[2]:
    st.subheader("ნაშრომში მიღებული შედეგები")
    st.table(pd.DataFrame({"მაჩვენებელი": ["სრული ჩანაწერები", "უნიკალური ICAO", "ფრენის სეგმენტები", "შეფასებადი წერტილები", "შეუფასებელი წერტილები"],
                           "შედეგი": ["39,820", "4,481", "11,809", "28,006", "11,814"]}))
    st.table(pd.DataFrame({"ექსპერიმენტი": ["ერთი ფრენის დემონსტრაცია (4D226D)", "გლობალური ანალიზი"],
                           "მონაცემები": ["8 წერტილი", "28,006 შეფასებადი წერტილი"],
                           "პარამეტრი": ["contamination=0.20", "contamination=0.05"],
                           "შედეგი": ["2 მონიშნული კანდიდატი", "1,401 მონიშნული კანდიდატი"]}))
    st.subheader("მიმდინარე გაშვების შედეგები (არჩეული წყარო და პარამეტრები)")
    if data is None:
        st.info("აირჩიე მონაცემთა წყარო მარცხენა პანელში.")
    else:
        s = P.summary(data)
        c = st.columns(5)
        for col, (l, k) in zip(c, [("ჩანაწერები", "records"), ("უნიკალური ICAO", "icao"), ("ფრენის სეგმენტები", "flights"),
                                  ("შეფასებადი", "evaluable"), ("მონიშნული კანდიდატები", "anomalies")]):
            col.metric(l, f"{s[k]:,}")
        st.caption(f"შეუფასებელი წერტილები: {s['not_evaluable']:,} (პირველი წერტილები ფრენაში — დინამიკა ვერ გამოითვლება; ისინი ავტომატურად ნორმალურად არ ითვლება).")
        pc = data["phase"].value_counts().reset_index()
        pc.columns = ["ფაზა", "წერტილები"]
        st.plotly_chart(go.Figure(go.Bar(x=pc["ფაზა"], y=pc["წერტილები"], marker_color="#4F8BF9")).update_layout(height=300, margin=dict(t=10)), use_container_width=True)

with tabs[3]:
    if data is None:
        st.info("აირჩიე მონაცემთა წყარო მარცხენა პანელში.")
    else:
        counts = data.groupby("icao").size().sort_values(ascending=False)
        default = "4D226D" if "4D226D" in counts.index else counts.index[0]
        c1, c2 = st.columns(2)
        icao = c1.selectbox("საჰაერო ხომალდი (ICAO)", list(counts.index), index=list(counts.index).index(default),
                            format_func=lambda x: f"{x} ({counts[x]} ჩანაწერი)")
        fl = data[data["icao"] == icao]
        fids = fl.groupby("flight_id").size()
        fid = c2.selectbox("ფრენის სეგმენტი", list(fids.index),
                           format_func=lambda i: f"#{i} · {fl[fl.flight_id == i]['time'].min():%Y-%m-%d %H:%M} · {fids[i]} წერტილი")
        f = fl[fl["flight_id"] == fid].sort_values("time")
        dur = (f["time"].max() - f["time"].min()).total_seconds() / 60
        m = st.columns(4)
        m[0].metric("წერტილები", len(f))
        m[1].metric("ხანგრძლივობა", f"{dur:.2f} წთ")
        m[2].metric("სიმაღლე", f"{f['altitude_ft'].iloc[0]:,.0f} → {f['altitude_ft'].iloc[-1]:,.0f} ft")
        m[3].metric("ჯამური მანძილი", f"{f['dist_km'].sum():.2f} კმ")
        a, b = st.columns(2)
        a.markdown("**2D რუკა**"); a.plotly_chart(flight_map(f), use_container_width=True)
        b.markdown("**3D ტრაექტორია**"); b.plotly_chart(flight_3d(f), use_container_width=True)
        st.markdown("**დინამიკური პროფილები**"); st.plotly_chart(profiles(f), use_container_width=True)
        st.markdown("**ფრენის ფაზები**"); st.plotly_chart(phases_fig(f), use_container_width=True)
        with st.expander("მონაცემთა ცხრილი"):
            st.dataframe(f.drop(columns=["evaluable"]), use_container_width=True)
        if len(f) < 10:
            st.caption("ფრენა მცირე რაოდენობის წერტილებით არის წარმოდგენილი — Isolation Forest გლობალურ მოდელზეა გაშვებული და ამ სეგმენტზე ცალკე არ ფასდება.")

with tabs[4]:
    if data is None:
        st.info("აირჩიე მონაცემთა წყარო მარცხენა პანელში.")
    else:
        mx = 30000
        view = data if len(data) <= mx else pd.concat([data[data["anomaly"]], data[~data["anomaly"]].sample(max(mx - int(data["anomaly"].sum()), 1000), random_state=1)])
        st.plotly_chart(scatter_map(view, f"მონაცემთა გეოგრაფიული განაწილება (მონიშნული: {int(data['anomaly'].sum()):,})"), use_container_width=True)
        top = data[data["anomaly"]].sort_values("altitude_ft", ascending=False).head(50)
        with st.expander("მონიშნული წერტილები (ზედა 50 სიმაღლით)"):
            st.dataframe(top[["time", "icao", "flight_id", "latitude", "longitude", "altitude_ft", "ground_speed_kt", "vertical_rate_fpm", "phase"]], use_container_width=True)

with tabs[5]:
    st.subheader("ონლაინ (ლაივ) ანომალიების გამოვლენა")
    st.caption("მონაცემები: OpenSky Network (რეალური ADS-B, ანონიმური წვდომა შეზღუდულია) ან ინტერნეტის გარეშე სასწავლო სიმულაცია. "
               "მონიშვნა = Isolation Forest + ფიზიკური დამაჯერებლობის წესები + საგანგებო squawk კოდები.")
    ss = st.session_state
    ss.setdefault("live_buf", pd.DataFrame(columns=LIVE_COLS))
    ss.setdefault("live_log", [])
    ss.setdefault("live_last", 0.0)
    ss.setdefault("live_err", None)
    ss.setdefault("live_sim", {})
    ss.setdefault("live_model", None)

    c1, c2, c3 = st.columns(3)
    live_src = c1.radio("წყარო", ["OpenSky (რეალური)", "სიმულაცია"], key="live_src")
    region = c2.selectbox("რეგიონი", list(LIVE_REGIONS), key="live_region")
    bbox = LIVE_REGIONS[region]
    if bbox is None:
        b = c3.columns(4)
        bbox = (b[0].number_input("lat min", value=43.0), b[1].number_input("lat max", value=47.0),
                b[2].number_input("lon min", value=8.0), b[3].number_input("lon max", value=14.0))
    c4, c5, c6, c7 = st.columns(4)
    interval = c4.slider("განახლება (წმ)", 10, 120, 20, 5, key="live_int")
    window_min = c5.slider("ბუფერის ფანჯარა (წთ)", 5, 60, 20, 5, key="live_win")
    live_cont = c6.slider("contamination", 0.01, 0.15, 0.03, 0.01, key="live_cont")
    base_opts = ["მიმდინარე ბუფერი"] + (["ისტორიული მონაცემები (ნაშრომის ნაკრები)"] if data is not None else [])
    base_src = c7.radio("მოდელის საბაზისო მონაცემები", base_opts, key="live_base")
    c8, c9 = st.columns([1, 1])
    auto = c8.toggle("ავტომატური განახლება", value=False, key="live_auto")
    force = c9.button("ერთხელ განახლება")
    with st.expander("OpenSky ანგარიში (არასავალდებულო, ზრდის ლიმიტს)"):
        cid = st.text_input("client_id", value="", key="os_cid")
        csec = st.text_input("client_secret", value="", type="password", key="os_sec")
    if not auto and not force and ss["live_buf"].empty:
        st.info("დააჭირე „ერთხელ განახლებას“ ან ჩართე ავტომატური განახლება.")
    if st.button("ბუფერისა და ჟურნალის გასუფთავება"):
        ss["live_buf"] = pd.DataFrame(columns=LIVE_COLS); ss["live_log"] = []; ss["live_model"] = None; ss["live_sim"] = {}

    def live_body(auto_run):
        force_run = ss.pop("live_force", False)
        now = _time.time()
        if force_run or (auto_run and now - ss["live_last"] >= interval - 0.5):
            try:
                if live_src.startswith("OpenSky"):
                    token = opensky_token(cid, csec) if cid and csec else None
                    new = fetch_opensky(bbox, token)
                else:
                    step = interval if ss["live_last"] == 0 else min(now - ss["live_last"], 300)
                    new = fetch_simulated(bbox, ss["live_sim"], step)
                ss["live_buf"] = live_update_buffer(ss["live_buf"], new, window_min)
                ss["live_last"] = now
                ss["live_err"] = None
            except Exception as e:  # noqa: BLE001
                ss["live_err"] = f"განახლება ვერ მოხერხდა: {e}"
        if ss["live_err"]:
            st.error(ss["live_err"])
        buf = ss["live_buf"]
        if buf.empty:
            return
        # მოდელი: ისტორიულ ნაკრებზე (ერთხელ) ან მიმდინარე ბუფერზე
        model = None
        if base_src.startswith("ისტორიული") and data is not None:
            key = ("hist", round(live_cont, 3), len(data))
            if ss["live_model"] is None or ss["live_model"][0] != key:
                hist = data[data["evaluable"]] if "evaluable" in data.columns else data
                ss["live_model"] = (key, fit_live_model(hist, live_cont))
            model = ss["live_model"][1]
        elif len(buf.dropna(subset=LIVE_FEATURES)) >= 30:
            model = fit_live_model(buf, live_cont)
        res = detect_live(buf, model)
        latest = res.sort_values("time").groupby("icao", as_index=False).tail(1)
        cur = latest[latest["anomaly"]]
        # ჟურნალი
        seen = {(e["icao"], e["time"]) for e in ss["live_log"]}
        for _, r in res[res["anomaly"]].iterrows():
            k = (r["icao"], str(r["time"]))
            if k not in seen:
                ss["live_log"].append(dict(icao=r["icao"], time=str(r["time"]), callsign=r["callsign"],
                                           altitude_ft=round(r["altitude_ft"]), ground_speed_kt=round(r["ground_speed_kt"]),
                                           vertical_rate_fpm=None if pd.isna(r["vertical_rate_fpm"]) else round(r["vertical_rate_fpm"]),
                                           reason=r["reason"]))
        ss["live_log"] = ss["live_log"][-500:]
        m = st.columns(5)
        m[0].metric("ხომალდი კადრში", f"{latest['icao'].nunique():,}")
        m[1].metric("წერტილი ბუფერში", f"{len(buf):,}")
        m[2].metric("მონიშნული ახლა", f"{len(cur):,}")
        m[3].metric("მოდელი", "ისტორიული" if base_src.startswith("ისტორიული") else ("ბუფერი" if model else "ნაკლები მონაცემი"))
        m[4].metric("ბოლო განახლება (UTC)", f"{buf['time'].max():%H:%M:%S}")
        nrm = latest[~latest["anomaly"]]
        fig = go.Figure()
        trail = res[res["icao"].isin(cur["icao"])].sort_values("time")
        for ic, g in trail.groupby("icao"):
            fig.add_trace(go.Scattermap(lat=g["latitude"], lon=g["longitude"], mode="lines", line=dict(width=2, color="#ff3b6b"), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scattermap(lat=nrm["latitude"], lon=nrm["longitude"], mode="markers", marker=dict(size=7, color="#2ecc71"), name="ნორმალური",
                                    text=nrm["icao"] + " " + nrm["callsign"], hoverinfo="text"))
        fig.add_trace(go.Scattermap(lat=cur["latitude"], lon=cur["longitude"], mode="markers", marker=dict(size=13, color="#ff3b6b"), name="ანომალიის კანდიდატი",
                                    text=cur["icao"] + " " + cur["callsign"] + " · " + cur["altitude_ft"].round().astype(int).astype(str) + " ft · " + cur["reason"], hoverinfo="text"))
        fig.update_layout(map=map_view(latest), height=560, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=0.02))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("**მონიშნული ხომალდები (ბოლო პოზიცია)**")
        if cur.empty:
            st.success("ამ მომენტში ანომალიის კანდიდატი არ არის.")
        else:
            st.dataframe(cur[["time", "icao", "callsign", "altitude_ft", "ground_speed_kt", "vertical_rate_fpm", "squawk", "ml_score", "reason"]]
                         .sort_values("ml_score"), use_container_width=True)
        with st.expander(f"მოვლენების ჟურნალი ({len(ss['live_log'])})"):
            if ss["live_log"]:
                lg = pd.DataFrame(ss["live_log"]).iloc[::-1]
                st.dataframe(lg, use_container_width=True)
                st.download_button("ჟურნალის ჩამოტვირთვა (CSV)", lg.to_csv(index=False).encode("utf-8"), "live_anomalies.csv", "text/csv")
    if live_src == "სიმულაცია":
        st.warning("სიმულაციის რეჟიმი: ხომალდები და ანომალიები ხელოვნურად გენერირდება და არ არის რეალური ფრენების მონაცემი.")
    frag = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
    if force:
        ss["live_force"] = True
    if auto and frag is not None:
        frag(run_every=interval)(live_body)(True)
    else:
        if auto:
            st.warning("ავტომატური განახლებისთვის საჭიროა streamlit ≥ 1.37; გამოიყენე „ერთხელ განახლება“.")
        live_body(False)
    st.caption("შენიშვნა: ლაივ სიჩქარე და ვერტიკალური სიჩქარე ბორტული ADS-B ველებიდან მოდის, ხოლო ნაშრომის ისტორიულ ნაკრებში ისინი პოზიციებიდან არის გამოთვლილი — "
               "ამიტომ ისტორიულ მოდელზე გადატანა მიახლოებითია. მონიშვნა სტატისტიკური კანდიდატია და არა დადასტურებული ინციდენტი.")

with tabs[6]:
    figs = [("fig1_workflow.png", "ნახ. 1. სამუშაო პროცესი"), ("fig2_global_map.png", "ნახ. 2. მონაცემთა სრული ნაკრების გეოგრაფიული განაწილება და უჩვეულო დაკვირვებები"),
            ("fig3_map_8points.png", "ნახ. 3. 4D226D — 2023 წლის 10 ივნისის ფრენის რვა წერტილი რუკაზე"), ("fig4_3d_trajectory.png", "ნახ. 4. ფრენის სივრცული გადაადგილება 3D ხედში"),
            ("fig5_dynamics.png", "ნახ. 5. სიმაღლე, სიჩქარე, კურსი და ვერტიკალური სიჩქარე დროის ფუნქციად"), ("fig6_phases.png", "ნახ. 6. არჩეული სეგმენტის ფაზები"),
            ("fig7_anomaly_2d.png", "ნახ. 7. ორი სტატისტიკურად უჩვეულო კანდიდატი რვაწერტილიან სეგმენტში"), ("fig8_anomaly_3d.png", "ნახ. 8. ანომალიის კანდიდატების 3D ვიზუალიზაცია"),
            ("fig9_dashboard.png", "ნახ. 9. ტრაექტორიის, დინამიკისა და ანომალიების ერთობლივი წარმოდგენა")]
    cols = st.columns(2)
    for i, (n, cap) in enumerate(figs):
        with cols[i % 2]:
            fig_img(n, cap)

with tabs[7]:
    st.markdown("""
**შედეგების შეჯამება.** 39,820 ჩანაწერიდან გამოიყო 11,809 ფრენის სეგმენტი; 28,006 შეფასებად წერტილზე Isolation Forest-მა (contamination = 0.05) 1,401 წერტილი მონიშნა.
ჰიპოთეზა H1 პრაქტიკულად დადასტურდა; H2 მხარდაჭერილია როგორც უჩვეულო დაკვირვებების გამოვლენის შესაძლებლობა, მაგრამ არა როგორც რეალური ინციდენტების ამოცნობის სიზუსტე.

**შეზღუდვები:** მონაცემთა არათანაბარი სიმჭიდროვე · გამოთვლილი სიჩქარეების საშუალო ხასიათი · 20-წუთიანი ზღვრის პრაქტიკული არჩევანი · ეტიკეტირებული ანომალიების არარსებობა (Precision/Recall/F1 ვერ გამოითვლება).

**რეკომენდაციები:** უფრო უწყვეტი მონაცემები · სიჩქარის დამოუკიდებელი გადამოწმება · ეტიკეტირებული მონაცემებით ვალიდაცია · შედარება LOF-თან და One-Class SVM-თან · შეფასებადი/შეუფასებელი/კანდიდატი წერტილების მკაფიო გამიჯვნა.
""")
    st.error("სისტემა არის სასწავლო-კვლევითი პროტოტიპი და არ არის განკუთვნილი ფრენის უსაფრთხოების ოპერატიული გადაწყვეტილებებისთვის.")
