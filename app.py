import os
import importlib
import streamlit as st

st.set_page_config(
    page_title="Dashboard — PT Tama Buana Service",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .stApp { background-color: #0B1120; color: #F8FAFC; }
        [data-testid="stSidebar"] { background-color: #0F172A; border-right: 1px solid #1E293B; }
        [data-testid="stSidebar"] * { color: #E2E8F0; }
        .sidebar-brand { padding: 10px 4px 14px 4px; border-bottom: 1px solid #1E293B; margin-bottom: 16px; }
        .sidebar-brand-title { font-size: 20px; font-weight: 800; color: #FFFFFF !important; margin: 0; }
        .sidebar-brand-sub { font-size: 12px; color: #94A3B8 !important; margin-top: 2px; }
        .nav-section-label { font-size: 11px; font-weight: 700; letter-spacing: 0.08em; color: #38BDF8 !important; text-transform: uppercase; margin-bottom: 8px; }
        .source-box { background-color: #111827; border: 1px solid #26334D; border-radius: 8px; padding: 12px 14px; margin-top: 24px; font-size: 12px; }
        .source-box-title { font-weight: 700; color: #38BDF8 !important; margin-bottom: 4px; }
        .source-box-detail { color: #CBD5E1 !important; font-size: 11.5px; }
    </style>
""", unsafe_allow_html=True)

STAGE_CONFIG = [
    ("stage1", "Business Understanding"),
    ("stage2", "Data Acquisition"),
    ("stage3", "Data Preparation"),
    ("stage4", "EDA"),
    ("stage5", "Feature Engineering"),
    ("modeling_3metode", "Data Modeling"),
    ("stage9", "Laporan & Evaluasi"),
]

modules_dir = os.path.join(os.path.dirname(__file__), "modules")
available_files = sorted([
    f[:-3] for f in os.listdir(modules_dir)
    if f.endswith(".py") and not f.startswith("__") and "iso" not in f.lower() and "stage10" not in f.lower()
])

PAGES = {}
for prefix, label in STAGE_CONFIG:
    matched = [fname for fname in available_files if fname.startswith(prefix)]
    if matched:
        PAGES[label] = importlib.import_module(f"modules.{matched[0]}")

with st.sidebar:
    st.markdown("""
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Dashboard</div>
            <div class="sidebar-brand-sub">PT Tama Buana Service</div>
        </div>
        <div class="nav-section-label">NAVIGASI TAHAPAN</div>
    """, unsafe_allow_html=True)

    selected_page = st.radio(
        label="Pilih Tahapan:",
        options=list(PAGES.keys()),
        label_visibility="collapsed"
    )

    st.markdown("""
        <div class="source-box">
            <div class="source-box-title">Project SM:</div>
            <div class="source-box-detail"><b>Rosdiana</b></div>
        </div>
    """, unsafe_allow_html=True)

if selected_page in PAGES:
    PAGES[selected_page].render()




### 2. `modules/stage9_laporan_evaluasi.py`
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import DBSCAN
from utils import (
    load_data,
    calculate_haversine,
    render_page_guide,
    inject_card_css,
    render_stat_card,
)


def _clean_nip(val) -> str:
    s = str(val).strip()
    if s.lower() in ["", "nan", "none", "nat", "-"]:
        return ""
    if s.endswith(".0"):
        s = s[:-2]
    return s.strip()


def _parse_ts(tgl_val, jam_val):
    tgl_dt = pd.to_datetime(tgl_val, errors="coerce")
    if pd.isna(tgl_dt):
        return pd.NaT
    jam_str = str(jam_val).strip()
    if not jam_str or jam_str.lower() in ["nan", "none", "-", "nat", ""]:
        return pd.NaT
    return pd.to_datetime(f"{tgl_dt.strftime('%Y-%m-%d')} {jam_str}", errors="coerce")


def _find_col(df: pd.DataFrame, keywords: list[str]):
    if df is None or df.empty:
        return None
    for kw in keywords:
        for col in df.columns:
            if kw == str(col).strip().lower():
                return col
    for kw in keywords:
        for col in df.columns:
            if kw in str(col).strip().lower():
                return col
    return None


def _get_clean_datasets():
    if (
        "df_absensi_clean" in st.session_state
        and "df_pekerjaan_clean" in st.session_state
        and isinstance(st.session_state["df_absensi_clean"], pd.DataFrame)
        and not st.session_state["df_absensi_clean"].empty
    ):
        return (
            st.session_state["df_absensi_clean"].copy(),
            st.session_state["df_pekerjaan_clean"].copy(),
            None,
        )
    df_abs, df_pek, err = load_data()
    if err:
        return pd.DataFrame(), pd.DataFrame(), err
    return df_abs, df_pek, None


def _fallback_anomaly(df_absensi: pd.DataFrame, df_pekerjaan: pd.DataFrame, batas: int = 120) -> pd.DataFrame:
    events = []
    if df_absensi is not None and not df_absensi.empty:
        col_nip = _find_col(df_absensi, ["nip"])
        col_nama = _find_col(df_absensi, ["nama"])
        col_tgl = _find_col(df_absensi, ["tanggal"])
        col_jam_m = _find_col(df_absensi, ["jam masuk", "waktu masuk", "jam"])
        col_lat_m = _find_col(df_absensi, ["lat masuk", "latitude", "lat"])
        col_lng_m = _find_col(df_absensi, ["lng masuk", "longitude", "lon", "lng"])
        col_ket = _find_col(df_absensi, ["keterangan", "lokasi", "area", "site"])
        for _, r in df_absensi.iterrows():
            nip = _clean_nip(r.get(col_nip, "")) if col_nip else ""
            nama = str(r.get(col_nama, nip)).strip() if col_nama else nip
            ts = _parse_ts(r.get(col_tgl), r.get(col_jam_m)) if (col_tgl and col_jam_m) else pd.NaT
            lat = pd.to_numeric(r.get(col_lat_m), errors="coerce") if col_lat_m else np.nan
            lng = pd.to_numeric(r.get(col_lng_m), errors="coerce") if col_lng_m else np.nan
            lok = str(r.get(col_ket, "Lokasi Absen")).split(" - ")[0].strip() if col_ket else "Lokasi Absen"
            if nip and pd.notna(ts) and pd.notna(lat) and pd.notna(lng):
                events.append({
                    "NIP": nip, "Nama": nama, "Tanggal": ts.strftime("%Y-%m-%d"),
                    "Waktu": ts.strftime("%H:%M:%S"), "Timestamp": ts,
                    "Lokasi": lok or "Lokasi Absen", "Lat": float(lat), "Lng": float(lng),
                })

    if df_pekerjaan is not None and not df_pekerjaan.empty:
        p_nip = _find_col(df_pekerjaan, ["nip"])
        p_nama = _find_col(df_pekerjaan, ["nama"])
        p_tgl = _find_col(df_pekerjaan, ["tanggal laporan", "tanggal"])
        p_wkt = _find_col(df_pekerjaan, ["waktu", "jam laporan", "jam"])
        p_lat = _find_col(df_pekerjaan, ["latitude gps", "lat", "latitude"])
        p_lng = _find_col(df_pekerjaan, ["longitude gps", "lng", "lon", "longitude"])
        p_lok = _find_col(df_pekerjaan, ["lokasi", "tipe lokasi", "area", "site"])
        for _, r in df_pekerjaan.iterrows():
            nip = _clean_nip(r.get(p_nip, "")) if p_nip else ""
            nama = str(r.get(p_nama, nip)).strip() if p_nama else nip
            ts = _parse_ts(r.get(p_tgl), r.get(p_wkt)) if (p_tgl and p_wkt) else pd.NaT
            lat = pd.to_numeric(r.get(p_lat), errors="coerce") if p_lat else np.nan
            lng = pd.to_numeric(r.get(p_lng), errors="coerce") if p_lng else np.nan
            lok = str(r.get(p_lok, "Lokasi Pekerjaan")).strip() if p_lok else "Lokasi Pekerjaan"
            if nip and pd.notna(ts) and pd.notna(lat) and pd.notna(lng):
                events.append({
                    "NIP": nip, "Nama": nama if nama and nama.lower() != "nan" else nip,
                    "Tanggal": ts.strftime("%Y-%m-%d"), "Waktu": ts.strftime("%H:%M:%S"),
                    "Timestamp": ts, "Lokasi": lok if lok and lok.lower() != "nan" else "Lokasi Pekerjaan",
                    "Lat": float(lat), "Lng": float(lng),
                })

    if not events:
        return pd.DataFrame()

    df_ev = pd.DataFrame(events).sort_values(["NIP", "Tanggal", "Timestamp"]).reset_index(drop=True)
    df_ev["Prev_Tgl"] = df_ev.groupby("NIP")["Tanggal"].shift(1)
    df_ev["Prev_Ts"] = df_ev.groupby("NIP")["Timestamp"].shift(1)
    df_ev["Lat_Prev"] = df_ev.groupby("NIP")["Lat"].shift(1)
    df_ev["Lng_Prev"] = df_ev.groupby("NIP")["Lng"].shift(1)
    df_tr = df_ev[df_ev["Tanggal"] == df_ev["Prev_Tgl"]].copy()
    if df_tr.empty:
        return pd.DataFrame()

    df_tr["Jarak (km)"] = calculate_haversine(df_tr["Lat_Prev"], df_tr["Lng_Prev"], df_tr["Lat"], df_tr["Lng"]).round(2)
    selisih_jam = np.maximum((df_tr["Timestamp"] - df_tr["Prev_Ts"]).dt.total_seconds() / 3600.0, 1.0 / 60.0)
    df_tr["Kecepatan (km/jam)"] = np.where(df_tr["Jarak (km)"] > 0.05, df_tr["Jarak (km)"] / selisih_jam, 0.0).round(1)
    df_tr["anomaly_flag"] = np.where(df_tr["Kecepatan (km/jam)"] > batas, 1, 0).astype(int)
    return df_tr


def _fallback_dbscan(df_absensi: pd.DataFrame, df_pekerjaan: pd.DataFrame, eps_m: int = 500, min_s: int = 2) -> pd.DataFrame:
    pts = []
    if df_absensi is not None and not df_absensi.empty:
        lat_c = _find_col(df_absensi, ["lat masuk", "latitude", "lat"])
        lng_c = _find_col(df_absensi, ["lng masuk", "longitude", "lon", "lng"])
        lok_c = _find_col(df_absensi, ["lokasi", "keterangan", "area"])
        if lat_c and lng_c:
            for _, r in df_absensi.iterrows():
                lat = pd.to_numeric(r.get(lat_c), errors="coerce")
                lng = pd.to_numeric(r.get(lng_c), errors="coerce")
                if pd.notna(lat) and pd.notna(lng):
                    lok = str(r.get(lok_c, "Titik Absen")).strip() if lok_c else "Titik Absen"
                    pts.append({"Sumber": "Absensi", "Lokasi": lok or "Titik Absen", "Lat": float(lat), "Lng": float(lng)})

    if df_pekerjaan is not None and not df_pekerjaan.empty:
        lat_p = _find_col(df_pekerjaan, ["latitude gps", "lat", "latitude"])
        lng_p = _find_col(df_pekerjaan, ["longitude gps", "lng", "lon", "longitude"])
        lok_p = _find_col(df_pekerjaan, ["lokasi", "tipe lokasi", "area"])
        if lat_p and lng_p:
            for _, r in df_pekerjaan.iterrows():
                lat = pd.to_numeric(r.get(lat_p), errors="coerce")
                lng = pd.to_numeric(r.get(lng_p), errors="coerce")
                if pd.notna(lat) and pd.notna(lng):
                    lok = str(r.get(lok_p, "Titik Pekerjaan")).strip() if lok_p else "Titik Pekerjaan"
                    pts.append({"Sumber": "Laporan Pekerjaan", "Lokasi": lok or "Titik Pekerjaan", "Lat": float(lat), "Lng": float(lng)})

    if not pts:
        return pd.DataFrame()

    df_pts = pd.DataFrame(pts)
    coords_rad = np.radians(df_pts[["Lat", "Lng"]].to_numpy())
    labels = DBSCAN(eps=(eps_m / 1000.0) / 6371.0, min_samples=min_s, metric="haversine").fit_predict(coords_rad)
    df_pts["Cluster_ID"] = labels
    df_pts["Kelompok"] = np.where(df_pts["Cluster_ID"] == -1, "Noise", "Kelompok Lokasi")
    return df_pts


def _fallback_forecast(df_pekerjaan: pd.DataFrame) -> pd.DataFrame:
    if df_pekerjaan is None or df_pekerjaan.empty:
        return pd.DataFrame()
    col_jam = _find_col(df_pekerjaan, ["waktu", "jam laporan", "jam"])
    if not col_jam:
        return pd.DataFrame()
    jam_series = pd.to_datetime(df_pekerjaan[col_jam].astype(str), errors="coerce").dt.hour.dropna().astype(int)
    if jam_series.empty:
        return pd.DataFrame()

    df_hr = pd.DataFrame({"Jam": range(24)})
    counts = jam_series.value_counts()
    df_hr["Jumlah Laporan"] = df_hr["Jam"].map(counts).fillna(0).astype(int)
    df_hr["Rentang Jam"] = df_hr["Jam"].apply(lambda h: f"{h:02d}:00 - {h:02d}:59")
    df_hr["Prediksi Jam Sibuk"] = df_hr["Jumlah Laporan"].rolling(3, min_periods=1, center=True).mean().round(1)
    return df_hr


def render():
    inject_card_css()

    st.title("Laporan & Evaluasi")
    st.caption("Ringkasan hasil akhir data, anomali kecepatan, klaster spasial DBSCAN, serta proyeksi jam sibuk laporan pekerjaan.")
    render_page_guide("stage9")

    df_abs, df_pek, err = _get_clean_datasets()
    if err:
        st.warning(err)
        return

    df_anom = st.session_state.get("df_anomaly_results")
    if not isinstance(df_anom, pd.DataFrame) or df_anom.empty:
        df_anom = _fallback_anomaly(df_abs, df_pek)

    df_dbscan = st.session_state.get("df_dbscan_results")
    if not isinstance(df_dbscan, pd.DataFrame) or df_dbscan.empty:
        df_dbscan = _fallback_dbscan(df_abs, df_pek)

    df_fc = st.session_state.get("df_forecast_future")
    if not isinstance(df_fc, pd.DataFrame) or df_fc.empty:
        df_fc = _fallback_forecast(df_pek)

    n_abs = len(df_abs) if isinstance(df_abs, pd.DataFrame) else 0
    n_pek = len(df_pek) if isinstance(df_pek, pd.DataFrame) else 0

    if isinstance(df_anom, pd.DataFrame) and not df_anom.empty:
        if "anomaly_flag" in df_anom.columns:
            n_anom = int((df_anom["anomaly_flag"] == 1).sum())
        elif "Kecepatan (km/jam)" in df_anom.columns:
            n_anom = int((df_anom["Kecepatan (km/jam)"] > 120).sum())
        else:
            n_anom = 0
    else:
        n_anom = 0

    if isinstance(df_dbscan, pd.DataFrame) and not df_dbscan.empty and "Cluster_ID" in df_dbscan.columns:
        n_klaster = len([c for c in set(df_dbscan["Cluster_ID"]) if c != -1])
        n_noise = int((df_dbscan["Cluster_ID"] == -1).sum())
    else:
        n_klaster, n_noise = 0, 0

    if isinstance(df_fc, pd.DataFrame) and not df_fc.empty and "Jumlah Laporan" in df_fc.columns:
        peak_row = df_fc.sort_values("Jumlah Laporan", ascending=False).iloc[0]
        jam_puncak = str(peak_row.get("Rentang Jam", "-"))
        jml_puncak = int(peak_row.get("Jumlah Laporan", 0))
    else:
        jam_puncak, jml_puncak = "-", 0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_stat_card("Data Absensi & Kerja", f"{n_abs + n_pek:,} Baris", f"Absensi: <b>{n_abs:,}</b> | Kerja: <b>{n_pek:,}</b>")
    with m2:
        render_stat_card("Kasus Anomali (>120 km/j)", f"{n_anom} Kasus", "Terdeteksi dari perpindahan harian")
    with m3:
        render_stat_card("Klaster & Noise DBSCAN", f"{n_klaster} Klaster", f"Noise: <b>{n_noise}</b> titik")
    with m4:
        render_stat_card("Jam Puncak Laporan", jam_puncak, f"Tertinggi: <b>{jml_puncak}</b> laporan")

    st.markdown("### Ringkasan Evaluasi per Metode")
    ringkasan_rows = [
        {
            "Tahapan / Metode": "Speed Anomaly Detection",
            "Status": "Siap" if isinstance(df_anom, pd.DataFrame) and not df_anom.empty else "Menunggu Data",
            "Temuan Utama": f"{n_anom} perpindahan melebihi ambang kecepatan wajar",
        },
        {
            "Tahapan / Metode": "Spatial Clustering DBSCAN",
            "Status": "Siap" if isinstance(df_dbscan, pd.DataFrame) and not df_dbscan.empty else "Menunggu Data",
            "Temuan Utama": f"{n_klaster} kelompok lokasi aktif dan {n_noise} titik noise",
        },
        {
            "Tahapan / Metode": "Time Series Forecasting",
            "Status": "Siap" if isinstance(df_fc, pd.DataFrame) and not df_fc.empty else "Menunggu Data",
            "Temuan Utama": f"Jam tersibuk tercatat pada {jam_puncak} ({jml_puncak} laporan)",
        },
    ]
    st.dataframe(pd.DataFrame(ringkasan_rows), use_container_width=True, hide_index=True)

    if isinstance(df_fc, pd.DataFrame) and not df_fc.empty and {"Rentang Jam", "Jumlah Laporan"}.issubset(df_fc.columns):
        y_cols = ["Jumlah Laporan"] + (["Prediksi Jam Sibuk"] if "Prediksi Jam Sibuk" in df_fc.columns else [])
        fig = px.line(
            df_fc,
            x="Rentang Jam",
            y=y_cols,
            markers=True,
            title="Ringkasan Pola Laporan per Jam & Prediksi Jam Sibuk",
        )
        fig.update_layout(
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            font=dict(color="#F8FAFC"),
            height=330,
            xaxis=dict(tickangle=-45, title="Jam"),
            yaxis=dict(title="Jumlah Laporan / Skor"),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Unduh Ringkasan Hasil (CSV)")
    c1, c2, c3 = st.columns(3)
    with c1:
        if isinstance(df_anom, pd.DataFrame) and not df_anom.empty:
            st.download_button(
                "Unduh Hasil Anomali (CSV)",
                data=df_anom.to_csv(index=False).encode("utf-8"),
                file_name="ringkasan_anomali_kecepatan.csv",
                mime="text/csv",
                key="dl_stage9_anom",
            )
    with c2:
        if isinstance(df_dbscan, pd.DataFrame) and not df_dbscan.empty:
            st.download_button(
                "Unduh Hasil DBSCAN (CSV)",
                data=df_dbscan.to_csv(index=False).encode("utf-8"),
                file_name="ringkasan_klaster_dbscan.csv",
                mime="text/csv",
                key="dl_stage9_dbscan",
            )
    with c3:
        if isinstance(df_fc, pd.DataFrame) and not df_fc.empty:
            st.download_button(
                "Unduh Hasil Forecasting (CSV)",
                data=df_fc.to_csv(index=False).encode("utf-8"),
                file_name="ringkasan_forecasting_jam.csv",
                mime="text/csv",
                key="dl_stage9_fc",
            )   