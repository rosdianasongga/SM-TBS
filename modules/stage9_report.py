import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import folium
from streamlit_folium import st_folium
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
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
    if not isinstance(df, pd.DataFrame) or df.empty:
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


def _series_num(df: pd.DataFrame, candidates: list[str], default: float = 0.0) -> pd.Series:
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.Series(dtype=float)
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(default)
    for col in df.columns:
        low = str(col).strip().lower()
        if any(c.lower() in low for c in candidates):
            return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series([default] * len(df), index=df.index, dtype=float)


def _series_str(df: pd.DataFrame, candidates: list[str], default: str = "-") -> pd.Series:
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.Series(dtype=str)
    for col in candidates:
        if col in df.columns:
            return df[col].fillna(default).astype(str)
    for col in df.columns:
        low = str(col).strip().lower()
        if any(c.lower() in low for c in candidates):
            return df[col].fillna(default).astype(str)
    return pd.Series([default] * len(df), index=df.index, dtype=str)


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
    if isinstance(df_absensi, pd.DataFrame) and not df_absensi.empty:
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

    if isinstance(df_pekerjaan, pd.DataFrame) and not df_pekerjaan.empty:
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
    if isinstance(df_absensi, pd.DataFrame) and not df_absensi.empty:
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

    if isinstance(df_pekerjaan, pd.DataFrame) and not df_pekerjaan.empty:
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
    if not isinstance(df_pekerjaan, pd.DataFrame) or df_pekerjaan.empty:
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


def _compute_forecast_metrics(df_fc: pd.DataFrame) -> tuple[float, float, float]:
    if not isinstance(df_fc, pd.DataFrame) or df_fc.empty:
        return 0.0, 0.0, 0.0
    if "Jumlah Laporan" not in df_fc.columns or "Prediksi Jam Sibuk" not in df_fc.columns:
        return 0.0, 0.0, 0.0

    y_true = pd.to_numeric(df_fc["Jumlah Laporan"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    y_pred = pd.to_numeric(df_fc["Prediksi Jam Sibuk"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(y_true) == 0:
        return 0.0, 0.0, 0.0

    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mask_nonzero = y_true > 0
    if np.any(mask_nonzero):
        mape = float(np.mean(np.abs((y_true[mask_nonzero] - y_pred[mask_nonzero]) / y_true[mask_nonzero])) * 100.0)
    else:
        mape = 0.0

    accuracy = float(np.clip(100.0 - mape, 0.0, 100.0))
    return round(rmse, 2), round(mape, 2), round(accuracy, 2)


def _compute_silhouette(df_dbscan: pd.DataFrame) -> float | None:
    if not isinstance(df_dbscan, pd.DataFrame) or df_dbscan.empty:
        return None
    if not {"Lat", "Lng", "Cluster_ID"}.issubset(df_dbscan.columns):
        return None

    sub = df_dbscan[df_dbscan["Cluster_ID"] != -1].copy()
    if len(sub) < 3 or sub["Cluster_ID"].nunique() < 2:
        return None

    coords_rad = np.radians(sub[["Lat", "Lng"]].to_numpy(dtype=float))
    labels = sub["Cluster_ID"].to_numpy()
    try:
        score = float(silhouette_score(coords_rad, labels, metric="haversine"))
        return round(score, 3)
    except Exception:
        return None


def _build_hrd_excel_bytes(
    df_abs: pd.DataFrame,
    df_pek: pd.DataFrame,
    df_anom_only: pd.DataFrame,
    df_dbscan: pd.DataFrame,
    df_fc: pd.DataFrame,
    rmse_val: float,
    mape_val: float,
    acc_val: float,
    sil_text: str,
) -> bytes | None:
    buf = io.BytesIO()
    try:
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            ringkasan_df = pd.DataFrame([
                {"Metrik": "Total Baris Absensi", "Nilai": len(df_abs) if isinstance(df_abs, pd.DataFrame) else 0},
                {"Metrik": "Total Baris Laporan Pekerjaan", "Nilai": len(df_pek) if isinstance(df_pek, pd.DataFrame) else 0},
                {"Metrik": "Jumlah Kasus Anomali GPS", "Nilai": len(df_anom_only) if isinstance(df_anom_only, pd.DataFrame) else 0},
                {"Metrik": "RMSE Prediksi Jam Sibuk", "Nilai": rmse_val},
                {"Metrik": "MAPE Prediksi Jam Sibuk (%)", "Nilai": mape_val},
                {"Metrik": "Estimasi Akurasi (%)", "Nilai": acc_val},
                {"Metrik": "Silhouette Score DBSCAN", "Nilai": sil_text},
            ])
            ringkasan_df.to_excel(writer, sheet_name="Ringkasan Eksekutif", index=False)

            if isinstance(df_abs, pd.DataFrame) and not df_abs.empty:
                df_abs.head(500).to_excel(writer, sheet_name="Rekap Kedisiplinan", index=False)
            else:
                pd.DataFrame({"Info": ["Data absensi belum tersedia"]}).to_excel(writer, sheet_name="Rekap Kedisiplinan", index=False)

            if isinstance(df_anom_only, pd.DataFrame) and not df_anom_only.empty:
                anom_export = pd.DataFrame({
                    "Tanggal": _series_str(df_anom_only, ["Tanggal", "tanggal"], "-"),
                    "NIP": _series_str(df_anom_only, ["NIP", "nip"], "-"),
                    "Nama": _series_str(df_anom_only, ["Nama", "nama"], "-"),
                    "Lokasi_Awal": _series_str(df_anom_only, ["Lokasi Awal", "Lokasi_Awal", "lokasi_awal"], "-"),
                    "Lokasi_Tujuan": _series_str(df_anom_only, ["Lokasi Tujuan", "Lokasi_Tujuan", "lokasi_tujuan"], "-"),
                    "Jarak_km": _series_num(df_anom_only, ["Jarak_km", "Jarak (km)", "jarak_km", "jarak"]).round(2),
                    "Kecepatan_kmh": _series_num(df_anom_only, ["Kecepatan_kmh", "Kecepatan (km/jam)", "kecepatan_kmh", "kecepatan"]).round(1),
                    "Status_Audit": _series_str(df_anom_only, ["Status Audit", "Status_Audit", "status_audit"], "Anomali"),
                })
                anom_export.to_excel(writer, sheet_name="Daftar Anomali GPS", index=False)
            else:
                pd.DataFrame({"Info": ["Tidak ada kasus anomali GPS terdeteksi"]}).to_excel(writer, sheet_name="Daftar Anomali GPS", index=False)

            if isinstance(df_pek, pd.DataFrame) and not df_pek.empty:
                df_pek.head(500).to_excel(writer, sheet_name="Produktivitas Karyawan", index=False)
            elif isinstance(df_fc, pd.DataFrame) and not df_fc.empty:
                df_fc.to_excel(writer, sheet_name="Produktivitas Karyawan", index=False)
            else:
                pd.DataFrame({"Info": ["Data produktivitas belum tersedia"]}).to_excel(writer, sheet_name="Produktivitas Karyawan", index=False)

        buf.seek(0)
        return buf.getvalue()
    except Exception:
        return None


def render():
    inject_card_css()

    st.title("Laporan & Evaluasi")
    st.caption("Evaluasi hasil akhir melalui tabel anomali, peta klaster DBSCAN, grafik prediksi jam sibuk, serta metrik RMSE, MAPE, dan Silhouette Score.")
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
            df_anom_only = df_anom[df_anom["anomaly_flag"] == 1].copy()
        elif "Kecepatan (km/jam)" in df_anom.columns:
            df_anom_only = df_anom[pd.to_numeric(df_anom["Kecepatan (km/jam)"], errors="coerce") > 120].copy()
        else:
            df_anom_only = pd.DataFrame()
    else:
        df_anom_only = pd.DataFrame()

    n_anom = len(df_anom_only)

    if isinstance(df_dbscan, pd.DataFrame) and not df_dbscan.empty and "Cluster_ID" in df_dbscan.columns:
        n_klaster = len([c for c in set(df_dbscan["Cluster_ID"]) if c != -1])
        n_noise = int((df_dbscan["Cluster_ID"] == -1).sum())
    else:
        n_klaster, n_noise = 0, 0

    rmse_val, mape_val, acc_val = _compute_forecast_metrics(df_fc)
    sil_val = _compute_silhouette(df_dbscan)
    sil_text = f"{sil_val:.3f}" if sil_val is not None else "N/A (<2 klaster)"

    if isinstance(df_fc, pd.DataFrame) and not df_fc.empty and "Jumlah Laporan" in df_fc.columns:
        peak_row = df_fc.sort_values("Jumlah Laporan", ascending=False).iloc[0]
        jam_puncak = str(peak_row.get("Rentang Jam", "-"))
        jml_puncak = int(peak_row.get("Jumlah Laporan", 0))
    else:
        jam_puncak, jml_puncak = "-", 0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_stat_card("RMSE Prediksi", f"{rmse_val:.2f}", "Root Mean Squared Error (jam)")
    with m2:
        render_stat_card("MAPE Prediksi", f"{mape_val:.2f}%", f"Estimasi akurasi: <b>{acc_val:.2f}%</b>")
    with m3:
        render_stat_card("Silhouette Score", sil_text, f"<b>{n_klaster}</b> klaster | <b>{n_noise}</b> noise")
    with m4:
        render_stat_card("Anomali & Jam Puncak", f"{n_anom} Kasus", f"Puncak: <b>{jam_puncak}</b> ({jml_puncak})")

    target_acc = 85.0
    status_target = "MEMENUHI TARGET (>= 85%)" if acc_val >= target_acc else "BELUM MEMENUHI TARGET (< 85%)"
    st.info(
        f"Perbandingan Target Keberhasilan: Estimasi tingkat akurasi prediksi sebesar **{acc_val:.2f}%** "
        f"(MAPE **{mape_val:.2f}%**, RMSE **{rmse_val:.2f}**) terhadap target minimal **{target_acc:.0f}%** -> **{status_target}**."
    )

    st.markdown("### 1. Tabel Anomali Kecepatan")
    if not df_anom_only.empty:
        st.dataframe(df_anom_only, use_container_width=True, hide_index=True)
    elif isinstance(df_anom, pd.DataFrame) and not df_anom.empty:
        st.caption("Tidak ada baris berstatus anomali pada data uji saat ini; menampilkan ringkasan riwayat perpindahan.")
        st.dataframe(df_anom.head(20), use_container_width=True, hide_index=True)
    else:
        st.info("Data anomali kecepatan belum tersedia.")

    st.markdown("### 2. Peta Klaster DBSCAN")
    if isinstance(df_dbscan, pd.DataFrame) and not df_dbscan.empty and {"Lat", "Lng"}.issubset(df_dbscan.columns):
        m = folium.Map(
            location=[float(df_dbscan["Lat"].median()), float(df_dbscan["Lng"].median())],
            zoom_start=11,
            tiles="OpenStreetMap",
            control_scale=True,
        )
        palette = ["#3B82F6", "#10B981", "#A855F7", "#F59E0B", "#06B6D4", "#EC4899"]
        c_ids = sorted([int(c) for c in df_dbscan["Cluster_ID"].unique() if c != -1]) if "Cluster_ID" in df_dbscan.columns else []
        c_color_map = {cid: palette[i % len(palette)] for i, cid in enumerate(c_ids)}

        for _, r in df_dbscan.iterrows():
            cid = int(r["Cluster_ID"]) if "Cluster_ID" in r and pd.notna(r["Cluster_ID"]) else -1
            lok = str(r.get("Lokasi", "Titik Lokasi"))
            grp = str(r.get("Kelompok", "Noise" if cid == -1 else f"Kelompok {cid + 1}"))
            clr = "#EF4444" if cid == -1 else c_color_map.get(cid, "#3B82F6")
            folium.CircleMarker(
                location=[float(r["Lat"]), float(r["Lng"])],
                radius=7 if cid == -1 else 8,
                color="#FFFFFF",
                weight=1.5,
                fill=True,
                fill_color=clr,
                fill_opacity=0.92,
                tooltip=f"{lok} • {grp}",
                popup=folium.Popup(f"<b>{lok}</b><br>Kelompok: {grp}", max_width=220),
            ).add_to(m)

        if len(df_dbscan) >= 2:
            lats, lngs = df_dbscan["Lat"].tolist(), df_dbscan["Lng"].tolist()
            if (min(lats), min(lngs)) != (max(lats), max(lngs)):
                m.fit_bounds([[min(lats), min(lngs)], [max(lats), max(lngs)]], padding=(35, 35))

        st_folium(m, use_container_width=True, height=420, returned_objects=[], key="eval_dbscan_map")
    else:
        st.info("Data koordinat klaster DBSCAN belum tersedia.")

    st.markdown("### 3. Grafik Prediksi Jam Sibuk & Ringkasan Metrik Evaluasi")
    if isinstance(df_fc, pd.DataFrame) and not df_fc.empty and {"Rentang Jam", "Jumlah Laporan"}.issubset(df_fc.columns):
        y_cols = ["Jumlah Laporan"] + (["Prediksi Jam Sibuk"] if "Prediksi Jam Sibuk" in df_fc.columns else [])
        fig = px.line(
            df_fc,
            x="Rentang Jam",
            y=y_cols,
            markers=True,
            title="Pola Laporan per Jam & Prediksi Jam Sibuk",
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

    eval_table = pd.DataFrame([
        {
            "Komponen Evaluasi": "Speed Anomaly Detection",
            "Metrik / Indikator": f"Jumlah Kasus Anomali = {n_anom}",
            "Keterangan": "Evaluasi pelanggaran batas kecepatan perpindahan harian",
        },
        {
            "Komponen Evaluasi": "Spatial Clustering DBSCAN",
            "Metrik / Indikator": f"Silhouette Score = {sil_text} ({n_klaster} klaster, {n_noise} noise)",
            "Keterangan": "Kualitas pengelompokan spasial titik lokasi",
        },
        {
            "Komponen Evaluasi": "Time Series Forecasting",
            "Metrik / Indikator": f"RMSE = {rmse_val:.2f} | MAPE = {mape_val:.2f}% | Akurasi = {acc_val:.2f}%",
            "Keterangan": f"Target minimal 85% -> {status_target}",
        },
    ])
    st.dataframe(eval_table, use_container_width=True, hide_index=True)

    st.markdown("### 9.4 Unduh Paket Laporan Analisis HRD (.xlsx)")
    st.caption("File Excel berisi 4 sheet terstruktur (Ringkasan Eksekutif, Rekap Kedisiplinan, Daftar Anomali GPS, dan Produktivitas Karyawan).")
    xlsx_bytes = _build_hrd_excel_bytes(
        df_abs=df_abs,
        df_pek=df_pek,
        df_anom_only=df_anom_only,
        df_dbscan=df_dbscan,
        df_fc=df_fc,
        rmse_val=rmse_val,
        mape_val=mape_val,
        acc_val=acc_val,
        sil_text=sil_text,
    )
    if xlsx_bytes:
        st.download_button(
            "Unduh Paket Laporan Analisis HRD (.xlsx)",
            data=xlsx_bytes,
            file_name="laporan_analisis_hrd_tama_buana.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="dl_stage9_hrd_xlsx",
        )
    else:
        st.info("Paket Excel (.xlsx) memerlukan library openpyxl atau data hasil untuk diunduh.")