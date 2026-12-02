import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import folium
from streamlit_folium import st_folium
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


def _newbie_note(judul: str, penjelasan: str, cara_baca: str):
    st.markdown(
        f"""
        <div style="
            background-color: #111827;
            border: 1px solid #26334D;
            border-left: 5px solid #38BDF8;
            padding: 14px 18px;
            border-radius: 8px;
            margin-bottom: 16px;
        ">
            <div style="font-size: 14px; font-weight: 700; color: #38BDF8 !important; margin-bottom: 5px;">
                {judul}
            </div>
            <div style="font-size: 13px; color: #E2E8F0 !important; line-height: 1.55; margin-bottom: 6px;">
                {penjelasan}
            </div>
            <div style="font-size: 12.5px; color: #CBD5E1 !important; background-color: #0B1120; padding: 8px 12px; border-radius: 6px; border: 1px solid #1E293B;">
                <b style="color: #FFFFFF !important;">Cara cepat membacanya:</b> {cara_baca}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _compute_recommended_speed_limit(df_trans: pd.DataFrame) -> int:
    """
    Menghitung batas kecepatan wajar berbasis statistik sebaran kecepatan:
    - Rumus: Q3 + 1.5 * IQR (batas atas Tukey/IQR), dibulatkan ke kelipatan 5 km/jam
      dan dibatasi pada rentang wajar 60 - 180 km/jam.
    - Jika sebaran sangat sempit/rendah, tetap menjaga batas wajar operasional.
    """
    if df_trans is None or df_trans.empty or "Kecepatan (km/jam)" not in df_trans.columns:
        return 120

    spd = pd.to_numeric(df_trans["Kecepatan (km/jam)"], errors="coerce").dropna()
    spd = spd[spd > 0]
    if len(spd) < 4:
        return 120

    q1 = float(np.percentile(spd, 25))
    q3 = float(np.percentile(spd, 75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    rounded_5 = int(round(upper_fence / 5.0) * 5)
    return int(np.clip(rounded_5, 60, 180))


def _map_cluster_label(c_id: int, lok_text: str, cluster_name_map: dict[int, str]) -> str:
    if c_id == -1:
        return "Noise"
    low = str(lok_text).strip().lower()
    if "workshop" in low:
        return "Workshop"
    if any(k in low for k in ["klien", "client", "site", "proyek", "project", "lapangan"]):
        return "Area Klien"
    return cluster_name_map.get(c_id, f"Kelompok {c_id + 1}")


def _compute_transitions(df_absensi: pd.DataFrame, df_pekerjaan: pd.DataFrame) -> pd.DataFrame:
    events = []

    if df_absensi is not None and not df_absensi.empty:
        col_nip = _find_col(df_absensi, ["nip"])
        col_nama = _find_col(df_absensi, ["nama"])
        col_jab = _find_col(df_absensi, ["jabatan", "role", "posisi"])
        col_tgl = _find_col(df_absensi, ["tanggal"])
        col_jam_m = _find_col(df_absensi, ["jam masuk", "waktu masuk", "jam"])
        col_lat_m = _find_col(df_absensi, ["lat masuk", "latitude", "lat"])
        col_lng_m = _find_col(df_absensi, ["lng masuk", "longitude", "lon", "lng"])
        col_jam_k = _find_col(df_absensi, ["jam keluar", "waktu keluar"])
        col_lat_k = _find_col(df_absensi, ["lat keluar"])
        col_lng_k = _find_col(df_absensi, ["lng keluar"])
        col_ket = _find_col(df_absensi, ["keterangan", "lokasi", "area", "site"])

        for _, row in df_absensi.iterrows():
            nip = _clean_nip(row.get(col_nip, "")) if col_nip else ""
            nama = str(row.get(col_nama, nip)).strip() if col_nama else nip
            jabatan = str(row.get(col_jab, "Teknisi")).strip() if col_jab else "Teknisi"
            if not jabatan or jabatan.lower() == "nan":
                jabatan = "Teknisi"
            lok_txt = str(row.get(col_ket, "Lokasi Absen")).split(" - ")[0].strip() if col_ket else "Lokasi Absen"

            ts_m = _parse_ts(row.get(col_tgl), row.get(col_jam_m)) if (col_tgl and col_jam_m) else pd.NaT
            lat_m = pd.to_numeric(row.get(col_lat_m), errors="coerce") if col_lat_m else np.nan
            lng_m = pd.to_numeric(row.get(col_lng_m), errors="coerce") if col_lng_m else np.nan
            if nip and pd.notna(ts_m) and pd.notna(lat_m) and pd.notna(lng_m):
                events.append({
                    "NIP": nip,
                    "Nama": nama,
                    "Jabatan": jabatan,
                    "Tanggal": ts_m.strftime("%Y-%m-%d"),
                    "Waktu": ts_m.strftime("%H:%M:%S"),
                    "Timestamp": ts_m,
                    "Jenis Log": "Absen Masuk",
                    "Nama Lokasi": lok_txt or "Lokasi Absen Masuk",
                    "Lat": float(lat_m),
                    "Lng": float(lng_m),
                })

            if col_jam_k and col_lat_k and col_lng_k and col_tgl:
                ts_k = _parse_ts(row.get(col_tgl), row.get(col_jam_k))
                lat_k = pd.to_numeric(row.get(col_lat_k), errors="coerce")
                lng_k = pd.to_numeric(row.get(col_lng_k), errors="coerce")
                if nip and pd.notna(ts_k) and pd.notna(lat_k) and pd.notna(lng_k):
                    events.append({
                        "NIP": nip,
                        "Nama": nama,
                        "Jabatan": jabatan,
                        "Tanggal": ts_k.strftime("%Y-%m-%d"),
                        "Waktu": ts_k.strftime("%H:%M:%S"),
                        "Timestamp": ts_k,
                        "Jenis Log": "Absen Keluar",
                        "Nama Lokasi": lok_txt or "Lokasi Absen Keluar",
                        "Lat": float(lat_k),
                        "Lng": float(lng_k),
                    })

    if df_pekerjaan is not None and not df_pekerjaan.empty:
        p_nip = _find_col(df_pekerjaan, ["nip"])
        p_nama = _find_col(df_pekerjaan, ["nama"])
        p_jab = _find_col(df_pekerjaan, ["jabatan", "role", "posisi"])
        p_tgl = _find_col(df_pekerjaan, ["tanggal laporan", "tanggal"])
        p_wkt = _find_col(df_pekerjaan, ["waktu", "jam laporan", "jam"])
        p_lat = _find_col(df_pekerjaan, ["latitude gps", "lat", "latitude"])
        p_lng = _find_col(df_pekerjaan, ["longitude gps", "lng", "lon", "longitude"])
        p_lok = _find_col(df_pekerjaan, ["lokasi", "tipe lokasi", "area", "site"])

        emp_meta = {ev["NIP"]: (ev["Nama"], ev["Jabatan"]) for ev in events}

        for _, row in df_pekerjaan.iterrows():
            nip = _clean_nip(row.get(p_nip, "")) if p_nip else ""
            ts_p = _parse_ts(row.get(p_tgl), row.get(p_wkt)) if (p_tgl and p_wkt) else pd.NaT
            lat_p = pd.to_numeric(row.get(p_lat), errors="coerce") if p_lat else np.nan
            lng_p = pd.to_numeric(row.get(p_lng), errors="coerce") if p_lng else np.nan

            if nip and pd.notna(ts_p) and pd.notna(lat_p) and pd.notna(lng_p):
                meta_nama, meta_jab = emp_meta.get(nip, (nip, "Teknisi"))
                nama = str(row.get(p_nama, "")).strip() if p_nama else meta_nama
                if not nama or nama.lower() == "nan":
                    nama = meta_nama
                jabatan = str(row.get(p_jab, "")).strip() if p_jab else meta_jab
                if not jabatan or jabatan.lower() == "nan":
                    jabatan = meta_jab
                lok_p = str(row.get(p_lok, "Lokasi Pekerjaan")).strip() if p_lok else "Lokasi Pekerjaan"

                events.append({
                    "NIP": nip,
                    "Nama": nama,
                    "Jabatan": jabatan,
                    "Tanggal": ts_p.strftime("%Y-%m-%d"),
                    "Waktu": ts_p.strftime("%H:%M:%S"),
                    "Timestamp": ts_p,
                    "Jenis Log": "Laporan Pekerjaan",
                    "Nama Lokasi": lok_p if lok_p.lower() != "nan" else "Lokasi Pekerjaan",
                    "Lat": float(lat_p),
                    "Lng": float(lng_p),
                })

    if not events:
        return pd.DataFrame()

    df_ev = pd.DataFrame(events)
    df_ev = (
        df_ev.sort_values(["NIP", "Tanggal", "Timestamp"])
        .drop_duplicates(subset=["NIP", "Tanggal", "Timestamp", "Jenis Log"])
        .reset_index(drop=True)
    )

    df_ev["Prev_Tanggal"] = df_ev.groupby("NIP")["Tanggal"].shift(1)
    df_ev["Prev_Timestamp"] = df_ev.groupby("NIP")["Timestamp"].shift(1)
    df_ev["Waktu Awal"] = df_ev.groupby("NIP")["Waktu"].shift(1)
    df_ev["Lokasi Awal"] = df_ev.groupby("NIP")["Nama Lokasi"].shift(1)
    df_ev["Lat Awal"] = df_ev.groupby("NIP")["Lat"].shift(1)
    df_ev["Lng Awal"] = df_ev.groupby("NIP")["Lng"].shift(1)

    df_trans = df_ev[df_ev["Tanggal"] == df_ev["Prev_Tanggal"]].copy()
    if df_trans.empty:
        return pd.DataFrame()

    df_trans["Jarak (km)"] = calculate_haversine(
        df_trans["Lat Awal"], df_trans["Lng Awal"], df_trans["Lat"], df_trans["Lng"]
    )
    df_trans["Selisih Menit"] = (df_trans["Timestamp"] - df_trans["Prev_Timestamp"]).dt.total_seconds() / 60.0

    effective_hours = np.where(df_trans["Selisih Menit"] >= 1.0, df_trans["Selisih Menit"] / 60.0, 1.0 / 60.0)
    df_trans["Kecepatan (km/jam)"] = np.where(
        df_trans["Jarak (km)"] > 0.05,
        df_trans["Jarak (km)"] / effective_hours,
        0.0,
    )

    df_trans["Jarak (km)"] = df_trans["Jarak (km)"].round(2)
    df_trans["Selisih Menit"] = df_trans["Selisih Menit"].round(0).astype(int)
    df_trans["Kecepatan (km/jam)"] = df_trans["Kecepatan (km/jam)"].round(1)

    df_trans = df_trans.rename(columns={
        "Waktu": "Waktu Tujuan",
        "Nama Lokasi": "Lokasi Tujuan",
    })

    return df_trans.sort_values(["Kecepatan (km/jam)", "Tanggal"], ascending=[False, False]).reset_index(drop=True)


def _render_tab_anomaly(df_absensi: pd.DataFrame, df_pekerjaan: pd.DataFrame):
    _newbie_note(
        judul="Apa yang Dicek di Speed Anomaly Detection?",
        penjelasan=(
            "Metode ini membandingkan dua titik catatan GPS berurutan milik karyawan yang sama pada hari yang sama. "
            "Kecepatan dihitung dari rumus <b>v = jarak_haversine(km) / selisih_waktu(jam)</b>, lalu batas wajar dapat "
            "menggunakan standar <b>120 km/jam</b> atau dihitung dari rumus statistik sebaran data "
            "<b>Q3 + 1.5 x IQR</b>. Perpindahan di atas batas diberi <b>anomaly_flag = 1</b>."
        ),
        cara_baca=(
            "Gunakan tombol preset <b>120 km/jam</b> atau <b>Rumus Q3 + 1.5xIQR</b>, atau geser slider (misalnya menguji "
            "batas <b>120</b> dan <b>121 km/jam</b>), lalu periksa kolom <b>anomaly_flag</b> dan daftar kasus anomali."
        ),
    )

    df_trans = _compute_transitions(df_absensi, df_pekerjaan)
    if df_trans.empty:
        st.info("Belum ada pasangan catatan waktu pada hari yang sama untuk dihitung.")
        return

    rec_limit = _compute_recommended_speed_limit(df_trans)
    if "dm_tab1_speed_limit" not in st.session_state:
        st.session_state["dm_tab1_speed_limit"] = 120

    b1, b2, b_info = st.columns([1.05, 1.35, 1.6])
    with b1:
        if st.button("Standar 120 km/jam", key="dm_btn_spd_120"):
            st.session_state["dm_tab1_speed_limit"] = 120
            st.rerun()
    with b2:
        if st.button(f"Rumus IQR ({rec_limit} km/jam)", key="dm_btn_spd_iqr"):
            st.session_state["dm_tab1_speed_limit"] = rec_limit
            st.rerun()
    with b_info:
        st.caption(f"Rumus batas sebaran: Q3 + 1.5 x IQR = {rec_limit} km/jam (dibulatkan ke kelipatan 5, rentang 60–180 km/jam).")

    f1, f2, f3, f4 = st.columns([1.15, 1, 1, 1])
    with f1:
        batas = st.slider(
            "Batas Kecepatan Wajar (km/jam):",
            min_value=10,
            max_value=200,
            step=1,
            key="dm_tab1_speed_limit",
        )
    with f2:
        role_opts = ["Semua Role"] + sorted(df_trans["Jabatan"].dropna().unique().tolist())
        sel_role = st.selectbox("Filter Role:", role_opts, key="dm_tab1_role")
    with f3:
        sub_emp = df_trans if sel_role == "Semua Role" else df_trans[df_trans["Jabatan"] == sel_role]
        emp_opts = ["Semua Karyawan"] + sorted(sub_emp["Nama"].dropna().unique().tolist())
        sel_emp = st.selectbox("Filter Karyawan:", emp_opts, key="dm_tab1_emp")
    with f4:
        kat_view = st.selectbox(
            "Kategori Tampilan:",
            ["Semua Perpindahan", "Hanya Anomali (flag=1)", "Hanya Normal (flag=0)"],
            key="dm_tab1_kat",
        )

    df_trans["anomaly_flag"] = np.where(df_trans["Kecepatan (km/jam)"] > batas, 1, 0).astype(int)
    df_trans["Status Audit"] = np.where(
        df_trans["anomaly_flag"] == 1,
        f"Anomali (> {batas} km/jam)",
        "Normal",
    )
    st.session_state["df_anomaly_results"] = df_trans

    df_filt = df_trans.copy()
    if sel_role != "Semua Role":
        df_filt = df_filt[df_filt["Jabatan"] == sel_role]
    if sel_emp != "Semua Karyawan":
        df_filt = df_filt[df_filt["Nama"] == sel_emp]

    df_anom = df_filt[df_filt["anomaly_flag"] == 1]
    df_norm = df_filt[df_filt["anomaly_flag"] == 0]

    if "Hanya Anomali" in kat_view:
        df_disp = df_anom
    elif "Hanya Normal" in kat_view:
        df_disp = df_norm
    else:
        df_disp = df_filt

    total_log = len(df_filt)
    total_anom = len(df_anom)
    pct_anom = (total_anom / total_log * 100.0) if total_log > 0 else 0.0
    max_spd = float(df_filt["Kecepatan (km/jam)"].max()) if not df_filt.empty else 0.0
    avg_norm = float(df_norm["Kecepatan (km/jam)"].mean()) if not df_norm.empty else 0.0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_stat_card("Total Perpindahan", f"{total_log:,} Log", "Pasangan titik berurutan per hari")
    with m2:
        render_stat_card("Kasus Anomali (flag=1)", f"{total_anom} Kasus", f"Proporsi <b>{pct_anom:.1f}%</b> (&gt; {batas} km/jam)")
    with m3:
        render_stat_card("Kecepatan Tertinggi", f"{max_spd:.1f} km/jam", "Perpindahan tercepat pada filter aktif")
    with m4:
        render_stat_card("Rata-Rata Normal", f"{avg_norm:.1f} km/jam", "Kecepatan rata-rata (anomaly_flag=0)")

    cols = [
        "Tanggal", "NIP", "Nama", "Jabatan",
        "Waktu Awal", "Lokasi Awal", "Waktu Tujuan", "Lokasi Tujuan",
        "Jarak (km)", "Selisih Menit", "Kecepatan (km/jam)", "anomaly_flag", "Status Audit"
    ]

    st.markdown("**1. Daftar Perpindahan Melebihi Batas (`anomaly_flag = 1`):**")
    if df_anom.empty:
        st.info(f"Tidak ada perpindahan yang melebihi {batas} km/jam pada filter saat ini.")
    else:
        st.dataframe(df_anom[cols], use_container_width=True, hide_index=True)

    st.markdown("**2. Riwayat Perpindahan Sesuai Filter:**")
    st.dataframe(df_disp[cols], use_container_width=True, height=280, hide_index=True)

    st.markdown("**3. Visualisasi Kecepatan & Sebaran Titik:**")
    v1, v2 = st.columns(2)
    with v1:
        if not df_anom.empty:
            anom_emp = (
                df_anom.groupby(["Nama", "Jabatan"], as_index=False)
                .agg(Jumlah_Kasus=("Kecepatan (km/jam)", "count"))
                .sort_values("Jumlah_Kasus", ascending=True)
            )
            fig_emp = px.bar(
                anom_emp,
                x="Jumlah_Kasus",
                y="Nama",
                color="Jabatan",
                orientation="h",
                text="Jumlah_Kasus",
                title="Jumlah Kasus Anomali per Karyawan",
            )
            fig_emp.update_traces(textposition="outside")
            fig_emp.update_layout(
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                font=dict(color="#F8FAFC"),
                height=340,
                margin=dict(l=20, r=30, t=55, b=25),
            )
            st.plotly_chart(fig_emp, use_container_width=True)
        else:
            st.info("Belum ada kasus anomali pada filter aktif untuk ditampilkan dalam grafik.")

    with v2:
        if not df_filt.empty:
            fig_scat = px.scatter(
                df_filt,
                x="Jarak (km)",
                y="Kecepatan (km/jam)",
                color="Status Audit",
                hover_data=["Tanggal", "Nama", "Lokasi Awal", "Lokasi Tujuan", "Selisih Menit", "anomaly_flag"],
                title="Jarak Tempuh vs Kecepatan Perpindahan",
            )
            fig_scat.add_hline(
                y=batas,
                line_dash="dash",
                line_color="#EF4444",
                annotation_text=f"Batas ({batas} km/jam)",
                annotation_font_color="#FCA5A5",
            )
            fig_scat.update_layout(
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                font=dict(color="#F8FAFC"),
                height=340,
                margin=dict(l=20, r=20, t=55, b=25),
            )
            st.plotly_chart(fig_scat, use_container_width=True)


def _render_tab_dbscan(df_absensi: pd.DataFrame, df_pekerjaan: pd.DataFrame):
    _newbie_note(
        judul="Memahami Peta Kelompok Lokasi (DBSCAN)",
        penjelasan=(
            "Peta ini mengelompokkan titik kehadiran dan laporan pekerjaan menggunakan radius <b>Eps = 500 m</b> "
            "(dan bisa diatur lewat slider bila perlu) menjadi kelompok aktif seperti <b>Workshop</b>, <b>Area Klien</b>, "
            "serta <b>Noise</b> untuk titik terpencil di luar kelompok."
        ),
        cara_baca=(
            "Lihat lingkaran radius <b>500 m</b> dan lingkaran titik di peta. Arahkan atau klik titik untuk melihat "
            "nama lokasi, kelompoknya, serta sumber datanya."
        ),
    )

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
                    lok_raw = str(r.get(lok_c, "Titik Absen")).strip() if lok_c else "Titik Absen"
                    pts.append({
                        "Sumber": "Absensi",
                        "Lokasi": lok_raw if lok_raw and lok_raw.lower() != "nan" else "Titik Absen",
                        "Lat": float(lat),
                        "Lng": float(lng),
                    })

    if df_pekerjaan is not None and not df_pekerjaan.empty:
        lat_p = _find_col(df_pekerjaan, ["latitude gps", "lat", "latitude"])
        lng_p = _find_col(df_pekerjaan, ["longitude gps", "lng", "lon", "longitude"])
        lok_p = _find_col(df_pekerjaan, ["lokasi", "tipe lokasi", "area"])
        if lat_p and lng_p:
            for _, r in df_pekerjaan.iterrows():
                lat = pd.to_numeric(r.get(lat_p), errors="coerce")
                lng = pd.to_numeric(r.get(lng_p), errors="coerce")
                if pd.notna(lat) and pd.notna(lng):
                    lok_raw = str(r.get(lok_p, "Titik Pekerjaan")).strip() if lok_p else "Titik Pekerjaan"
                    pts.append({
                        "Sumber": "Laporan Pekerjaan",
                        "Lokasi": lok_raw if lok_raw and lok_raw.lower() != "nan" else "Titik Pekerjaan",
                        "Lat": float(lat),
                        "Lng": float(lng),
                    })

    if not pts:
        st.info("Belum ada titik koordinat GPS valid untuk ditampilkan di peta.")
        return

    df_pts = pd.DataFrame(pts)

    c1, c2, _ = st.columns([1.2, 1.2, 1.6])
    with c1:
        eps_m = st.slider(
            "Radius Eps (meter):",
            min_value=100,
            max_value=2000,
            value=500,
            step=50,
            key="dm_tab2_eps",
        )
    with c2:
        min_s = st.slider(
            "Minimal Titik (min_samples):",
            min_value=2,
            max_value=10,
            value=2,
            step=1,
            key="dm_tab2_min_s",
        )

    coords_rad = np.radians(df_pts[["Lat", "Lng"]].to_numpy())
    eps_rad = (eps_m / 1000.0) / 6371.0
    labels = DBSCAN(eps=eps_rad, min_samples=min_s, metric="haversine").fit_predict(coords_rad)
    df_pts["Cluster_ID"] = labels

    valid_clusters = sorted([int(c) for c in set(labels) if c != -1])
    cluster_name_map = {}
    used_names = set()
    for c_id in valid_clusters:
        sub_l = df_pts[df_pts["Cluster_ID"] == c_id]["Lokasi"].astype(str).str.lower()
        if sub_l.str.contains("workshop").any() and "Workshop" not in used_names:
            cluster_name_map[c_id] = "Workshop"
            used_names.add("Workshop")
        elif sub_l.str.contains("klien|client|site|proyek|project|lapangan").any() and "Area Klien" not in used_names:
            cluster_name_map[c_id] = "Area Klien"
            used_names.add("Area Klien")
        else:
            base_lbl = "Area Klien" if "Area Klien" not in used_names else f"Kelompok {len(used_names) + 1}"
            cluster_name_map[c_id] = base_lbl
            used_names.add(base_lbl)

    df_pts["Kelompok"] = [
        _map_cluster_label(int(r["Cluster_ID"]), r["Lokasi"], cluster_name_map)
        for _, r in df_pts.iterrows()
    ]
    st.session_state["df_dbscan_results"] = df_pts

    n_clusters = len(valid_clusters)
    n_noise = int((labels == -1).sum())
    n_grouped = int((labels != -1).sum())

    m1, m2, m3 = st.columns(3)
    with m1:
        render_stat_card("Titik Berkelompok", f"{n_grouped} Titik", f"Terbentuk <b>{n_clusters}</b> klaster aktif")
    with m2:
        render_stat_card("Noise", f"{n_noise} Titik", "Titik terpencil di luar radius")
    with m3:
        render_stat_card("Radius Eps", f"{eps_m} m", f"min_samples = <b>{min_s}</b>")

    palette_hex = ["#3B82F6", "#10B981", "#A855F7", "#F59E0B", "#06B6D4", "#EC4899"]
    group_order = list(dict.fromkeys(df_pts[df_pts["Cluster_ID"] != -1]["Kelompok"].tolist()))
    group_hex_map = {
        grp_name: palette_hex[idx % len(palette_hex)]
        for idx, grp_name in enumerate(group_order)
    }

    ringkasan_chips = []
    for grp_name, hex_c in group_hex_map.items():
        cnt = int((df_pts["Kelompok"] == grp_name).sum())
        ringkasan_chips.append(
            f'<span style="display:inline-flex;align-items:center;gap:6px;background:#111827;border:1px solid #26334D;'
            f'padding:5px 10px;border-radius:999px;font-size:12px;color:#F8FAFC !important;">'
            f'<span style="width:10px;height:10px;border-radius:50%;background:{hex_c};display:inline-block;"></span>'
            f'<b>{grp_name}</b> ({cnt} titik)</span>'
        )
    ringkasan_chips.append(
        f'<span style="display:inline-flex;align-items:center;gap:6px;background:#111827;border:1px solid #7F1D1D;'
        f'padding:5px 10px;border-radius:999px;font-size:12px;color:#FCA5A5 !important;">'
        f'<span style="width:10px;height:10px;border-radius:50%;background:#EF4444;display:inline-block;"></span>'
        f'<b>Noise</b> ({n_noise} titik)</span>'
    )
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 12px 0;">{"".join(ringkasan_chips)}</div>',
        unsafe_allow_html=True,
    )

    m = folium.Map(
        location=[float(df_pts["Lat"].median()), float(df_pts["Lng"].median())],
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    for c_id in valid_clusters:
        sub_c = df_pts[df_pts["Cluster_ID"] == c_id]
        grp_lbl = sub_c["Kelompok"].iloc[0]
        hex_c = group_hex_map.get(grp_lbl, "#3B82F6")
        c_lat = float(sub_c["Lat"].mean())
        c_lng = float(sub_c["Lng"].mean())
        folium.Circle(
            location=[c_lat, c_lng],
            radius=eps_m,
            color=hex_c,
            fill=True,
            fill_color=hex_c,
            fill_opacity=0.14,
            weight=2,
            tooltip=f"{grp_lbl} — Eps {eps_m} m ({len(sub_c)} titik)",
        ).add_to(m)

    for _, row in df_pts.iterrows():
        lat, lng = float(row["Lat"]), float(row["Lng"])
        c_id = int(row["Cluster_ID"])
        grp_lbl = str(row["Kelompok"])
        if c_id == -1:
            hex_color = "#EF4444"
            radius_px = 7
        else:
            hex_color = group_hex_map.get(grp_lbl, "#3B82F6")
            radius_px = 8

        popup_html = (
            f"<div style='font-family:sans-serif;font-size:12.5px;color:#0F172A;line-height:1.45;'>"
            f"<div style='font-weight:700;margin-bottom:3px;'>{row['Lokasi']}</div>"
            f"<div><b>Kelompok:</b> {grp_lbl}</div>"
            f"<div><b>Sumber Data:</b> {row['Sumber']}</div>"
            f"<div style='color:#475569;font-size:11px;margin-top:2px;'>{lat:.5f}, {lng:.5f}</div>"
            f"</div>"
        )
        folium.CircleMarker(
            location=[lat, lng],
            radius=radius_px,
            color="#FFFFFF",
            weight=1.5,
            fill=True,
            fill_color=hex_color,
            fill_opacity=0.92,
            popup=folium.Popup(popup_html, max_width=240),
            tooltip=f"{row['Lokasi']} • {grp_lbl}",
        ).add_to(m)

    if len(df_pts) >= 2:
        lats = df_pts["Lat"].tolist()
        lngs = df_pts["Lng"].tolist()
        if (min(lats), min(lngs)) != (max(lats), max(lngs)):
            m.fit_bounds([[min(lats), min(lngs)], [max(lats), max(lngs)]], padding=(35, 35))

    st_folium(m, use_container_width=True, height=460, returned_objects=[], key="dm_dbscan_map_clean")


def _render_tab_forecast(df_pekerjaan: pd.DataFrame):
    _newbie_note(
        judul="Apa yang Ditunjukkan di Time Series Forecasting?",
        penjelasan=(
            "Bagian ini merangkum pola jumlah laporan pekerjaan per jam (00:00–23:59) dan memprediksi jam sibuk "
            "menggunakan metode <b>Moving Average</b> atau <b>Exponential Smoothing</b>."
        ),
        cara_baca=(
            "Pilih metode prediksi (<b>Moving Average</b> atau <b>Exponential Smoothing</b>), lalu lihat kartu <b>Jam Paling Sibuk</b> "
            "dan puncak grafik untuk mengetahui jam dengan volume laporan tertinggi."
        ),
    )

    if df_pekerjaan is None or df_pekerjaan.empty:
        st.info("Belum ada data laporan pekerjaan untuk dianalisis.")
        return

    col_jam = _find_col(df_pekerjaan, ["waktu", "jam laporan", "jam"])
    if not col_jam:
        st.info("Kolom jam/waktu pada laporan pekerjaan tidak ditemukan.")
        return

    jam_series = pd.to_datetime(df_pekerjaan[col_jam].astype(str), errors="coerce").dt.hour.dropna().astype(int)
    if jam_series.empty:
        st.info("Tidak ada data jam yang valid pada laporan pekerjaan.")
        return

    c_met, c_par, _ = st.columns([1.3, 1.3, 1.4])
    with c_met:
        metode_pred = st.selectbox(
            "Metode Prediksi Jam Sibuk:",
            ["Moving Average", "Exponential Smoothing"],
            key="dm_tab3_method",
        )
    with c_par:
        if metode_pred == "Moving Average":
            win_ma = st.slider("Jendela Moving Average (jam):", min_value=2, max_value=6, value=3, step=1, key="dm_tab3_ma_win")
        else:
            alpha_es = st.slider("Faktor Smoothing (alpha):", min_value=0.1, max_value=0.9, value=0.4, step=0.1, key="dm_tab3_es_alpha")

    df_hr = pd.DataFrame({"Jam": range(24)})
    counts = jam_series.value_counts()
    df_hr["Jumlah Laporan"] = df_hr["Jam"].map(counts).fillna(0).astype(int)
    df_hr["Rentang Jam"] = df_hr["Jam"].apply(lambda h: f"{h:02d}:00 - {h:02d}:59")

    if metode_pred == "Moving Average":
        df_hr["Prediksi Jam Sibuk"] = (
            df_hr["Jumlah Laporan"].rolling(win_ma, min_periods=1, center=True).mean().round(1)
        )
    else:
        df_hr["Prediksi Jam Sibuk"] = (
            df_hr["Jumlah Laporan"].ewm(alpha=alpha_es, adjust=False).mean().round(1)
        )

    st.session_state["df_forecast_future"] = df_hr

    with st.expander("Penjelasan Singkat: Moving Average vs Exponential Smoothing", expanded=True):
        st.markdown(
            """
            * **Moving Average (Rata-Rata Bergerak)**: Menghitung rata-rata jumlah laporan dalam rentang beberapa jam berdekatan (misalnya jendela 3 jam) agar fluktuasi naik-turun sesaat terlihat lebih halus. Cocok untuk melihat **rata-rata tingkat kesibukan** di sekitar jam tertentu secara merata.
            * **Exponential Smoothing (Pemulusan Eksponensial)**: Memberi bobot lebih besar pada data jam yang lebih baru/berurutan dan bobot yang mengecil secara eksponensial ke data sebelumnya, dikendalikan oleh parameter **alpha** ($0.1	ext{–}0.9$). Semakin besar **alpha**, semakin cepat prediksi merespons perubahan jumlah laporan; semakin kecil **alpha**, garis prediksi semakin halus.
            """
        )

    peak_actual = df_hr.sort_values("Jumlah Laporan", ascending=False).iloc[0]
    peak_pred = df_hr.sort_values("Prediksi Jam Sibuk", ascending=False).iloc[0]

    m1, m2, m3 = st.columns(3)
    with m1:
        render_stat_card("Total Laporan Kerja", f"{len(jam_series):,}", "Catatan berwaktu valid")
    with m2:
        render_stat_card("Jam Paling Ramai (Aktual)", peak_actual["Rentang Jam"], f"Tertinggi: <b>{int(peak_actual['Jumlah Laporan'])}</b> laporan")
    with m3:
        render_stat_card("Prediksi Jam Tersibuk", peak_pred["Rentang Jam"], f"Skor ({metode_pred}): <b>{peak_pred['Prediksi Jam Sibuk']:.1f}</b>")

    fig = px.line(
        df_hr,
        x="Rentang Jam",
        y=["Jumlah Laporan", "Prediksi Jam Sibuk"],
        markers=True,
        title=f"Pola Laporan per Jam & Prediksi Jam Sibuk ({metode_pred})",
    )
    fig.update_layout(
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(color="#F8FAFC"),
        height=350,
        xaxis=dict(tickangle=-45, title="Jam"),
        yaxis=dict(title="Jumlah Laporan / Skor Prediksi"),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df_hr[["Rentang Jam", "Jumlah Laporan", "Prediksi Jam Sibuk"]], use_container_width=True, hide_index=True)


def render():
    inject_card_css()

    st.title("Data Modeling")
    st.caption("Tiga metode modeling dalam satu halaman: Speed Anomaly Detection, Spatial Clustering DBSCAN, dan Time Series Forecasting.")
    render_page_guide("stage6")

    df_abs, df_pek, err = _get_clean_datasets()
    if err:
        st.warning(err)
        return

    tab1, tab2, tab3 = st.tabs([
        "1. Speed Anomaly Detection",
        "2. Spatial Clustering DBSCAN",
        "3. Time Series Forecasting",
    ])

    with tab1:
        _render_tab_anomaly(df_abs, df_pek)

    with tab2:
        _render_tab_dbscan(df_abs, df_pek)

    with tab3:
        _render_tab_forecast(df_pek)