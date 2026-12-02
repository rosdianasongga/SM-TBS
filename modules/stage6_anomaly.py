import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils import load_data, calculate_haversine, render_page_guide, inject_card_css, render_stat_card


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


def _compute_all_transitions(df_absensi: pd.DataFrame, df_pekerjaan: pd.DataFrame) -> pd.DataFrame:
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
    df_ev["Aktivitas Awal"] = df_ev.groupby("NIP")["Jenis Log"].shift(1)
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
        0.0
    )

    df_trans["Jarak (km)"] = df_trans["Jarak (km)"].round(2)
    df_trans["Selisih Menit"] = df_trans["Selisih Menit"].round(0).astype(int)
    df_trans["Kecepatan (km/jam)"] = df_trans["Kecepatan (km/jam)"].round(1)

    df_trans = df_trans.rename(columns={
        "Waktu": "Waktu Tujuan",
        "Jenis Log": "Aktivitas Tujuan",
        "Nama Lokasi": "Lokasi Tujuan",
    })

    return df_trans.sort_values(["Kecepatan (km/jam)", "Tanggal"], ascending=[False, False]).reset_index(drop=True)


def render():
    inject_card_css()

    st.title("Tahap 6. Speed Anomaly Detection")
    st.caption("Audit Kewajaran Kecepatan Perpindahan Lokasi Antar-Titik GPS (Jarak Lurus ÷ Selisih Waktu)")
    render_page_guide("stage6")

    if "df_absensi_clean" in st.session_state and "df_pekerjaan_clean" in st.session_state:
        df_absensi = st.session_state["df_absensi_clean"].copy()
        df_pekerjaan = st.session_state["df_pekerjaan_clean"].copy()
    else:
        df_absensi, df_pekerjaan, err = load_data()
        if err:
            st.error(f"Gagal memuat sumber data: {err}")
            return

    df_trans = _compute_all_transitions(df_absensi, df_pekerjaan)
    if df_trans.empty:
        st.warning("Belum ditemukan pasangan catatan waktu dalam hari yang sama untuk dihitung kecepatannya.")
        return

    st.markdown("""
        <div style="
            background-color: #111827;
            border: 1px solid #26334D;
            border-left: 5px solid #38BDF8;
            padding: 14px 18px;
            border-radius: 8px;
            margin-bottom: 16px;
        ">
            <div style="font-size: 13.5px; font-weight: 700; color: #38BDF8 !important; margin-bottom: 4px;">
                Prinsip Kerja Audit Kecepatan Perpindahan Antar-Titik GPS
            </div>
            <div style="font-size: 13px; color: #E2E8F0 !important; line-height: 1.55;">
                Kecepatan dihitung dari <b style="color:#FFFFFF !important;">jarak lurus GPS (Haversine)</b> dibagi
                <b style="color:#FFFFFF !important;">selisih jam catatan</b> berurutan dalam hari yang sama (bukan dari speedometer kendaraan).
                Jika melebihi batas wajar (<b style="color:#FCD34D !important;">&gt; 120 km/jam</b>), baris ditandai sebagai
                <b style="color:#FCD34D !important;">Anomali</b> untuk ditinjau.
            </div>
        </div>
    """, unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns([1.1, 1, 1, 1])
    with f1:
        batas_kecepatan = st.slider("Batas Wajar Kecepatan (km/jam):", min_value=10, max_value=200, value=120, step=5)
    with f2:
        role_list = ["Semua Role"] + sorted(df_trans["Jabatan"].dropna().unique().tolist())
        sel_role = st.selectbox("Filter Role:", role_list)
    with f3:
        df_sub = df_trans if sel_role == "Semua Role" else df_trans[df_trans["Jabatan"] == sel_role]
        emp_list = ["Semua Karyawan"] + sorted(df_sub["Nama"].dropna().unique().tolist())
        sel_emp = st.selectbox("Filter Nama Karyawan:", emp_list)
    with f4:
        kategori_view = st.selectbox("Kategori Tampilan:", ["Semua Perpindahan", "Hanya Anomali", "Hanya Normal"])

    df_trans["Status Audit"] = np.where(
        df_trans["Kecepatan (km/jam)"] > batas_kecepatan,
        f"Anomali (> {batas_kecepatan} km/jam)",
        "Normal"
    )
    st.session_state["df_anomaly_results"] = df_trans

    df_filtered = df_trans.copy()
    if sel_role != "Semua Role":
        df_filtered = df_filtered[df_filtered["Jabatan"] == sel_role]
    if sel_emp != "Semua Karyawan":
        df_filtered = df_filtered[df_filtered["Nama"] == sel_emp]

    df_anom_only = df_filtered[df_filtered["Kecepatan (km/jam)"] > batas_kecepatan]
    df_norm_only = df_filtered[df_filtered["Kecepatan (km/jam)"] <= batas_kecepatan]

    if kategori_view == "Hanya Anomali":
        df_display = df_anom_only
    elif kategori_view == "Hanya Normal":
        df_display = df_norm_only
    else:
        df_display = df_filtered

    total_log = len(df_filtered)
    total_anom = len(df_anom_only)
    pct_anom = (total_anom / total_log * 100.0) if total_log > 0 else 0.0

    if not df_filtered.empty:
        top_row = df_filtered.iloc[0]
        max_spd = float(top_row["Kecepatan (km/jam)"])
        top_person = f"{top_row['Nama']} ({top_row['Jabatan']})"
    else:
        max_spd = 0.0
        top_person = "-"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card(
            title="Total Transisi Aktivitas",
            value=f"{total_log:,} Log",
            desc="Pasangan perpindahan lokasi berurutan dalam hari yang sama."
        )
    with c2:
        badge_a = (
            f'<span class="badge-warn">{total_anom} Perlu Audit</span>'
            if total_anom > 0 else '<span class="badge-ok">Semua Wajar</span>'
        )
        render_stat_card(
            title=f"Terdeteksi Anomali (> {batas_kecepatan} km/j)",
            value=f"{total_anom} Kasus",
            desc=f"Proporsi <b>{pct_anom:.1f}%</b> dari total transisi. {badge_a}"
        )
    with c3:
        render_stat_card(
            title="Kecepatan Tertinggi Tercatat",
            value=f"{max_spd:,.1f} km/jam",
            desc=f"Tercatat pada: <b>{top_person}</b>."
        )
    with c4:
        avg_norm = float(df_norm_only["Kecepatan (km/jam)"].mean()) if not df_norm_only.empty else 0.0
        render_stat_card(
            title="Rata-Rata Kecepatan Normal",
            value=f"{avg_norm:.1f} km/jam",
            desc="Kecepatan rata-rata perpindahan antar-titik di bawah batas wajar."
        )

    st.markdown("---")

    tab_audit, tab_semua, tab_visual = st.tabs([
        f"1. Daftar Kasus Anomali ({total_anom} Kasus)",
        f"2. Seluruh Riwayat Perpindahan ({total_log} Log)",
        "3. Visualisasi Audit Kecepatan"
    ])

    cols_audit = [
        "Tanggal", "NIP", "Nama", "Jabatan",
        "Waktu Awal", "Lokasi Awal",
        "Waktu Tujuan", "Lokasi Tujuan",
        "Jarak (km)", "Selisih Menit", "Kecepatan (km/jam)", "Status Audit"
    ]

    with tab_audit:
        st.subheader("Daftar Kasus Terindikasi Anomali Kecepatan")
        st.caption("Transisi lokasi yang melebihi batas wajar yang dipilih.")

        if df_anom_only.empty:
            st.info(f"Tidak ditemukan perpindahan lokasi yang melebihi {batas_kecepatan} km/jam pada filter yang dipilih.")
        else:
            st.dataframe(df_anom_only[cols_audit], use_container_width=True, height=380, hide_index=True)

    with tab_semua:
        st.subheader("Seluruh Riwayat Perpindahan Lokasi Karyawan")
        st.caption("Menampilkan seluruh log perpindahan baik yang berstatus Normal maupun Anomali sesuai filter aktif.")
        st.dataframe(df_display[cols_audit], use_container_width=True, height=400, hide_index=True)

    with tab_visual:
        st.subheader("Grafik Sebaran Kecepatan & Pelaku Anomali")

        v1, v2 = st.columns(2)

        with v1:
            if not df_anom_only.empty:
                anom_per_emp = (
                    df_anom_only.groupby(["Nama", "Jabatan"], as_index=False)
                    .agg(Jumlah_Kasus=("Kecepatan (km/jam)", "count"), Kecepatan_Maks=("Kecepatan (km/jam)", "max"))
                    .sort_values("Jumlah_Kasus", ascending=True)
                )
                fig_emp = px.bar(
                    anom_per_emp,
                    x="Jumlah_Kasus",
                    y="Nama",
                    color="Jabatan",
                    orientation="h",
                    text="Jumlah_Kasus",
                    title="Jumlah Kasus Anomali per Karyawan",
                    color_discrete_map={
                        "Teknisi": "#F59E0B",
                        "Manager Teknisi": "#EF4444",
                        "Admin": "#38BDF8"
                    }
                )
                fig_emp.update_traces(textposition="outside")
                fig_emp.update_layout(
                    paper_bgcolor="#111827",
                    plot_bgcolor="#111827",
                    font=dict(color="#F8FAFC"),
                    height=380,
                    margin=dict(l=20, r=35, t=60, b=25),
                    xaxis=dict(gridcolor="#1E293B", title="Jumlah Kasus Anomali"),
                    yaxis=dict(gridcolor="#1E293B", title="")
                )
                st.plotly_chart(fig_emp, use_container_width=True)
            else:
                st.info("Belum ada kasus anomali pada filter aktif untuk ditampilkan dalam grafik.")

        with v2:
            fig_scat = px.scatter(
                df_filtered,
                x="Jarak (km)",
                y="Kecepatan (km/jam)",
                color="Status Audit",
                hover_data=["Tanggal", "Nama", "Jabatan", "Lokasi Awal", "Lokasi Tujuan", "Selisih Menit"],
                title="Peta Sebaran Jarak Tempuh vs Kecepatan Perpindahan",
                color_discrete_map={
                    f"Anomali (> {batas_kecepatan} km/jam)": "#F59E0B",
                    "Normal": "#38BDF8"
                }
            )
            fig_scat.add_hline(
                y=batas_kecepatan,
                line_dash="dash",
                line_color="#EF4444",
                annotation_text=f"Batas Wajar ({batas_kecepatan} km/jam)",
                annotation_font_color="#FCA5A5"
            )
            fig_scat.update_layout(
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                font=dict(color="#F8FAFC"),
                height=380,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=60, b=25),
                xaxis=dict(gridcolor="#1E293B", title="Jarak Haversine (km)"),
                yaxis=dict(gridcolor="#1E293B", title="Kecepatan (km/jam)")
            )
            st.plotly_chart(fig_scat, use_container_width=True)