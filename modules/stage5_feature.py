import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
from utils import load_data, calculate_haversine, render_page_guide, inject_card_css, render_stat_card


WILAYAH_REFERENSI = [
    ("Harapan Baru", -0.5580, 117.1100),
    ("Samarinda Kota", -0.5021, 117.1536),
    ("Sungai Pinang", -0.4680, 117.1750),
    ("Samarinda Ulu", -0.4820, 117.1250),
    ("Sungai Kunjang", -0.5200, 117.1050),
    ("Palaran", -0.5662, 117.1815),
    ("Sambutan", -0.5150, 117.1950),
    ("Samarinda Seberang", -0.5250, 117.1350),
    ("Loa Janan", -0.5850, 117.0850),
    ("Tenggarong", -0.4400, 116.9800),
    ("Sangasanga", -0.6745, 117.2510),
    ("Muara Badak", -0.3120, 117.4350),
    ("Balikpapan Utara", -1.1580, 116.8850),
    ("Balikpapan Kota", -1.2500, 116.8500),
]

LOKASI_PRESET = {
    "Workshop Samarinda": (-0.502100, 117.153600),
    "Harapan Baru": (-0.558000, 117.110000),
    "Sungai Pinang": (-0.468000, 117.175000),
    "Palaran": (-0.566200, 117.181500),
    "Tenggarong": (-0.440000, 116.980000),
    "Sangasanga": (-0.674500, 117.251000),
    "Muara Badak": (-0.312000, 117.435000),
    "Balikpapan Utara": (-1.158000, 116.885000),
}

NAMA_BULAN_ID = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember"
}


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


def _nama_wilayah_dari_gps(lat: float, lng: float, raw_label: str = "") -> str:
    clean_lbl = str(raw_label).strip()
    generic_labels = {
        "nan", "none", "-", "lokasi absen", "titik absen masuk",
        "titik absen pulang", "area klien", "lokasi klien", "area workshop", "workshop"
    }

    best_name = "Samarinda"
    best_dist = 999999.0
    for nama_area, r_lat, r_lng in WILAYAH_REFERENSI:
        d = float(calculate_haversine(lat, lng, r_lat, r_lng))
        if d < best_dist:
            best_dist = d
            best_name = nama_area

    if not clean_lbl or clean_lbl.lower() in generic_labels:
        return best_name

    return clean_lbl


def _format_durasi(total_jam: float) -> str:
    total_menit = int(round(total_jam * 60))
    jam = total_menit // 60
    menit = total_menit % 60
    if jam > 0 and menit > 0:
        return f"{jam} jam {menit} menit"
    if jam > 0:
        return f"{jam} jam"
    return f"{menit} menit"


def _format_rute_singkat(asal: str, tujuan: str, jarak_km: float = 0.0) -> str:
    if asal == tujuan and jarak_km < 1.0:
        return f"{asal} (Titik Sama)"
    if asal == tujuan:
        return f"{asal} (Area Sama)"
    return f"{asal} -> {tujuan}"


def _build_timeline_events(df_absensi: pd.DataFrame, df_pekerjaan: pd.DataFrame) -> pd.DataFrame:
    events = []

    if df_absensi is not None and not df_absensi.empty:
        col_nip = _find_col(df_absensi, ["nip"])
        col_nama = _find_col(df_absensi, ["nama"])
        col_tgl = _find_col(df_absensi, ["tanggal"])
        col_jam_m = _find_col(df_absensi, ["jam masuk", "waktu masuk", "jam"])
        col_lat_m = _find_col(df_absensi, ["lat masuk", "latitude", "lat"])
        col_lng_m = _find_col(df_absensi, ["lng masuk", "longitude", "lon", "lng"])
        col_lok_m = _find_col(df_absensi, ["lokasi masuk", "lokasi", "area", "site"])

        col_jam_k = _find_col(df_absensi, ["jam keluar", "waktu keluar"])
        col_lat_k = _find_col(df_absensi, ["lat keluar"])
        col_lng_k = _find_col(df_absensi, ["lng keluar"])
        col_lok_k = _find_col(df_absensi, ["lokasi keluar"])

        if all([col_nip, col_nama, col_tgl, col_jam_m, col_lat_m, col_lng_m]):
            for _, r in df_absensi.iterrows():
                nip = str(r.get(col_nip, "")).strip()
                nama = str(r.get(col_nama, "")).strip()
                tgl_dt = pd.to_datetime(r.get(col_tgl), errors="coerce")
                if not nip or pd.isna(tgl_dt):
                    continue
                tgl_str = tgl_dt.strftime("%Y-%m-%d")

                lat_m = pd.to_numeric(r.get(col_lat_m), errors="coerce")
                lng_m = pd.to_numeric(r.get(col_lng_m), errors="coerce")
                ts_m = pd.to_datetime(f"{tgl_str} {str(r.get(col_jam_m, '')).strip()}", errors="coerce")
                if pd.notna(ts_m) and pd.notna(lat_m) and pd.notna(lng_m):
                    lbl_m = str(r.get(col_lok_m, "")) if col_lok_m else ""
                    events.append({
                        "NIP": nip,
                        "Nama": nama,
                        "Tanggal_str": tgl_str,
                        "Timestamp": ts_m,
                        "Jenis_Aktivitas": "Absen Datang",
                        "Order_Prioritas": 1,
                        "Lokasi": _nama_wilayah_dari_gps(float(lat_m), float(lng_m), lbl_m),
                        "Lat": float(lat_m),
                        "Lng": float(lng_m),
                        "Keterangan": "Absen masuk kerja"
                    })

                if col_jam_k and col_lat_k and col_lng_k:
                    lat_k = pd.to_numeric(r.get(col_lat_k), errors="coerce")
                    lng_k = pd.to_numeric(r.get(col_lng_k), errors="coerce")
                    ts_k = pd.to_datetime(f"{tgl_str} {str(r.get(col_jam_k, '')).strip()}", errors="coerce")
                    if pd.notna(ts_k) and pd.notna(lat_k) and pd.notna(lng_k):
                        lbl_k = str(r.get(col_lok_k, "")) if col_lok_k else ""
                        events.append({
                            "NIP": nip,
                            "Nama": nama,
                            "Tanggal_str": tgl_str,
                            "Timestamp": ts_k,
                            "Jenis_Aktivitas": "Absen Pulang",
                            "Order_Prioritas": 3,
                            "Lokasi": _nama_wilayah_dari_gps(float(lat_k), float(lng_k), lbl_k),
                            "Lat": float(lat_k),
                            "Lng": float(lng_k),
                            "Keterangan": "Absen selesai kerja"
                        })

    if df_pekerjaan is not None and not df_pekerjaan.empty:
        p_nip = _find_col(df_pekerjaan, ["nip"])
        p_nama = _find_col(df_pekerjaan, ["nama"])
        p_tgl = _find_col(df_pekerjaan, ["tanggal laporan", "tanggal"])
        p_jam = _find_col(df_pekerjaan, ["waktu", "jam laporan", "jam"])
        p_lat = _find_col(df_pekerjaan, ["latitude gps", "lat", "latitude"])
        p_lng = _find_col(df_pekerjaan, ["longitude gps", "lng", "lon", "longitude"])
        p_lok = _find_col(df_pekerjaan, ["lokasi", "tipe lokasi", "area", "site"])
        p_akt = _find_col(df_pekerjaan, ["aktivitas", "pekerjaan", "deskripsi", "kegiatan"])

        if all([p_nip, p_tgl, p_jam, p_lat, p_lng]):
            nip_to_name = {ev["NIP"]: ev["Nama"] for ev in events} if events else {}

            for _, r in df_pekerjaan.iterrows():
                nip = str(r.get(p_nip, "")).strip()
                tgl_dt = pd.to_datetime(r.get(p_tgl), errors="coerce")
                if not nip or pd.isna(tgl_dt):
                    continue
                tgl_str = tgl_dt.strftime("%Y-%m-%d")

                lat_p = pd.to_numeric(r.get(p_lat), errors="coerce")
                lng_p = pd.to_numeric(r.get(p_lng), errors="coerce")
                ts_p = pd.to_datetime(f"{tgl_str} {str(r.get(p_jam, '')).strip()}", errors="coerce")
                if pd.notna(ts_p) and pd.notna(lat_p) and pd.notna(lng_p):
                    nama = str(r.get(p_nama, "")).strip() if p_nama else nip_to_name.get(nip, nip)
                    if not nama or nama.lower() == "nan":
                        nama = nip_to_name.get(nip, nip)
                    lbl_p = str(r.get(p_lok, "")) if p_lok else ""
                    akt_txt = str(r.get(p_akt, "Laporan Pekerjaan")).strip() if p_akt else "Laporan Pekerjaan"
                    events.append({
                        "NIP": nip,
                        "Nama": nama,
                        "Tanggal_str": tgl_str,
                        "Timestamp": ts_p,
                        "Jenis_Aktivitas": "Laporan Pekerjaan",
                        "Order_Prioritas": 2,
                        "Lokasi": _nama_wilayah_dari_gps(float(lat_p), float(lng_p), lbl_p),
                        "Lat": float(lat_p),
                        "Lng": float(lng_p),
                        "Keterangan": akt_txt if akt_txt.lower() != "nan" else "Laporan Pekerjaan"
                    })

    if not events:
        return pd.DataFrame()

    df_ev = pd.DataFrame(events)
    df_ev = (
        df_ev.sort_values(["NIP", "Tanggal_str", "Timestamp", "Order_Prioritas"])
        .drop_duplicates(subset=["NIP", "Tanggal_str", "Timestamp", "Jenis_Aktivitas"])
        .reset_index(drop=True)
    )
    return df_ev


def _compute_features(df_absensi: pd.DataFrame, df_pekerjaan: pd.DataFrame = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_ev = _build_timeline_events(df_absensi, df_pekerjaan)
    if df_ev.empty:
        return pd.DataFrame(), pd.DataFrame()

    df_ev["Prev_Timestamp"] = df_ev.groupby(["NIP", "Tanggal_str"])["Timestamp"].shift(1)
    df_ev["Prev_Lat"] = df_ev.groupby(["NIP", "Tanggal_str"])["Lat"].shift(1)
    df_ev["Prev_Lng"] = df_ev.groupby(["NIP", "Tanggal_str"])["Lng"].shift(1)
    df_ev["Lokasi_Awal"] = df_ev.groupby(["NIP", "Tanggal_str"])["Lokasi"].shift(1)
    df_ev["Jenis_Awal"] = df_ev.groupby(["NIP", "Tanggal_str"])["Jenis_Aktivitas"].shift(1)

    df_ev["Lokasi_Tujuan"] = df_ev["Lokasi"]
    df_ev["Jenis_Tujuan"] = df_ev["Jenis_Aktivitas"]
    df_ev["Lat_num"] = df_ev["Lat"]
    df_ev["Lng_num"] = df_ev["Lng"]

    df_moves = df_ev.dropna(subset=["Prev_Timestamp", "Prev_Lat", "Prev_Lng"]).copy()
    if df_moves.empty:
        return pd.DataFrame(), df_ev

    df_moves["Selisih_Jam"] = (df_moves["Timestamp"] - df_moves["Prev_Timestamp"]).dt.total_seconds() / 3600.0
    df_moves = df_moves[df_moves["Selisih_Jam"] > 0].copy()

    df_moves["Jarak_km"] = calculate_haversine(
        df_moves["Prev_Lat"].values,
        df_moves["Prev_Lng"].values,
        df_moves["Lat_num"].values,
        df_moves["Lng_num"].values,
    )
    df_moves["Kecepatan_kmh"] = df_moves["Jarak_km"] / df_moves["Selisih_Jam"]
    df_moves["anomaly_flag"] = (df_moves["Kecepatan_kmh"] > 120.0).astype(int)
    df_moves["jarak_jauh_flag"] = (df_moves["Jarak_km"] > 30.0).astype(int)
    df_moves["Tahap_Perpindahan"] = df_moves["Jenis_Awal"] + " -> " + df_moves["Jenis_Tujuan"]
    df_moves["Bulan_Sort"] = df_moves["Timestamp"].dt.to_period("M")
    df_moves["Bulan_Label"] = df_moves["Timestamp"].apply(
        lambda ts: f"{NAMA_BULAN_ID.get(ts.month, ts.strftime('%b'))} {ts.year}"
    )

    return df_moves.sort_values(["Timestamp", "NIP"]).reset_index(drop=True), df_ev


def _render_daily_journey_map(df_day_events: pd.DataFrame, active_ts_start, active_ts_end, is_anom: bool, map_key: str):
    m = folium.Map(
        location=[float(df_day_events["Lat"].median()), float(df_day_events["Lng"].median())],
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True
    )

    coords_all = []
    for _, ev in df_day_events.iterrows():
        lat, lng = float(ev["Lat"]), float(ev["Lng"])
        coords_all.append([lat, lng])
        jenis = ev["Jenis_Aktivitas"]
        if jenis == "Absen Datang":
            m_color, m_icon = "blue", "play"
        elif jenis == "Laporan Pekerjaan":
            m_color, m_icon = "orange", "wrench"
        else:
            m_color, m_icon = "green", "flag"

        popup_txt = (
            f"<div style='font-family:sans-serif;font-size:12px;color:#0F172A;'>"
            f"<b>{jenis}</b> ({ev['Timestamp'].strftime('%H:%M')})<br>"
            f"Lokasi: {ev['Lokasi']}</div>"
        )
        folium.Marker(
            [lat, lng],
            popup=folium.Popup(popup_txt, max_width=220),
            tooltip=f"{jenis}: {ev['Lokasi']}",
            icon=folium.Icon(color=m_color, icon=m_icon, prefix="fa")
        ).add_to(m)

    if len(coords_all) >= 2:
        folium.PolyLine(locations=coords_all, color="#64748B", weight=2.5, opacity=0.55).add_to(m)

    seg_events = df_day_events[df_day_events["Timestamp"].isin([active_ts_start, active_ts_end])]
    if len(seg_events) >= 2:
        seg_coords = [[float(r["Lat"]), float(r["Lng"])] for _, r in seg_events.iterrows()]
        folium.PolyLine(
            locations=seg_coords,
            color="#EF4444" if is_anom else "#10B981",
            weight=4.5,
            dash_array="6"
        ).add_to(m)

    if len(coords_all) >= 2:
        lats = [c[0] for c in coords_all]
        lngs = [c[1] for c in coords_all]
        if (min(lats), min(lngs)) != (max(lats), max(lngs)):
            m.fit_bounds([[min(lats), min(lngs)], [max(lats), max(lngs)]], padding=(45, 45))

    st_folium(m, use_container_width=True, height=310, returned_objects=[], key=map_key)


def render():
    inject_card_css()

    st.title("Tahap 5. Feature Engineering")
    st.caption(
        "Menghitung jarak lurus GPS (Haversine), selisih waktu catatan, dan kecepatan rata-rata perpindahan antar-titik "
        "(bukan dari kendaraan/speedometer) untuk deteksi anomali (UAT-1.4 & UAT-2.7)."
    )
    render_page_guide("stage5")

    if "df_absensi_clean" in st.session_state and "df_pekerjaan_clean" in st.session_state:
        df_absensi = st.session_state["df_absensi_clean"].copy()
        df_pekerjaan = st.session_state["df_pekerjaan_clean"].copy()
    else:
        df_absensi, df_pekerjaan, err = load_data()
        if err:
            st.warning(err)
            return

    df_features, df_timeline = _compute_features(df_absensi, df_pekerjaan)
    st.session_state["df_features"] = df_features

    total_segmen = len(df_features) if isinstance(df_features, pd.DataFrame) else 0
    avg_jarak = float(df_features["Jarak_km"].mean()) if total_segmen > 0 else 0.0
    max_speed = float(df_features["Kecepatan_kmh"].max()) if total_segmen > 0 else 0.0
    anom_count = int(df_features["anomaly_flag"].sum()) if total_segmen > 0 else 0

    st.subheader("1. Ringkasan Fitur")
    st.caption("Kecepatan (km/jam) dihitung dari Jarak Lurus GPS (km) ÷ Selisih Waktu Catatan (jam), sebagai patokan kewajaran perpindahan.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("Total Segmen", f"{total_segmen:,}", "Urutan: Datang -> Laporan -> Pulang")
    with c2:
        render_stat_card("Rata-Rata Jarak", f"{avg_jarak:.2f} km", "Jarak lurus Haversine per segmen")
    with c3:
        render_stat_card("Kecepatan Maksimum", f"{max_speed:.1f} km/jam", "Kecepatan rata-rata antar-titik tertinggi")
    with c4:
        render_stat_card("Anomali Kecepatan", f"{anom_count}", "Melebihi batas <b>120 km/jam</b>")

    st.markdown("---")

    st.subheader("2. Cek Data & Perhitungan Manual")

    tab_data, tab_sim = st.tabs([
        "Data Karyawan & Hitungan Manual (UAT-1.4)",
        "Simulasi Rute (UAT-2.7)"
    ])

    with tab_data:
        if df_features.empty:
            st.info("Belum ada segmen aktivitas pada dataset aktif.")
        else:
            fc1, fc2, fc3, fc4 = st.columns(4)
            df_filtered = df_features.copy()

            with fc1:
                bulan_unik = (
                    df_features[["Bulan_Sort", "Bulan_Label"]]
                    .drop_duplicates()
                    .sort_values("Bulan_Sort")["Bulan_Label"]
                    .tolist()
                )
                pilih_bulan = st.selectbox("Bulan:", ["Semua Bulan"] + bulan_unik, key="fe_filter_bulan")
                if pilih_bulan != "Semua Bulan":
                    df_filtered = df_filtered[df_filtered["Bulan_Label"] == pilih_bulan]

            with fc2:
                semua_daerah = sorted(
                    set(df_filtered["Lokasi_Awal"].dropna().unique()).union(
                        set(df_filtered["Lokasi_Tujuan"].dropna().unique())
                    )
                )
                pilih_daerah = st.selectbox("Daerah / Lokasi:", ["Semua Daerah"] + semua_daerah, key="fe_filter_daerah")
                if pilih_daerah != "Semua Daerah":
                    df_filtered = df_filtered[
                        (df_filtered["Lokasi_Awal"] == pilih_daerah) |
                        (df_filtered["Lokasi_Tujuan"] == pilih_daerah)
                    ]

            with fc3:
                karyawan_unik = sorted(df_filtered["Nama"].dropna().unique().tolist())
                pilih_nama = st.selectbox("Karyawan:", ["Semua Karyawan"] + karyawan_unik, key="fe_filter_nama")
                if pilih_nama != "Semua Karyawan":
                    df_filtered = df_filtered[df_filtered["Nama"] == pilih_nama]

            with fc4:
                filter_status = st.selectbox(
                    "Kondisi:",
                    [
                        "Semua Kondisi",
                        "Normal (<= 120 km/jam)",
                        "Anomali (> 120 km/jam)",
                        "Jarak Jauh (> 30 km)"
                    ],
                    key="fe_filter_status"
                )
                if "Anomali" in filter_status:
                    df_filtered = df_filtered[df_filtered["anomaly_flag"] == 1]
                elif "Jarak Jauh" in filter_status:
                    df_filtered = df_filtered[df_filtered["jarak_jauh_flag"] == 1]
                elif "Normal" in filter_status:
                    df_filtered = df_filtered[df_filtered["anomaly_flag"] == 0]

            jml_normal = int((df_filtered["anomaly_flag"] == 0).sum()) if not df_filtered.empty else 0
            jml_anomali = int((df_filtered["anomaly_flag"] == 1).sum()) if not df_filtered.empty else 0

            aktif_badge = ""
            if "Anomali" in filter_status:
                aktif_badge = (
                    '<span style="margin-left:auto; padding:2px 10px; border-radius:999px; '
                    'background:rgba(239,68,68,0.2); border:1px solid #EF4444; color:#FCA5A5 !important; font-weight:700;">'
                    'Aktif: MERAH (Anomali)</span>'
                )
            elif "Normal" in filter_status:
                aktif_badge = (
                    '<span style="margin-left:auto; padding:2px 10px; border-radius:999px; '
                    'background:rgba(16,185,129,0.2); border:1px solid #10B981; color:#6EE7B7 !important; font-weight:700;">'
                    'Aktif: HIJAU (Normal)</span>'
                )

            st.markdown(
                f'<div style="display:flex; flex-wrap:wrap; align-items:center; gap:12px; '
                f'background:#0F172A; border:1px solid #1E293B; padding:8px 14px; border-radius:8px; margin:4px 0 14px 0; font-size:12.5px;">'
                f'<span style="display:inline-flex; align-items:center; gap:6px; color:#6EE7B7 !important; font-weight:600;">'
                f'<span style="width:9px; height:9px; border-radius:50%; background:#10B981; display:inline-block;"></span>'
                f'Normal (&le; 120 km/jam): <b>{jml_normal}</b></span>'
                f'<span style="color:#334155 !important;">|</span>'
                f'<span style="display:inline-flex; align-items:center; gap:6px; color:#FCA5A5 !important; font-weight:600;">'
                f'<span style="width:9px; height:9px; border-radius:50%; background:#EF4444; display:inline-block;"></span>'
                f'Anomali (&gt; 120 km/jam): <b>{jml_anomali}</b></span>'
                f'{aktif_badge}'
                f'</div>',
                unsafe_allow_html=True
            )

            if df_filtered.empty:
                st.info("Tidak ada data yang cocok dengan filter tersebut.")
            else:
                df_filtered = df_filtered.reset_index(drop=True)

                pilihan = [
                    f"{r['Timestamp'].strftime('%d %b %Y')} | {r['Nama']} | "
                    f"{r['Prev_Timestamp'].strftime('%H:%M')}-{r['Timestamp'].strftime('%H:%M')} | "
                    f"{_format_rute_singkat(r['Lokasi_Awal'], r['Lokasi_Tujuan'], float(r['Jarak_km']))} "
                    f"({'ANOMALI' if r['anomaly_flag'] == 1 else 'NORMAL'})"
                    for _, r in df_filtered.iterrows()
                ]

                selected = st.selectbox(
                    f"Pilih Segmen ({len(pilihan)} data):",
                    options=pilihan,
                    index=0,
                    key="fe_manual_check_selector"
                )

                sel_idx = pilihan.index(selected)
                row = df_filtered.iloc[sel_idx]
                is_anom_row = bool(row["anomaly_flag"] == 1)
                is_far_row = bool(row["jarak_jauh_flag"] == 1)
                durasi_teks = _format_durasi(float(row["Selisih_Jam"]))
                sys_jarak = round(float(row["Jarak_km"]), 2)
                sys_speed = round(float(row["Kecepatan_kmh"]), 2)
                rute_ringkas = _format_rute_singkat(row["Lokasi_Awal"], row["Lokasi_Tujuan"], float(row["Jarak_km"]))

                day_events = df_timeline[
                    (df_timeline["NIP"] == row["NIP"]) &
                    (df_timeline["Tanggal_str"] == row["Tanggal_str"])
                ].sort_values(["Timestamp", "Order_Prioritas"]).reset_index(drop=True)

                st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

                m1, m2, m3 = st.columns(3)
                with m1:
                    render_stat_card(
                        "Tahap & Jam",
                        f"{row['Prev_Timestamp'].strftime('%H:%M')} -> {row['Timestamp'].strftime('%H:%M')}",
                        f"{row['Tahap_Perpindahan']} (<b>{durasi_teks}</b>)"
                    )
                with m2:
                    jarak_note = " <span class='badge-warn'>&gt;30 km</span>" if is_far_row else ""
                    render_stat_card(
                        "Jarak Tempuh",
                        f"{sys_jarak:.2f} km",
                        f"{rute_ringkas}{jarak_note}"
                    )
                with m3:
                    status_badge = (
                        '<span class="badge-warn">Anomali (&gt; 120)</span>'
                        if is_anom_row
                        else '<span class="badge-ok">Normal (&le; 120)</span>'
                    )
                    render_stat_card(
                        "Kecepatan Rata-Rata",
                        f"{sys_speed:.2f} km/jam",
                        f"Status: {status_badge}"
                    )

                st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

                col_kiri, col_peta = st.columns([1.2, 1])

                with col_kiri:
                    st.markdown(f"**Alur Harian {row['Nama']} ({row['Timestamp'].strftime('%d %b %Y')})**")
                    alur_rows = []
                    for i_ev, ev in day_events.iterrows():
                        is_active_node = ev["Timestamp"] in [row["Prev_Timestamp"], row["Timestamp"]]
                        alur_rows.append({
                            "No": f"{'-> ' if is_active_node else ''}{i_ev+1}",
                            "Aktivitas": ev["Jenis_Aktivitas"],
                            "Jam": ev["Timestamp"].strftime("%H:%M"),
                            "Lokasi": ev["Lokasi"]
                        })
                    st.dataframe(pd.DataFrame(alur_rows), use_container_width=True, hide_index=True)

                    st.markdown("**Perhitungan Manual**")
                    status_ket = (
                        "ANOMALI (> 120 km/jam)"
                        if is_anom_row
                        else ("Normal (<120 km/jam) | Jarak >30 km" if is_far_row else "NORMAL (<= 120 km/jam)")
                    )
                    tabel_manual_step = pd.DataFrame({
                        "Komponen": [
                            "Titik Awal",
                            "Titik Berikutnya",
                            "Selisih Waktu",
                            "Jarak (Haversine)",
                            "Kecepatan",
                            "Evaluasi"
                        ],
                        "Nilai & Hitungan": [
                            f"{row['Lokasi_Awal']} ({row['Prev_Timestamp'].strftime('%H:%M')}) — {row['Jenis_Awal']}",
                            f"{row['Lokasi_Tujuan']} ({row['Timestamp'].strftime('%H:%M')}) — {row['Jenis_Tujuan']}",
                            f"{durasi_teks} ({row['Selisih_Jam']:.2f} jam)",
                            f"{sys_jarak:.2f} km",
                            f"{sys_jarak:.2f} ÷ {row['Selisih_Jam']:.2f} = {sys_speed:.2f} km/jam",
                            status_ket
                        ]
                    })
                    st.dataframe(tabel_manual_step, use_container_width=True, hide_index=True)
                    st.caption(
                        "Catatan: Nilai km/jam dihitung dari jarak garis lurus antar koordinat GPS dibagi selisih jam pencatatan "
                        "(bukan dari speedometer kendaraan atau rute jalan aktual)."
                    )

                    if st.button(
                        "Sesuai dengan Catatan Excel",
                        type="primary",
                        key=f"btn_ok_{pilih_bulan}_{pilih_daerah}_{pilih_nama}_{filter_status}_{sel_idx}"
                    ):
                        st.session_state["fe_verified_record"] = selected
                        st.success(f"Terverifikasi: {row['Nama']} | {sys_jarak:.2f} km | {sys_speed:.2f} km/jam.")

                with col_peta:
                    st.markdown("**Peta Pergerakan**")
                    _render_daily_journey_map(
                        day_events,
                        row["Prev_Timestamp"],
                        row["Timestamp"],
                        is_anom_row,
                        map_key=f"map_fe_data_{pilih_bulan}_{pilih_daerah}_{pilih_nama}_{filter_status}_{sel_idx}"
                    )
                    st.markdown(
                        '<div style="background:#0F172A; border:1px solid #1E293B; padding:8px 12px; border-radius:8px; margin-top:6px; font-size:12px; color:#CBD5E1 !important;">'
                        '&#128309; Datang &nbsp;|&nbsp; &#128992; Laporan Kerja &nbsp;|&nbsp; &#128994; Pulang &nbsp;|&nbsp; '
                        '<span style="color:#94A3B8 !important;">Garis putus-putus = jarak lurus GPS</span>'
                        '</div>',
                        unsafe_allow_html=True
                    )

    with tab_sim:
        st.caption(
            "Uji coba skenario perpindahan titik GPS: pilih dua lokasi dan atur lama perjalanan untuk melihat hasil "
            "kecepatan rata-rata antar-titik (Jarak Lurus ÷ Lama Waktu)."
        )

        b_col1, b_col2, _ = st.columns([1.1, 1.3, 2.6])
        with b_col1:
            if st.button("Contoh Normal", key="btn_sim_normal"):
                st.session_state["sim_lok_awal"] = "Workshop Samarinda"
                st.session_state["sim_lok_tujuan"] = "Harapan Baru"
                st.session_state["sim_durasi_menit"] = 25
                st.rerun()
        with b_col2:
            if st.button("Contoh Anomali (>120)", key="btn_sim_anom"):
                st.session_state["sim_lok_awal"] = "Workshop Samarinda"
                st.session_state["sim_lok_tujuan"] = "Tenggarong"
                st.session_state["sim_durasi_menit"] = 10
                st.rerun()

        if "sim_durasi_menit" not in st.session_state:
            st.session_state["sim_durasi_menit"] = 10

        s_col1, s_col2, s_col3 = st.columns([1.15, 1.15, 1.2])
        nama_lokasi_list = list(LOKASI_PRESET.keys())

        with s_col1:
            lok_awal = st.selectbox("Lokasi Awal:", nama_lokasi_list, index=0, key="sim_lok_awal")
        with s_col2:
            lok_tujuan = st.selectbox("Lokasi Berikutnya:", nama_lokasi_list, index=4, key="sim_lok_tujuan")
        with s_col3:
            durasi_menit = st.slider(
                "Lama Perjalanan (Menit):",
                min_value=5,
                max_value=180,
                step=5,
                key="sim_durasi_menit"
            )

        lat1, lng1 = LOKASI_PRESET[lok_awal]
        lat2, lng2 = LOKASI_PRESET[lok_tujuan]

        sim_jarak = float(calculate_haversine(lat1, lng1, lat2, lng2))
        sim_jam = durasi_menit / 60.0
        sim_speed = sim_jarak / sim_jam
        is_sim_anom = sim_speed > 120.0
        sim_durasi_teks = _format_durasi(sim_jam)

        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

        k1, k2, k3 = st.columns(3)
        with k1:
            render_stat_card("Jarak Lurus", f"{sim_jarak:.2f} km", f"{lok_awal} -> {lok_tujuan}")
        with k2:
            render_stat_card("Kecepatan Rata-Rata", f"{sim_speed:.1f} km/jam", f"{sim_jarak:.2f} km ÷ {sim_jam:.2f} jam")
        with k3:
            render_stat_card(
                "Status",
                "ANOMALI (>120)" if is_sim_anom else "NORMAL (<=120)",
                "Batas wajar: <b>120 km/jam</b>"
            )

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        sim_events = pd.DataFrame([
            {"Timestamp": pd.Timestamp("2026-01-01 08:00:00"), "Jenis_Aktivitas": "Absen Datang", "Lokasi": lok_awal, "Lat": lat1, "Lng": lng1, "Keterangan": "Titik awal"},
            {"Timestamp": pd.Timestamp("2026-01-01 08:00:00") + pd.Timedelta(minutes=durasi_menit), "Jenis_Aktivitas": "Laporan Pekerjaan", "Lokasi": lok_tujuan, "Lat": lat2, "Lng": lng2, "Keterangan": "Titik tujuan"},
        ])

        c_map_sim, c_txt_sim = st.columns([1.2, 1])
        with c_map_sim:
            _render_daily_journey_map(
                sim_events,
                sim_events.iloc[0]["Timestamp"],
                sim_events.iloc[1]["Timestamp"],
                is_sim_anom,
                map_key="map_fe_sim"
            )
            st.markdown(
                '<div style="background:#0F172A; border:1px solid #1E293B; padding:8px 12px; border-radius:8px; margin-top:6px; font-size:12px; color:#CBD5E1 !important;">'
                '&#128309; Lokasi Awal &nbsp;|&nbsp; &#128992; Lokasi Berikutnya &nbsp;|&nbsp; '
                '<span style="color:#94A3B8 !important;">Garis putus-putus = jarak lurus (Haversine)</span>'
                '</div>',
                unsafe_allow_html=True
            )
        with c_txt_sim:
            border_sim = "#EF4444" if is_sim_anom else "#10B981"
            title_sim = "Anomali (> 120 km/jam)" if is_sim_anom else "Normal (<= 120 km/jam)"
            title_color = "#FCA5A5" if is_sim_anom else "#6EE7B7"
            ket_sim = (
                f"Jarak lurus GPS <b>{lok_awal}</b> ke <b>{lok_tujuan}</b> adalah <b>{sim_jarak:.2f} km</b>. "
                f"Jika selisih waktunya <b>{sim_durasi_teks}</b> ({sim_jam:.2f} jam), kecepatan perpindahan rata-ratanya "
                f"<b>{sim_speed:.1f} km/jam</b> (di atas batas 120 km/jam), sehingga terdeteksi <b>Anomali</b>."
                if is_sim_anom
                else f"Jarak lurus GPS <b>{lok_awal}</b> ke <b>{lok_tujuan}</b> adalah <b>{sim_jarak:.2f} km</b>. "
                f"Jika selisih waktunya <b>{sim_durasi_teks}</b> ({sim_jam:.2f} jam), kecepatan perpindahan rata-ratanya "
                f"<b>{sim_speed:.1f} km/jam</b> (di bawah batas 120 km/jam), sehingga tergolong <b>Normal</b>."
            )
            sim_html = (
                f'<div style="background:#0F172A; border:1px solid #1E293B; border-left:5px solid {border_sim}; padding:14px 16px; border-radius:8px; margin-bottom:10px;">'
                f'<div style="font-size:14px; font-weight:700; color:{title_color} !important; margin-bottom:6px;">{title_sim}</div>'
                f'<div style="font-size:13px; color:#E2E8F0 !important; line-height:1.6;">{ket_sim}</div>'
                f'</div>'
            )
            st.markdown(sim_html, unsafe_allow_html=True)

            tabel_sim_manual = pd.DataFrame({
                "Langkah": ["Lokasi Awal", "Lokasi Berikutnya", "Lama Waktu", "Jarak Lurus GPS", "Rumus Kecepatan"],
                "Detail": [
                    f"{lok_awal} ({lat1:.4f}, {lng1:.4f})",
                    f"{lok_tujuan} ({lat2:.4f}, {lng2:.4f})",
                    f"{durasi_menit} menit = {sim_jam:.2f} jam",
                    f"{sim_jarak:.2f} km",
                    f"{sim_jarak:.2f} ÷ {sim_jam:.2f} = {sim_speed:.1f} km/jam"
                ]
            })
            st.dataframe(tabel_sim_manual, use_container_width=True, hide_index=True)
            st.caption(
                "Bukan pembacaan speedometer kendaraan; ini adalah perkiraan kecepatan perpindahan rata-rata di atas garis lurus GPS."
            )

    st.markdown("---")

    st.subheader("3. Tabel Hasil Fitur")

    t1, t2 = st.tabs([
        f"Riwayat Segmen ({total_segmen})",
        "Rekap per Jam"
    ])

    with t1:
        if df_features.empty:
            st.info("Belum ada data segmen.")
        else:
            tabel_fe = pd.DataFrame({
                "NIP": df_features["NIP"],
                "Karyawan": df_features["Nama"],
                "Bulan": df_features["Bulan_Label"],
                "Tanggal": df_features["Timestamp"].dt.strftime("%Y-%m-%d"),
                "Tahap": df_features["Tahap_Perpindahan"],
                "Lokasi": df_features.apply(
                    lambda r: _format_rute_singkat(r["Lokasi_Awal"], r["Lokasi_Tujuan"], float(r["Jarak_km"])),
                    axis=1
                ),
                "Jam": df_features.apply(
                    lambda r: f"{r['Prev_Timestamp'].strftime('%H:%M')}-{r['Timestamp'].strftime('%H:%M')}",
                    axis=1
                ),
                "Jarak (km)": df_features["Jarak_km"].round(2),
                "Durasi": df_features["Selisih_Jam"].apply(_format_durasi),
                "Kecepatan": df_features["Kecepatan_kmh"].round(2),
                "Status": df_features["anomaly_flag"].apply(lambda x: "Anomali" if x == 1 else "Normal")
            })
            st.dataframe(tabel_fe, use_container_width=True, hide_index=True)

    with t2:
        col_jam = _find_col(df_pekerjaan, ["waktu", "jam"])
        if col_jam:
            jam_s = pd.to_datetime(df_pekerjaan[col_jam].astype(str), errors="coerce").dt.hour.dropna()
            if not jam_s.empty:
                agg = jam_s.astype(int).value_counts().sort_index().reset_index()
                agg.columns = ["Jam", "Jumlah Pekerjaan"]
                agg["Rentang Jam"] = agg["Jam"].apply(lambda h: f"{h:02d}:00 - {h:02d}:59")
                st.dataframe(agg[["Rentang Jam", "Jumlah Pekerjaan"]], use_container_width=True, hide_index=True)
            else:
                st.info("Belum ada data jam pekerjaan.")
        else:
            st.info("Kolom waktu pekerjaan tidak ditemukan.")