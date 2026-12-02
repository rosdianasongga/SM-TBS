import math
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
from utils import load_data, render_page_guide, inject_card_css, render_stat_card


def _find_col(df: pd.DataFrame, keywords: list[str]):
    """Mencari nama kolom yang cocok secara fleksibel berdasarkan daftar kata kunci."""
    for kw in keywords:
        for col in df.columns:
            if kw == str(col).strip().lower():
                return col
    for kw in keywords:
        for col in df.columns:
            if kw in str(col).strip().lower():
                return col
    return None


def _info_box(title: str, text: str, border_color: str = "#38BDF8"):
    """Menampilkan kotak penjelasan singkat di bawah grafik agar mudah dibaca pengguna awam."""
    st.markdown(f"""
        <div style="
            background-color: #0F172A;
            border: 1px solid #1E293B;
            border-left: 4px solid {border_color};
            padding: 12px 15px;
            border-radius: 8px;
            margin-top: 6px;
            margin-bottom: 14px;
        ">
            <div style="font-size: 12.5px; font-weight: 700; color: {border_color} !important; margin-bottom: 3px;">
                {title}
            </div>
            <div style="font-size: 13px; color: #E2E8F0 !important; line-height: 1.55;">
                {text}
            </div>
        </div>
    """, unsafe_allow_html=True)


def render():
    inject_card_css()

    st.title("Tahap 4. Ringkasan Pola & Eksplorasi Data (EDA)")
    st.caption("Melihat Jam Ramai Absen, Kedisiplinan Karyawan, Peta Lokasi Daerah, dan Menyimpan Catatan Temuan (UAT-1.3)")
    render_page_guide("stage4")

    if "df_absensi_clean" in st.session_state and "df_pekerjaan_clean" in st.session_state:
        df_absensi = st.session_state["df_absensi_clean"].copy()
        df_pekerjaan = st.session_state["df_pekerjaan_clean"].copy()
    else:
        df_absensi, df_pekerjaan, err = load_data()
        if err:
            st.warning(err)
            return

    col_lok = _find_col(df_pekerjaan, ["tipe lokasi kerja", "tipe lokasi", "lokasi kerja", "lokasi", "area", "site"])
    if not col_lok:
        col_lok = _find_col(df_absensi, ["tipe lokasi kerja", "tipe lokasi", "lokasi kerja", "lokasi", "area"])

    col_status = _find_col(df_absensi, ["status kehadiran", "status"])
    col_jabatan = _find_col(df_absensi, ["jabatan", "divisi", "posisi", "role"])
    col_jam_masuk = _find_col(df_absensi, ["jam masuk", "waktu masuk", "jam"])

    total_abs = len(df_absensi)
    total_pek = len(df_pekerjaan)

    top_lokasi_name = "-"
    top_lokasi_count = 0
    if col_lok and not df_pekerjaan.empty:
        vc_lok = df_pekerjaan[col_lok].dropna().astype(str).value_counts()
        if not vc_lok.empty:
            top_lokasi_name = str(vc_lok.index[0])
            top_lokasi_count = int(vc_lok.iloc[0])

    top_status_name = "-"
    top_status_pct = 0.0
    tepat_waktu_pct = 0.0
    if col_status and not df_absensi.empty:
        vc_stat = df_absensi[col_status].dropna().astype(str).value_counts()
        if not vc_stat.empty:
            top_status_name = str(vc_stat.index[0])
            top_status_pct = (vc_stat.iloc[0] / total_abs * 100.0) if total_abs > 0 else 0.0
        tepat_count = df_absensi[col_status].astype(str).str.lower().str.contains("tepat").sum()
        tepat_waktu_pct = (tepat_count / total_abs * 100.0) if total_abs > 0 else 0.0

    # ---------------------------------------------------------
    # LANGKAH 1: 4 KARTU RINGKASAN UTAMA
    # ---------------------------------------------------------
    st.subheader("1. Gambaran Singkat Data Operasional")
    st.caption("Empat angka utama di bawah ini merangkum seluruh isi catatan absensi dan laporan lapangan yang sedang diuji.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card(
            title="Total Catatan Absen",
            value=f"{total_abs:,} Data",
            desc="Jumlah seluruh catatan absen masuk dan pulang karyawan."
        )
    with c2:
        render_stat_card(
            title="Total Laporan Lapangan",
            value=f"{total_pek:,} Laporan",
            desc="Jumlah laporan aktivitas pekerjaan di workshop maupun lokasi klien."
        )
    with c3:
        render_stat_card(
            title="Lokasi Paling Sering",
            value=top_lokasi_name,
            desc=f"Muncul sebanyak <b>{top_lokasi_count:,} kali</b> dari seluruh laporan pekerjaan."
        )
    with c4:
        render_stat_card(
            title="Tingkat Tepat Waktu",
            value=f"{tepat_waktu_pct:.1f}%",
            desc=f"Status terbanyak adalah <b>{top_status_name}</b> ({top_status_pct:.1f}%)."
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # LANGKAH 2: DUA GRAFIK UTAMA + PENJELASAN OTOMATIS
    # ---------------------------------------------------------
    st.subheader("2. Jam Ramai Absen & Perbandingan Kedisiplinan")

    col_left, col_right = st.columns(2)

    peak_hour_label = "-"
    peak_hour_explain = "Belum ada data jam masuk yang dapat dibaca."
    with col_left:
        if col_jam_masuk and col_jam_masuk in df_absensi.columns:
            jam_series = pd.to_datetime(df_absensi[col_jam_masuk].astype(str), errors="coerce").dt.hour.dropna()
            if not jam_series.empty:
                jam_counts = jam_series.astype(int).value_counts().sort_index().reset_index()
                jam_counts.columns = ["Jam", "Frekuensi"]
                jam_counts["Label Jam"] = jam_counts["Jam"].apply(lambda h: f"{h:02d}:00")

                peak_row = jam_counts.loc[jam_counts["Frekuensi"].idxmax()]
                peak_hour_label = f"{peak_row['Label Jam']} ({int(peak_row['Frekuensi'])} kali)"
                peak_hour_explain = (
                    f"Karyawan paling ramai melakukan absen masuk pada pukul <b style='color:#FFFFFF !important;'>{peak_row['Label Jam']}</b> "
                    f"dengan total <b style='color:#38BDF8 !important;'>{int(peak_row['Frekuensi'])} catatan absen</b>."
                )

                fig_jam = go.Figure(data=[
                    go.Bar(
                        x=jam_counts["Label Jam"],
                        y=jam_counts["Frekuensi"],
                        text=jam_counts["Frekuensi"],
                        textposition="outside",
                        marker_color=["#10B981" if h == peak_row["Jam"] else "#38BDF8" for h in jam_counts["Jam"]]
                    )
                ])
                fig_jam.update_layout(
                    title="Pola Jam Absen Masuk Karyawan",
                    paper_bgcolor="#111827",
                    plot_bgcolor="#111827",
                    font=dict(color="#F8FAFC"),
                    height=350,
                    margin=dict(l=20, r=20, t=50, b=20),
                    yaxis=dict(gridcolor="#1E293B", title="Banyaknya Karyawan Absen"),
                    xaxis=dict(gridcolor="#1E293B", title="Jam Masuk (WIB)")
                )
                st.plotly_chart(fig_jam, use_container_width=True)
                _info_box("Cara Membaca Grafik Kiri (Jam Ramai):", peak_hour_explain, "#10B981")
            else:
                st.info("Format jam masuk belum dapat dipetakan ke grafik per jam.")
        else:
            st.info("Kolom jam masuk tidak ditemukan pada dataset aktif.")

    jab_explain = "Perbandingan status kehadiran tiap jabatan akan muncul jika kolom Jabatan dan Status tersedia."
    with col_right:
        if col_jabatan and col_status and {col_jabatan, col_status}.issubset(df_absensi.columns):
            jab_stat = (
                df_absensi.dropna(subset=[col_jabatan, col_status])
                .groupby([col_jabatan, col_status], as_index=False)
                .size()
            )
            jab_stat.columns = ["Jabatan", "Status Kehadiran", "Jumlah"]

            telat_df = jab_stat[jab_stat["Status Kehadiran"].astype(str).str.lower().str.contains("terlambat")]
            if not telat_df.empty:
                top_telat = telat_df.loc[telat_df["Jumlah"].idxmax()]
                jab_explain = (
                    f"Batang <b style='color:#6EE7B7 !important;'>hijau</b> menunjukkan hadir tepat waktu, sedangkan "
                    f"<b style='color:#FCD34D !important;'>kuning</b> menunjukkan terlambat. "
                    f"Keterlambatan paling banyak terjadi pada jabatan <b style='color:#FFFFFF !important;'>{top_telat['Jabatan']}</b> "
                    f"({int(top_telat['Jumlah'])} kali)."
                )
            else:
                jab_explain = (
                    "Batang <b style='color:#6EE7B7 !important;'>hijau</b> menunjukkan hadir tepat waktu. "
                    "Seluruh jabatan tercatat hadir tanpa keterlambatan pada periode ini."
                )

            fig_jab = px.bar(
                jab_stat,
                x="Jabatan",
                y="Jumlah",
                color="Status Kehadiran",
                barmode="group",
                text="Jumlah",
                title="Kedisiplinan Berdasarkan Jabatan",
                color_discrete_map={
                    "Tepat Waktu": "#10B981",
                    "Terlambat": "#F59E0B",
                    "Izin": "#94A3B8",
                    "Sakit": "#EF4444"
                }
            )
            fig_jab.update_traces(textposition="outside")
            fig_jab.update_layout(
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                font=dict(color="#F8FAFC"),
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=""),
                margin=dict(l=20, r=20, t=55, b=20),
                yaxis=dict(gridcolor="#1E293B", title="Jumlah Catatan"),
                xaxis=dict(gridcolor="#1E293B", title="")
            )
            st.plotly_chart(fig_jab, use_container_width=True)
            _info_box("Cara Membaca Grafik Kanan (Kedisiplinan):", jab_explain, "#38BDF8")
        else:
            st.info("Kolom Jabatan atau Status Kehadiran tidak tersedia untuk perbandingan.")

    st.markdown("---")

    # ---------------------------------------------------------
    # LANGKAH 3: PETA SEBARAN LOKASI ABSEN KARYAWAN
    # ---------------------------------------------------------
    st.subheader("3. Peta Sebaran Lokasi Absen Karyawan")
    st.caption("Peta menampilkan nama jalan dan wilayah daerah. Titik yang berada di lokasi sama disebar tipis agar semua warna jabatan terlihat jelas.")

    lat_col = _find_col(df_absensi, ["lat masuk", "latitude", "lat"])
    lng_col = _find_col(df_absensi, ["lng masuk", "longitude", "lon", "lng"])

    def _map_role_style(jab_text: str):
        j = str(jab_text).strip().lower()
        if "manager" in j or "manajer" in j or "spv" in j or "koordinator" in j:
            return "Manager Teknisi", "#10B981", 3
        if "admin" in j or "staf" in j or "staff" in j or "hrd" in j:
            return "Admin Kantor", "#F59E0B", 2
        return "Teknisi Lapangan", "#2563EB", 1

    if lat_col and lng_col:
        df_map = df_absensi.copy()
        df_map["Lat_num"] = pd.to_numeric(df_map[lat_col], errors="coerce")
        df_map["Lng_num"] = pd.to_numeric(df_map[lng_col], errors="coerce")
        df_map = df_map.dropna(subset=["Lat_num", "Lng_num"]).copy()

        if col_jabatan and col_jabatan in df_map.columns:
            mapped = df_map[col_jabatan].apply(_map_role_style)
        else:
            mapped = pd.Series([("Teknisi Lapangan", "#2563EB", 1)] * len(df_map), index=df_map.index)

        df_map["Role_Group"] = [m[0] for m in mapped]
        df_map["Role_Color"] = [m[1] for m in mapped]
        df_map["Draw_Order"] = [m[2] for m in mapped]

        col_f1, col_f2 = st.columns([1.15, 2.1])
        with col_f1:
            if col_jabatan and not df_map.empty:
                opsi_jab_map = ["Semua Jabatan"] + sorted(df_map[col_jabatan].dropna().astype(str).unique().tolist())
                pilih_jab_map = st.selectbox("Tampilkan Lokasi untuk Jabatan:", opsi_jab_map, key="eda_map_filter_jab")
                if pilih_jab_map != "Semua Jabatan":
                    df_map = df_map[df_map[col_jabatan].astype(str) == pilih_jab_map]

        cnt_tek = int((df_map["Role_Group"] == "Teknisi Lapangan").sum())
        cnt_mgr = int((df_map["Role_Group"] == "Manager Teknisi").sum())
        cnt_adm = int((df_map["Role_Group"] == "Admin Kantor").sum())

        with col_f2:
            st.markdown(f"""
                <div style="background:#0F172A; border:1px solid #1E293B; padding:10px 14px; border-radius:8px; margin-top:24px; font-size:12.5px; color:#E2E8F0 !important;">
                    <b style="color:#FFFFFF !important;">Keterangan Warna &amp; Jumlah Titik:</b> &nbsp;&nbsp;
                    <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#2563EB;margin-right:4px;"></span>Teknisi ({cnt_tek}) &nbsp;&nbsp;
                    <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#10B981;margin-right:4px;"></span>Manager ({cnt_mgr}) &nbsp;&nbsp;
                    <span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#F59E0B;margin-right:4px;"></span>Admin ({cnt_adm})
                </div>
            """, unsafe_allow_html=True)

        if not df_map.empty:
            df_map = df_map.sort_values("Draw_Order", ascending=True).reset_index(drop=True)

            dup_rank = df_map.groupby(["Lat_num", "Lng_num"]).cumcount()
            angles = dup_rank * 2.39996
            radii = 0.00022 * (dup_rank > 0) * (1 + (dup_rank // 8) * 0.45)
            df_map["Lat_plot"] = df_map["Lat_num"] + radii * angles.apply(math.cos)
            df_map["Lng_plot"] = df_map["Lng_num"] + radii * angles.apply(math.sin)

            m = folium.Map(
                location=[float(df_map["Lat_num"].median()), float(df_map["Lng_num"].median())],
                zoom_start=12,
                tiles="OpenStreetMap",
                control_scale=True
            )
            folium.TileLayer("CartoDB positron", name="Peta Cerah Minimalis").add_to(m)

            groups = {
                "Teknisi Lapangan": folium.FeatureGroup(name=f"Teknisi Lapangan ({cnt_tek})", show=True),
                "Admin Kantor": folium.FeatureGroup(name=f"Admin Kantor ({cnt_adm})", show=True),
                "Manager Teknisi": folium.FeatureGroup(name=f"Manager Teknisi ({cnt_mgr})", show=True),
            }

            for _, row in df_map.iterrows():
                jab_asli = str(row.get(col_jabatan, "-")) if col_jabatan else "-"
                grp_name = row["Role_Group"]
                c_hex = row["Role_Color"]
                popup_txt = (
                    f"<div style='font-family:sans-serif;font-size:12px;color:#0F172A;'>"
                    f"<b>{row.get('Nama', '-')}</b> ({jab_asli})<br>"
                    f"Tanggal: {row.get('Tanggal', '-')} | Jam: {row.get(col_jam_masuk, '-') if col_jam_masuk else '-'}<br>"
                    f"Status: {row.get(col_status, '-') if col_status else '-'}<br>"
                    f"Koordinat Asli: {row['Lat_num']:.5f}, {row['Lng_num']:.5f}</div>"
                )
                folium.CircleMarker(
                    location=[row["Lat_plot"], row["Lng_plot"]],
                    radius=6,
                    color="#FFFFFF",
                    weight=1.5,
                    fill=True,
                    fill_color=c_hex,
                    fill_opacity=0.92,
                    popup=folium.Popup(popup_txt, max_width=250)
                ).add_to(groups[grp_name])

            for grp in groups.values():
                grp.add_to(m)

            sw = [float(df_map["Lat_plot"].min()), float(df_map["Lng_plot"].min())]
            ne = [float(df_map["Lat_plot"].max()), float(df_map["Lng_plot"].max())]
            if sw != ne:
                m.fit_bounds([sw, ne], padding=(35, 35))

            folium.LayerControl(position="topright", collapsed=False).add_to(m)

            st_folium(m, use_container_width=True, height=430, returned_objects=[])
            _info_box(
                "Ringkasan Peta Lokasi Daerah:",
                f"Seluruh <b style='color:#FFFFFF !important;'>{len(df_map):,} titik GPS</b> telah ditampilkan di atas peta jalan daerah. "
                f"Terdiri dari <b style='color:#60A5FA !important;'>{cnt_tek} titik Teknisi</b>, "
                f"<b style='color:#6EE7B7 !important;'>{cnt_mgr} titik Manager</b>, dan "
                f"<b style='color:#FCD34D !important;'>{cnt_adm} titik Admin</b>. "
                "Anda dapat melakukan zoom-in untuk melihat pemisahan tiap titik dan nama jalannya.",
                "#38BDF8"
            )
        else:
            st.info("Tidak ada koordinat GPS valid untuk ditampilkan pada pilihan jabatan ini.")
    else:
        st.info("Kolom koordinat GPS (Lat Masuk / Lng Masuk) tidak tersedia pada dataset.")

    st.markdown("---")

    # ---------------------------------------------------------
    # LANGKAH 4: CATATAN TEMUAN (INSIGHT LOG) — UAT-1.3 LANGKAH 3
    # ---------------------------------------------------------
    st.subheader("4. Catatan Temuan (Insight Log)")
    st.caption("Sistem sudah menuliskan ringkasan temuan awal di bawah ini. Anda dapat menambah atau mengubah catatannya, lalu klik tombol Simpan Catatan.")

    default_insight = (
        f"1. Total data diperiksa: {total_abs} catatan absensi dan {total_pek} laporan pekerjaan lapangan.\n"
        f"2. Jam paling ramai absen masuk berada pada pukul {peak_hour_label}.\n"
        f"3. Lokasi kerja yang paling sering tercatat adalah '{top_lokasi_name}' ({top_lokasi_count} kali).\n"
        f"4. Tingkat kehadiran tepat waktu mencapai {tepat_waktu_pct:.1f}% (status dominan: {top_status_name})."
    )

    if "eda_insight_log" not in st.session_state:
        st.session_state["eda_insight_log"] = default_insight

    insight_text = st.text_area(
        "Isi Catatan Temuan Penguji / HRD:",
        value=st.session_state["eda_insight_log"],
        height=130,
        key="input_eda_insight"
    )

    col_btn1, col_btn2 = st.columns([1.1, 2.5])
    with col_btn1:
        if st.button("Simpan Catatan", type="primary", use_container_width=True):
            st.session_state["eda_insight_log"] = insight_text
            st.success("Catatan Temuan (Insight Log) berhasil disimpan!")
    with col_btn2:
        if st.button("Kembalikan ke Ringkasan Otomatis"):
            st.session_state["eda_insight_log"] = default_insight
            st.rerun()