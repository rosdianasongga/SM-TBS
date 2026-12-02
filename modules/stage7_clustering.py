import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score
from utils import load_data, calculate_haversine, render_page_guide, inject_card_css, render_stat_card

CLUSTER_PALETTE = [
    ("#38BDF8", "Biru Langit"),
    ("#10B981", "Hijau Zamrud"),
    ("#818CF8", "Ungu Indigo"),
    ("#34D399", "Hijau Mint"),
    ("#60A5FA", "Biru Cerah"),
    ("#A78BFA", "Ungu Lavender"),
    ("#2DD4BF", "Toska"),
    ("#F472B6", "Merah Muda"),
    ("#A3E635", "Hijau Limau"),
]
NOISE_COLOR_HEX = "#F59E0B"


def _prepare_spatial_points(df_absensi: pd.DataFrame, df_pekerjaan: pd.DataFrame, exclude_speed_anomalies: bool = False, speed_limit: float = 120.0):
    points = []
    if not df_absensi.empty:
        for _, row in df_absensi.iterrows():
            nip, nama = str(row.get("NIP", "")).strip(), str(row.get("Nama", "")).strip()
            jabatan = str(row.get("Jabatan", "Teknisi")).strip()
            tgl = str(row.get("Tanggal", "")).strip()[:10]
            ket = str(row.get("Keterangan", "Lokasi Absensi")).split(" - ")[0]

            for j_col, lat_col, lng_col, src, def_w in [
                ("Jam Masuk", "Lat Masuk", "Lng Masuk", "Absen Masuk", "08:00:00"),
                ("Jam Keluar", "Lat Keluar", "Lng Keluar", "Absen Keluar", "17:00:00")
            ]:
                jam = str(row.get(j_col, def_w)).strip()[:8]
                lat_v = pd.to_numeric(row.get(lat_col), errors="coerce")
                lng_v = pd.to_numeric(row.get(lng_col), errors="coerce")
                if pd.notna(lat_v) and pd.notna(lng_v):
                    points.append({
                        "Tanggal": tgl, "Waktu": jam if jam not in ["", "-", "nan", "None"] else def_w,
                        "NIP": nip, "Nama": nama, "Jabatan": jabatan, "Sumber": src,
                        "Nama Lokasi Asli": ket, "Lat": float(lat_v), "Lng": float(lng_v)
                    })

    if not df_pekerjaan.empty:
        col_tgl = "Tanggal Laporan" if "Tanggal Laporan" in df_pekerjaan.columns else "Tanggal"
        col_wkt = "Waktu Laporan" if "Waktu Laporan" in df_pekerjaan.columns else "Waktu"
        col_lat = "Latitude GPS" if "Latitude GPS" in df_pekerjaan.columns else "Lat Masuk"
        col_lng = "Longitude GPS" if "Longitude GPS" in df_pekerjaan.columns else "Lng Masuk"
        col_lok = "Nama Lokasi" if "Nama Lokasi" in df_pekerjaan.columns else "Lokasi"

        for _, row in df_pekerjaan.iterrows():
            lat_p = pd.to_numeric(row.get(col_lat), errors="coerce")
            lng_p = pd.to_numeric(row.get(col_lng), errors="coerce")
            wkt_p = str(row.get(col_wkt, "10:00:00")).strip()[:8]
            if pd.notna(lat_p) and pd.notna(lng_p):
                points.append({
                    "Tanggal": str(row.get(col_tgl, "")).strip()[:10],
                    "Waktu": wkt_p if wkt_p not in ["", "-", "nan", "None"] else "10:00:00",
                    "NIP": str(row.get("NIP", "")).strip(),
                    "Nama": str(row.get("Nama", "")).strip(),
                    "Jabatan": str(row.get("Jabatan", "Teknisi")).strip(),
                    "Sumber": "Laporan Pekerjaan",
                    "Nama Lokasi Asli": str(row.get(col_lok, "-")),
                    "Lat": float(lat_p), "Lng": float(lng_p)
                })

    if not points:
        return pd.DataFrame(), 0

    df_pts = pd.DataFrame(points)
    df_pts = df_pts[(df_pts["Lat"].between(-11.0, 6.0)) & (df_pts["Lng"].between(95.0, 141.0))].reset_index(drop=True)
    df_pts["Timestamp"] = pd.to_datetime(df_pts["Tanggal"] + " " + df_pts["Waktu"], errors="coerce")
    df_pts = df_pts.sort_values(["NIP", "Timestamp"]).reset_index(drop=True)

    same_day = df_pts["Tanggal"] == df_pts.groupby("NIP")["Tanggal"].shift(1)
    dist_km = np.where(
        same_day,
        calculate_haversine(df_pts.groupby("NIP")["Lat"].shift(1), df_pts.groupby("NIP")["Lng"].shift(1), df_pts["Lat"], df_pts["Lng"]),
        0.0
    )
    dt_hours = np.where(same_day, (df_pts["Timestamp"] - df_pts.groupby("NIP")["Timestamp"].shift(1)).dt.total_seconds() / 3600.0, np.nan)
    eff_hours = np.where(dt_hours >= (1.0 / 60.0), dt_hours, (1.0 / 60.0))
    speed_kmh = np.where(same_day & (dist_km > 0.05), dist_km / eff_hours, 0.0)

    df_pts["Is_Speed_Anomaly"] = speed_kmh > speed_limit
    anom_filtered_count = int(df_pts["Is_Speed_Anomaly"].sum())
    if exclude_speed_anomalies:
        df_pts = df_pts[~df_pts["Is_Speed_Anomaly"]].reset_index(drop=True)

    return df_pts, anom_filtered_count


def _run_dbscan_haversine(df_pts: pd.DataFrame, radius_meter: int, min_samples: int):
    df = df_pts.copy()
    coords_rad = np.radians(df[["Lat", "Lng"]].values)
    model = DBSCAN(eps=radius_meter / 6371000.0, min_samples=min_samples, metric="haversine")
    labels = model.fit_predict(coords_rad)
    df["Cluster_ID"] = labels

    cluster_names, cluster_colors = {}, {}
    unique_clusters = sorted([c for c in set(labels) if c != -1])

    for cid in unique_clusters:
        sub = df[df["Cluster_ID"] == cid]
        top_loc = sub["Nama Lokasi Asli"].value_counts().index[0]
        hex_c, _ = CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)]
        cluster_colors[cid] = hex_c
        prefix = "Workshop Utama" if "workshop" in str(top_loc).lower() else "Klien"
        cluster_names[cid] = f"Area {cid + 1}: {prefix} ({top_loc})"

    cluster_names[-1] = "Luar Area Rutin / Outlier (-1)"
    cluster_colors[-1] = NOISE_COLOR_HEX

    df["Label Area"] = df["Cluster_ID"].map(cluster_names)
    df["Warna Hex"] = df["Cluster_ID"].map(cluster_colors)
    df["Kategori Area"] = np.where(
        df["Cluster_ID"] == -1, "Outlier / Transit",
        np.where(df["Label Area"].str.contains("Workshop", case=False), "Workshop Utama", "Area Klien")
    )

    valid_mask = df["Cluster_ID"] != -1
    if valid_mask.sum() >= 4 and len(unique_clusters) >= 2:
        sil_avg = float(silhouette_score(coords_rad[valid_mask], labels[valid_mask], metric="haversine"))
        sil_vals = np.full(len(df), np.nan)
        sil_vals[valid_mask] = silhouette_samples(coords_rad[valid_mask], labels[valid_mask], metric="haversine")
        df["Silhouette_Score"] = sil_vals

        lat0 = float(df.loc[valid_mask, "Lat"].mean())
        xy_km = np.column_stack([
            df.loc[valid_mask, "Lng"].values * 111.32 * np.cos(np.radians(lat0)),
            df.loc[valid_mask, "Lat"].values * 110.57
        ])
        dbi_score = float(davies_bouldin_score(xy_km, labels[valid_mask]))
    else:
        sil_avg, dbi_score = 0.0, 0.0
        df["Silhouette_Score"] = np.nan

    return df, sil_avg, dbi_score


def _build_elbow_figure(df_pts: pd.DataFrame, k_val: int, radius_m: int) -> go.Figure:
    coords_rad = np.radians(df_pts[["Lat", "Lng"]].values)
    n_samples = len(coords_rad)
    k_eff = min(k_val, max(2, n_samples))
    nbrs = NearestNeighbors(n_neighbors=k_eff, metric="haversine").fit(coords_rad)
    distances, _ = nbrs.kneighbors(coords_rad)
    k_dist_asc = np.sort(distances[:, k_eff - 1] * 6371000.0)

    if n_samples >= 5 and k_dist_asc.max() > k_dist_asc.min():
        x_norm = np.linspace(0.0, 1.0, n_samples)
        y_norm = (k_dist_asc - k_dist_asc.min()) / (k_dist_asc.max() - k_dist_asc.min())
        knee_idx_asc = int(np.argmax(np.abs(y_norm - x_norm)))
    else:
        knee_idx_asc = max(0, n_samples - 1)

    k_dist_desc = np.clip(k_dist_asc[::-1], 0, 2500)
    knee_idx_desc = (n_samples - 1) - knee_idx_asc

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(range(1, len(k_dist_desc) + 1)), y=k_dist_desc, mode="lines", line=dict(color="#38BDF8", width=3)))
    fig.add_hline(y=radius_m, line_dash="dash", line_color="#F59E0B", annotation_text=f"Radius ({radius_m} m)", annotation_font_color="#FCD34D")
    fig.add_trace(go.Scatter(
        x=[knee_idx_desc + 1], y=[k_dist_desc[knee_idx_desc]], mode="markers+text",
        text=["Titik Patahan (Elbow)"], textposition="top right", textfont=dict(color="#FCD34D", size=11),
        marker=dict(size=10, color="#F59E0B", line=dict(color="#FFFFFF", width=2))
    ))
    fig.update_layout(
        title=f"2. Grafik Elbow (K = {k_val})", paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#F8FAFC"), height=360, showlegend=False, margin=dict(l=15, r=15, t=50, b=30),
        xaxis=dict(gridcolor="#1E293B", title="Urutan Titik (Terpencil -> Rapat)"),
        yaxis=dict(gridcolor="#1E293B", title="Jarak ke Tetangga ke-K (Meter)")
    )
    return fig


def _build_silhouette_figure(df_clustered: pd.DataFrame, sil_avg: float) -> go.Figure:
    df_valid = df_clustered[df_clustered["Cluster_ID"] != -1].dropna(subset=["Silhouette_Score"]).copy()
    fig = go.Figure()
    if df_valid.empty:
        fig.update_layout(title="3. Visualisasi Silhouette", paper_bgcolor="#111827", plot_bgcolor="#111827", font=dict(color="#F8FAFC"), height=360)
        return fig

    y_lower, y_ticks, y_tick_labels = 10, [], []
    for cid in sorted(df_valid["Cluster_ID"].unique()):
        sub = df_valid[df_valid["Cluster_ID"] == cid].sort_values("Silhouette_Score")
        vals = sub["Silhouette_Score"].values
        size_c = len(vals)
        y_upper = y_lower + size_c
        color_c = str(sub["Warna Hex"].iloc[0])

        fig.add_trace(go.Scatter(
            x=vals, y=np.arange(y_lower, y_upper), mode="lines",
            line=dict(width=0.5, color=color_c), fill="tozerox", fillcolor=color_c,
            hovertemplate="Skor Silhouette: %{x:.3f}<extra></extra>"
        ))
        y_ticks.append(y_lower + 0.5 * size_c)
        y_tick_labels.append(str(sub["Label Area"].iloc[0]).split(":")[0] + f" ({size_c})")
        y_lower = y_upper + 10

    fig.add_vline(x=sil_avg, line_dash="dash", line_color="#F59E0B", annotation_text=f"Rata-rata: {sil_avg:.3f}", annotation_font_color="#FCD34D")
    fig.update_layout(
        title=f"3. Silhouette Plot (Skor {sil_avg:.3f})", paper_bgcolor="#111827", plot_bgcolor="#111827",
        font=dict(color="#F8FAFC"), height=360, showlegend=False, margin=dict(l=15, r=15, t=50, b=30),
        xaxis=dict(range=[-0.1, 1.05], gridcolor="#1E293B", title="Koefisien Silhouette (-1 s/d +1)"),
        yaxis=dict(tickmode="array", tickvals=y_ticks, ticktext=y_tick_labels, gridcolor="#1E293B", title="")
    )
    return fig


def render():
    inject_card_css()
    st.title("Tahap 7. Pemetaan Area Kerja Otomatis (DBSCAN)")
    st.caption("Mengelompokkan Titik Aktivitas Lapangan Menjadi Zona Workshop, Area Klien, dan Titik Outlier")
    render_page_guide("stage7")

    if "df_absensi_clean" in st.session_state and "df_pekerjaan_clean" in st.session_state:
        df_absensi = st.session_state["df_absensi_clean"].copy()
        df_pekerjaan = st.session_state["df_pekerjaan_clean"].copy()
    else:
        df_absensi, df_pekerjaan, err = load_data()
        if err:
            st.error(f"Gagal memuat sumber data: {err}")
            return

    st.markdown("""
        <div style="background-color:#111827; border:1px solid #26334D; border-left:5px solid #38BDF8; padding:14px 18px; border-radius:8px; margin-bottom:16px;">
            <div style="font-size:13.5px; font-weight:700; color:#38BDF8 !important; margin-bottom:4px;">
                Bagaimana Cara Sistem Memetakan Area Kerja?
            </div>
            <div style="font-size:13px; color:#E2E8F0 !important; line-height:1.55;">
                Sistem membaca seluruh titik GPS kehadiran dan laporan pekerjaan, lalu mengelompokkan lokasi berdekatan menjadi 
                <b style="color:#FFFFFF !important;">Zona Kerja Rutin</b> (Workshop Utama &amp; Lokasi Klien) secara otomatis tanpa batas peta manual. 
                Titik yang muncul sesekali di luar zona rutin otomatis dipisahkan sebagai <b style="color:#FCD34D !important;">Outlier / Noise (-1)</b>.
            </div>
        </div>
    """, unsafe_allow_html=True)

    if "dbscan_radius" not in st.session_state:
        st.session_state["dbscan_radius"] = 500
    if "dbscan_k" not in st.session_state:
        st.session_state["dbscan_k"] = 5

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.2, 0.95, 1.05])
    with ctrl1:
        radius_m = st.slider("Jarak Toleransi Area Kerja (Meter):", 100, 2000, step=100, key="dbscan_radius")
    with ctrl2:
        min_pts = st.slider("Minimal Kunjungan Rutin / Nilai K (Kali):", 2, 15, step=1, key="dbscan_k")
    with ctrl3:
        sel_role = st.selectbox("Filter Role Tim:", ["Semua Role", "Teknisi", "Manager Teknisi", "Admin"])
    with ctrl4:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("Setel Optimal (500m, K=5)", use_container_width=True):
            st.session_state["dbscan_radius"] = 500
            st.session_state["dbscan_k"] = 5
            st.rerun()

    filter_anom = st.checkbox("Kecualikan titik lonjakan kecepatan (> 120 km/jam) dari Tahap 6 sebelum membuat peta klaster", value=False)
    df_pts, _ = _prepare_spatial_points(df_absensi, df_pekerjaan, exclude_speed_anomalies=filter_anom, speed_limit=120.0)
    if df_pts.empty:
        st.warning("Tidak ditemukan data koordinat GPS yang valid.")
        return

    df_filtered_pts = df_pts if sel_role == "Semua Role" else df_pts[df_pts["Jabatan"] == sel_role].reset_index(drop=True)
    if df_filtered_pts.empty:
        st.info("Tidak ada titik koordinat pada filter role yang dipilih.")
        return

    df_clustered, sil_avg, dbi_val = _run_dbscan_haversine(df_filtered_pts, radius_meter=radius_m, min_samples=min_pts)
    st.session_state["df_dbscan_results"] = df_clustered

    total_titik = len(df_clustered)
    jml_klaster = len([c for c in df_clustered["Cluster_ID"].unique() if c != -1])
    jml_noise = int((df_clustered["Cluster_ID"] == -1).sum())
    pct_rutin = ((total_titik - jml_noise) / total_titik * 100.0) if total_titik > 0 else 0.0

    m1, m2, m3 = st.columns(3)
    with m1:
        render_stat_card("Zona Kerja Rutin Terbentuk", f"{jml_klaster} Zona Aktif", f"Area Workshop &amp; lokasi klien dalam radius <b>{radius_m} m</b> (min. {min_pts}x kunjungan).")
    with m2:
        badge_q = '<span class="badge-ok">Sangat Akurat</span>' if sil_avg >= 0.7 else '<span class="badge-warn">Perlu Penyesuaian</span>'
        render_stat_card("Kepatuhan Lokasi & Kualitas", f"{pct_rutin:.1f}% Di Zona Rutin", f"<b>{total_titik - jml_noise:,} dari {total_titik:,} titik</b> di area kerja (Silhouette: <b>{sil_avg:.3f}</b>). {badge_q}")
    with m3:
        badge_o = f'<span class="badge-warn">{jml_noise} Perlu Audit</span>' if jml_noise > 0 else '<span class="badge-ok">0 Outlier</span>'
        render_stat_card("Titik Luar Wilayah / Outlier", f"{jml_noise} Titik", f"Aktivitas transit / luar zona rutin (ditandai warna kuning di peta). {badge_o}")

    st.markdown("---")
    tab_peta, tab_profil, tab_validasi = st.tabs([
        "1. Peta Lokasi & Keterangan Warna Klaster",
        f"2. Ringkasan Aktivitas per Area ({jml_klaster} Zona)",
        f"3. Bukti Validasi Model & Audit Outlier ({jml_noise} Titik)"
    ])

    # TAB 1: PETA FOLIUM & KETERANGAN WARNA
    with tab_peta:
        col_hdr, col_opt = st.columns([2, 1])
        with col_hdr:
            st.subheader("Peta Interaktif Persebaran Aktivitas Lapangan")
            st.caption("Geser peta (pan) atau gulir roda tetikus (zoom) untuk meninjau area kerja.")
        with col_opt:
            show_zones = st.checkbox("Tampilkan Lingkaran Batas Radius Wilayah", value=True)

        col_map, col_leg = st.columns([2.35, 1])
        with col_map:
            m = folium.Map(location=[float(df_clustered["Lat"].median()), float(df_clustered["Lng"].median())], zoom_start=10, tiles="CartoDB dark_matter")
            for _, row in df_clustered.iterrows():
                color = str(row["Warna Hex"])
                popup_html = (
                    f"<div style='font-family:sans-serif;font-size:12px;color:#0F172A;min-width:170px;'>"
                    f"<b>{row['Label Area']}</b><br><b>Nama:</b> {row['Nama']} ({row['Jabatan']})<br>"
                    f"<b>Waktu:</b> {row['Tanggal']} {row['Waktu']}<br><b>Lokasi:</b> {row['Nama Lokasi Asli']}</div>"
                )
                folium.CircleMarker(
                    location=[row["Lat"], row["Lng"]], radius=6, color=color,
                    fill=True, fill_color=color, fill_opacity=0.88,
                    popup=folium.Popup(popup_html, max_width=250)
                ).add_to(m)

            if show_zones:
                for cid in sorted([c for c in df_clustered["Cluster_ID"].unique() if c != -1]):
                    sub_c = df_clustered[df_clustered["Cluster_ID"] == cid]
                    c_lat, c_lng = float(sub_c["Lat"].mean()), float(sub_c["Lng"].mean())
                    color_z = str(sub_c["Warna Hex"].iloc[0])
                    folium.Circle(location=[c_lat, c_lng], radius=radius_m, color=color_z, weight=2, fill=True, fill_color=color_z, fill_opacity=0.12).add_to(m)
                    folium.Marker(
                        location=[c_lat, c_lng],
                        icon=folium.DivIcon(html=f"<div style='background:{color_z};width:12px;height:12px;border-radius:50%;border:2px solid #fff;'></div>"),
                        popup=f"Pusat {sub_c['Label Area'].iloc[0]}"
                    ).add_to(m)

            st_folium(m, use_container_width=True, height=500, returned_objects=[])

        with col_leg:
            legend_df = df_clustered.groupby(["Cluster_ID", "Label Area", "Warna Hex"], as_index=False).agg(Jumlah=("Lat", "count")).sort_values("Cluster_ID")
            legend_ordered = pd.concat([legend_df[legend_df["Cluster_ID"] != -1], legend_df[legend_df["Cluster_ID"] == -1]], ignore_index=True)

            items_html = ""
            for _, lrow in legend_ordered.iterrows():
                cid_l, hex_l, lbl_l, cnt_l = int(lrow["Cluster_ID"]), str(lrow["Warna Hex"]), str(lrow["Label Area"]), int(lrow["Jumlah"])
                ket_l = "Titik luar area rutin (perlu audit)" if cid_l == -1 else "Zona kerja sah (lingkaran radius)"
                items_html += (
                    f"<div style='display:flex;align-items:flex-start;gap:10px;padding:8px 0;border-bottom:1px solid #1E293B;'>"
                    f"<span style='display:inline-block;width:13px;height:13px;border-radius:50%;background:{hex_l};border:1.5px solid #FFF;margin-top:3px;flex-shrink:0;'></span>"
                    f"<div style='font-size:12.5px;line-height:1.4;'><div style='color:#F8FAFC !important;font-weight:600;'>{lbl_l}</div>"
                    f"<div style='color:#94A3B8 !important;font-size:11.5px;'>{cnt_l} titik &bull; {ket_l}</div></div></div>"
                )

            st.markdown(f"""
                <div style="background:#111827;border:1px solid #26334D;border-top:3px solid #38BDF8;border-radius:10px;padding:14px 16px;">
                    <div style="font-size:13px;font-weight:700;color:#38BDF8 !important;text-transform:uppercase;margin-bottom:6px;">
                        Keterangan Warna Peta DBSCAN
                    </div>
                    <div style="font-size:12px;color:#CBD5E1 !important;line-height:1.5;margin-bottom:10px;">
                        Setiap warna berbeda menandakan <b style="color:#FFFFFF !important;">zona kerja mandiri</b> yang terbentuk otomatis. 
                        Warna <b style="color:#FCD34D !important;">Kuning/Oranye</b> khusus menandai titik <b style="color:#FCD34D !important;">Outlier (-1)</b> di luar zona rutin.
                    </div>
                    <div style="max-height:365px;overflow-y:auto;padding-right:4px;">{items_html}</div>
                </div>
            """, unsafe_allow_html=True)

    # TAB 2: RINGKASAN AKTIVITAS PER AREA & BEBAN ROLE
    with tab_profil:
        st.subheader("Profil Area Kerja & Distribusi Kunjungan Tim")
        summary_area = (
            df_clustered.groupby(["Cluster_ID", "Label Area", "Kategori Area"], as_index=False)
            .agg(Total_Aktivitas=("Lat", "count"), Jumlah_Personel=("Nama", "nunique"), Pusat_Lat=("Lat", "mean"), Pusat_Lng=("Lng", "mean"))
            .sort_values("Total_Aktivitas", ascending=False)
        )
        summary_area["Pusat_Lat"] = summary_area["Pusat_Lat"].round(6)
        summary_area["Pusat_Lng"] = summary_area["Pusat_Lng"].round(6)
        summary_area["Porsi (%)"] = (summary_area["Total_Aktivitas"] / total_titik * 100.0).round(1)
        st.dataframe(summary_area.drop(columns=["Cluster_ID"]), use_container_width=True, height=290, hide_index=True)

        st.markdown("---")
        c_left, c_right = st.columns(2)
        with c_left:
            fig_bar = go.Figure(data=[go.Bar(
                x=summary_area["Total_Aktivitas"], y=summary_area["Label Area"], orientation="h",
                text=summary_area["Total_Aktivitas"], textposition="outside",
                marker_color=[NOISE_COLOR_HEX if cid == -1 else CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)][0] for cid in summary_area["Cluster_ID"]]
            )])
            fig_bar.update_layout(title="Volume Kunjungan per Zona Lokasi", paper_bgcolor="#111827", plot_bgcolor="#111827", font=dict(color="#F8FAFC"), height=360, margin=dict(l=10, r=35, t=50, b=20), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_bar, use_container_width=True)

        with c_right:
            role_area = df_clustered.groupby(["Label Area", "Jabatan"], as_index=False).size()
            role_area.columns = ["Label Area", "Role", "Jumlah"]
            fig_role = px.bar(role_area, x="Jumlah", y="Label Area", color="Role", orientation="h", title="Komposisi 3 Role di Setiap Lokasi", color_discrete_map={"Teknisi": "#38BDF8", "Manager Teknisi": "#10B981", "Admin": "#94A3B8"})
            fig_role.update_layout(barmode="stack", paper_bgcolor="#111827", plot_bgcolor="#111827", font=dict(color="#F8FAFC"), height=360, margin=dict(l=10, r=20, t=60, b=20), yaxis=dict(title="", autorange="reversed"))
            st.plotly_chart(fig_role, use_container_width=True)

    # TAB 3: BUKTI VALIDASI MODEL & AUDIT OUTLIER
    with tab_validasi:
        st.subheader("Daftar Titik Outlier / Luar Wilayah Rutin (-1)")
        df_noise = df_clustered[df_clustered["Cluster_ID"] == -1].copy()
        if df_noise.empty:
            st.info("Tidak ditemukan titik outlier pada pengaturan saat ini.")
        else:
            df_noise["Keterangan Audit"] = np.where(df_noise["Is_Speed_Anomaly"], "Terindikasi Anomali Kecepatan (>120 km/j)", "Kunjungan Transit / Luar Area Rutin")
            st.dataframe(df_noise[["Tanggal", "Waktu", "NIP", "Nama", "Jabatan", "Sumber", "Nama Lokasi Asli", "Keterangan Audit", "Lat", "Lng"]], use_container_width=True, height=250, hide_index=True)

        st.markdown("---")
        st.subheader("Bukti Ilmiah Penentuan Parameter (Stabilitas K, Elbow, & Silhouette)")
        st.caption(f"Silhouette Score = {sil_avg:.4f} (mendekati 1.0 = sangat terpisah) | Davies-Bouldin Index = {dbi_val:.4f} (mendekati 0.0 = tidak tumpang tindih).")

        v1, v2, v3 = st.columns(3)
        with v1:
            sweep_rows = [{"K": k_val, "Zona": len([c for c in _run_dbscan_haversine(df_filtered_pts, radius_m, k_val)[0]["Cluster_ID"].unique() if c != -1])} for k_val in range(2, 16)]
            df_sweep = pd.DataFrame(sweep_rows)
            fig_k = go.Figure(data=[go.Scatter(x=df_sweep["K"], y=df_sweep["Zona"], mode="lines+markers", line=dict(color="#38BDF8", width=3))])
            fig_k.add_vline(x=min_pts, line_dash="dash", line_color="#10B981")
            fig_k.update_layout(title="1. Stabilitas Nilai K (2 s/d 15)", paper_bgcolor="#111827", plot_bgcolor="#111827", font=dict(color="#F8FAFC"), height=360, margin=dict(l=15, r=15, t=50, b=30), xaxis=dict(dtick=2, gridcolor="#1E293B", title="Nilai K"), yaxis=dict(gridcolor="#1E293B", title="Jumlah Zona"))
            st.plotly_chart(fig_k, use_container_width=True)
            st.caption("Garis datar (K = 4 s/d 10) menunjukkan jumlah zona kerja paling stabil.")

        with v2:
            st.plotly_chart(_build_elbow_figure(df_filtered_pts, k_val=min_pts, radius_m=radius_m), use_container_width=True)
            st.caption("Titik patahan kuning menjadi batas alami antara titik outlier dan area kerja rapat.")

        with v3:
            st.plotly_chart(_build_silhouette_figure(df_clustered, sil_avg), use_container_width=True)
            st.caption("Balok lebar melewati garis putus-putus menandakan setiap zona terpisah tegas.")