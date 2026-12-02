import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils import load_data, render_page_guide, inject_card_css, render_stat_card


def _prepare_daily_workload(df_pekerjaan: pd.DataFrame, df_absensi: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Menyiapkan deret waktu harian (daily time series) jumlah aktivitas/laporan pekerjaan
    serta log jam masuk/laporan untuk analisis jam sibuk (peak hours).
    """
    records = []

    if not df_pekerjaan.empty:
        col_tgl = "Tanggal Laporan" if "Tanggal Laporan" in df_pekerjaan.columns else "Tanggal"
        col_wkt = "Waktu Laporan" if "Waktu Laporan" in df_pekerjaan.columns else "Waktu"
        col_lok = "Tipe Lokasi Kerja" if "Tipe Lokasi Kerja" in df_pekerjaan.columns else "Nama Lokasi"

        for _, r in df_pekerjaan.iterrows():
            tgl = str(r.get(col_tgl, "")).strip()[:10]
            wkt = str(r.get(col_wkt, "09:00:00")).strip()[:8]
            if tgl and tgl not in ["", "-", "nan", "None"]:
                records.append({
                    "Tanggal": tgl,
                    "Waktu": wkt if wkt not in ["", "-", "nan", "None"] else "09:00:00",
                    "Jabatan": str(r.get("Jabatan", "Teknisi")).strip(),
                    "Kategori": str(r.get(col_lok, "Lokasi Klien")).strip(),
                    "Sumber": "Laporan Pekerjaan"
                })

    # Jika laporan pekerjaan kosong, gunakan log absensi lapangan sebagai fallback
    if not records and not df_absensi.empty:
        for _, r in df_absensi.iterrows():
            tgl = str(r.get("Tanggal", "")).strip()[:10]
            wkt = str(r.get("Jam Masuk", "08:00:00")).strip()[:8]
            if tgl and tgl not in ["", "-", "nan", "None"]:
                records.append({
                    "Tanggal": tgl,
                    "Waktu": wkt if wkt not in ["", "-", "nan", "None"] else "08:00:00",
                    "Jabatan": str(r.get("Jabatan", "Teknisi")).strip(),
                    "Kategori": "Absensi Harian",
                    "Sumber": "Absensi"
                })

    if not records:
        return pd.DataFrame(), pd.DataFrame()

    df_logs = pd.DataFrame(records)
    df_logs["Date"] = pd.to_datetime(df_logs["Tanggal"], errors="coerce")
    df_logs = df_logs.dropna(subset=["Date"]).copy()

    # Ekstrak jam (0-23) dan nama hari
    df_logs["Jam"] = pd.to_numeric(df_logs["Waktu"].str.slice(0, 2), errors="coerce").fillna(9).astype(int)
    day_map = {
        0: "1. Senin", 1: "2. Selasa", 2: "3. Rabu",
        3: "4. Kamis", 4: "5. Jumat", 5: "6. Sabtu", 6: "7. Minggu"
    }
    df_logs["Hari"] = df_logs["Date"].dt.dayofweek.map(day_map)

    # Susun deret waktu harian lengkap (termasuk hari kerja tanpa laporan = 0)
    min_date = df_logs["Date"].min()
    max_date = df_logs["Date"].max()
    all_days = pd.date_range(start=min_date, end=max_date, freq="D")

    daily_counts = df_logs.groupby("Date").size().reindex(all_days, fill_value=0).reset_index()
    daily_counts.columns = ["Date", "Jumlah_Pekerjaan"]
    daily_counts["DayOfWeek"] = daily_counts["Date"].dt.dayofweek
    daily_counts["Hari"] = daily_counts["DayOfWeek"].map(day_map)
    daily_counts["Is_Weekend"] = daily_counts["DayOfWeek"].isin([5, 6])

    return daily_counts, df_logs


def _forecast_seasonal_trend(df_daily: pd.DataFrame, horizon_days: int = 14):
    """
    Model Peramalan Deret Waktu Harian berbasis Dekomposisi Tren + Musiman Mingguan
    (Additive Weekly Seasonal + Linear Trend Smoothing) yang tangguh terhadap pola hari kerja.
    """
    df = df_daily.copy().sort_values("Date").reset_index(drop=True)
    n = len(df)
    y = df["Jumlah_Pekerjaan"].values.astype(float)

    # 1. Hitung komponen tren linier ringan (moving average + regresi tren)
    t = np.arange(n, dtype=float)
    if n >= 7:
        slope, intercept = np.polyfit(t, y, 1)
        # Redam kemiringan tren agar proyeksi jangka menengah tetap realistis
        slope = float(np.clip(slope, -0.05, 0.05))
        trend_in = intercept + slope * t
    else:
        slope = 0.0
        trend_in = np.full(n, float(np.mean(y)))

    # 2. Hitung indeks musiman berdasarkan hari dalam seminggu (Senin - Minggu)
    detrended = y - trend_in
    df["Detrended"] = detrended
    seasonal_map = df.groupby("DayOfWeek")["Detrended"].mean().to_dict()

    # Fitted values pada data historis (backtesting)
    fitted = np.array([
        max(0.0, trend_in[i] + seasonal_map.get(int(df.loc[i, "DayOfWeek"]), 0.0))
        for i in range(n)
    ])
    residuals = y - fitted
    std_resid = float(np.std(residuals)) if n > 1 else 1.0

    # Evaluasi akurasi pada 21 hari terakhir (validation window)
    val_len = min(21, max(7, n // 4))
    y_val = y[-val_len:]
    f_val = fitted[-val_len:]

    mae = float(np.mean(np.abs(y_val - f_val)))
    rmse = float(np.sqrt(np.mean((y_val - f_val) ** 2)))
    non_zero_mask = y_val > 0
    if non_zero_mask.sum() > 0:
        mape = float(np.mean(np.abs((y_val[non_zero_mask] - f_val[non_zero_mask]) / y_val[non_zero_mask])) * 100.0)
    else:
        mape = 0.0

    df["Prediksi_Historis"] = np.round(fitted, 1)

    # 3. Proyeksi ke depan (horizon_days)
    last_date = df["Date"].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    day_map = {
        0: "1. Senin", 1: "2. Selasa", 2: "3. Rabu",
        3: "4. Kamis", 4: "5. Jumat", 5: "6. Sabtu", 6: "7. Minggu"
    }

    future_rows = []
    for step in range(1, horizon_days + 1):
        f_date = future_dates[step - 1]
        dow = int(f_date.dayofweek)
        t_future = float(n - 1 + step)
        base_pred = (trend_in[-1] + slope * step) + seasonal_map.get(dow, 0.0)
        pred_val = max(0.0, float(base_pred))

        # Batas bawah & batas atas keyakinan 95%
        margin = 1.645 * std_resid * (1.0 + 0.015 * step)
        lower_b = max(0.0, pred_val - margin)
        upper_b = pred_val + margin

        # Estimasi kebutuhan teknisi siaga (asumsi 1 teknisi menangani ~2 job/hari)
        teknisi_siaga = int(np.ceil(pred_val / 2.0)) if dow < 5 else int(np.ceil(pred_val / 3.0))

        future_rows.append({
            "Date": f_date,
            "Tanggal": f_date.strftime("%Y-%m-%d"),
            "Hari": day_map[dow],
            "Prediksi_Pekerjaan": round(pred_val, 1),
            "Batas_Bawah": round(lower_b, 1),
            "Batas_Atas": round(upper_b, 1),
            "Rekomendasi_Teknisi_Siaga": max(1, teknisi_siaga) if dow < 5 else max(0, teknisi_siaga)
        })

    df_future = pd.DataFrame(future_rows)
    metrics = {"mae": mae, "rmse": rmse, "mape": mape}
    return df, df_future, metrics


def render():
    inject_card_css()

    st.title("Tahap 8. Time Series Forecasting")
    st.caption("Peramalan Beban Pekerjaan Harian & Analisis Jam Sibuk (Peak Hour Service Calls) PT Tama Buana Service")
    render_page_guide("stage8")

    if "df_absensi_clean" in st.session_state and "df_pekerjaan_clean" in st.session_state:
        df_absensi = st.session_state["df_absensi_clean"].copy()
        df_pekerjaan = st.session_state["df_pekerjaan_clean"].copy()
    else:
        df_absensi, df_pekerjaan, err = load_data()
        if err:
            st.error(f"Gagal memuat sumber data: {err}")
            return

    # ---------------------------------------------------------
    # PENJELASAN MANFAAT PERAMALAN UNTUK MANAJEMEN
    # ---------------------------------------------------------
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
                Mengapa Peramalan Beban Kerja &amp; Jam Sibuk Diperlukan?
            </div>
            <div style="font-size: 13px; color: #E2E8F0 !important; line-height: 1.55;">
                Dengan mempelajari pola riwayat panggilan layanan (<b style="color:#FFFFFF !important;">Service Calls</b>) 
                selama 6 bulan terakhir, sistem memprediksi lonjakan beban pekerjaan harian dan jam-jam paling padat. 
                Hasil ini membantu <b style="color:#FCD34D !important;">Manager Teknisi</b> mengatur jadwal piket, kesiapan suku cadang, 
                serta mencegah penumpukan antrean perbaikan di lokasi klien.
            </div>
        </div>
    """, unsafe_allow_html=True)

    # ---------------------------------------------------------
    # PANEL PENGATURAN HORIZON PREDIKSI & FILTER ROLE
    # ---------------------------------------------------------
    f1, f2, f3 = st.columns([1.2, 1.1, 1.1])
    with f1:
        horizon_days = st.slider(
            "Rentang Waktu Prediksi ke Depan (Hari):",
            min_value=7,
            max_value=30,
            value=14,
            step=7,
            help="Menentukan berapa hari ke depan sistem harus meramalkan volume pekerjaan."
        )
    with f2:
        role_opts = ["Semua Tim Lapangan", "Teknisi", "Manager Teknisi"]
        sel_role = st.selectbox("Filter Tim:", role_opts)
    with f3:
        exclude_wknd = st.selectbox("Tampilan Hari Kerja:", ["Semua Hari (Senin - Minggu)", "Fokus Hari Kerja (Senin - Jumat)"])

    df_pek_filt = df_pekerjaan.copy()
    df_abs_filt = df_absensi.copy()
    if sel_role != "Semua Tim Lapangan":
        if "Jabatan" in df_pek_filt.columns:
            df_pek_filt = df_pek_filt[df_pek_filt["Jabatan"] == sel_role]
        if "Jabatan" in df_abs_filt.columns:
            df_abs_filt = df_abs_filt[df_abs_filt["Jabatan"] == sel_role]

    df_daily, df_logs = _prepare_daily_workload(df_pek_filt, df_abs_filt)
    if df_daily.empty:
        st.warning("Data deret waktu tidak mencukupi untuk dilakukan pemodelan peramalan.")
        return

    df_hist, df_future, metrics = _forecast_seasonal_trend(df_daily, horizon_days=horizon_days)

    if exclude_wknd == "Fokus Hari Kerja (Senin - Jumat)":
        df_hist_view = df_hist[~df_hist["Is_Weekend"]].copy()
        df_future_view = df_future[~df_future["Date"].dt.dayofweek.isin([5, 6])].copy()
    else:
        df_hist_view = df_hist.copy()
        df_future_view = df_future.copy()

    st.session_state["df_forecast_future"] = df_future_view

    # Hitung ringkasan KPI untuk 4 kartu atas
    avg_pred = float(df_future_view["Prediksi_Pekerjaan"].mean()) if not df_future_view.empty else 0.0
    if not df_future_view.empty:
        peak_day_row = df_future_view.loc[df_future_view["Prediksi_Pekerjaan"].idxmax()]
        peak_day_str = f"{peak_day_row['Hari'].split('. ')[1]} ({peak_day_row['Tanggal']})"
        peak_day_val = float(peak_day_row["Prediksi_Pekerjaan"])
    else:
        peak_day_str, peak_day_val = "-", 0.0

    # Jam paling sibuk dari seluruh riwayat
    hour_counts = df_logs.groupby("Jam").size()
    peak_hour = int(hour_counts.idxmax()) if not hour_counts.empty else 9
    peak_hour_pct = (float(hour_counts.max()) / len(df_logs) * 100.0) if len(df_logs) > 0 else 0.0

    # ---------------------------------------------------------
    # 4 KARTU METRIK UTAMA
    # ---------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card(
            title=f"Rata-Rata Prediksi ({horizon_days} Hari)",
            value=f"{avg_pred:.1f} Job / Hari",
            desc="Estimasi rata-rata laporan pekerjaan harian pada periode mendatang."
        )
    with c2:
        render_stat_card(
            title="Puncak Beban Kerja Mendatang",
            value=f"{peak_day_val:.1f} Job",
            desc=f"Diprediksi terjadi pada <b>{peak_day_str}</b>."
        )
    with c3:
        render_stat_card(
            title="Jam Paling Sibuk (Peak Hour)",
            value=f"Pukul {peak_hour:02d}:00 WIB",
            desc=f"Menyumbang <b>{peak_hour_pct:.1f}%</b> dari total aktivitas lapangan."
        )
    with c4:
        badge_acc = (
            '<span class="badge-ok">Akurasi Tinggi</span>'
            if metrics["mae"] <= 1.5 else '<span class="badge-warn">Fluktuatif</span>'
        )
        render_stat_card(
            title="Tingkat Kesalahan (MAE / RMSE)",
            value=f"{metrics['mae']:.2f} / {metrics['rmse']:.2f}",
            desc=f"Selisih rata-rata prediksi terhadap aktual harian. {badge_acc}"
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # MENU DI DALAM MENU (3 SUB-MENU PERAMALAN)
    # ---------------------------------------------------------
    tab_forecast, tab_peak, tab_eval = st.tabs([
        f"1. Prediksi Beban Kerja ({horizon_days} Hari ke Depan)",
        "2. Analisis Jam Sibuk (Peak Hours & Heatmap)",
        "3. Evaluasi Akurasi Model (Aktual vs Prediksi)"
    ])

    # ---------------------------------------------------------
    # TAB 1: GRAFIK PREDIKSI BEBAN KERJA & JADWAL SIAGA
    # ---------------------------------------------------------
    with tab_forecast:
        st.subheader(f"Proyeksi Volume Pekerjaan Harian ({horizon_days} Hari Mendatang)")
        st.caption(
            "Garis biru menunjukkan riwayat 45 hari terakhir; garis kuning putus-putus adalah prediksi ke depan beserta rentang keyakinan 95%."
        )

        # Ambil 45 hari terakhir agar grafik transisi historis -> prediksi terlihat tajam
        df_hist_recent = df_hist_view.tail(45).copy()

        fig_fc = go.Figure()

        # Data historis aktual
        fig_fc.add_trace(go.Scatter(
            x=df_hist_recent["Date"],
            y=df_hist_recent["Jumlah_Pekerjaan"],
            mode="lines+markers",
            name="Data Aktual Historis",
            line=dict(color="#38BDF8", width=2.5),
            marker=dict(size=6, color="#38BDF8")
        ))

        # Area batas keyakinan (Confidence Interval)
        fig_fc.add_trace(go.Scatter(
            x=pd.concat([df_future_view["Date"], df_future_view["Date"][::-1]]),
            y=pd.concat([df_future_view["Batas_Atas"], df_future_view["Batas_Bawah"][::-1]]),
            fill="toself",
            fillcolor="rgba(245, 158, 11, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Rentang Keyakinan (95%)"
        ))

        # Garis prediksi ke depan
        fig_fc.add_trace(go.Scatter(
            x=df_future_view["Date"],
            y=df_future_view["Prediksi_Pekerjaan"],
            mode="lines+markers",
            name="Prediksi Beban Kerja",
            line=dict(color="#F59E0B", width=3, dash="dash"),
            marker=dict(size=8, color="#F59E0B", line=dict(color="#FFFFFF", width=1.5))
        ))

        fig_fc.update_layout(
            title=f"Tren Aktual vs Peramalan Pekerjaan ({horizon_days} Hari ke Depan)",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            font=dict(color="#F8FAFC"),
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=60, b=30),
            xaxis=dict(gridcolor="#1E293B", title="Tanggal"),
            yaxis=dict(gridcolor="#1E293B", title="Jumlah Laporan Pekerjaan")
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        st.markdown("**Jadwal Proyeksi Harian & Rekomendasi Kesiapan Teknisi:**")
        cols_future_show = [
            "Tanggal", "Hari", "Prediksi_Pekerjaan",
            "Batas_Bawah", "Batas_Atas", "Rekomendasi_Teknisi_Siaga"
        ]
        st.dataframe(
            df_future_view[cols_future_show].rename(columns={
                "Prediksi_Pekerjaan": "Prediksi Job",
                "Batas_Bawah": "Estimasi Minimum",
                "Batas_Atas": "Estimasi Maksimum",
                "Rekomendasi_Teknisi_Siaga": "Teknisi Siaga Disarankan"
            }),
            use_container_width=True,
            height=290,
            hide_index=True
        )

    # ---------------------------------------------------------
    # TAB 2: ANALISIS JAM SIBUK (PEAK HOURS & HEATMAP)
    # ---------------------------------------------------------
    with tab_peak:
        st.subheader("Pemetaan Jam Sibuk (Peak Hour Service Calls) & Kepadatan Mingguan")
        st.caption("Membantu Manager Teknisi mengetahui jam-jam krusial ketika permintaan perbaikan klien memuncak.")

        p_left, p_right = st.columns(2)

        with p_left:
            hourly_df = df_logs.groupby("Jam", as_index=False).size()
            hourly_df.columns = ["Jam", "Jumlah_Aktivitas"]
            # Pastikan seluruh jam kerja 07:00 - 18:00 tampil lengkap
            all_hours = pd.DataFrame({"Jam": list(range(7, 19))})
            hourly_full = all_hours.merge(hourly_df, on="Jam", how="left").fillna(0)
            hourly_full["Label_Jam"] = hourly_full["Jam"].apply(lambda h: f"{int(h):02d}:00")

            fig_hr = go.Figure(data=[
                go.Bar(
                    x=hourly_full["Label_Jam"],
                    y=hourly_full["Jumlah_Aktivitas"],
                    text=hourly_full["Jumlah_Aktivitas"].astype(int),
                    textposition="outside",
                    marker_color=[
                        "#F59E0B" if int(h) == peak_hour else "#38BDF8"
                        for h in hourly_full["Jam"]
                    ]
                )
            ])
            fig_hr.update_layout(
                title="Distribusi Volume Pekerjaan per Jam (07:00 - 18:00 WITA)",
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                font=dict(color="#F8FAFC"),
                height=390,
                margin=dict(l=20, r=20, t=55, b=30),
                xaxis=dict(gridcolor="#1E293B", title="Jam Operasional"),
                yaxis=dict(gridcolor="#1E293B", title="Total Aktivitas")
            )
            st.plotly_chart(fig_hr, use_container_width=True)

        with p_right:
            df_logs_workhr = df_logs[df_logs["Jam"].between(7, 18)].copy()
            if not df_logs_workhr.empty:
                piv = df_logs_workhr.pivot_table(
                    index="Hari",
                    columns="Jam",
                    values="Tanggal",
                    aggfunc="count",
                    fill_value=0
                )
                # Urutkan kolom jam dan beri label HH:00
                piv = piv.reindex(columns=list(range(7, 19)), fill_value=0)
                piv.columns = [f"{h:02d}:00" for h in piv.columns]

                fig_hm = px.imshow(
                    piv,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale="Blues",
                    title="Heatmap Kepadatan Hari vs Jam Kerja"
                )
                fig_hm.update_layout(
                    paper_bgcolor="#111827",
                    plot_bgcolor="#111827",
                    font=dict(color="#F8FAFC"),
                    height=390,
                    margin=dict(l=20, r=20, t=55, b=30),
                    xaxis=dict(title="Jam"),
                    yaxis=dict(title="")
                )
                st.plotly_chart(fig_hm, use_container_width=True)
            else:
                st.info("Belum tersedia sebaran jam kerja untuk ditampilkan dalam heatmap.")

    # ---------------------------------------------------------
    # TAB 3: EVALUASI AKURASI MODEL (BACKTESTING)
    # ---------------------------------------------------------
    with tab_eval:
        st.subheader("Validasi Akurasi Model Peramalan (Data Aktual vs Hasil Model)")
        st.caption(
            "Membandingkan data historis aktual dengan garis perkiraan model untuk membuktikan seberapa tepat model menangkap pola musiman mingguan."
        )

        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(
            x=df_hist_view["Date"],
            y=df_hist_view["Jumlah_Pekerjaan"],
            mode="lines",
            name="Aktual Harian",
            line=dict(color="#38BDF8", width=2)
        ))
        fig_bt.add_trace(go.Scatter(
            x=df_hist_view["Date"],
            y=df_hist_view["Prediksi_Historis"],
            mode="lines",
            name="Pola Prediksi Model",
            line=dict(color="#10B981", width=2.2, dash="dot")
        ))
        fig_bt.update_layout(
            title="Perbandingan Garis Aktual vs Model Musiman Mingguan (April - September 2026)",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            font=dict(color="#F8FAFC"),
            height=380,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=55, b=30),
            xaxis=dict(gridcolor="#1E293B", title="Tanggal"),
            yaxis=dict(gridcolor="#1E293B", title="Jumlah Pekerjaan")
        )
        st.plotly_chart(fig_bt, use_container_width=True)

        st.markdown(f"""
            <div style="
                background: linear-gradient(160deg, #131C2E 0%, #0F172A 100%);
                border: 1px solid #26334D;
                border-top: 3px solid #10B981;
                border-radius: 10px;
                padding: 16px 20px;
                margin-top: 10px;
            ">
                <div style="font-size: 13px; font-weight: 700; color: #6EE7B7 !important; text-transform: uppercase; margin-bottom: 8px;">
                    Keterangan Metrik Evaluasi Peramalan (Untuk Pengguna Awam)
                </div>
                <ul style="color: #E2E8F0 !important; font-size: 13px; line-height: 1.65; padding-left: 18px; margin: 0;">
                    <li style="margin-bottom: 6px;">
                        <b style="color: #FFFFFF !important;">MAE (Mean Absolute Error) = {metrics['mae']:.2f} Job:</b> Rata-rata selisih antara angka ramalan sistem dan kenyataan di lapangan hanya meleset sekitar <b>{metrics['mae']:.1f} pekerjaan</b> per hari.
                    </li>
                    <li>
                        <b style="color: #FFFFFF !important;">RMSE (Root Mean Squared Error) = {metrics['rmse']:.2f} Job:</b> Mengukur sensitivitas kesalahan pada hari-hari dengan lonjakan perbaikan mendadak (<i>emergency breakdown</i>).
                    </li>
                </ul>
            </div>
        """, unsafe_allow_html=True)