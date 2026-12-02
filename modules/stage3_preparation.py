import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from utils import load_data, render_page_guide, inject_card_css, render_stat_card


_MISSING_TOKENS = {"", "-", "--", "none", "null", "nan", "nat", "n/a", "na", "<na>"}


def _is_missing_series(s: pd.Series) -> pd.Series:
    norm = s.apply(lambda v: "" if v is None else str(v)).str.strip().str.lower()
    return s.isna() | norm.isin(_MISSING_TOKENS)


def _count_missing_cells(df: pd.DataFrame) -> int:
    if not isinstance(df, pd.DataFrame) or df.empty:
        return 0
    total = 0
    for col in df.columns:
        total += int(_is_missing_series(df[col]).sum())
    return total


def _run_detailed_cleaning(df_raw: pd.DataFrame, table_type: str):
    """
    Menjalankan pembersihan langkah demi langkah dan menyimpan jejak (trace)
    perubahan pada setiap tahapan agar pengguna bisa menelusuri prosesnya.
    """
    trace = {}
    df = df_raw.copy()
    trace["step0_raw"] = df.copy()
    initial_rows = len(df)
    initial_nulls = _count_missing_cells(df)

    # --- LANGKAH 1: Hapus baris kosong total & baris duplikat ---
    df = df.dropna(how="all")
    dup_mask = df.duplicated(keep="first")
    df_duplicates = df[dup_mask].copy()
    dup_removed = int(dup_mask.sum())
    df = df[~dup_mask].reset_index(drop=True)
    trace["step1_after_dedup"] = df.copy()
    trace["duplicates_found"] = df_duplicates

    # --- LANGKAH 2: Normalisasi teks (hapus spasi berlebih & token kosong / 'None' / '-') ---
    text_changes = []
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            before_series = df[col].apply(lambda v: "" if v is None else str(v))
            stripped = before_series.str.strip()
            missing_mask = _is_missing_series(df[col])
            cleaned_series = pd.Series(
                np.where(missing_mask, np.nan, stripped),
                index=df.index,
                dtype=object,
            )

            changed_idx = before_series[before_series != cleaned_series.fillna("")].index
            for idx in changed_idx[:5]:
                text_changes.append({
                    "Kolom": col,
                    "Sebelum Dirapikan": repr(before_series.loc[idx]),
                    "Sesudah Dirapikan": repr(cleaned_series.loc[idx]),
                })
            df[col] = cleaned_series
    trace["step2_after_text"] = df.copy()
    trace["text_examples"] = pd.DataFrame(text_changes).drop_duplicates().head(6)

    # --- LANGKAH 3: Validasi Koordinat GPS ---
    if table_type == "absensi":
        gps_cols = [c for c in ["Lat Masuk", "Lng Masuk", "Lat Keluar", "Lng Keluar"] if c in df.columns]
        req_gps = [c for c in ["Lat Masuk", "Lng Masuk"] if c in df.columns]
    else:
        gps_cols = [c for c in ["Latitude GPS", "Longitude GPS"] if c in df.columns]
        req_gps = gps_cols

    for c in gps_cols:
        clean_num_str = np.where(_is_missing_series(df[c]), np.nan, df[c].apply(lambda v: "" if v is None else str(v).strip()))
        df[c] = pd.to_numeric(clean_num_str, errors="coerce")

    if req_gps:
        bad_gps_mask = df[req_gps].isna().any(axis=1)
        df_bad_gps = df[bad_gps_mask].copy()
        missing_coord_rows = int(bad_gps_mask.sum())
        df = df[~bad_gps_mask].reset_index(drop=True)
    else:
        df_bad_gps = pd.DataFrame()
        missing_coord_rows = 0

    trace["step3_after_gps"] = df.copy()
    trace["bad_gps_found"] = df_bad_gps

    # --- LANGKAH 4: Penyeragaman Format Tanggal & Jam ---
    date_col = "Tanggal" if table_type == "absensi" else next((c for c in df.columns if "tanggal" in c.lower()), None)
    date_comparison = pd.DataFrame()
    invalid_date = 0

    if date_col and date_col in df.columns:
        raw_date_sample = df[date_col].apply(lambda v: "" if v is None else str(v)).copy()
        parsed_date = pd.to_datetime(df[date_col], errors="coerce")
        invalid_date = int(parsed_date.isna().sum())

        valid_mask = parsed_date.notna()
        formatted_date = parsed_date.dt.strftime("%Y-%m-%d")

        comp_df = pd.DataFrame({
            "Format Tanggal Asli (Mentah)": raw_date_sample[valid_mask],
            "Format Tanggal Standar (Sistem)": formatted_date[valid_mask],
        }).drop_duplicates().head(6)
        date_comparison = comp_df

        df = df[valid_mask].reset_index(drop=True)
        df[date_col] = formatted_date[valid_mask].reset_index(drop=True)

    if table_type == "absensi":
        for time_col in ["Jam Masuk", "Jam Keluar"]:
            if time_col in df.columns:
                is_miss = _is_missing_series(df[time_col])
                parsed_time = pd.Series(
                    pd.to_datetime(
                        np.where(is_miss, np.nan, df[time_col].apply(lambda v: "" if v is None else str(v).strip())),
                        errors="coerce",
                    ),
                    index=df.index,
                )
                clean_time = np.where(
                    parsed_time.notna(),
                    parsed_time.dt.strftime("%H:%M:%S"),
                    np.where(is_miss, np.nan, df[time_col].apply(lambda v: "" if v is None else str(v).strip()).str.slice(0, 8)),
                )
                df[time_col] = pd.Series(clean_time, index=df.index, dtype=object)

    trace["step4_after_date"] = df.copy()
    trace["date_comparison"] = date_comparison

    # --- LANGKAH 5: Penanganan Nilai Kosong ('None', 'nan', '-') Secara Bersih ---
    null_filled_count = _count_missing_cells(df)
    for col in df.columns:
        col_low = str(col).strip().lower()
        miss_mask = _is_missing_series(df[col])
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            default_label = "Tidak Tercatat"
            if "jam" in col_low or "waktu" in col_low:
                default_label = "Belum Tercatat"
            elif any(k in col_low for k in ["lokasi", "keterangan", "aktivitas", "catatan"]):
                default_label = "Tidak Tercatat"
            cleaned_col = df[col].apply(lambda v: "" if v is None else str(v).strip())
            df[col] = pd.Series(
                np.where(miss_mask, default_label, cleaned_col),
                index=df.index,
                dtype=object,
            )

    trace["step5_final"] = df.copy()
    final_nulls = _count_missing_cells(df)

    stats = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "removed_rows": initial_rows - len(df),
        "dup_removed": dup_removed,
        "missing_coord_rows": missing_coord_rows,
        "invalid_date": invalid_date,
        "initial_nulls": initial_nulls,
        "null_filled": null_filled_count,
        "final_nulls": final_nulls,
    }
    return df, stats, trace


def render():
    inject_card_css()

    st.title("Tahap 3. Data Preparation & Cleaning")
    st.caption("Pembersihan Data Mentah, Validasi GPS, dan Standardisasi Format Waktu")
    render_page_guide("stage3")

    df_abs_raw, df_pek_raw, err = load_data()
    if err:
        st.error(f"Gagal memuat sumber data: {err}")
        return

    df_abs_clean, stat_abs, trace_abs = _run_detailed_cleaning(df_abs_raw, "absensi")
    df_pek_clean, stat_pek, trace_pek = _run_detailed_cleaning(df_pek_raw, "pekerjaan")

    st.session_state["df_absensi_clean"] = df_abs_clean
    st.session_state["df_pekerjaan_clean"] = df_pek_clean

    pilih_tabel = st.radio(
        "Pilih Dataset yang Ingin Diperiksa:",
        ["Catatan Kehadiran (Absensi)", "Laporan Pekerjaan Lapangan"],
        horizontal=True,
    )

    if pilih_tabel == "Catatan Kehadiran (Absensi)":
        active_stat = stat_abs
        active_trace = trace_abs
    else:
        active_stat = stat_pek
        active_trace = trace_pek

    retention_pct = (
        (active_stat["final_rows"] / active_stat["initial_rows"] * 100.0)
        if active_stat["initial_rows"] > 0 else 0.0
    )

    tab_sebelum, tab_proses, tab_sesudah, tab_visual = st.tabs([
        "1. Sebelum Cleaning",
        "2. Proses Cleaning",
        "3. Sesudah Cleaning",
        "4. Perbandingan Visual",
    ])

    with tab_sebelum:
        st.subheader("Kondisi Data Mentah (Sebelum Cleaning)")
        st.caption("Gambaran data asli saat pertama kali dibaca dari file Excel sebelum dilakukan penyaringan.")

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_stat_card(
                title="Jumlah Baris Awal",
                value=f"{active_stat['initial_rows']:,} Baris",
                desc="Total seluruh rekaman mentah yang masuk dari file sumber.",
            )
        with b2:
            render_stat_card(
                title="Jumlah Kolom Awal",
                value=f"{active_trace['step0_raw'].shape[1]} Kolom",
                desc="Struktur atribut bawaan tabel sebelum diproses sistem.",
            )
        with b3:
            render_stat_card(
                title="Baris Tanpa Koordinat GPS",
                value=f"{active_stat['missing_coord_rows']} Baris",
                desc="Rekaman tanpa titik lintang/bujur (misalnya status Izin, Sakit, atau Cuti).",
            )
        with b4:
            render_stat_card(
                title="Total Sel Kosong & Duplikat",
                value=f"{active_stat['initial_nulls']} Sel / {active_stat['dup_removed']} Dup",
                desc="Jumlah kotak kosong/strip keseluruhan dan baris ganda identik.",
            )

        st.markdown("**Tabel Data Mentah (Sebelum Cleaning):**")
        st.dataframe(active_trace["step0_raw"], use_container_width=True, height=380, hide_index=True)

    with tab_proses:
        st.subheader("Alur & Bukti Proses Cleaning (5 Langkah Berurutan)")
        st.caption("Penelusuran langkah demi langkah bagaimana sistem menyaring dan merapikan data mentah.")

        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            sisa_1 = len(active_trace["step1_after_dedup"])
            render_stat_card(
                title="Langkah 1: Hapus Ganda",
                value=f"{sisa_1} Baris",
                desc=f"Menghapus <b>{active_stat['dup_removed']}</b> baris duplikat identik.",
            )
        with p2:
            sisa_2 = len(active_trace["step2_after_text"])
            render_stat_card(
                title="Langkah 2: Rapikan Teks",
                value=f"{sisa_2} Baris",
                desc="Membersihkan spasi berlebih serta token kosong ('None' / 'nan' / '-').",
            )
        with p3:
            sisa_3 = len(active_trace["step3_after_gps"])
            render_stat_card(
                title="Langkah 3: Validasi GPS",
                value=f"{sisa_3} Baris",
                desc=f"Menyaring <b>{active_stat['missing_coord_rows']}</b> baris yang koordinat utamanya kosong.",
            )
        with p4:
            sisa_4 = len(active_trace["step4_after_date"])
            render_stat_card(
                title="Langkah 4: Format Waktu",
                value="YYYY-MM-DD",
                desc=f"Menyeragamkan tanggal pada <b>{sisa_4}</b> baris valid.",
            )
        with p5:
            render_stat_card(
                title="Langkah 5: Rapikan Kosong",
                value=f"{active_stat['null_filled']} Sel",
                desc="Mengganti nilai 'None', 'nan', dan '-' dengan label standar yang jelas.",
            )

        st.markdown("---")

        col_log1, col_log2 = st.columns(2)
        with col_log1:
            st.markdown("**Bukti Standardisasi Format Tanggal:**")
            if not active_trace["date_comparison"].empty:
                st.dataframe(active_trace["date_comparison"], use_container_width=True, hide_index=True)
            else:
                st.info("Seluruh format tanggal sudah sesuai standar YYYY-MM-DD.")

            if not active_trace["text_examples"].empty:
                st.markdown("**Contoh Teks yang Dirapikan:**")
                st.dataframe(active_trace["text_examples"], use_container_width=True, hide_index=True)

        with col_log2:
            st.markdown("**Daftar Baris yang Disaring / Dibuang Saat Cleaning:**")
            if not active_trace["bad_gps_found"].empty:
                st.caption(
                    f"Sebanyak {len(active_trace['bad_gps_found'])} baris berikut disaring pada Langkah 3 karena tidak memiliki koordinat GPS (Izin/Sakit/Cuti/GPS Kosong):"
                )
                st.dataframe(active_trace["bad_gps_found"], use_container_width=True, height=280, hide_index=True)
            elif not active_trace["duplicates_found"].empty:
                st.caption(f"Sebanyak {len(active_trace['duplicates_found'])} baris duplikat dihapus:")
                st.dataframe(active_trace["duplicates_found"], use_container_width=True, height=280, hide_index=True)
            else:
                st.markdown("""
                    <div style="
                        background-color: #111827;
                        border: 1px solid #26334D;
                        border-left: 4px solid #10B981;
                        padding: 14px 16px;
                        border-radius: 8px;
                        font-size: 13px;
                        color: #E2E8F0 !important;
                        line-height: 1.55;
                    ">
                        <b style="color: #6EE7B7 !important;">Tidak Ada Baris yang Dibuang:</b><br>
                        Seluruh baris pada tabel ini memiliki koordinat GPS numerik yang lengkap dan tidak mengandung duplikat.
                    </div>
                """, unsafe_allow_html=True)

    with tab_sesudah:
        st.subheader("Hasil Akhir Data Bersih (Sesudah Cleaning)")
        st.caption("Dataset yang telah lolos validasi dan siap dipakai untuk analisis kecepatan, klaster DBSCAN, dan prediksi.")

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            render_stat_card(
                title="Jumlah Baris Bersih",
                value=f"{active_stat['final_rows']:,} Baris",
                desc="Total rekaman valid yang siap diproses pada tahap analisis.",
            )
        with a2:
            render_stat_card(
                title="Persentase Data Lolos",
                value=f"{retention_pct:.1f}%",
                desc=f"Sebanyak <b>{active_stat['removed_rows']} baris</b> disaring karena tidak memiliki GPS aktif.",
            )
        with a3:
            render_stat_card(
                title="Sisa Sel Kosong",
                value=f"{active_stat['final_nulls']} Sel",
                desc="Seluruh nilai 'None', 'nan', dan '-' sudah dibersihkan ke format standar.",
            )
        with a4:
            render_stat_card(
                title="Status Kesiapan Data",
                value="Siap Analisis",
                desc="Format tanggal, jam, teks, dan koordinat GPS telah 100% seragam.",
            )

        st.markdown("**Tabel Data Bersih (Sesudah Cleaning):**")
        st.dataframe(active_trace["step5_final"], use_container_width=True, height=380, hide_index=True)

    with tab_visual:
        st.subheader("Perbandingan Visual (Sebelum vs Sesudah Cleaning)")
        st.caption("Visualisasi perbandingan metrik kualitas data dan jejak penyaringan baris di setiap tahap.")

        v1, v2 = st.columns(2)

        with v1:
            fig_comp = go.Figure(data=[
                go.Bar(
                    name="Sebelum Cleaning",
                    x=["Total Baris Data", "Koordinat GPS Valid", "Sel Kosong", "Baris Duplikat"],
                    y=[
                        active_stat["initial_rows"],
                        active_stat["initial_rows"] - active_stat["missing_coord_rows"],
                        active_stat["initial_nulls"],
                        active_stat["dup_removed"],
                    ],
                    text=[
                        active_stat["initial_rows"],
                        active_stat["initial_rows"] - active_stat["missing_coord_rows"],
                        active_stat["initial_nulls"],
                        active_stat["dup_removed"],
                    ],
                    textposition="outside",
                    marker_color="#64748B",
                ),
                go.Bar(
                    name="Sesudah Cleaning",
                    x=["Total Baris Data", "Koordinat GPS Valid", "Sel Kosong", "Baris Duplikat"],
                    y=[
                        active_stat["final_rows"],
                        active_stat["final_rows"],
                        active_stat["final_nulls"],
                        0,
                    ],
                    text=[
                        active_stat["final_rows"],
                        active_stat["final_rows"],
                        active_stat["final_nulls"],
                        0,
                    ],
                    textposition="outside",
                    marker_color="#38BDF8",
                ),
            ])
            fig_comp.update_layout(
                title="Perbandingan Kualitas Data (Sebelum vs Sesudah)",
                barmode="group",
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                font=dict(color="#F8FAFC"),
                height=400,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=65, b=25),
                yaxis=dict(gridcolor="#1E293B", zerolinecolor="#1E293B"),
            )
            st.plotly_chart(fig_comp, use_container_width=True)

        with v2:
            step_labels = [
                "0. Data Awal",
                "1. Hapus Duplikat",
                "2. Rapikan Teks",
                "3. Validasi GPS",
                "4-5. Hasil Akhir",
            ]
            step_counts = [
                active_stat["initial_rows"],
                len(active_trace["step1_after_dedup"]),
                len(active_trace["step2_after_text"]),
                len(active_trace["step3_after_gps"]),
                active_stat["final_rows"],
            ]
            fig_flow = go.Figure(data=[
                go.Scatter(
                    x=step_labels,
                    y=step_counts,
                    mode="lines+markers+text",
                    text=[f"{c} Baris" for c in step_counts],
                    textposition="top center",
                    line=dict(color="#38BDF8", width=3),
                    marker=dict(size=10, color="#0F172A", line=dict(color="#38BDF8", width=3)),
                )
            ])
            max_y = max(step_counts) if step_counts else 10
            fig_flow.update_layout(
                title="Jejak Jumlah Baris Data di Setiap Tahap Cleaning",
                paper_bgcolor="#111827",
                plot_bgcolor="#111827",
                font=dict(color="#F8FAFC"),
                height=400,
                margin=dict(l=20, r=20, t=65, b=25),
                yaxis=dict(
                    range=[0, max_y * 1.25],
                    gridcolor="#1E293B",
                    zerolinecolor="#1E293B",
                    title="Jumlah Baris",
                ),
                xaxis=dict(gridcolor="#1E293B"),
            )
            st.plotly_chart(fig_flow, use_container_width=True)