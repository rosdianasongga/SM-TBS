import streamlit as st
import pandas as pd
from utils import (
    load_data,
    ingest_excel_file,
    clear_active_dataset,
    has_active_dataset,
    generate_sample_template_xlsx,
    render_page_guide,
    inject_card_css,
    render_stat_card,
)


COLUMN_DESCRIPTIONS = {
    "nip": "Nomor Induk Pegawai sebagai identitas unik setiap karyawan.",
    "nama": "Nama lengkap karyawan (staf kantor maupun teknisi lapangan).",
    "jabatan": "Posisi atau divisi kerja karyawan di PT Tama Buana Service.",
    "divisi": "Bagian unit kerja karyawan (Kantor atau Operasional Lapangan).",
    "tanggal": "Tanggal pencatatan aktivitas atau kehadiran karyawan.",
    "tanggal laporan": "Tanggal saat laporan pekerjaan lapangan dikirimkan.",
    "jam masuk": "Waktu karyawan melakukan absen mulai bekerja.",
    "jam keluar": "Waktu karyawan melakukan absen selesai bekerja.",
    "waktu": "Catatan stempel waktu pengiriman laporan atau absensi.",
    "lat masuk": "Titik koordinat lintang (GPS) lokasi saat karyawan absen masuk.",
    "lng masuk": "Titik koordinat bujur (GPS) lokasi saat karyawan absen masuk.",
    "lat keluar": "Titik koordinat lintang (GPS) lokasi saat karyawan absen keluar.",
    "lng keluar": "Titik koordinat bujur (GPS) lokasi saat karyawan absen keluar.",
    "latitude gps": "Titik koordinat lintang (GPS) lokasi pelaksanaan pekerjaan.",
    "longitude gps": "Titik koordinat bujur (GPS) lokasi pelaksanaan pekerjaan.",
    "status": "Keterangan kehadiran karyawan (Tepat Waktu, Terlambat, atau Izin).",
    "tipe lokasi": "Kategori tempat bekerja (Area Workshop Utama atau Lokasi Klien).",
    "lokasi": "Nama tempat atau area kerja tempat karyawan berada.",
    "aktivitas": "Jenis pekerjaan atau perbaikan unit yang dilakukan teknisi.",
    "keterangan": "Catatan tambahan terkait kehadiran atau kendala di lapangan."
}


def _get_human_description(col_name: str) -> str:
    """Mencocokkan nama kolom dengan penjelasan fungsi bisnisnya."""
    key = str(col_name).strip().lower()
    if key in COLUMN_DESCRIPTIONS:
        return COLUMN_DESCRIPTIONS[key]
    for k, desc in COLUMN_DESCRIPTIONS.items():
        if k in key:
            return desc
    return "Informasi pendukung catatan operasional karyawan."


def render():
    inject_card_css()

    st.title("Tahap 2. Data Acquisition & Data Understanding")
    st.caption("Input Dataset Excel (.xlsx), Unduh Template Uji, Pemeriksaan Profil Dataset, dan Validasi Kelengkapan Kolom (UAT-1.1)")
    render_page_guide("stage2")

    # ---------------------------------------------------------
    # PANEL INPUT DATASET (.XLSX) & TEMPLATE UJI
    # ---------------------------------------------------------
    st.subheader("2.0 Input & Manajemen Dataset Uji")

    col_up, col_tpl, col_act = st.columns([2.2, 1.1, 1.0])
    with col_up:
        uploaded_file = st.file_uploader(
            "Pilih File Dataset (.xlsx)",
            type=["xlsx"],
            help="Unggah file Excel yang berisi sheet Absensi dan Laporan_Pekerjaan.",
            key="uploader_dataset_xlsx"
        )

    if uploaded_file is not None:
        current_file = st.session_state.get("data_source_file")
        if current_file != uploaded_file.name or not has_active_dataset():
            ok, msg = ingest_excel_file(uploaded_file)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
                return

    with col_tpl:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Unduh Template (.xlsx)",
            data=generate_sample_template_xlsx(),
            file_name="Template_Dataset_Uji_TBS.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            help="Unduh contoh file Excel berformat baku untuk menguji seluruh fitur dashboard."
        )

    with col_act:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if has_active_dataset():
            if st.button("Hapus Dataset Aktif", type="secondary", use_container_width=True):
                clear_active_dataset(keep_raw=False)
                st.rerun()

    if not has_active_dataset():
        st.markdown("""
            <div style="
                background-color: #111827;
                border: 1px solid #26334D;
                border-left: 5px solid #F59E0B;
                padding: 18px 20px;
                border-radius: 8px;
                margin-top: 10px;
            ">
                <div style="font-size: 14.5px; font-weight: 700; color: #FCD34D !important; margin-bottom: 6px;">
                    Belum Ada Dataset yang Dimuat
                </div>
                <div style="font-size: 13px; color: #E2E8F0 !important; line-height: 1.6;">
                    Sistem tidak lagi menggunakan data bawaan secara otomatis. Silakan unggah file dataset operasional 
                    dalam format <b style="color:#FFFFFF !important;">.xlsx</b> melalui area <b style="color:#38BDF8 !important;">Pilih File Dataset (.xlsx)</b> di atas 
                    (atau unduh contoh format melalui tombol <b style="color:#6EE7B7 !important;">Unduh Template (.xlsx)</b>) 
                    untuk memulai pemeriksaan profil data dan menjalankan seluruh tahapan analisis (Tahap 3 sampai Tahap 9).
                </div>
            </div>
        """, unsafe_allow_html=True)
        return

    df_absensi, df_pekerjaan, err = load_data()
    if err:
        st.error(f"Gagal membaca sumber data: {err}")
        return

    # --- 1. Kalkulasi Dimensi Dasar ---
    rows_abs, cols_abs = df_absensi.shape
    rows_pek, cols_pek = df_pekerjaan.shape
    total_rows = rows_abs + rows_pek
    total_cols = cols_abs + cols_pek

    tgl_abs = pd.to_datetime(df_absensi.get("Tanggal"), errors="coerce").dropna()
    tgl_pek = pd.to_datetime(df_pekerjaan.get("Tanggal Laporan"), errors="coerce").dropna()
    all_dates = pd.concat([tgl_abs, tgl_pek])
    if not all_dates.empty:
        rentang_hari = (all_dates.max() - all_dates.min()).days + 1
        periode_str = f"{all_dates.min().strftime('%d %b %Y')} - {all_dates.max().strftime('%d %b %Y')}"
    else:
        rentang_hari = 0
        periode_str = "-"

    # --- 2. Kalkulasi Profil SDM & Operasional ---
    nip_abs = set(df_absensi["NIP"].dropna().astype(str)) if "NIP" in df_absensi.columns else set()
    nip_pek = set(df_pekerjaan["NIP"].dropna().astype(str)) if "NIP" in df_pekerjaan.columns else set()
    total_karyawan = len(nip_abs.union(nip_pek))

    jabatan_summary = "Mencakup Staf Kantor & Teknisi Lapangan"
    col_jab = next((c for c in df_absensi.columns if "jabatan" in c.lower() or "divisi" in c.lower()), None)
    if col_jab and "NIP" in df_absensi.columns:
        unique_emp = df_absensi[["NIP", col_jab]].drop_duplicates()
        counts_jab = unique_emp[col_jab].value_counts()
        jab_parts = [f"<b>{v}</b> {k}" for k, v in counts_jab.items()]
        if jab_parts:
            jabatan_summary = "Komposisi: " + ", ".join(jab_parts) + "."

    lokasi_summary = "Terbagi antara aktivitas Workshop dan Kunjungan Klien."
    col_lok = next((c for c in df_pekerjaan.columns if "tipe" in c.lower() or "lokasi" in c.lower()), None)
    if col_lok:
        counts_lok = df_pekerjaan[col_lok].dropna().value_counts()
        if not counts_lok.empty:
            lok_parts = [f"<b>{v}</b> {k}" for k, v in counts_lok.head(2).items()]
            lokasi_summary = "Sebaran: " + " &amp; ".join(lok_parts) + "."

    # --- 3. Kalkulasi Kualitas & Kelengkapan Data ---
    total_cells = df_absensi.size + df_pekerjaan.size
    missing_cells = int(df_absensi.isna().sum().sum() + df_pekerjaan.isna().sum().sum())
    completeness_pct = ((total_cells - missing_cells) / total_cells * 100) if total_cells > 0 else 0.0

    dup_abs = int(df_absensi.duplicated().sum())
    dup_pek = int(df_pekerjaan.duplicated().sum())
    total_dup = dup_abs + dup_pek

    gps_abs = int(df_absensi[["Lat Masuk", "Lng Masuk"]].dropna().shape[0]) if {"Lat Masuk", "Lng Masuk"}.issubset(df_absensi.columns) else 0
    gps_pek = int(df_pekerjaan[["Latitude GPS", "Longitude GPS"]].dropna().shape[0]) if {"Latitude GPS", "Longitude GPS"}.issubset(df_pekerjaan.columns) else 0
    total_gps = gps_abs + gps_pek

    st.markdown("---")

    # ---------------------------------------------------------
    # SECTION 1: KARTU PROFIL DATASET
    # ---------------------------------------------------------
    st.subheader("2.1 Ringkasan Ukuran & Cakupan Dataset")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card(
            title="Total Catatan Data",
            value=f"{total_rows:,} Baris",
            desc=f"Terdiri dari <b>{rows_abs:,}</b> catatan kehadiran dan <b>{rows_pek:,}</b> laporan pekerjaan."
        )
    with c2:
        render_stat_card(
            title="Jumlah Jenis Informasi",
            value=f"{total_cols} Kolom",
            desc=f"Mencakup <b>{cols_abs} kolom</b> tabel absensi &amp; <b>{cols_pek} kolom</b> tabel pekerjaan."
        )
    with c3:
        render_stat_card(
            title="Karyawan yang Tercatat",
            value=f"{total_karyawan} Orang",
            desc=jabatan_summary
        )
    with c4:
        render_stat_card(
            title="Periode Perekaman Data",
            value=f"{rentang_hari} Hari",
            desc=f"Rentang tanggal:<br><b>{periode_str}</b>"
        )

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_stat_card(
            title="Tabel Catatan Kehadiran",
            value=f"{rows_abs:,} Baris",
            desc=f"Memiliki <b>{cols_abs} kolom</b> berisi jam masuk, jam keluar, dan titik lokasi GPS."
        )
    with c6:
        render_stat_card(
            title="Tabel Aktivitas Lapangan",
            value=f"{rows_pek:,} Baris",
            desc=f"Memiliki <b>{cols_pek} kolom</b>. {lokasi_summary}"
        )
    with c7:
        badge_comp = '<span class="badge-ok">Lengkap</span>' if completeness_pct >= 95 else '<span class="badge-warn">Perlu Dirapikan</span>'
        render_stat_card(
            title="Kelengkapan Isi Data",
            value=f"{completeness_pct:.1f}%",
            desc=f"Terdapat <b>{missing_cells} kotak kosong</b> dari {total_cells:,} total isian data. {badge_comp}"
        )
    with c8:
        badge_dup = '<span class="badge-ok">Tidak Ada Ganda</span>' if total_dup == 0 else f'<span class="badge-warn">{total_dup} Data Ganda</span>'
        render_stat_card(
            title="Titik Lokasi GPS Valid",
            value=f"{total_gps:,} Titik",
            desc=f"Koordinat siap dipetakan. Kondisi data ganda: {badge_dup}"
        )

    status_ganda_txt = (
        "tidak ditemukan catatan ganda (duplikat)"
        if total_dup == 0
        else f"ditemukan <b>{total_dup} catatan ganda (duplikat)</b> yang akan dibersihkan otomatis pada Tahap 3 (Data Preparation)"
    )
    status_kosong_txt = (
        "seluruh kolom terisi penuh (100% lengkap)"
        if missing_cells == 0
        else f"terdapat <b>{missing_cells} bagian yang kosong</b> sehingga perlu disaring pada Tahap 3"
    )

    st.markdown(f"""
        <div style="
            background-color: #111827;
            border: 1px solid #26334D;
            border-left: 5px solid #10B981;
            padding: 14px 18px;
            border-radius: 8px;
            margin-top: 6px;
            margin-bottom: 18px;
        ">
            <div style="font-size: 13.5px; font-weight: 700; color: #6EE7B7 !important; margin-bottom: 4px;">
                Kesimpulan Pemeriksaan Awal (Data Readiness)
            </div>
            <div style="font-size: 13px; color: #E2E8F0 !important; line-height: 1.55;">
                File <b style="color:#FFFFFF !important;">{st.session_state.get('data_source_file', '-')}</b> berhasil dimuat dengan total 
                <b style="color:#FFFFFF !important;">{total_rows:,} catatan</b> dari <b style="color:#FFFFFF !important;">{total_karyawan} karyawan</b> 
                selama <b style="color:#FFFFFF !important;">{rentang_hari} hari</b> operasional. 
                Dari hasil pengecekan awal, {status_kosong_txt} dan {status_ganda_txt}. 
                Dataset ini dinyatakan <b style="color:#6EE7B7 !important;">LAYAK</b> untuk dilanjutkan ke tahap pembersihan dan analisis.
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ---------------------------------------------------------
    # SECTION 4: KAMUS KOLOM & CONTOH ISI DALAM BAHASA AWAM
    # ---------------------------------------------------------
    st.subheader("2.2 Penjelasan Fungsi Setiap Kolom & Contoh Data")
    st.caption("Tabel berikut menjelaskan kegunaan masing-masing kolom data agar mudah dipahami sebelum diolah.")

    tab_abs, tab_pek = st.tabs([
        f"Catatan Kehadiran ({rows_abs} Baris, {cols_abs} Kolom)",
        f"Laporan Pekerjaan Lapangan ({rows_pek} Baris, {cols_pek} Kolom)"
    ])

    with tab_abs:
        info_abs = pd.DataFrame({
            "No": range(1, cols_abs + 1),
            "Nama Kolom": df_absensi.columns,
            "Fungsi & Arti Kolom": [_get_human_description(c) for c in df_absensi.columns],
            "Format Isi": [
                "Angka / Koordinat" if pd.api.types.is_numeric_dtype(df_absensi[c]) else "Teks / Tanggal & Jam"
                for c in df_absensi.columns
            ],
            "Terisi": [int(df_absensi[c].notna().sum()) for c in df_absensi.columns],
            "Kosong": [int(df_absensi[c].isna().sum()) for c in df_absensi.columns],
            "Contoh Nilai": [str(df_absensi[c].dropna().iloc[0]) if df_absensi[c].notna().any() else "-" for c in df_absensi.columns]
        })
        st.dataframe(info_abs, use_container_width=True, hide_index=True)

        with st.expander("Lihat Sampel 5 Baris Pertama Catatan Kehadiran", expanded=True):
            st.dataframe(df_absensi.head(5), use_container_width=True, hide_index=True)

    with tab_pek:
        info_pek = pd.DataFrame({
            "No": range(1, cols_pek + 1),
            "Nama Kolom": df_pekerjaan.columns,
            "Fungsi & Arti Kolom": [_get_human_description(c) for c in df_pekerjaan.columns],
            "Format Isi": [
                "Angka / Koordinat" if pd.api.types.is_numeric_dtype(df_pekerjaan[c]) else "Teks / Tanggal & Jam"
                for c in df_pekerjaan.columns
            ],
            "Terisi": [int(df_pekerjaan[c].notna().sum()) for c in df_pekerjaan.columns],
            "Kosong": [int(df_pekerjaan[c].isna().sum()) for c in df_pekerjaan.columns],
            "Contoh Nilai": [str(df_pekerjaan[c].dropna().iloc[0]) if df_pekerjaan[c].notna().any() else "-" for c in df_pekerjaan.columns]
        })
        st.dataframe(info_pek, use_container_width=True, hide_index=True)

        with st.expander("Lihat Sampel 5 Baris Pertama Laporan Pekerjaan Lapangan", expanded=True):
            st.dataframe(df_pekerjaan.head(5), use_container_width=True, hide_index=True)