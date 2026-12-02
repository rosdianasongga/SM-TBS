import io
import os
import streamlit as st
import pandas as pd
import numpy as np


def calculate_haversine(lat1, lon1, lat2, lon2):
    """Menghitung jarak permukaan bumi (km) antara dua titik koordinat GPS."""
    r = 6371.0
    lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
    lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return r * c


def _read_excel_sheet_smart(excel_file: pd.ExcelFile, sheet_name: str) -> pd.DataFrame:
    """Membaca sheet Excel dan otomatis mendeteksi baris header tabel yang sebenarnya."""
    raw = pd.read_excel(excel_file, sheet_name=sheet_name, header=None)
    header_row = 0
    keywords = ["nip", "nama", "jabatan", "tanggal", "jam", "lat", "lng", "lokasi", "status"]

    for idx in range(min(15, len(raw))):
        row_vals = [str(v).strip().lower() for v in raw.iloc[idx].values if pd.notna(v)]
        matches = sum(any(kw in val for kw in keywords) for val in row_vals)
        if matches >= 3:
            header_row = idx
            break

    df = pd.read_excel(excel_file, sheet_name=sheet_name, header=header_row)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def ingest_excel_file(uploaded_file) -> tuple[bool, str]:
    """
    Membaca file Excel (.xlsx) yang diunggah pengguna, memvalidasi sheet dan kolom utama,
    lalu menyimpannya ke st.session_state sebagai sumber data aktif.
    """
    try:
        xl = pd.ExcelFile(uploaded_file)
        sheets = xl.sheet_names
        if not sheets:
            return False, "File Excel tidak memiliki sheet yang dapat dibaca."

        sheet_abs = next((s for s in sheets if "absen" in s.lower()), sheets[0])
        sheet_pek = next(
            (s for s in sheets if "kerja" in s.lower() or "lap" in s.lower()),
            sheets[1] if len(sheets) > 1 else sheets[0]
        )

        df_absensi = _read_excel_sheet_smart(xl, sheet_abs)
        df_pekerjaan = _read_excel_sheet_smart(xl, sheet_pek) if len(sheets) > 1 else df_absensi.copy()

        required_cols_abs = {"NIP", "Nama", "Tanggal"}
        missing_req = required_cols_abs - set(df_absensi.columns)
        if missing_req:
            return False, f"Kolom wajib tidak ditemukan pada sheet '{sheet_abs}': {', '.join(sorted(missing_req))}."

        clear_active_dataset(keep_raw=True)

        st.session_state["raw_absensi"] = df_absensi
        st.session_state["raw_pekerjaan"] = df_pekerjaan
        st.session_state["data_source_label"] = "Input Dataset Pengguna"
        st.session_state["data_source_file"] = getattr(uploaded_file, "name", "dataset_uji.xlsx")
        return True, f"Dataset '{st.session_state['data_source_file']}' berhasil dimuat."
    except Exception as e:
        return False, f"Gagal memproses file Excel: {e}"


def clear_active_dataset(keep_raw: bool = False):
    """Menghapus dataset aktif dan seluruh hasil analisis turunan dari memori sesi."""
    derived_keys = [
        "df_absensi_clean",
        "df_pekerjaan_clean",
        "df_features",
        "df_anomaly_results",
        "df_dbscan_results",
        "df_forecast_future",
    ]
    for k in derived_keys:
        st.session_state.pop(k, None)

    if not keep_raw:
        for k in ["raw_absensi", "raw_pekerjaan", "data_source_label", "data_source_file"]:
            st.session_state.pop(k, None)


def has_active_dataset() -> bool:
    """Mengecek apakah pengguna sudah mengunggah dataset."""
    return (
        "raw_absensi" in st.session_state
        and isinstance(st.session_state["raw_absensi"], pd.DataFrame)
        and not st.session_state["raw_absensi"].empty
    )


def load_data():
    """Mengambil dataset aktif dari st.session_state (tanpa membaca file bawaan hardcode)."""
    if not has_active_dataset():
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            "Belum ada dataset yang diunggah. Silakan unggah file dataset (.xlsx) pada menu Tahap 2 (Data Acquisition)."
        )

    df_absensi = st.session_state["raw_absensi"].copy()
    df_pekerjaan = st.session_state.get("raw_pekerjaan", df_absensi).copy()
    return df_absensi, df_pekerjaan, None


def generate_sample_template_xlsx() -> bytes:
    """Membuat file template Excel (.xlsx) berisi sheet Absensi & Laporan_Pekerjaan siap uji."""
    df_abs_sample = pd.DataFrame([
        {"NIP": "TBS-001", "Nama": "Budi Santoso", "Jabatan": "Teknisi", "Tanggal": "2026-10-01", "Jam Masuk": "07:55:00", "Lat Masuk": -0.50210, "Lng Masuk": 117.15360, "Jam Keluar": "17:05:00", "Lat Keluar": -0.50215, "Lng Keluar": 117.15365, "Status": "Tepat Waktu", "Lokasi": "Workshop Samarinda"},
        {"NIP": "TBS-002", "Nama": "Andi Pratama", "Jabatan": "Teknisi", "Tanggal": "2026-10-01", "Jam Masuk": "08:20:00", "Lat Masuk": -0.50212, "Lng Masuk": 117.15362, "Jam Keluar": "17:15:00", "Lat Keluar": -0.52100, "Lng Keluar": 117.13500, "Status": "Terlambat", "Lokasi": "Jobsite Loa Janan"},
        {"NIP": "TBS-003", "Nama": "Rina Marlina", "Jabatan": "Admin", "Tanggal": "2026-10-01", "Jam Masuk": "07:50:00", "Lat Masuk": -0.50210, "Lng Masuk": 117.15360, "Jam Keluar": "17:00:00", "Lat Keluar": -0.50210, "Lng Keluar": 117.15360, "Status": "Tepat Waktu", "Lokasi": "Kantor Utama"},
        {"NIP": "TBS-004", "Nama": "Hendra Wijaya", "Jabatan": "Manager Teknisi", "Tanggal": "2026-10-01", "Jam Masuk": "07:45:00", "Lat Masuk": -0.50211, "Lng Masuk": 117.15361, "Jam Keluar": "17:30:00", "Lat Keluar": -0.50211, "Lng Keluar": 117.15361, "Status": "Tepat Waktu", "Lokasi": "Workshop Samarinda"},
        {"NIP": "TBS-001", "Nama": "Budi Santoso", "Jabatan": "Teknisi", "Tanggal": "2026-10-01", "Jam Masuk": "07:55:00", "Lat Masuk": -0.50210, "Lng Masuk": 117.15360, "Jam Keluar": "17:05:00", "Lat Keluar": -0.50215, "Lng Keluar": 117.15365, "Status": "Tepat Waktu", "Lokasi": "Workshop Samarinda"},
        {"NIP": "TBS-002", "Nama": "Andi Pratama", "Jabatan": "Teknisi", "Tanggal": "2026-10-02", "Jam Masuk": "08:00:00", "Lat Masuk": -0.50210, "Lng Masuk": 117.15360, "Jam Keluar": "08:10:00", "Lat Keluar": -0.41480, "Lng Keluar": 116.98900, "Status": "Tepat Waktu", "Lokasi": "Jobsite Tenggarong"},
        {"NIP": "TBS-001", "Nama": "Budi Santoso", "Jabatan": "Teknisi", "Tanggal": "2026-10-02", "Jam Masuk": "07:58:00", "Lat Masuk": -0.50210, "Lng Masuk": 117.15360, "Jam Keluar": "17:02:00", "Lat Keluar": -0.50210, "Lng Keluar": 117.15360, "Status": "Tepat Waktu", "Lokasi": "Workshop Samarinda"},
        {"NIP": "TBS-003", "Nama": "Rina Marlina", "Jabatan": "Admin", "Tanggal": "2026-10-02", "Jam Masuk": "08:05:00", "Lat Masuk": -0.50210, "Lng Masuk": 117.15360, "Jam Keluar": "17:01:00", "Lat Keluar": -0.50210, "Lng Keluar": 117.15360, "Status": "Terlambat", "Lokasi": "Kantor Utama"},
        {"NIP": "TBS-005", "Nama": "Dedi Kurniawan", "Jabatan": "Teknisi", "Tanggal": "2026-10-03", "Jam Masuk": "08:00:00", "Lat Masuk": -0.55120, "Lng Masuk": 117.11800, "Jam Keluar": "17:10:00", "Lat Keluar": -0.55125, "Lng Keluar": 117.11805, "Status": "Tepat Waktu", "Lokasi": "Titik Singgah Acak"},
        {"NIP": "TBS-004", "Nama": "Hendra Wijaya", "Jabatan": "Manager Teknisi", "Tanggal": "2026-10-03", "Jam Masuk": "07:50:00", "Lat Masuk": -0.50211, "Lng Masuk": 117.15361, "Jam Keluar": "17:15:00", "Lat Keluar": -0.50211, "Lng Keluar": 117.15361, "Status": "Tepat Waktu", "Lokasi": "Workshop Samarinda"},
    ])

    df_pek_sample = pd.DataFrame([
        {"NIP": "TBS-001", "Nama": "Budi Santoso", "Jabatan": "Teknisi", "Tanggal Laporan": "2026-10-01", "Waktu": "09:15:00", "Tipe Lokasi": "Area Workshop", "Latitude GPS": -0.50210, "Longitude GPS": 117.15360, "Aktivitas": "Overhaul Engine Excavator PC200"},
        {"NIP": "TBS-002", "Nama": "Andi Pratama", "Jabatan": "Teknisi", "Tanggal Laporan": "2026-10-01", "Waktu": "10:30:00", "Tipe Lokasi": "Area Klien", "Latitude GPS": -0.52100, "Longitude GPS": 117.13500, "Aktivitas": "Perbaikan Sistem Hidrolik Dump Truck"},
        {"NIP": "TBS-001", "Nama": "Budi Santoso", "Jabatan": "Teknisi", "Tanggal Laporan": "2026-10-01", "Waktu": "14:00:00", "Tipe Lokasi": "Area Workshop", "Latitude GPS": -0.50210, "Longitude GPS": 117.15360, "Aktivitas": "Penggantian Filter & Oli Transmisi"},
        {"NIP": "TBS-004", "Nama": "Hendra Wijaya", "Jabatan": "Manager Teknisi", "Tanggal Laporan": "2026-10-01", "Waktu": "11:00:00", "Tipe Lokasi": "Area Workshop", "Latitude GPS": -0.50211, "Longitude GPS": 117.15361, "Aktivitas": "Inspeksi Kualitas Perbaikan Unit"},
        {"NIP": "TBS-002", "Nama": "Andi Pratama", "Jabatan": "Teknisi", "Tanggal Laporan": "2026-10-02", "Waktu": "09:45:00", "Tipe Lokasi": "Area Klien", "Latitude GPS": -0.41480, "Longitude GPS": 116.98900, "Aktivitas": "Troubleshooting Kelistrikan Alat Berat"},
        {"NIP": "TBS-001", "Nama": "Budi Santoso", "Jabatan": "Teknisi", "Tanggal Laporan": "2026-10-02", "Waktu": "10:15:00", "Tipe Lokasi": "Area Klien", "Latitude GPS": -0.52100, "Longitude GPS": 117.13500, "Aktivitas": "Servis Berkala 500 Jam"},
        {"NIP": "TBS-005", "Nama": "Dedi Kurniawan", "Jabatan": "Teknisi", "Tanggal Laporan": "2026-10-03", "Waktu": "09:30:00", "Tipe Lokasi": "Area Klien", "Latitude GPS": -0.55120, "Longitude GPS": 117.11800, "Aktivitas": "Pengecekan Pompa Bahan Bakar"},
        {"NIP": "TBS-001", "Nama": "Budi Santoso", "Jabatan": "Teknisi", "Tanggal Laporan": "2026-10-03", "Waktu": "13:30:00", "Tipe Lokasi": "Area Workshop", "Latitude GPS": -0.50210, "Longitude GPS": 117.15360, "Aktivitas": "Welding Bucket Loader"},
        {"NIP": "TBS-002", "Nama": "Andi Pratama", "Jabatan": "Teknisi", "Tanggal Laporan": "2026-10-04", "Waktu": "10:00:00", "Tipe Lokasi": "Area Klien", "Latitude GPS": -0.52100, "Longitude GPS": 117.13500, "Aktivitas": "Kalibrasi Sensor Tekanan"},
        {"NIP": "TBS-005", "Nama": "Dedi Kurniawan", "Jabatan": "Teknisi", "Tanggal Laporan": "2026-10-04", "Waktu": "15:10:00", "Tipe Lokasi": "Area Workshop", "Latitude GPS": -0.50210, "Longitude GPS": 117.15360, "Aktivitas": "Perakitan Komponen Alternator"},
    ])

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_abs_sample.to_excel(writer, sheet_name="Absensi", index=False)
        df_pek_sample.to_excel(writer, sheet_name="Laporan_Pekerjaan", index=False)
    return buf.getvalue()


def generate_hrd_report_xlsx(
    df_ringkasan: pd.DataFrame,
    df_disiplin: pd.DataFrame,
    df_anomali: pd.DataFrame,
    df_leaderboard: pd.DataFrame
) -> bytes:
    """Mengekspor Paket Laporan HRD multi-sheet (.xlsx) siap tindak lanjut."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_ringkasan.to_excel(writer, sheet_name="1_Ringkasan_Eksekutif", index=False)
        df_disiplin.to_excel(writer, sheet_name="2_Rekap_Kedisiplinan", index=False)
        df_anomali.to_excel(writer, sheet_name="3_Anomali_GPS", index=False)
        df_leaderboard.to_excel(writer, sheet_name="4_Produktivitas_Teknisi", index=False)
    return buf.getvalue()


# =========================================================
# PANDUAN HALAMAN RAMAH PENGGUNA AWAM
# =========================================================

PAGE_GUIDES = {
    "stage1": {
        "judul": "Apa Tujuan Sistem Analitik SM 1 Ini?",
        "deskripsi": (
            "Halaman ini menjelaskan latar belakang masalah operasional di PT Tama Buana Service. "
            "Sistem ini dirancang untuk mengolah catatan absensi GPS dan laporan pekerjaan teknisi lapangan "
            "agar HRD dan manajemen dapat mendeteksi anomali perpindahan lokasi, memetakan area kerja aktif, "
            "serta memprediksi jam sibuk permintaan servis."
        ),
        "cara_baca": "Pelajari target solusi dan daftar skenario pengujian (UAT) yang menjadi acuan keberhasilan sistem."
    },
    "stage2": {
        "judul": "Apa itu Tahap Data Acquisition & Data Understanding?",
        "deskripsi": (
            "Tahap ini adalah proses pengambilan data mentah dari sumber aktif (unggah file Excel .xlsx) "
            "serta pemeriksaan profil awal data: berapa banyak baris catatan, jumlah kolom, jenis informasi yang tersimpan, "
            "dan kelengkapan isinya sebelum diolah lebih lanjut."
        ),
        "cara_baca": "Unggah file dataset (.xlsx) Anda atau unduh template contoh, lalu periksa kartu ringkasan dan pratinjau tabel."
    },
    "stage3": {
        "judul": "Mengapa Data Perlu Dibersihkan (Data Preparation)?",
        "deskripsi": (
            "Data mentah dari lapangan sering mengandung catatan ganda (duplikat), format jam yang tidak seragam, "
            "atau koordinat GPS yang kosong. Tahap ini menyaring dan merapikan data agar hasil perhitungan kecepatan "
            "dan pemetaan lokasi menjadi akurat."
        ),
        "cara_baca": "Bandingkan jumlah data sebelum dan sesudah pembersihan untuk melihat berapa banyak data bermasalah yang disaring."
    },
    "stage4": {
        "judul": "Apa itu Exploratory Data Analysis (EDA)?",
        "deskripsi": (
            "EDA adalah proses membaca pola umum dari data yang sudah bersih melalui grafik sederhana dan peta lokasi daerah, "
            "seperti perbandingan jumlah kehadiran tepat waktu dan terlambat serta jam ramai absen masuk."
        ),
        "cara_baca": "Amati grafik batang, peta lokasi daerah, dan simpan ringkasan temuan Anda pada kotak Catatan Temuan (Insight Log)."
    },
    "stage5": {
        "judul": "Apa yang Dilakukan pada Tahap Feature Engineering?",
        "deskripsi": (
            "Koordinat GPS dan jam absensi mentah belum bisa langsung menunjukkan kecepatan gerak karyawan. "
            "Di tahap ini, sistem menghitung jarak lurus antar-titik (Metode Haversine) dan selisih waktu absen "
            "untuk menghasilkan kecepatan perpindahan (km/jam)."
        ),
        "cara_baca": "Pilih catatan perpindahan pada Verifikasi Hitungan Manual untuk membandingkan hasil sistem dengan hitungan rumus."
    },
    "stage6": {
        "judul": "Bagaimana Cara Kerja Deteksi Anomali Kecepatan?",
        "deskripsi": (
            "Sistem memeriksa kecepatan perpindahan antara dua titik absensi berurutan. Jika kecepatan melebihi "
            "batas wajar kendaraan darat (> 120 km/jam), sistem menandainya sebagai Anomali karena berindikasi "
            "manipulasi lokasi (Fake GPS) atau titip absen."
        ),
        "cara_baca": "Fokus pada baris berstatus Anomali, uji batas kecepatan 120 vs 121 km/jam, dan lihat peta rute lonjakannya."
    },
    "stage7": {
        "judul": "Apa Fungsi Pemetaan Hotspot & Klaster DBSCAN?",
        "deskripsi": (
            "Karena absensi lapangan tidak dibatasi pagar virtual (no-geofencing), sistem mengelompokkan titik GPS yang "
            "berdekatan (radius 500 meter) menjadi klaster Area Workshop dan Area Klien, serta memisahkan titik singgah acak (Noise)."
        ),
        "cara_baca": "Gunakan filter jabatan/periode dan amati perubahan kepadatan peta Heatmap serta daftar titik Noise (-1)."
    },
    "stage8": {
        "judul": "Apa Manfaat Prediksi Jam & Hari Sibuk (Forecasting)?",
        "deskripsi": (
            "Berdasarkan riwayat panggilan perbaikan di lokasi klien, sistem memproyeksikan jam dan hari dengan "
            "permintaan servis tertinggi agar manajemen dapat menyiagakan jumlah mekanik standby secara tepat."
        ),
        "cara_baca": "Perhatikan puncak garis prediksi, nilai RMSE/MAPE, dan baca kotak rekomendasi penjadwalan di bagian bawah grafik."
    },
    "stage9": {
        "judul": "Apa Isi Halaman Laporan & Evaluasi Kedisiplinan?",
        "deskripsi": (
            "Halaman ini merangkum seluruh temuan analitik menjadi laporan siap baca untuk HRD: perbandingan tingkat "
            "kedisiplinan Staf Kantor vs Mekanik Lapangan, rekap anomali, dan file Excel laporan siap tindak lanjut."
        ),
        "cara_baca": "Pilih periode evaluasi, tinjau rekomendasi HRD, lalu klik Unduh Paket Laporan HRD Lengkap (.xlsx)."
    },
    "stage10": {
        "judul": "Apa itu Uji Kualitas ISO/IEC 9126 & Sign-Off UAT?",
        "deskripsi": (
            "Tahap akhir ini memverifikasi apakah seluruh fitur sistem telah berjalan sesuai kebutuhan pengguna "
            "(User Acceptance Testing) dan memenuhi standar kualitas perangkat lunak ISO/IEC 9126 (minimal kelulusan 85%)."
        ),
        "cara_baca": "Periksa status kelulusan tiap skenario uji, isi catatan penguji, dan simpan berita acara persetujuan sistem."
    }
}


# =========================================================
# KOMPONEN KARTU & PANDUAN TEMA GELAP
# =========================================================

def render_page_guide(stage_key: str):
    guide = PAGE_GUIDES.get(stage_key)
    if not guide:
        return
    st.markdown(f"""
        <div style="
            background: linear-gradient(145deg, #131C2E 0%, #0F172A 100%);
            border: 1px solid #26334D;
            border-left: 5px solid #38BDF8;
            padding: 16px 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 4px 16px rgba(56, 189, 248, 0.14);
        ">
            <div style="font-weight: 700; color: #38BDF8 !important; font-size: 15.5px; margin-bottom: 6px;">
                {guide['judul']}
            </div>
            <div style="font-size: 13.5px; line-height: 1.6; color: #F1F5F9 !important; margin-bottom: 10px;">
                {guide['deskripsi']}
            </div>
            <div style="font-size: 12.5px; color: #CBD5E1 !important; background-color: #0B0F19; padding: 8px 12px; border-radius: 6px; border: 1px solid #1E293B;">
                <b style="color: #FFFFFF !important;">Panduan Singkat:</b> {guide['cara_baca']}
            </div>
        </div>
    """, unsafe_allow_html=True)


def inject_card_css():
    st.markdown("""
        <style>
        .stat-card-custom {
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }
        .stat-card-custom:hover {
            transform: translateY(-3px);
            border-color: #38BDF8 !important;
            box-shadow: 0 8px 22px rgba(56, 189, 248, 0.28) !important;
        }
        </style>
    """, unsafe_allow_html=True)


def render_stat_card(title: str, value: str, desc: str, accent_color: str = "#38BDF8"):
    styled_desc = (
        desc.replace("<b>", '<b style="color: #FFFFFF !important; font-weight: 600;">')
            .replace("<i>", '<i style="color: #94A3B8 !important;">')
            .replace(
                'class="badge-ok"',
                'style="display:inline-block; background-color:rgba(16, 185, 129, 0.18); color:#6EE7B7 !important; border:1px solid #10B981; padding:1px 8px; border-radius:4px; font-weight:600; font-size:11px; margin-left:4px;"'
            )
            .replace(
                'class="badge-warn"',
                'style="display:inline-block; background-color:rgba(245, 158, 11, 0.18); color:#FCD34D !important; border:1px solid #F59E0B; padding:1px 8px; border-radius:4px; font-weight:600; font-size:11px; margin-left:4px;"'
            )
    )

    st.markdown(f"""
        <div class="stat-card-custom" style="
            background: linear-gradient(160deg, #131C2E 0%, #0F172A 100%);
            border: 1px solid #26334D;
            border-top: 3px solid #38BDF8;
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 4px 14px rgba(14, 165, 233, 0.15);
            margin-bottom: 14px;
            min-height: 132px;
        ">
            <div style="
                font-size: 11.5px;
                font-weight: 700;
                color: #94A3B8 !important;
                text-transform: uppercase;
                letter-spacing: 0.6px;
                margin-bottom: 8px;
            ">{title}</div>
            <div style="
                font-size: 26px;
                font-weight: 800;
                color: #FFFFFF !important;
                line-height: 1.15;
                margin-bottom: 8px;
            ">{value}</div>
            <div style="
                font-size: 12.5px;
                color: #CBD5E1 !important;
                line-height: 1.45;
            ">{styled_desc}</div>
        </div>
    """, unsafe_allow_html=True)