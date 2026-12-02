import streamlit as st
from utils import render_page_guide, inject_card_css, render_stat_card


def render():
    inject_card_css()

    st.title("Tahap 1. Business Understanding")
    st.caption("Profil Perusahaan, Latar Belakang Operasional PT Tama Buana Service, dan Tujuan Sistem Analitik SM 1")
    render_page_guide("stage1")

    # ---------------------------------------------------------
    # SECTION 1: PROFIL & LATAR BELAKANG PERUSAHAAN
    # ---------------------------------------------------------
    st.subheader("1.1 Profil & Latar Belakang Perusahaan")

    st.markdown("""
        <div style="
            background: linear-gradient(155deg, #131C2E 0%, #0F172A 100%);
            border: 1px solid #26334D;
            border-left: 5px solid #38BDF8;
            border-radius: 10px;
            padding: 20px 22px;
            margin-bottom: 18px;
            box-shadow: 0 4px 16px rgba(56, 189, 248, 0.12);
        ">
            <div style="font-size: 16px; font-weight: 700; color: #FFFFFF !important; margin-bottom: 8px;">
                PT Tama Buana Service
            </div>
            <div style="font-size: 13.5px; line-height: 1.65; color: #E2E8F0 !important; margin-bottom: 10px;">
                <b style="color: #FFFFFF !important;">PT Tama Buana Service</b> merupakan perusahaan yang bergerak di bidang layanan jasa teknik, 
                pemeliharaan, dan perbaikan unit operasional industri maupun alat berat. Dalam menjalankan kegiatan bisnis sehari-hari, 
                perusahaan mengoordinasikan dua kelompok sumber daya manusia utama, yaitu <b style="color: #FFFFFF !important;">Staf Kantor</b> 
                yang bertugas di area administrasi dan workshop utama, serta <b style="color: #FFFFFF !important;">Tim Teknisi Lapangan</b> 
                (mekanik, welder, dan electrician) yang bekerja secara dinamis berpindah-pindah menuju lokasi kerja klien (jobsite).
            </div>
            <div style="font-size: 13.5px; line-height: 1.65; color: #CBD5E1 !important;">
                Seiring meningkatnya volume permintaan servis dan bertambahnya titik lokasi proyek di luar workshop, perusahaan 
                membutuhkan transparansi pencatatan kehadiran serta pemetaan aktivitas lapangan yang akurat. Sistem analitik 
                <b style="color: #38BDF8 !important;">SM 1</b> dikembangkan untuk mengolah rekaman absensi berbasis GPS dan laporan pekerjaan 
                harian agar manajemen dapat mengevaluasi kedisiplinan karyawan, memvalidasi kewajaran mobilitas teknisi, serta 
                merencanakan kesiapan personel secara terukur.
            </div>
        </div>
    """, unsafe_allow_html=True)

    # 4 Kartu Karakteristik Bisnis Perusahaan
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card(
            title="Bidang Usaha Utama",
            value="Jasa Servis Teknik",
            desc="Pemeliharaan, perbaikan unit mekanikal, pengelasan (welding), dan kelistrikan industri."
        )
    with c2:
        render_stat_card(
            title="Model Kerja Karyawan",
            value="Workshop & Lapangan",
            desc="Kombinasi kerja menetap di kantor/workshop dan mobilitas tinggi di berbagai lokasi klien."
        )
    with c3:
        render_stat_card(
            title="Sistem Pencatatan Awal",
            value="Absensi GPS & Laporan",
            desc="Rekaman jam masuk/keluar berkoordinat GPS dan laporan aktivitas servis harian karyawan."
        )
    with c4:
        render_stat_card(
            title="Kebutuhan Manajemen",
            value="Audit & Perencanaan",
            desc="Validasi keabsahan lokasi absen, evaluasi kedisiplinan HRD, dan prediksi beban servis."
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # SECTION 2: TANTANGAN OPERASIONAL VS TUJUAN SISTEM SM 1
    # ---------------------------------------------------------
    st.subheader("1.2 Tantangan Operasional Perusahaan & Solusi Sistem")
    st.caption("Keterkaitan antara kendala bisnis di lapangan dengan fungsi analitik yang dibangun pada dashboard.")

    col_prob, col_sol = st.columns(2)

    with col_prob:
        st.markdown("""
            <div style="
                background: linear-gradient(160deg, #131C2E 0%, #0F172A 100%);
                border: 1px solid #26334D;
                border-top: 3px solid #F59E0B;
                border-radius: 10px;
                padding: 18px 20px;
                box-shadow: 0 4px 14px rgba(245, 158, 11, 0.12);
                min-height: 295px;
            ">
                <div style="font-size: 13px; font-weight: 700; color: #FCD34D !important; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 12px;">
                    Tantangan Bisnis di PT Tama Buana Service
                </div>
                <ul style="color: #E2E8F0 !important; font-size: 13px; line-height: 1.65; padding-left: 18px; margin: 0;">
                    <li style="margin-bottom: 10px;">
                        <b style="color: #FFFFFF !important;">Pengawasan Teknisi Berpindah Lokasi:</b> Sebagian besar teknisi langsung menuju lokasi klien sehingga HRD kesulitan memantau kehadiran secara langsung.
                    </li>
                    <li style="margin-bottom: 10px;">
                        <b style="color: #FFFFFF !important;">Potensi Ketidakwajaran Koordinat Absensi:</b> Diperlukan mekanisme untuk mendeteksi perpindahan lokasi antar-absen yang tidak masuk akal atau indikasi manipulasi GPS.
                    </li>
                    <li style="margin-bottom: 10px;">
                        <b style="color: #FFFFFF !important;">Titik Lokasi Klien yang Terus Bertambah:</b> Penerapan batas wilayah kaku (geofencing statis) kurang fleksibel karena lokasi servis lapangan sering berubah mengikuti kebutuhan klien.
                    </li>
                    <li>
                        <b style="color: #FFFFFF !important;">Pembagian Mekanik Siaga Belum Terukur:</b> Manajemen belum memiliki gambaran pola jam dan hari tersibuk untuk mengatur jadwal personel standby.
                    </li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

    with col_sol:
        st.markdown("""
            <div style="
                background: linear-gradient(160deg, #131C2E 0%, #0F172A 100%);
                border: 1px solid #26334D;
                border-top: 3px solid #38BDF8;
                border-radius: 10px;
                padding: 18px 20px;
                box-shadow: 0 4px 14px rgba(56, 189, 248, 0.14);
                min-height: 295px;
            ">
                <div style="font-size: 13px; font-weight: 700; color: #38BDF8 !important; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 12px;">
                    Tujuan Pengembangan Sistem Analitik SM 1
                </div>
                <ul style="color: #E2E8F0 !important; font-size: 13px; line-height: 1.65; padding-left: 18px; margin: 0;">
                    <li style="margin-bottom: 10px;">
                        <b style="color: #FFFFFF !important;">Deteksi Anomali Kecepatan Perpindahan:</b> Menghitung jarak antar-titik GPS (Haversine) dan selisih waktu absen untuk menandai kecepatan di atas 120 km/jam.
                    </li>
                    <li style="margin-bottom: 10px;">
                        <b style="color: #FFFFFF !important;">Pemetaan Klaster Kerja Tanpa Geofencing Kaku:</b> Menggunakan algoritma DBSCAN untuk mengelompokkan area workshop, area klien, dan titik singgah acak (Noise).
                    </li>
                    <li style="margin-bottom: 10px;">
                        <b style="color: #FFFFFF !important;">Proyeksi Jam & Hari Puncak Permintaan Servis:</b> Menganalisis tren panggilan luar historis guna membantu manajemen menyiagakan jumlah mekanik secara tepat.
                    </li>
                    <li>
                        <b style="color: #FFFFFF !important;">Evaluasi Kedisiplinan Berbasis Data:</b> Menyediakan laporan perbandingan ketepatan waktu Staf Kantor dan Teknisi Lapangan untuk mendukung keputusan HRD.
                    </li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ---------------------------------------------------------
    # SECTION 3: ALUR KERJA PENGOLAHAN DATA (3 FASE UTAMA)
    # ---------------------------------------------------------
    st.subheader("1.3 Tahapan Transformasi Data Menjadi Keputusan Bisnis")
    st.caption("Gambaran ringkas alur kerja sistem dari data mentah perusahaan hingga laporan manajerial.")

    p1, p2, p3 = st.columns(3)
    with p1:
        render_stat_card(
            title="Fase 1: Penyiapan Data (Tahap 2 - 4)",
            value="Akuisisi & Pembersihan",
            desc="Memeriksa kelengkapan data absensi dan laporan kerja, menghapus duplikat, serta membaca pola kehadiran dasar."
        )
    with p2:
        render_stat_card(
            title="Fase 2: Analisis Cerdas (Tahap 5 - 8)",
            value="Spasial & Prediksi",
            desc="Menghitung kecepatan perpindahan, mendeteksi anomali GPS, memetakan klaster lokasi kerja, dan meramal jam sibuk."
        )
    with p3:
        render_stat_card(
            title="Fase 3: Evaluasi Bisnis (Tahap 9 - 10)",
            value="Laporan & Kelayakan",
            desc="Menyajikan rekapitulasi kedisiplinan bulanan bagi HRD serta memverifikasi kesiapan operasional sistem."
        )