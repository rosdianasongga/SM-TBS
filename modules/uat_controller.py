import streamlit as st

def get_uat_database():
    return {
        "UAT-1.1": {
            "Tahap": "Data Understanding",
            "Nama": "Data Ingestion & Understanding",
            "Steps": [
                "Langkah 1: Jalankan penarikan data dari EPD 1 / File Simulasi",
                "Langkah 2: Buka hasil tarikan data pada tabel preview",
                "Langkah 3: Cek kelengkapan kolom (user_id, lat, lng, timestamp, role, status)"
            ],
            "Hasil_Diharapkan": "Data berhasil ditarik, kolom dan jumlah baris sesuai, tidak ada error."
        },
        "UAT-1.2": {
            "Tahap": "Data Preparation",
            "Nama": "Data Cleaning & Preprocessing",
            "Steps": [
                "Langkah 1: Masukkan data yang ada baris kosongnya (null GPS)",
                "Langkah 2: Jalankan pembersihan data otomatis",
                "Langkah 3: Lihat hasilnya (baris kosong dibuang, format datetime YYYY-MM-DD HH:MM:SS seragam)"
            ],
            "Hasil_Diharapkan": "Baris kosong dibuang atau ditandai, format waktu seragam, data proses tidak error."
        },
        "UAT-1.3": {
            "Tahap": "Exploratory Data Analysis (EDA)",
            "Nama": "EDA & Visualisasi Sebaran Data",
            "Steps": [
                "Langkah 1: Buka tampilan sebaran data secara visual (peta/grafik)",
                "Langkah 2: Amati pola absen (jam ramai dan lokasi yang sering dipakai)",
                "Langkah 3: Catat temuan menarik (insight operasional)"
            ],
            "Hasil_Diharapkan": "Sebaran dan pola absen terlihat jelas dan mudah dibaca."
        },
        "UAT-1.4": {
            "Tahap": "Feature Engineering",
            "Nama": "Kalkulasi Haversine & Implied Speed",
            "Steps": [
                "Langkah 1: Pilih 2 absen berurutan dari satu karyawan",
                "Langkah 2: Lihat jarak (Haversine) dan kecepatan (Implied Speed) yang keluar",
                "Langkah 3: Bandingkan hasil sistem dengan kalkulasi manual"
            ],
            "Hasil_Diharapkan": "Kolom jarak, kecepatan, dan jumlah per jam terbentuk, dan hasilnya sama dengan hitungan manual."
        },
        "UAT-1.5": {
            "Tahap": "Data Modeling",
            "Nama": "Deteksi Anomali, DBSCAN & Forecasting",
            "Steps": [
                "Langkah 1: Jalankan ketiga proses (deteksi anomali, klasterisasi DBSCAN, dan peramalan)",
                "Langkah 2: Uji data di batas kecepatan (120 km/jam dan 121 km/jam)",
                "Langkah 3: Lihat hasil setiap proses (klaster & tren prediksi)"
            ],
            "Hasil_Diharapkan": "Anomali tertandai benar (120 km/jam tidak ditandai, 121 km/jam ditandai), klaster terbentuk, dan hasil prediksi keluar."
        },
        "UAT-1.6": {
            "Tahap": "Model Evaluation",
            "Nama": "Evaluasi Output & Metrik Error",
            "Steps": [
                "Langkah 1: Buka ketiga tampilan hasil (Heatmap, tabel anomali, dan grafik prediksi)",
                "Langkah 2: Lihat nilai RMSE dan MAPE",
                "Langkah 3: Bandingkan dengan target keberhasilan"
            ],
            "Hasil_Diharapkan": "Hasil tampil sesuai data, nilai RMSE dan MAPE tercatat, dan mencapai target keberhasilan."
        },
        "UAT-2.3": {
            "Tahap": "Anomali Mobilitas",
            "Nama": "Deteksi Speed Anomaly HRD",
            "Steps": [
                "Langkah 1: Masukkan data uji 3 kasus (Wajar 30 km/h, Batas 120 km/h, Anomali 200 km/h)",
                "Langkah 2: Buka tabel anomali perpindahan lokasi di dashboard",
                "Langkah 3: Cek nama dan indikasi yang ditandai (hanya >120 km/jam yang masuk tabel)"
            ],
            "Hasil_Diharapkan": "Hanya kecepatan di atas 120 km/jam yang masuk di tabel. Tabel menampilkan nama, waktu, dua lokasi, jarak, dan kecepatan."
        },
        "UAT-2.4": {
            "Tahap": "Hotspot Spasial",
            "Nama": "Pemetaan Heatmap & Klaster DBSCAN",
            "Steps": [
                "Langkah 1: Buka peta interaktif Heatmap & Cluster Marker",
                "Langkah 2: Lakukan zoom in, zoom out, dan geser posisi peta",
                "Langkah 3: Terapkan filter periode dan jabatan untuk melihat perubahan peta"
            ],
            "Hasil_Diharapkan": "Peta bisa dizoom dan digeser, area padat tampak lebih pekat, titik acak berlabel Noise (-1), dan peta ikut berubah saat filter dipakai."
        },
        "UAT-2.5": {
            "Tahap": "Peak Hours",
            "Nama": "Prediksi Jam Sibuk Servis",
            "Steps": [
                "Langkah 1: Buka grafik prediksi jam sibuk panggilan perbaikan luar",
                "Langkah 2: Analisis jam dan hari puncak perbaikan",
                "Langkah 3: Uji sistem dengan memasukkan histori data yang sedikit (cek warning alert)"
            ],
            "Hasil_Diharapkan": "Sistem berhasil memprediksi jam sibuk. Kalau data terlalu sedikit, muncul peringatan, bukan prediksi yang menyesatkan."
        },
        "UAT-2.6": {
            "Tahap": "Laporan Kedisiplinan",
            "Nama": "Komparasi Staf vs Mekanik",
            "Steps": [
                "Langkah 1: Buka menu laporan kedisiplinan",
                "Langkah 2: Pilih filter periode analisis",
                "Langkah 3: Cocokkan persentase ketepatan waktu dengan hitungan manual"
            ],
            "Hasil_Diharapkan": "Perbandingan kedua kelompok tampil jelas dan angkanya sama dengan hitungan manual."
        }
    }

def render_expected_result_card(uat_id):
    """Banner Hasil yang Diharapkan"""
    db = get_uat_database()
    if uat_id in db:
        info = db[uat_id]
        st.markdown(f"""
        <div style="background-color: #112211; border-left: 5px solid #28A745; padding: 14px 18px; border-radius: 6px; margin-bottom: 20px;">
            <h5 style="margin: 0 0 6px 0; color: #44FF44;">🎯 Hasil yang Diharapkan ({uat_id} - {info['Nama']})</h5>
            <p style="margin: 0; color: #E0E1DD; font-size: 14px; line-height: 1.5;">
                <b>Target Kriteria Pass:</b> {info['Hasil_Diharapkan']}
            </p>
        </div>
        """, unsafe_allow_html=True)

def render_uat_step_controller(current_uat_id="UAT-1.1"):
    """Pengatur Langkah Pengujian UAT (Step Checklist)"""
    db = get_uat_database()
    st.markdown("---")
    st.markdown("""
    <div style="background-color: #1A1F2C; border: 1px solid #2D3748; padding: 16px; border-radius: 8px; margin-top: 10px;">
        <h4 style="margin: 0 0 8px 0; color: #4FD1C5;">⚙️ Pengatur Langkah Pengujian UAT</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        selected_uat_id = st.selectbox(
            "Filter Skenario UAT:",
            list(db.keys()),
            index=list(db.keys()).index(current_uat_id) if current_uat_id in db else 0,
            key=f"sb_{current_uat_id}"
        )
    
    uat_info = db[selected_uat_id]
    
    with col_f2:
        st.markdown(f"**Skenario Active:** `{selected_uat_id}` — **{uat_info['Nama']}** ({uat_info['Tahap']})")
        
        completed_steps = 0
        total_steps = len(uat_info['Steps'])
        for idx, step_text in enumerate(uat_info['Steps']):
            chk = st.checkbox(step_text, value=True, key=f"chk_{selected_uat_id}_{idx}")
            if chk:
                completed_steps += 1
                
        if completed_steps == total_steps:
            st.success(f"🟢 **STATUS UAT {selected_uat_id}: PASS** ({completed_steps}/{total_steps} Langkah Pengujian Selesai)")
        else:
            st.warning(f"🟡 **STATUS UAT {selected_uat_id}: PENDING** ({completed_steps}/{total_steps} Langkah Pengujian Selesai)")