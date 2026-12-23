# Hasil Estimasi Waktu Pengiriman Makanan

**Judul:** Estimasi Waktu Pengiriman Makanan Berdasarkan Karakteristik Operasional Menggunakan Regresi Linear Berganda yang Dioptimalkan dengan Genetic Algorithm

**Metode:** regresi linear berganda memberi koefisien awal, lalu genetic algorithm (GA) menyesuaikan koefisien itu agar MAE minimal.
**Data:** 1.000 pesanan simulasi; 800 latih, 200 uji. Kolom cuaca, kemacetan, waktu, dan pengalaman kurir masing-masing memiliki 30 nilai kosong. Outlier dipertahankan karena nilainya masih masuk akal.

## Pemilihan dua algoritma

Seluruh 10 pasangan dari lima algoritma yang diizinkan diuji dengan 5-fold cross-validation diulang 4 kali pada data latih. Selisih negatif berarti lebih akurat daripada regresi linear saja (MAE 6,79).

| Peringkat | Pasangan | MAE | RMSE | R² | Selisih MAE (interval 95%) |
|---|---|---|---|---|---|
| **1** | **Regresi linear + Genetic algorithm** | **6,56** | **10,94** | **0,753** | **-0,23 (-0,37 s.d. -0,08)** |
| 2 | Regresi linear + Naive Bayes | 6,69 | 11,05 | 0,749 | -0,10 (-0,29 s.d. 0,10) |
| 3 | Regresi linear + KNN | 6,81 | 10,95 | 0,753 | +0,02 (-0,05 s.d. 0,08) |
| 4 | Regresi linear + Decision tree | 6,83 | 10,98 | 0,752 | +0,04 (-0,04 s.d. 0,11) |
| 5 | Genetic algorithm + KNN | 7,51 | 11,73 | 0,718 | +0,72 (0,36 s.d. 1,09) |
| 6 | Decision tree + KNN | 8,09 | 12,16 | 0,698 | +1,30 (0,84 s.d. 1,76) |
| 7 | KNN + Naive Bayes | 8,14 | 12,22 | 0,695 | +1,35 (0,93 s.d. 1,78) |
| 8 | Decision tree + Naive Bayes | 8,45 | 12,46 | 0,683 | +1,66 (1,22 s.d. 2,10) |
| 9 | Genetic algorithm + Naive Bayes | 8,71 | 12,65 | 0,673 | +1,92 (1,37 s.d. 2,48) |
| 10 | Genetic algorithm + Decision tree | 9,03 | 12,93 | 0,658 | +2,24 (1,83 s.d. 2,64) |

Regresi logistik tidak diuji karena targetnya kontinu. Naive Bayes diadaptasi dengan membagi waktu menjadi beberapa kelas. Pasangan dua model prediksi digabung dengan rata-rata berbobot (atau koreksi residual bila ada regresi linear); GA dipakai untuk mengoptimalkan model pasangannya.

## Cara kerja genetic algorithm

| Unsur | Rancangan |
|---|---|
| Kromosom | 14 bilangan riil: intersep dan 13 koefisien regresi |
| Populasi awal | 80 kromosom di sekitar koefisien regresi linear |
| Fitness | MAE pada data latih (makin kecil makin baik) |
| Seleksi | Turnamen 3 kandidat |
| Crossover | Campuran dua induk |
| Mutasi | Gauss, peluang 0,3 per gen, mengecil tiap generasi |
| Elitisme | 4 kromosom terbaik dipertahankan |
| Berhenti | 150 generasi |

Regresi linear biasa meminimalkan galat kuadrat sehingga mudah tertarik oleh keterlambatan ekstrem. GA meminimalkan MAE secara langsung, sehingga lebih tahan terhadap outlier.

## Kinerja pada 200 pesanan uji

| Model | MAE (menit) | RMSE | R² |
|---|---|---|---|
| Tebakan rata-rata | 17,50 | 21,23 | -0,01 |
| Regresi, jarak saja | 9,58 | 12,58 | 0,65 |
| Regresi linear saja | 6,07 | 8,96 | 0,82 |
| **Regresi linear + GA (sistem)** | **5,99** | **9,03** | **0,82** |

Rentang perkiraan 80% mencakup 80,5% pesanan uji. Dengan 20 seed GA berbeda, MAE uji tetap 5,98-5,99.

![Prediksi pada data uji](hasil/prediksi_uji.png)

## Pengaruh faktor menurut model akhir

| Faktor | Pengaruh, saat faktor lain tetap |
|---|---|
| Jarak | +3,1 menit per km |
| Durasi persiapan | +1,0 menit per menit persiapan |
| Kemacetan | +5,0 menit per kenaikan tingkat |
| Cuaca, dibanding cerah | bersalju +10,6; berkabut +5,5; hujan +4,4; berangin +2,7 |
| Pengalaman kurir | -0,6 menit per tahun |
| Waktu pemesanan dan kendaraan | kurang dari 1 menit |

## Studi ablasi

5-fold cross-validation diulang 10 kali pada data latih. Selisih positif berarti akurasi memburuk saat komponen dihilangkan. Interval kepercayaan memakai koreksi Nadeau-Bengio.

| Skenario | MAE | Selisih MAE | Interval 95% | Perubahan |
|---|---|---|---|---|
| S0 Baseline | 6,56 | - | - | - |
| S1 Tanpa genetic algorithm | 6,80 | +0,24 | 0,11 s.d. 0,38 | +3,7% |
| S2 Tanpa titik awal regresi (GA mulai acak) | 6,56 | 0,00 | -0,02 s.d. 0,03 | +0,1% |
| S3 Tanpa jarak | 16,84 | +10,29 | 9,44 s.d. 11,14 | +156,9% |
| S4 Tanpa durasi persiapan | 9,38 | +2,82 | 2,45 s.d. 3,20 | +43,1% |
| S5 Tanpa kemacetan dan cuaca | 7,92 | +1,36 | 1,04 s.d. 1,69 | +20,8% |
| S6 Tanpa pengalaman kurir | 6,88 | +0,32 | 0,17 s.d. 0,47 | +4,9% |
| S7 Tanpa waktu dan kendaraan | 6,52 | -0,04 | -0,09 s.d. 0,02 | -0,5% |
| S8 Tanpa imputasi* | 6,30 | +0,01 | -0,05 s.d. 0,07 | +0,2% |

*S8 dibandingkan pada baris uji lengkap saja; MAE baseline pada baris tersebut 6,29.

Model regresi linear tidak bisa dihapus sepenuhnya karena GA hanya mengoptimalkan dan tidak memprediksi sendiri. Karena itu S2 hanya menghapus titik awalnya.

![Hasil ablasi](hasil/ablasi.png)

## Kesimpulan

1. Regresi linear + GA adalah pasangan terbaik dari 10 yang diuji, dan satu-satunya yang terbukti lebih akurat daripada regresi linear saja.
2. Jarak adalah fitur terpenting, diikuti durasi persiapan, lalu kemacetan dan cuaca.
3. GA memberi perbaikan kecil tetapi konsisten pada validasi silang (3,7%). Titik awal regresi tidak terbukti menaikkan akurasi.
4. Waktu pemesanan, jenis kendaraan, dan imputasi tidak terbukti meningkatkan akurasi. Imputasi tetap berguna agar pesanan dengan data tidak lengkap dapat diestimasi.

**Keterbatasan:** data bersifat simulasi dan hubungan yang ditemukan bukan sebab-akibat. Pada data uji, GA menurunkan MAE hanya 0,08 menit dan RMSE sedikit naik. Sistem cenderung meremehkan keterlambatan ekstrem. Data uji yang sama sudah pernah dipakai untuk menilai rancangan sebelumnya; pemilihan pasangan sendiri hanya memakai data latih.

## Aplikasi

| Halaman | Fungsi |
|---|---|
| Estimasi | Menghitung satu pesanan: estimasi, rentang 80%, dan pengaruh tiap faktor |
| Banyak pesanan | Mengestimasi berkas CSV, menandai baris yang tidak valid, dan mengunduh hasilnya |
| Analisis data | Menampilkan pola jarak dan kondisi terhadap waktu pengiriman |
| Proses GA | Menampilkan penurunan MAE tiap generasi serta koefisien sebelum dan sesudah GA |
| Evaluasi | Menampilkan kinerja uji, perbandingan pasangan algoritma, dan ablasi |

## Menjalankan

    python -m pip install -r requirements.txt
    python latih.py
    python ablasi.py
    python pasangan.py
    python grafik.py
    python -m streamlit run aplikasi.py
    python -m unittest uji -v
