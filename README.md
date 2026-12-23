# Estimasi Waktu Pengiriman Makanan

Aplikasi untuk memperkirakan waktu pengiriman makanan (dalam menit) menggunakan **regresi linear berganda** yang dioptimalkan dengan **genetic algorithm (GA)**.

## Identifikasi studi kasus

**Masalah.** Waktu pengiriman makanan tidak selalu konsisten. Dua pesanan dengan jarak hampir sama bisa selesai dalam waktu yang berbeda karena cuaca, kemacetan, waktu pemesanan, kendaraan, durasi persiapan, dan pengalaman kurir. Akibatnya, estimasi yang hanya berdasarkan jarak sering meleset.

**Tujuan.** Memperkirakan waktu pengiriman dari karakteristik pesanan dan mengetahui faktor yang paling berpengaruh.

**Jenis masalah.** Regresi, karena targetnya berupa angka (menit), bukan kategori.

**Dataset.** [Food Delivery Time Prediction](https://www.kaggle.com/datasets/denkuznetz/food-delivery-time-prediction) oleh Den_Kuznetz (lisensi Apache 2.0): 1.000 pesanan simulasi.

| Peran | Kolom |
|---|---|
| Input | Jarak, durasi persiapan, pengalaman kurir, kemacetan, cuaca, waktu pemesanan, kendaraan |
| Target | `Delivery_Time_min` (waktu pengiriman dalam menit) |

**Algoritma yang digunakan:**

1. **Regresi linear berganda** sebagai model prediksi.
2. **Genetic algorithm** sebagai pengoptimal koefisien model tersebut.

## Alasan pemilihan algoritma

Pilihan algoritma dibatasi pada genetic algorithm, regresi linear/logistik, decision tree, K-Nearest Neighbours (KNN), dan Naive Bayes. Seluruh 10 pasangan yang mungkin diuji dengan validasi silang pada data latih. Regresi logistik tidak diuji karena khusus untuk klasifikasi.

| Peringkat | Pasangan | MAE (menit) |
|---|---|---|
| **1** | **Regresi linear + Genetic algorithm** | **6,56** |
| 2 | Regresi linear + Naive Bayes | 6,69 |
| - | *Regresi linear saja (acuan)* | *6,79* |
| 3 | Regresi linear + KNN | 6,81 |
| 4 | Regresi linear + Decision tree | 6,83 |
| 5 | Genetic algorithm + KNN | 7,51 |
| 6-10 | Pasangan lainnya | 8,09-9,03 |

- **Regresi linear** cocok untuk target berupa menit, ringan, dan pengaruh tiap faktornya mudah dijelaskan.
- **Genetic algorithm** menutupi kelemahan regresi linear. Regresi linear biasa meminimalkan galat kuadrat, sehingga mudah terpengaruh keterlambatan ekstrem. GA langsung meminimalkan MAE, yaitu rata-rata kesalahan dalam menit.
- **Gabungan keduanya** adalah satu-satunya pasangan yang terbukti lebih akurat daripada regresi linear saja, dan pelatihannya hanya sekitar 0,05 detik.

## Cara kerja

```mermaid
flowchart TD
    A[/Dataset pesanan/] --> B[Pembersihan data]
    B --> C[Pembagian data: 80% latih, 20% uji]
    C --> D[Prapemrosesan: imputasi, encoding, scaling]
    D --> E[Regresi linear: koefisien awal]
    E --> F[Genetic algorithm: optimasi koefisien]
    F --> G[Validasi silang 5-fold]
    G --> H{Error memadai?}
    H -- Tidak --> D
    H -- Ya --> I[Uji akhir dan simpan model]
    I --> M
    J[/Input pesanan baru/] --> K{Input valid?}
    K -- Tidak --> J
    K -- Ya --> L[Prapemrosesan yang sama]
    L --> M[Persamaan regresi dengan koefisien GA]
    M --> N[/Estimasi, rentang, dan faktor utama/]
```

1. **Prapemrosesan.** Nilai kosong diisi median atau modus, kategori diubah menjadi angka, dan fitur numerik distandardisasi. Parameternya hanya dihitung dari data latih.
2. **Regresi linear.** Menghitung koefisien awal untuk persamaan:

   `Waktu = intersep + koefisien1 x fitur1 + koefisien2 x fitur2 + ...`

3. **Genetic algorithm.** Setiap kromosom berisi 14 angka: satu intersep dan 13 koefisien. Sebanyak 80 kromosom dikembangkan selama 150 generasi:
   - **Fitness:** MAE pada data latih; makin kecil makin baik.
   - **Seleksi:** turnamen 3 kandidat.
   - **Crossover:** mencampur koefisien dua induk.
   - **Mutasi:** mengubah koefisien secara acak dengan besaran yang mengecil tiap generasi.
   - **Elitisme:** 4 kromosom terbaik selalu dipertahankan.
4. **Prediksi.** Koefisien terbaik dipakai untuk menghitung estimasi pesanan baru, beserta rentang 80% dan pengaruh tiap faktor.

## Hasil

Kinerja pada 200 pesanan uji:

| Model | MAE (menit) | RMSE | R² |
|---|---|---|---|
| Tebakan rata-rata | 17,50 | 21,23 | -0,01 |
| Regresi, jarak saja | 9,58 | 12,58 | 0,65 |
| Regresi linear saja | 6,07 | 8,96 | 0,82 |
| **Regresi linear + GA** | **5,99** | **9,03** | **0,82** |

Studi ablasi menunjukkan jarak sebagai faktor terpenting, diikuti durasi persiapan, lalu kemacetan dan cuaca. Kontribusi GA kecil: MAE naik 3,7% pada validasi silang jika GA dihilangkan.

![Hasil studi ablasi](hasil/ablasi.png)

Data bersifat simulasi, sehingga hasil ini belum tentu berlaku pada layanan nyata. Rincian lengkap ada di [HASIL.md](HASIL.md).

## Cara menjalankan

Membutuhkan **Python 3.12** atau lebih baru.

1. Unduh proyek:

   ```bash
   git clone https://github.com/Ghibran-nim/Food-Delivery-Time-Prediction.git
   cd Food-Delivery-Time-Prediction
   ```

2. Pasang paket:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Latih model. Langkah ini wajib sebelum membuka aplikasi untuk pertama kali:

   ```bash
   python latih.py
   ```

4. Jalankan aplikasi, lalu buka `http://localhost:8501`:

   ```bash
   python -m streamlit run aplikasi.py
   ```

Perintah opsional:

| Perintah | Fungsi |
|---|---|
| `python pasangan.py` | Mengulang perbandingan 10 pasangan algoritma |
| `python ablasi.py` | Mengulang studi ablasi |
| `python grafik.py` | Membuat ulang grafik; jalankan setelah `latih.py` dan `ablasi.py` |
| `python -m unittest uji -v` | Menjalankan pengujian otomatis; jalankan setelah `latih.py` |

## Struktur proyek

| Berkas | Isi |
|---|---|
| `sistem.py` | Prapemrosesan, regresi linear, GA, dan validasi input |
| `aplikasi.py` | Tampilan aplikasi Streamlit |
| `latih.py` | Pelatihan, pengujian akhir, dan penyimpanan model |
| `pasangan.py` | Perbandingan pasangan algoritma |
| `ablasi.py` | Studi ablasi |
| `grafik.py` | Grafik untuk laporan |
| `uji.py` | Pengujian otomatis |
| `data/` | Dataset |
| `hasil/` | Metrik, tabel, dan grafik |
