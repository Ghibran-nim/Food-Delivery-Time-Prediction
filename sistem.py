"""Komponen inti: prapemrosesan + regresi linear yang koefisiennya dioptimalkan genetic algorithm."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "Food_Delivery_Times.csv"
MODEL = ROOT / "hasil" / "model.joblib"
HASIL = ROOT / "hasil"

TARGET = "Delivery_Time_min"
NUMERIK = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
KATEGORI = {
    "Traffic_Level": ["Low", "Medium", "High"],
    "Weather": ["Clear", "Foggy", "Rainy", "Snowy", "Windy"],
    "Time_of_Day": ["Morning", "Afternoon", "Evening", "Night"],
    "Vehicle_Type": ["Bike", "Car", "Scooter"],
}
ORDINAL = ["Traffic_Level"]
FITUR = NUMERIK + list(KATEGORI)
SEED = 42
# Rentang data latih. Di luar rentang ini model harus mengekstrapolasi, jadi input ditolak.
RENTANG = {"Distance_km": (0.5, 20), "Preparation_Time_min": (5, 29), "Courier_Experience_yrs": (0, 9)}
WAJIB = ["Distance_km", "Preparation_Time_min", "Vehicle_Type"]


def muat_data():
    """Baca CSV, buang duplikat dan Order_ID, lalu pisahkan fitur dan target."""
    df = pd.read_csv(DATA).drop_duplicates().drop(columns="Order_ID")
    return df[FITUR], df[TARGET]


def bagi_data():
    X, y = muat_data()
    return train_test_split(X, y, test_size=0.2, random_state=SEED)


def buat_prapemrosesan(fitur):
    num = [f for f in fitur if f in NUMERIK]
    ordi = [f for f in fitur if f in ORDINAL]
    nom = [f for f in fitur if f in KATEGORI and f not in ORDINAL]
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("ord", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OrdinalEncoder(categories=[KATEGORI[f] for f in ordi])), ordi),
        ("nom", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(categories=[KATEGORI[f] for f in nom],
                                            drop="first", sparse_output=False)), nom),
    ])


def genetic_algorithm(fitness, awal, sigma, rng, generasi, elit=4):
    """GA bilangan riil untuk meminimalkan fitness.

    Tiap generasi: seleksi turnamen (3 kandidat), crossover campuran, mutasi Gauss
    yang mengecil, dan elitisme (kromosom terbaik selalu dipertahankan).
    Mengembalikan kromosom terbaik dan riwayat fitness terbaik tiap generasi.
    """
    pop, n = awal, len(awal)
    f = fitness(pop)
    riwayat = [f.min()]
    for g in range(generasi):
        i = rng.integers(n, size=(2, n - elit, 3))
        induk = pop[np.take_along_axis(i, f[i].argmin(-1)[..., None], -1)[..., 0]]
        a = rng.random((n - elit, pop.shape[1]))
        anak = a * induk[0] + (1 - a) * induk[1]
        mutasi = rng.random(anak.shape) < 0.3
        anak += mutasi * rng.normal(size=anak.shape) * sigma * (1 - g / generasi)
        pop = np.vstack([pop[np.argsort(f)[:elit]], anak])
        f = fitness(pop)
        riwayat.append(f.min())
    return pop[f.argmin()], np.array(riwayat)


class EstimatorWaktu(RegressorMixin, BaseEstimator):
    """Regresi linear berganda dengan koefisien yang dioptimalkan genetic algorithm.

    Regresi linear memberi koefisien awal (meminimalkan galat kuadrat). GA lalu
    menyesuaikannya agar MAE, ukuran utama sistem, menjadi minimal.
    pakai_ga dan awal_regresi dapat dimatikan untuk studi ablasi.
    """

    def __init__(self, fitur=None, pakai_ga=True, awal_regresi=True, populasi=80,
                 generasi=150, hapus_baris_kosong=False, seed=SEED):
        self.fitur = fitur
        self.pakai_ga = pakai_ga
        self.awal_regresi = awal_regresi
        self.populasi = populasi
        self.generasi = generasi
        self.hapus_baris_kosong = hapus_baris_kosong
        self.seed = seed

    def fit(self, X, y):
        self.fitur_ = list(self.fitur or FITUR)
        X, y = X[self.fitur_], np.asarray(y, dtype=float)
        if self.hapus_baris_kosong:
            lengkap = X.notna().all(axis=1).to_numpy()
            X, y = X[lengkap], y[lengkap]
        self.prep_ = buat_prapemrosesan(self.fitur_)
        Z = self.prep_.fit_transform(X)
        self.rata_z_ = Z.mean(axis=0)
        A = self._desain(Z)
        ols = LinearRegression().fit(Z, y)
        self.koef_awal_ = np.r_[ols.intercept_, ols.coef_]
        self.koef_ = self.koef_awal_
        if self.pakai_ga:
            rng = np.random.default_rng(self.seed)
            acak = rng.normal(size=(self.populasi, A.shape[1]))
            if self.awal_regresi:
                # Ragam awal dan mutasi mengikuti galat baku koefisien regresi.
                sigma = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (y - ols.predict(Z)).var())
                awal = self.koef_awal_ + acak * sigma
                awal[0] = self.koef_awal_
            else:
                sigma = np.full(A.shape[1], 5.0)
                awal = acak * 20
            self.koef_, self.riwayat_ = genetic_algorithm(
                lambda P: np.abs(A @ P.T - y[:, None]).mean(axis=0),
                awal, sigma, rng, self.generasi)
        return self

    @staticmethod
    def _desain(Z):
        return np.c_[np.ones(len(Z)), Z]

    def predict_rinci(self, X):
        """Kembalikan (estimasi regresi awal, penyesuaian dari GA)."""
        A = self._desain(self.prep_.transform(X[self.fitur_]))
        return A @ self.koef_awal_, A @ (self.koef_ - self.koef_awal_)

    def predict(self, X):
        return self._desain(self.prep_.transform(X[self.fitur_])) @ self.koef_

    def kontribusi(self, X):
        """Kontribusi tiap fitur asli (menit) terhadap pesanan rata-rata."""
        Z = self.prep_.transform(X[self.fitur_])[0]
        nilai = self.koef_[1:] * (Z - self.rata_z_)
        hasil = dict.fromkeys(self.fitur_, 0.0)
        for nama, v in zip(self.prep_.get_feature_names_out(), nilai):
            kolom = nama.split("__", 1)[1]
            asli = next(f for f in self.fitur_ if kolom == f or kolom.startswith(f + "_"))
            hasil[asli] += v
        return hasil


def _teks(kolom):
    return kolom.map(lambda v: "" if pd.isna(v) else str(v).strip())


def periksa_pesanan(df):
    """Validasi tabel pesanan. Kembalikan (data siap prediksi, daftar masalah per baris).

    Sel kosong diterima untuk kolom yang tidak wajib karena akan diimputasi.
    """
    hilang = [f for f in FITUR if f not in df.columns]
    if hilang:
        raise ValueError("Kolom tidak ditemukan: " + ", ".join(hilang))
    X = pd.DataFrame(index=df.index)
    masalah = pd.Series("", index=df.index)
    for f in FITUR:
        teks = _teks(df[f])
        if f in NUMERIK:
            X[f] = pd.to_numeric(teks.str.replace(",", "."), errors="coerce")
            a, b = RENTANG[f]
            salah = (teks != "") & ~X[f].between(a, b)
            pesan = f"{f} harus angka {a}-{b}; "
        else:
            rapi = teks.str.capitalize()
            X[f] = rapi.where(rapi.isin(KATEGORI[f])).astype(object)
            salah = (teks != "") & X[f].isna()
            pesan = f"{f} harus salah satu dari {'/'.join(KATEGORI[f])}; "
        masalah[salah] += pesan
        if f in WAJIB:
            masalah[teks == ""] += f"{f} wajib diisi; "
    return X, masalah.str.removesuffix("; ")


def estimasi_banyak(paket, df):
    """Tambahkan estimasi, rentang 80%, dan keterangan. Baris tidak valid tidak diestimasi."""
    X, masalah = periksa_pesanan(df)
    ok = masalah == ""
    hasil = df.copy()
    for k in ("Estimasi_menit", "Batas_bawah", "Batas_atas"):
        hasil[k] = np.nan
    if ok.any():
        p = paket["model"].predict(X[ok])
        hasil.loc[ok, "Estimasi_menit"] = p.round(1)
        hasil.loc[ok, "Batas_bawah"] = np.maximum(0, p + paket["bawah"]).round(1)
        hasil.loc[ok, "Batas_atas"] = (p + paket["atas"]).round(1)
    hasil["Keterangan"] = masalah.where(~ok, "OK")
    return hasil
