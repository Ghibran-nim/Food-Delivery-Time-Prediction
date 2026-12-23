"""Studi ablasi S0-S8: 5-fold x 10 ulangan pada data latih, lipatan sama untuk semua."""
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RepeatedKFold

from sistem import FITUR, HASIL, EstimatorWaktu, bagi_data

X, _, y, _ = bagi_data()  # data uji tidak disentuh
tanpa = lambda *f: [k for k in FITUR if k not in f]

SKENARIO = {
    "S0 Baseline": dict(),
    "S1 Tanpa genetic algorithm": dict(pakai_ga=False),
    "S2 Tanpa titik awal regresi": dict(awal_regresi=False),
    "S3 Tanpa jarak": dict(fitur=tanpa("Distance_km")),
    "S4 Tanpa durasi persiapan": dict(fitur=tanpa("Preparation_Time_min")),
    "S5 Tanpa kemacetan dan cuaca": dict(fitur=tanpa("Traffic_Level", "Weather")),
    "S6 Tanpa pengalaman kurir": dict(fitur=tanpa("Courier_Experience_yrs")),
    "S7 Tanpa waktu dan kendaraan": dict(fitur=tanpa("Time_of_Day", "Vehicle_Type")),
    "S8 Tanpa imputasi": dict(hapus_baris_kosong=True),
}
LIPATAN = list(RepeatedKFold(n_splits=5, n_repeats=10, random_state=7).split(X))
LENGKAP = X.notna().all(axis=1).to_numpy()


def metrik(y, p):
    return mean_absolute_error(y, p), root_mean_squared_error(y, p), r2_score(y, p)


def jalankan(nama, kw):
    baris = []
    for a, b in LIPATAN:
        t0 = perf_counter()
        m = EstimatorWaktu(**kw).fit(X.iloc[a], y.iloc[a])
        t1 = perf_counter()
        p = m.predict(X.iloc[b])
        t2 = perf_counter()
        yb, k = y.iloc[b].to_numpy(), LENGKAP[b]
        baris.append([*metrik(yb, p), *metrik(yb[k], p[k]), (t1 - t0) * 1e3, (t2 - t1) * 1e3])
    return nama, np.array(baris)


res = dict(Parallel(n_jobs=3)(delayed(jalankan)(n, k) for n, k in SKENARIO.items()))
dasar, n, tabel = res["S0 Baseline"], len(LIPATAN), []
for nama, r in res.items():
    # S8 dibandingkan hanya pada baris uji yang lengkap.
    kol = 3 if nama.startswith("S8") else 0
    d = r[:, kol] - dasar[:, kol]
    # Uji-t terkoreksi Nadeau-Bengio, karena lipatan berulang saling tumpang tindih.
    se = np.sqrt((1 / n + 1 / 4) * d.var(ddof=1))
    h = t.ppf(0.975, n - 1) * se
    tabel.append({
        "Skenario": nama, "MAE": r[:, kol].mean(), "SD_MAE": r[:, kol].std(ddof=1),
        "RMSE": r[:, kol + 1].mean(), "R2": r[:, kol + 2].mean(), "Selisih_MAE": d.mean(),
        "KI95_bawah": d.mean() - h, "KI95_atas": d.mean() + h,
        "Delta_MAE_persen": 100 * d.mean() / dasar[:, kol].mean(),
        "Latih_ms": np.median(r[:, 6]), "Prediksi_ms": np.median(r[:, 7])})
df = pd.DataFrame(tabel)
df.to_csv(HASIL / "ablasi.csv", index=False, float_format="%.4f")
print(df.round(3).to_string(index=False))
print("S0 pada baris lengkap (MAE, RMSE, R2):", dasar[:, 3:6].mean(axis=0).round(3))
