"""Bandingkan seluruh 10 pasangan dari 5 algoritma yang diizinkan (data latih saja).

- Dua model prediksi  : digabung dengan rata-rata berbobot; bobot dipilih dari validasi dalam.
  Jika ada regresi linear, varian koreksi residual juga dicoba dan yang terbaik dipakai.
- Genetic algorithm + model: GA mengoptimalkan model tersebut (koefisien, bobot fitur, atau
  parameter), karena GA adalah metode optimasi dan tidak memprediksi sendiri.
"""
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from sistem import FITUR, HASIL, EstimatorWaktu, bagi_data, buat_prapemrosesan, genetic_algorithm

mae = lambda y, p: np.abs(y - p).mean()


class NBRegresi:
    """Naive Bayes atas target yang dibagi menjadi kelas; estimasi = rata-rata kelas berbobot."""
    def __init__(self, kelas=8):
        self.kelas = kelas

    def fit(self, Z, y):
        k = pd.qcut(y, self.kelas, labels=False, duplicates="drop")
        self.nb = GaussianNB(var_smoothing=1e-2).fit(Z, k)
        self.nilai = np.array([y[k == c].mean() for c in self.nb.classes_])
        return self

    def predict(self, Z):
        return self.nb.predict_proba(Z) @ self.nilai


BUAT = {
    "Regresi linear": [LinearRegression],
    "Decision tree": [lambda d=d, l=l: DecisionTreeRegressor(max_depth=d, min_samples_leaf=l, random_state=0)
                      for d, l in [(3, 40), (5, 20), (8, 5), (12, 5)]],
    "KNN": [lambda k=k: KNeighborsRegressor(k, weights="distance") for k in (5, 10, 20, 40)],
    "Naive Bayes": [lambda k=k: NBRegresi(k) for k in (5, 8, 12)],
}
DALAM = KFold(3, shuffle=True, random_state=1)


def oof(buat, Z, y, dasar=None):
    p = np.zeros(len(y))
    for a, b in DALAM.split(Z):
        if dasar is None:
            p[b] = buat().fit(Z[a], y[a]).predict(Z[b])
        else:
            m = dasar().fit(Z[a], y[a])
            p[b] = m.predict(Z[b]) + buat().fit(Z[a], y[a] - m.predict(Z[a])).predict(Z[b])
    return p


def terbaik(nama, Z, y):
    c = [(mae(y, p), i, p) for i, p in enumerate(oof(b, Z, y) for b in BUAT[nama])]
    _, i, p = min(c, key=lambda v: v[0])
    return BUAT[nama][i], p


def dua_model(n1, n2, Z, y, Zt):
    b1, p1 = terbaik(n1, Z, y)
    b2, p2 = terbaik(n2, Z, y)
    w = min(np.linspace(0.1, 0.9, 9), key=lambda w: mae(y, w * p1 + (1 - w) * p2))
    skor = mae(y, w * p1 + (1 - w) * p2)
    if n1 == "Regresi linear":
        r = [(mae(y, oof(b, Z, y, LinearRegression)), i) for i, b in enumerate(BUAT[n2])]
        if min(r)[0] < skor:
            m = LinearRegression().fit(Z, y)
            return m.predict(Zt) + BUAT[n2][min(r)[1]]().fit(Z, y - m.predict(Z)).predict(Zt)
    return w * b1().fit(Z, y).predict(Zt) + (1 - w) * b2().fit(Z, y).predict(Zt)


def ga_model(nama, Z, y, Zt, rng):
    """Gen: bobot tiap kolom (0-1) dan satu gen parameter. Fitness: MAE validasi dalam."""
    def bangun(g):
        w, q = np.clip(g[:-1], 0, 1), float(np.clip(g[-1], 0, 1))
        if nama == "KNN":
            return w, lambda: KNeighborsRegressor(int(3 + q * 30), weights="distance")
        w = (w > 0.3).astype(float)
        if nama == "Naive Bayes":
            return w, lambda: NBRegresi(int(4 + q * 12))
        return w, lambda: DecisionTreeRegressor(max_depth=12, min_samples_leaf=int(2 + q * 30), random_state=0)

    def fitness(P):
        return np.array([mae(y, oof(b, Z * w, y)) if w.any() else 1e9 for w, b in map(bangun, P)])
    gen, _ = genetic_algorithm(fitness, rng.random((20, Z.shape[1] + 1)), 0.25, rng, 15, elit=2)
    w, b = bangun(gen)
    return b().fit(Z * w, y).predict(Zt * w)


NAMA = list(BUAT)
PASANGAN = list(combinations(NAMA, 2)) + [("Genetic algorithm", n) for n in NAMA]
ACUAN = [(n,) for n in NAMA]


def tugas(ps, i, a, b, X, y):
    prep = buat_prapemrosesan(FITUR)
    Z, Zt = prep.fit_transform(X.iloc[a]), prep.transform(X.iloc[b])
    ya, yb = y[a], y[b]
    rng = np.random.default_rng(i)
    t0 = perf_counter()
    if len(ps) == 1:
        p = terbaik(ps[0], Z, ya)[0]().fit(Z, ya).predict(Zt)
    elif ps[0] != "Genetic algorithm":
        p = dua_model(*ps, Z, ya, Zt)
    elif ps[1] == "Regresi linear":
        p = EstimatorWaktu(seed=i).fit(X.iloc[a], ya).predict(X.iloc[b])
    else:
        p = ga_model(ps[1], Z, ya, Zt, rng)
    return mae(yb, p), np.sqrt(((yb - p) ** 2).mean()), 1 - ((yb - p) ** 2).sum() / ((yb - yb.mean()) ** 2).sum(), perf_counter() - t0


if __name__ == "__main__":
    X, _, y, _ = bagi_data()
    y = y.to_numpy(float)
    lip = list(RepeatedKFold(n_splits=5, n_repeats=4, random_state=11).split(X))
    semua = ACUAN + PASANGAN
    r = Parallel(n_jobs=4)(delayed(tugas)(p, i, a, b, X, y) for p in semua for i, (a, b) in enumerate(lip))
    r = np.array(r).reshape(len(semua), len(lip), 4)
    n, baris = len(lip), []
    for p, v in zip(semua, r):
        d = v[:, 0] - r[0, :, 0]
        h = t.ppf(.975, n - 1) * np.sqrt((1 / n + 1 / 4) * d.var(ddof=1))
        baris.append({"Algoritma": " + ".join(p), "Jumlah": len(p), "MAE": v[:, 0].mean(), "RMSE": v[:, 1].mean(),
                      "R2": v[:, 2].mean(), "Selisih_vs_regresi": d.mean(), "KI95_bawah": d.mean() - h,
                      "KI95_atas": d.mean() + h, "Detik": np.median(v[:, 3])})
    df = pd.DataFrame(baris).sort_values(["Jumlah", "MAE"])
    df.to_csv(HASIL / "pasangan.csv", index=False, float_format="%.4f")
    print(df.round(3).to_string(index=False))
