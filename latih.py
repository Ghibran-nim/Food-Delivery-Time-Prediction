"""Validasi, uji sekali pada data uji, lalu simpan model."""
import json

import joblib
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

from sistem import HASIL, MODEL, SEED, EstimatorWaktu, bagi_data

Xtr, Xte, ytr, yte = bagi_data()
cv = KFold(5, shuffle=True, random_state=SEED)


def skor(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": root_mean_squared_error(y, p),
            "R2": r2_score(y, p)}


kandidat = {
    "Tebakan rata-rata": DummyRegressor(),
    "Regresi, jarak saja": EstimatorWaktu(["Distance_km"], pakai_ga=False),
    "Regresi linear saja": EstimatorWaktu(pakai_ga=False),
    "Regresi linear + GA (sistem)": EstimatorWaktu(),
}
hasil = {"cv": {}, "uji": {}}
for nama, m in kandidat.items():
    oof = cross_val_predict(m, Xtr, ytr, cv=cv)
    hasil["cv"][nama] = skor(ytr, oof)
    hasil["uji"][nama] = skor(yte, m.fit(Xtr, ytr).predict(Xte))

# Rentang 80% dari residual validasi silang (bukan residual latih).
model = kandidat["Regresi linear + GA (sistem)"]
residual = ytr - cross_val_predict(model, Xtr, ytr, cv=cv)
bawah, atas = np.quantile(residual, [0.1, 0.9])
p = model.predict(Xte)
hasil["rentang_80"] = {"bawah": bawah, "atas": atas,
                       "cakupan_uji": float(((yte >= p + bawah) & (yte <= p + atas)).mean())}
hasil["koefisien"] = dict(zip([n.split("__")[1] for n in model.prep_.get_feature_names_out()],
                              model.koef_[1:]))
hasil["simpangan_baku_numerik"] = dict(zip(
    ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"],
    model.prep_.named_transformers_["num"][-1].scale_))

joblib.dump({"model": model, "bawah": bawah, "atas": atas}, MODEL)
np.savetxt(HASIL / "prediksi_uji.csv", np.c_[yte, p], delimiter=",",
           header="aktual,prediksi", comments="", fmt="%.3f")
(HASIL / "metrik.json").write_text(json.dumps(hasil, indent=2, default=float), encoding="utf-8")
print(json.dumps(hasil, indent=2, default=float))
