"""Pengujian otomatis. Jalankan: python -m unittest uji -v"""
import unittest

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from sistem import FITUR, MODEL, ROOT, EstimatorWaktu, bagi_data, estimasi_banyak, periksa_pesanan

Xtr, Xte, ytr, yte = bagi_data()
BARIS = {"Distance_km": "5,2", "Preparation_Time_min": "15", "Courier_Experience_yrs": "",
         "Traffic_Level": "low", "Weather": "Clear", "Time_of_Day": "Morning", "Vehicle_Type": "Bike"}


class UjiModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = EstimatorWaktu().fit(Xtr, ytr)

    def test_ga_tidak_lebih_buruk_dari_regresi_pada_data_latih(self):
        dasar, _ = self.m.predict_rinci(Xtr)
        self.assertLess(np.abs(ytr - self.m.predict(Xtr)).mean(), np.abs(ytr - dasar).mean())

    def test_riwayat_ga_tidak_pernah_memburuk(self):
        self.assertEqual(len(self.m.riwayat_), 151)
        self.assertTrue((np.diff(self.m.riwayat_) <= 0).all())

    def test_hasil_dapat_diulang(self):
        np.testing.assert_array_equal(self.m.koef_, EstimatorWaktu().fit(Xtr, ytr).koef_)

    def test_kontribusi_menjelaskan_selisih_dari_rata_rata(self):
        x = Xte.iloc[[0]]
        rata = self.m.koef_ @ np.r_[1, self.m.rata_z_]
        self.assertAlmostEqual(rata + sum(self.m.kontribusi(x).values()), self.m.predict(x)[0])

    def test_akurasi_data_uji(self):
        self.assertLess(np.abs(yte - self.m.predict(Xte)).mean(), 6.5)


class UjiValidasi(unittest.TestCase):
    def cek(self, **ubah):
        return periksa_pesanan(pd.DataFrame([{**BARIS, **ubah}]))[1].iloc[0]

    def test_valid_dengan_koma_desimal_dan_sel_kosong(self):
        X, masalah = periksa_pesanan(pd.DataFrame([BARIS]))
        self.assertEqual(masalah.iloc[0], "")
        self.assertEqual((X.Distance_km[0], X.Traffic_Level[0]), (5.2, "Low"))

    def test_input_salah_ditolak(self):
        for ubah in ({"Distance_km": "50"}, {"Distance_km": "abc"}, {"Distance_km": ""},
                     {"Weather": "Badai"}, {"Vehicle_Type": ""}):
            with self.subTest(ubah):
                self.assertIn(next(iter(ubah)), self.cek(**ubah))

    def test_kolom_hilang(self):
        with self.assertRaisesRegex(ValueError, "Weather"):
            periksa_pesanan(pd.DataFrame([BARIS]).drop(columns="Weather"))

    def test_baris_salah_tidak_menggagalkan_baris_lain(self):
        h = estimasi_banyak(joblib.load(MODEL), pd.DataFrame([BARIS, {**BARIS, "Distance_km": "99"}]))
        self.assertEqual(h.Estimasi_menit.notna().tolist(), [True, False])
        self.assertTrue(h.Batas_bawah[0] <= h.Estimasi_menit[0] <= h.Batas_atas[0])


class UjiAplikasi(unittest.TestCase):
    def setUp(self):
        self.a = AppTest.from_file(str(ROOT / "aplikasi.py"), default_timeout=30).run()

    def hitung(self):
        next(b for b in self.a.button if b.label == "Hitung estimasi").click()
        self.a.run()
        self.assertFalse(self.a.exception)
        return next(m.value for m in self.a.metric if m.label == "Estimasi akhir")

    def test_semua_halaman_tampil(self):
        self.assertFalse(self.a.exception)
        self.assertEqual(len(self.a.tabs), 5)

    def test_estimasi(self):
        dekat = int(self.hitung().split()[0])
        self.a.number_input[0].set_value(20.0)
        self.assertGreater(int(self.hitung().split()[0]), dekat)

    def test_kondisi_tidak_diketahui(self):
        self.a.checkbox[0].uncheck()
        for i in range(3):
            self.a.selectbox[i].select(None)
        self.assertTrue(self.hitung().endswith("menit"))


if __name__ == "__main__":
    unittest.main()
