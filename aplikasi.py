"""Aplikasi estimasi waktu pengiriman. Jalankan: python -m streamlit run aplikasi.py"""
import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sistem import FITUR, HASIL, KATEGORI, MODEL, TARGET, estimasi_banyak, muat_data

BIRU, ABU = "#257de0", "#878787"
LABEL = {
    "Distance_km": "Jarak", "Preparation_Time_min": "Durasi persiapan",
    "Courier_Experience_yrs": "Pengalaman kurir", "Traffic_Level": "Kemacetan",
    "Weather": "Cuaca", "Time_of_Day": "Waktu pemesanan", "Vehicle_Type": "Kendaraan",
    "Low": "Rendah", "Medium": "Sedang", "High": "Tinggi", "Clear": "Cerah", "Foggy": "Berkabut",
    "Rainy": "Hujan", "Snowy": "Bersalju", "Windy": "Berangin", "Morning": "Pagi",
    "Afternoon": "Siang", "Evening": "Sore/petang", "Night": "Malam", "Bike": "Sepeda (Bike)",
    "Car": "Mobil", "Scooter": "Skuter", None: "Tidak diketahui",
}

st.set_page_config(page_title="Estimasi Waktu Pengiriman", layout="centered")
st.title("Estimasi waktu pengiriman makanan")
st.caption("Regresi linear berganda yang dioptimalkan dengan genetic algorithm")

if not MODEL.exists():
    st.error("Model belum ada. Jalankan `python latih.py` lebih dulu.")
    st.stop()


@st.cache_resource
def muat_model(versi):  # versi = waktu ubah berkas, agar model baru langsung terbaca
    return joblib.load(MODEL)


paket = muat_model(MODEL.stat().st_mtime)
model = paket["model"]


def pilih(kolom, boleh_kosong=True):
    opsi = KATEGORI[kolom] + ([None] if boleh_kosong else [])
    return st.selectbox(LABEL[kolom], opsi, format_func=LABEL.get)


def nama_kolom(n):
    kolom = n.split("__", 1)[1]
    for f in FITUR:
        if kolom.startswith(f + "_") and f in KATEGORI:
            return f"{LABEL[f]}: {LABEL[kolom[len(f) + 1:]]}"
    return LABEL[kolom]


def halaman_estimasi():
    with st.form("pesanan"):
        a, b = st.columns(2)
        with a:
            jarak = st.number_input("Jarak (km)", 0.5, 20.0, 5.0, 0.1)
            siap = st.number_input("Perkiraan durasi persiapan (menit)", 5, 29, 15)
            tahu = st.checkbox("Pengalaman kurir diketahui", True)
            alami = st.number_input("Pengalaman kurir (tahun)", 0, 9, 3)
        with b:
            macet, cuaca = pilih("Traffic_Level"), pilih("Weather")
            waktu, kendaraan = pilih("Time_of_Day"), pilih("Vehicle_Type", False)
        kirim = st.form_submit_button("Hitung estimasi", type="primary")
    if not kirim:
        return
    x = pd.DataFrame([{
        "Distance_km": jarak, "Preparation_Time_min": siap,
        "Courier_Experience_yrs": float(alami) if tahu else np.nan,
        "Traffic_Level": macet or np.nan, "Weather": cuaca or np.nan,
        "Time_of_Day": waktu or np.nan, "Vehicle_Type": kendaraan}])
    dasar, ubah = (v[0] for v in model.predict_rinci(x))
    total = dasar + ubah
    k1, k2, k3 = st.columns(3)
    k1.metric("Estimasi akhir", f"{total:.0f} menit")
    k2.metric("Regresi linear awal", f"{dasar:.1f} menit")
    k3.metric("Penyesuaian GA", f"{ubah:+.1f} menit")
    st.write(f"Rentang perkiraan 80%: **{max(0, total + paket['bawah']):.0f}–"
             f"{total + paket['atas']:.0f} menit**")
    st.subheader("Faktor yang memengaruhi")
    st.caption("Pengaruh menurut model akhir, dibandingkan pesanan rata-rata.")
    f = sorted(model.kontribusi(x).items(), key=lambda i: -abs(i[1]))
    st.table(pd.DataFrame([(LABEL[n], f"{v:+.1f} menit") for n, v in f],
                          columns=["Faktor", "Pengaruh"]).set_index("Faktor"))


def halaman_banyak():
    st.write("Unggah CSV berisi beberapa pesanan. Nilai yang tidak diketahui boleh dikosongkan, "
             "kecuali jarak, durasi persiapan, dan kendaraan.")
    contoh = muat_data()[0].head(5).to_csv(index=False).encode("utf-8")
    st.download_button("Unduh contoh CSV", contoh, "contoh_pesanan.csv", "text/csv")
    berkas = st.file_uploader("Berkas CSV", type="csv")
    if berkas is None:
        return
    try:
        # sep=None mengenali koma maupun titik koma (CSV dari Excel Indonesia).
        hasil = estimasi_banyak(paket, pd.read_csv(berkas, sep=None, engine="python", dtype=str))
    except (ValueError, UnicodeDecodeError) as e:
        st.error(f"Berkas tidak dapat diproses. {e}")
        return
    ok = hasil["Keterangan"] == "OK"
    st.write(f"**{ok.sum()} dari {len(hasil)} pesanan** berhasil diestimasi.")
    if (~ok).any():
        st.warning("Sebagian baris tidak valid. Lihat kolom Keterangan.")
    st.dataframe(hasil[["Estimasi_menit", "Batas_bawah", "Batas_atas", "Keterangan",
                        *[c for c in hasil if c in FITUR]]])
    st.download_button("Unduh hasil", hasil.to_csv(index=False).encode("utf-8"),
                       "hasil_estimasi.csv", "text/csv")


def halaman_data():
    X, y = muat_data()
    d = X.assign(**{TARGET: y})
    st.subheader("Jarak dan waktu pengiriman")
    st.caption("Pada jarak yang sama, waktu pengiriman tetap bervariasi.")
    st.altair_chart(alt.Chart(d).mark_circle(size=45, color=BIRU, opacity=0.55).encode(
        x=alt.X("Distance_km", title="Jarak (km)"), y=alt.Y(TARGET, title="Waktu (menit)"),
        tooltip=list(d.columns)), width="stretch")
    st.subheader("Waktu menurut kondisi")
    f = st.selectbox("Kondisi", list(KATEGORI), format_func=LABEL.get, key="kondisi")
    r = d.dropna(subset=[f]).groupby(f)[TARGET].agg(["median", "count"]).reindex(KATEGORI[f]).reset_index()
    r["Kondisi"] = r[f].map(LABEL)
    st.altair_chart(alt.Chart(r).mark_bar(size=22, color=BIRU, cornerRadiusEnd=4).encode(
        x=alt.X("median", title="Median waktu (menit)"),
        y=alt.Y("Kondisi", sort=None, title=None),
        tooltip=["Kondisi", alt.Tooltip("median", title="Median"),
                 alt.Tooltip("count", title="Jumlah pesanan")]), width="stretch")


def halaman_ga():
    r = model.riwayat_
    a, b, c = st.columns(3)
    a.metric("Generasi", model.generasi)
    b.metric("Kromosom per generasi", model.populasi)
    c.metric("MAE latih", f"{r[-1]:.2f} menit", f"{r[-1] - r[0]:+.2f} dari regresi awal", "inverse")
    st.subheader("Perkembangan tiap generasi")
    st.caption("MAE kromosom terbaik pada data latih. Generasi 0 adalah koefisien regresi linear.")
    st.altair_chart(alt.Chart(pd.DataFrame({"Generasi": range(len(r)), "MAE": r})).mark_line(
        color=BIRU, strokeWidth=2).encode(
        x="Generasi", y=alt.Y("MAE", title="MAE (menit)", scale=alt.Scale(zero=False)),
        tooltip=["Generasi", alt.Tooltip("MAE", format=".3f")]), width="stretch")
    st.subheader("Koefisien sebelum dan sesudah GA")
    nama = ["Intersep"] + [nama_kolom(n) for n in model.prep_.get_feature_names_out()]
    k = pd.DataFrame({"Regresi linear": model.koef_awal_, "Setelah GA": model.koef_}, index=nama)
    k["Perubahan"] = k["Setelah GA"] - k["Regresi linear"]
    st.table(k.map("{:+.2f}".format))
    st.caption("Dalam menit. Jarak, persiapan, dan pengalaman dihitung per simpangan baku; "
               "kategori lain dibandingkan Cerah, Pagi, dan Sepeda.")


def halaman_evaluasi():
    m = json.loads((HASIL / "metrik.json").read_text(encoding="utf-8"))
    st.subheader("Kinerja pada 200 pesanan uji")
    st.table(pd.DataFrame(m["uji"]).T.rename(columns={"MAE": "MAE (menit)", "R2": "R²"})
             .map("{:.2f}".format))
    if (HASIL / "pasangan.csv").exists():
        st.subheader("Perbandingan 10 pasangan algoritma")
        st.caption("Validasi silang pada data latih. MAE lebih kecil berarti lebih akurat.")
        p = pd.read_csv(HASIL / "pasangan.csv")
        p = p[p.Jumlah == 2].sort_values("MAE")
        st.table(p.set_index("Algoritma")[["MAE", "RMSE", "R2"]].rename(columns={"R2": "R²"})
                 .map("{:.2f}".format))
    if (HASIL / "ablasi.csv").exists():
        st.subheader("Studi ablasi")
        st.caption("Kenaikan MAE saat satu komponen dihilangkan. Garis menunjukkan interval 95%.")
        d = pd.read_csv(HASIL / "ablasi.csv").iloc[1:]
        dasar = alt.Chart(d).encode(y=alt.Y("Skenario", sort="-x", title=None,
                                            axis=alt.Axis(labelLimit=260)))
        tip = ["Skenario", alt.Tooltip("Selisih_MAE", format="+.2f"), alt.Tooltip("MAE", format=".2f")]
        st.altair_chart(
            dasar.mark_bar(size=16, color=BIRU, cornerRadiusEnd=4).encode(
                x=alt.X("Selisih_MAE", title="Perubahan MAE (menit)"), tooltip=tip)
            + dasar.mark_rule(color=ABU, strokeWidth=2).encode(x="KI95_bawah", x2="KI95_atas"),
            width="stretch")


for tab, isi in zip(
        st.tabs(["Estimasi", "Banyak pesanan", "Analisis data", "Proses GA", "Evaluasi"]),
        [halaman_estimasi, halaman_banyak, halaman_data, halaman_ga, halaman_evaluasi]):
    with tab:
        isi()
