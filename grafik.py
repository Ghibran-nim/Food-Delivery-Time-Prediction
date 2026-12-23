"""Grafik statis untuk laporan."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sistem import HASIL

BIRU, TINTA, REDUP = "#257de0", "#191919", "#666666"
plt.rcParams.update({"font.family": "Segoe UI", "text.color": TINTA, "axes.edgecolor": "#cccccc",
                     "xtick.color": REDUP, "ytick.color": TINTA, "axes.labelcolor": REDUP})


def bersih(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


d = pd.read_csv(HASIL / "ablasi.csv").iloc[1:].sort_values("Selisih_MAE")
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.barh(d.Skenario, d.Selisih_MAE, height=.5, color=BIRU)
ax.errorbar(d.Selisih_MAE, d.Skenario, fmt="none", ecolor=TINTA, elinewidth=1, capsize=3,
            xerr=[d.Selisih_MAE - d.KI95_bawah, d.KI95_atas - d.Selisih_MAE])
for s, v, a in zip(d.Skenario, d.Selisih_MAE, d.KI95_atas):
    ax.annotate(f"{v:+.2f}", (max(a, 0), s), (6, 0), textcoords="offset points", va="center")
ax.axvline(0, color=REDUP, lw=1)
ax.grid(axis="x", color="#eeeeee")
bersih(ax)
ax.spines["left"].set_visible(False)
ax.set_xlim(-.6, d.KI95_atas.max() + 1.2)
ax.set_xlabel("Perubahan MAE terhadap baseline (menit), garis = interval kepercayaan 95%")
ax.set_title("Menghilangkan jarak paling merusak akurasi", loc="left", fontweight="bold")
fig.tight_layout()
fig.savefig(HASIL / "ablasi.png", dpi=160)

p = pd.read_csv(HASIL / "prediksi_uji.csv")
fig, ax = plt.subplots(figsize=(6, 5.6))
ax.plot([0, 150], [0, 150], color=REDUP, lw=1, ls="--")
ax.annotate("prediksi = aktual", (122, 126), rotation=45, color=REDUP, ha="center", va="center")
ax.scatter(p.aktual, p.prediksi, s=34, color=BIRU, edgecolor="white", linewidth=.8)
ax.set(xlim=(0, 150), ylim=(0, 150), aspect="equal", xlabel="Waktu aktual (menit)",
       ylabel="Waktu prediksi (menit)")
ax.grid(color="#eeeeee")
bersih(ax)
ax.set_title("Prediksi sistem pada 200 pesanan uji", loc="left", fontweight="bold")
fig.tight_layout()
fig.savefig(HASIL / "prediksi_uji.png", dpi=160)
