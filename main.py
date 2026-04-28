# ============================================================
#  PRAKTIKUM ANALISIS & VISUALISASI DATA - E-COMMERCE
#  File   : main.py
#  Dataset: data_praktikum_analisis_data.csv
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import datetime as dt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from scipy import stats

# ──────────────────────────────────────────────
# LANGKAH 1 — LOAD & INSPEKSI DATA
# ──────────────────────────────────────────────
print("=" * 55)
print("  LANGKAH 1: LOAD & INSPEKSI DATA")
print("=" * 55)

df = pd.read_csv("data_penjualan/data_praktikum_analisis_data.csv")

print("\n[INFO] 5 baris pertama:")
print(df.head())

print("\n[INFO] Tipe data setiap kolom:")
print(df.info())

print("\n[INFO] Jumlah nilai kosong per kolom:")
print(df.isnull().sum())

print("\n[INFO] Statistik deskriptif:")
print(df.describe())

# ──────────────────────────────────────────────
# LANGKAH 2 — DATA CLEANING
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  LANGKAH 2: DATA CLEANING")
print("=" * 55)

# Konversi Date ke datetime
df["Date"] = pd.to_datetime(df["Date"], format="%m-%d-%y")

# Hapus baris dengan Amount kosong atau negatif
rows_before = len(df)
df = df.dropna(subset=["Amount"])
df = df[df["Amount"] > 0]
df = df[df["Qty"] > 0]
rows_after = len(df)

print(f"\n[INFO] Baris dihapus saat cleaning : {rows_before - rows_after}")
print(f"[INFO] Baris tersisa               : {rows_after}")

# Tambah kolom bulan untuk analisis tren
df["Month"] = df["Date"].dt.to_period("M").astype(str)

# Hitung harga per unit
df["Price_Per_Unit"] = df["Amount"] / df["Qty"]

# ──────────────────────────────────────────────
# LANGKAH 3 — TREN PENJUALAN BULANAN (Line Chart)
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  LANGKAH 3: TREN PENJUALAN BULANAN")
print("=" * 55)

monthly_sales = df.groupby("Month")["Amount"].sum().reset_index()
monthly_sales.columns = ["Month", "Total_Sales"]

print("\n[INFO] Total penjualan per bulan:")
print(monthly_sales.to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(monthly_sales["Month"], monthly_sales["Total_Sales"],
        marker="o", color="#2563EB", linewidth=2.5, markersize=7)
ax.fill_between(monthly_sales["Month"], monthly_sales["Total_Sales"],
                alpha=0.15, color="#2563EB")
ax.set_title("Tren Penjualan Bulanan", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Bulan")
ax.set_ylabel("Total Penjualan (Rp)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"Rp {x/1_000_000:.1f}Jt"))
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("01_tren_penjualan_bulanan.png", dpi=150)
plt.close()
print("[SAVED] 01_tren_penjualan_bulanan.png")

# ──────────────────────────────────────────────
# LANGKAH 4 — ANALISIS KORELASI (Heatmap)
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  LANGKAH 4: ANALISIS KORELASI")
print("=" * 55)

corr_cols = ["Amount", "Price_Per_Unit", "Qty"]
correlation = df[corr_cols].corr()

print("\n[INFO] Matriks korelasi:")
print(correlation.round(3))

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, vmin=-1, vmax=1)
ax.set_title("Peta Korelasi Antar Variabel", fontsize=13, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("02_korelasi_heatmap.png", dpi=150)
plt.close()
print("[SAVED] 02_korelasi_heatmap.png")

# ──────────────────────────────────────────────
# TUGAS 1 — PRODUK UNDERPERFORMER (Scatter Plot)
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TUGAS 1: IDENTIFIKASI PRODUK UNDERPERFORMER")
print("=" * 55)

product_perf = df.groupby("Category").agg(
    Avg_Price=("Price_Per_Unit", "mean"),
    Total_Qty=("Qty", "sum")
).reset_index()

avg_price_threshold = product_perf["Avg_Price"].mean()
underperformer = product_perf[
    (product_perf["Avg_Price"] > avg_price_threshold) &
    (product_perf["Total_Qty"] == product_perf["Total_Qty"].min())
]

print(f"\n[INFO] Rata-rata harga seluruh kategori: Rp {avg_price_threshold:,.0f}")
print("\n[INFO] Performa per kategori produk:")
print(product_perf.to_string(index=False))
print("\n[INFO] Produk UNDERPERFORMER (Harga > Rata-rata & Qty Terendah):")
print(underperformer.to_string(index=False))

colors = ["#EF4444" if (row["Avg_Price"] > avg_price_threshold and
          row["Total_Qty"] == product_perf["Total_Qty"].min())
          else "#3B82F6"
          for _, row in product_perf.iterrows()]

fig, ax = plt.subplots(figsize=(9, 6))
scatter = ax.scatter(product_perf["Avg_Price"], product_perf["Total_Qty"],
                     c=colors, s=200, edgecolors="white", linewidth=1.5, zorder=3)
ax.axvline(avg_price_threshold, color="gray", linestyle="--",
           linewidth=1.2, label=f"Avg Price = Rp {avg_price_threshold/1_000_000:.1f}Jt")

for _, row in product_perf.iterrows():
    ax.annotate(row["Category"],
                (row["Avg_Price"], row["Total_Qty"]),
                textcoords="offset points", xytext=(8, 5), fontsize=9)

ax.set_title("Scatter Plot: Harga vs Volume Penjualan per Kategori",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Rata-rata Harga per Unit (Rp)")
ax.set_ylabel("Total Quantity Terjual")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"Rp {x/1_000_000:.1f}Jt"))
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("03_underperformer_scatter.png", dpi=150)
plt.close()
print("[SAVED] 03_underperformer_scatter.png")

# ──────────────────────────────────────────────
# TUGAS 2 — SEGMENTASI PELANGGAN (RFM Analysis)
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TUGAS 2: SEGMENTASI PELANGGAN (RFM ANALYSIS)")
print("=" * 55)

snapshot_date = df["Date"].max() + dt.timedelta(days=1)

rfm = df.groupby("Order ID").agg(
    Recency  =("Date",  lambda x: (snapshot_date - x.max()).days),
    Frequency=("Order ID",    "count"),
    Monetary =("Amount", "sum")
).reset_index()

rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5, 4, 3, 2, 1], duplicates="drop")
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5,
                          labels=[1, 2, 3, 4, 5], duplicates="drop")
rfm["M_Score"] = pd.qcut(rfm["Monetary"], 5, labels=[1, 2, 3, 4, 5], duplicates="drop")

rfm["RFM_Group"] = (rfm["R_Score"].astype(str) +
                    rfm["F_Score"].astype(str) +
                    rfm["M_Score"].astype(str))
rfm["RFM_Score"] = (rfm["R_Score"].astype(int) +
                    rfm["F_Score"].astype(int) +
                    rfm["M_Score"].astype(int))

def segment_customer(score):
    if score >= 13:
        return "Champions 🏆"
    elif score >= 10:
        return "Loyal 💚"
    elif score >= 7:
        return "At Risk ⚠️"
    else:
        return "Lost ❌"

rfm["Segment"] = rfm["RFM_Score"].apply(segment_customer)

print(f"\n[INFO] Snapshot Date : {snapshot_date.date()}")
print("\n[INFO] 10 pelanggan teratas (RFM Score):")
print(rfm.sort_values("RFM_Score", ascending=False).head(10).to_string(index=False))

segment_count = rfm["Segment"].value_counts().reset_index()
segment_count.columns = ["Segment", "Count"]

palette = {"Champions 🏆": "#16A34A", "Loyal 💚": "#3B82F6",
           "At Risk ⚠️": "#F59E0B", "Lost ❌": "#EF4444"}

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(segment_count["Segment"], segment_count["Count"],
               color=[palette.get(s, "#94A3B8") for s in segment_count["Segment"]],
               edgecolor="white")
for bar, count in zip(bars, segment_count["Count"]):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
            str(count), va="center", fontsize=10, fontweight="bold")
ax.set_title("Segmentasi Pelanggan Berdasarkan RFM Score",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Jumlah Pelanggan")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("04_rfm_segmentasi.png", dpi=150)
plt.close()
print("[SAVED] 04_rfm_segmentasi.png")

# ──────────────────────────────────────────────
# TUGAS 3 — EFISIENSI KATEGORI (Bar Chart Horizontal)
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TUGAS 3: EFISIENSI KATEGORI PRODUK")
print("=" * 55)

cat_perf = df.groupby("Category").agg(
    Revenue   =("Amount", "sum"),
    Quantity  =("Qty",   "sum")
).reset_index()

cat_perf["Efficiency"] = (cat_perf["Revenue"] / cat_perf["Quantity"]).round(2)
cat_perf = cat_perf.sort_values("Efficiency")

print("\n[INFO] Efisiensi (Revenue per Qty) per kategori:")
print(cat_perf.to_string(index=False))

colors_roi = ["#EF4444" if r < cat_perf["Efficiency"].median() else "#16A34A"
              for r in cat_perf["Efficiency"]]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(cat_perf["Category"], cat_perf["Efficiency"],
               color=colors_roi, edgecolor="white")
ax.axvline(cat_perf["Efficiency"].median(), color="gray", linestyle="--", linewidth=1.2, label="Median")
for bar, val in zip(bars, cat_perf["Efficiency"]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"Rp {val:,.0f}", va="center", fontsize=10, fontweight="bold")
ax.set_title("Efisiensi Kategori Produk (Revenue / Qty)",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Revenue per Unit (Rp)")
ax.legend()
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("05_efisiensi_kategori.png", dpi=150)
plt.close()
print("[SAVED] 05_efisiensi_kategori.png")

# ──────────────────────────────────────────────
# TUGAS 4 — UJI HIPOTESIS (Qty vs Sales)
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TUGAS 4: UJI HIPOTESIS — QTY TINGGI vs RENDAH")
print("=" * 55)

median_qty = df["Qty"].median()
high_qty = df[df["Qty"] >  median_qty]["Amount"]
low_qty  = df[df["Qty"] <= median_qty]["Amount"]

t_stat, p_value = stats.ttest_ind(high_qty, low_qty)

print(f"\n[INFO] Median Quantity          : {median_qty:.0f}")
print(f"[INFO] Rata-rata Sales Qty Tinggi : Rp {high_qty.mean():,.0f}")
print(f"[INFO] Rata-rata Sales Qty Rendah : Rp {low_qty.mean():,.0f}")
print(f"[INFO] T-Statistic             : {t_stat:.4f}")
print(f"[INFO] P-Value                 : {p_value:.4f}")
if p_value < 0.05:
    print("[KESIMPULAN] ✅ Perbedaan SIGNIFIKAN (p < 0.05) — Qty tinggi terbukti meningkatkan penjualan.")
else:
    print("[KESIMPULAN] ❌ Perbedaan TIDAK signifikan (p ≥ 0.05).")

fig, ax = plt.subplots(figsize=(8, 5))
bp = ax.boxplot([low_qty.values, high_qty.values],
           labels=["Qty Rendah\n(≤ Median)", "Qty Tinggi\n(> Median)"],
           patch_artist=True,
           boxprops=dict(facecolor="#BFDBFE", edgecolor="black", linewidth=1.5),
           medianprops=dict(color="#1D4ED8", linewidth=2.5),
           whiskerprops=dict(color="black", linewidth=1.5),
           capprops=dict(color="black", linewidth=1.5))
ax.set_title("Distribusi Penjualan: Qty Rendah vs Qty Tinggi",
             fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("Total Penjualan (Rp)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"Rp {x/1_000_000:.1f}Jt"))
ax.text(0.5, 0.97, f"p-value = {p_value:.4f}",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=11, color="red" if p_value < 0.05 else "gray", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("06_uji_hipotesis_boxplot.png", dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("[SAVED] 06_uji_hipotesis_boxplot.png")

# ──────────────────────────────────────────────
# TUGAS 5 — REGRESI LINEAR (Price → Sales)
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TUGAS 5: REGRESI LINEAR — Price vs Amount")
print("=" * 55)

X = df[["Price_Per_Unit"]]
y = df["Amount"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

r2    = model.score(X_test, y_test)
coeff = model.coef_[0]
intercept = model.intercept_

print(f"\n[INFO] Koefisien (slope) : {coeff:.4f}")
print(f"[INFO] Intercept         : {intercept:,.0f}")
print(f"[INFO] R² Score          : {r2:.4f}")
print(f"\n[INTERPRETASI] Setiap kenaikan Rp 1 harga → peningkatan penjualan Rp {coeff:.4f}")

y_pred_line = model.predict(X)
sorted_idx  = X["Price_Per_Unit"].argsort()

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(X, y, alpha=0.5, color="#3B82F6", s=50, label="Data Aktual")
ax.plot(X.iloc[sorted_idx], y_pred_line[sorted_idx],
        color="#EF4444", linewidth=2, label=f"Regresi Linear (R²={r2:.2f})")
ax.set_title("Regresi Linear: Price per Unit vs Amount",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Price per Unit (Rp)")
ax.set_ylabel("Amount (Rp)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"Rp {x/1_000_000:.1f}Jt"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f"Rp {x/1_000_000:.1f}Jt"))
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("07_regresi_linear.png", dpi=150)
plt.close()
print("[SAVED] 07_regresi_linear.png")

# ──────────────────────────────────────────────
# RINGKASAN AKHIR
# ──────────────────────────────────────────────
print("\n" + "=" * 55)
print("  RINGKASAN & REKOMENDASI")
print("=" * 55)
best_cat    = cat_perf.iloc[-1]["Category"]
worst_cat   = cat_perf.iloc[0]["Category"]
top_segment = rfm["Segment"].value_counts().idxmax()

print(f"""
BUSINESS QUESTIONS TERJAWAB:
  1. Produk Underperformer → Harga tinggi, Qty rendah (lihat grafik scatter)
  2. Segmen Terbanyak      → {top_segment}
  3. Kategori Paling Efisien (Revenue/Qty Tertinggi) → {best_cat}
  4. Kategori Paling Boros  (Revenue/Qty Terendah)   → {worst_cat}
  5. Pengaruh Qty          → p-value={p_value:.4f} ({'Signifikan ✅' if p_value < 0.05 else 'Tidak Signifikan ❌'})
  6. Model Prediksi        → R²={r2:.2f} (Price menjelaskan {r2*100:.1f}% variasi penjualan)

REKOMENDASI:
  • Fokuskan penjualan di kategori "{best_cat}" (Revenue/Qty tertinggi).
  • Review strategi kategori "{worst_cat}" (Revenue/Qty terendah).
  • Berikan voucher loyalitas kepada pelanggan segmen "Champions 🏆".
  • {"Pertahankan pricing tinggi karena terbukti berpengaruh signifikan." if p_value < 0.05 else "Evaluasi strategi pricing dan positioning produk."}
""")

print("=" * 55)
print("  SEMUA GRAFIK TERSIMPAN DI FOLDER YANG SAMA")
print("=" * 55)