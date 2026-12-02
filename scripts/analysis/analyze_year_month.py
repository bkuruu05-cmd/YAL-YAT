import pandas as pd

FILE = "data/processed/system_direction.csv"

df = pd.read_csv(
    FILE,
    parse_dates=["datetime"]
)

# Eksik hedefleri çıkar
df = df.dropna(subset=["direction"])

df["year"] = df["datetime"].dt.year
df["month"] = df["datetime"].dt.month

# Sadece YAL/YAT üzerinden oran hesaplamak için
df_binary = df[df["direction"].isin(["YAL", "YAT"])].copy()

df_binary["YAL"] = (
    df_binary["direction"] == "YAL"
).astype(int)


# ============================================================
# 1. YIL × AY — YAL ORANI
# ============================================================

print("\n" + "=" * 70)
print("YIL × AY — YAL ORANI (%)")
print("=" * 70)

yal_ratio = df_binary.pivot_table(
    index="year",
    columns="month",
    values="YAL",
    aggfunc="mean"
) * 100

yal_ratio = yal_ratio.round(2)

print(yal_ratio.to_string())


# ============================================================
# 2. YIL × AY — YAL/YAT SAYILARI
# ============================================================

print("\n" + "=" * 70)
print("YIL × AY — YAL SAYILARI")
print("=" * 70)

yal_counts = pd.crosstab(
    df_binary["year"],
    df_binary["month"],
    values=df_binary["YAL"],
    aggfunc="sum"
)

print(yal_counts.to_string())


print("\n" + "=" * 70)
print("YIL × AY — TOPLAM SAAT")
print("=" * 70)

total_counts = pd.crosstab(
    df_binary["year"],
    df_binary["month"]
)

print(total_counts.to_string())


# ============================================================
# 3. AY BAZINDA TÜM YILLARIN ORTALAMASI
# ============================================================

print("\n" + "=" * 70)
print("AYLIK YAL ORANI — TÜM YILLAR")
print("=" * 70)

monthly = (
    df_binary
    .groupby("month")["YAL"]
    .mean()
    * 100
)

print(monthly.round(2).to_string())


# ============================================================
# 4. İLKBAHAR AYLARINI AYRI İNCELE
# ============================================================

print("\n" + "=" * 70)
print("İLKBAHAR — MART / NİSAN / MAYIS")
print("=" * 70)

spring = (
    df_binary[df_binary["month"].isin([3, 4, 5])]
    .groupby(["year", "month"])["YAL"]
    .agg(["mean", "count"])
)

spring["YAL_%"] = spring["mean"] * 100

spring = spring.drop(columns=["mean"])

print(spring.round(2).to_string())


# ============================================================
# 5. YIL BAZINDA GENEL YAL ORANI
# ============================================================

print("\n" + "=" * 70)
print("YIL BAZINDA GENEL YAL ORANI")
print("=" * 70)

yearly = (
    df_binary
    .groupby("year")["YAL"]
    .mean()
    * 100
)

print(yearly.round(2).to_string())