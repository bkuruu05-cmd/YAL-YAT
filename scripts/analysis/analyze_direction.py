import pandas as pd

FILE = "data/processed/system_direction.csv"

df = pd.read_csv(
    FILE,
    parse_dates=["datetime"]
)

# Eksik hedefleri güvenli şekilde çıkar
df = df.dropna(subset=["direction"])

df["year"] = df["datetime"].dt.year
df["month"] = df["datetime"].dt.month
df["hour"] = df["datetime"].dt.hour
df["dayofweek"] = df["datetime"].dt.dayofweek


# ============================================================
# 1. AYLIK DAĞILIM
# ============================================================

print("\n" + "=" * 70)
print("AYLIK YAL / YAT DAĞILIMI")
print("=" * 70)

monthly = pd.crosstab(
    df["month"],
    df["direction"],
    normalize="index"
) * 100

monthly = monthly.reindex(
    columns=["YAL", "YAT", "DENGE"]
)

monthly = monthly.round(2)

print(monthly)


# ============================================================
# 2. YILLARA GÖRE AYLIK DAĞILIM
# ============================================================

print("\n" + "=" * 70)
print("YIL × AY YAL ORANI")
print("=" * 70)

year_month = pd.crosstab(
    [df["year"], df["month"]],
    df["direction"],
    normalize="index"
) * 100

year_month = year_month.reindex(
    columns=["YAL", "YAT", "DENGE"]
)

print(year_month.round(2))


# ============================================================
# 3. SAATLİK DAĞILIM
# ============================================================

print("\n" + "=" * 70)
print("SAATLİK YAL / YAT DAĞILIMI")
print("=" * 70)

hourly = pd.crosstab(
    df["hour"],
    df["direction"],
    normalize="index"
) * 100

hourly = hourly.reindex(
    columns=["YAL", "YAT", "DENGE"]
)

print(hourly.round(2))


# ============================================================
# 4. AY × SAAT YAL ORANI
# ============================================================

print("\n" + "=" * 70)
print("AY × SAAT YAL ORANI (%)")
print("=" * 70)

yal_df = df.copy()

yal_df["YAL"] = (
    yal_df["direction"] == "YAL"
).astype(int)

heatmap = yal_df.pivot_table(
    index="month",
    columns="hour",
    values="YAL",
    aggfunc="mean"
) * 100

print(heatmap.round(1))


# ============================================================
# 5. YAZ vs KIŞ
# ============================================================

df["season"] = df["month"].map({
    12: "Kış",
    1: "Kış",
    2: "Kış",
    3: "İlkbahar",
    4: "İlkbahar",
    5: "İlkbahar",
    6: "Yaz",
    7: "Yaz",
    8: "Yaz",
    9: "Sonbahar",
    10: "Sonbahar",
    11: "Sonbahar"
})

print("\n" + "=" * 70)
print("MEVSİMSEL DAĞILIM")
print("=" * 70)

seasonal = pd.crosstab(
    df["season"],
    df["direction"],
    normalize="index"
) * 100

seasonal = seasonal.reindex(
    columns=["YAL", "YAT", "DENGE"]
)

print(seasonal.round(2))