import pandas as pd
import numpy as np
from pathlib import Path

INPUT_PATH = Path("data/processed/day_ahead_1700.csv")
OUTPUT_PATH = Path("data/processed/features_1700.csv")

print("Day-ahead dataset yükleniyor...")

df = pd.read_csv(INPUT_PATH)

df["target_datetime"] = pd.to_datetime(
    df["target_datetime"],
    errors="coerce"
)

df["forecast_date"] = pd.to_datetime(
    df["forecast_date"],
    errors="coerce"
)

df = df.sort_values("target_datetime").reset_index(drop=True)

# ============================================================
# TEMEL ZAMAN DEĞİŞKENLERİ
# ============================================================

print("Calendar feature'ları oluşturuluyor...")

df["target_hour"] = df["target_datetime"].dt.hour
df["target_dayofweek"] = df["target_datetime"].dt.dayofweek
df["target_month"] = df["target_datetime"].dt.month
df["target_day"] = df["target_datetime"].dt.day
df["target_year"] = df["target_datetime"].dt.year

df["is_weekend"] = (
    df["target_dayofweek"] >= 5
).astype(int)

# Sin/cos cyclic encoding
df["hour_sin"] = np.sin(
    2 * np.pi * df["target_hour"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["target_hour"] / 24
)

df["dow_sin"] = np.sin(
    2 * np.pi * df["target_dayofweek"] / 7
)

df["dow_cos"] = np.cos(
    2 * np.pi * df["target_dayofweek"] / 7
)

# ============================================================
# D+1 MARKET FEATURELARI
# ============================================================

print("D+1 market feature'ları oluşturuluyor...")

# Arz-talep farkı
df["d1_supply_demand_gap"] = (
    df["d1_kgup_total"]
    - df["d1_load_forecast"]
)

# KGÜP / Load oranı
df["d1_generation_load_ratio"] = (
    df["d1_kgup_total"]
    / df["d1_load_forecast"].replace(0, np.nan)
)

# KGÜP generation mix share'leri
mix_cols = [
    "natural_gas",
    "wind",
    "lignite",
    "hard_coal",
    "import_coal",
    "fuel_oil",
    "geothermal",
    "dammed_hydro",
    "naphtha",
    "biomass",
    "river",
    "solar",
    "other"
]

for source in mix_cols:

    kgup_col = f"d1_kgup_{source}"

    if kgup_col in df.columns:

        df[f"d1_{source}_share"] = (
            df[kgup_col]
            / df["d1_kgup_total"].replace(0, np.nan)
        )

# Yenilenebilir toplam
renewable_cols = [
    "d1_kgup_wind",
    "d1_kgup_solar",
    "d1_kgup_dammed_hydro",
    "d1_kgup_river",
    "d1_kgup_geothermal",
    "d1_kgup_biomass"
]

existing_renewable = [
    c for c in renewable_cols
    if c in df.columns
]

df["d1_renewable_generation"] = (
    df[existing_renewable].sum(axis=1)
)

df["d1_renewable_share"] = (
    df["d1_renewable_generation"]
    / df["d1_kgup_total"].replace(0, np.nan)
)

# ============================================================
# D-1 GERÇEKLEŞEN GENERATION FEATURELARI
# ============================================================

print("D-1 generation feature'ları oluşturuluyor...")

df["dminus1_supply_demand_gap"] = (
    df["dminus1_gen_total"]
    - df["d1_load_forecast"]
)

# D-1 generation mix share
gen_mix_cols = [
    "natural_gas",
    "dammed_hydro",
    "lignite",
    "river",
    "import_coal",
    "wind",
    "solar",
    "fuel_oil",
    "geothermal",
    "asphaltite_coal",
    "black_coal",
    "biomass",
    "naphtha",
    "lng",
    "waste_heat"
]

for source in gen_mix_cols:

    gen_col = f"dminus1_gen_{source}"

    if gen_col in df.columns:

        df[f"dminus1_{source}_share"] = (
            df[gen_col]
            / df["dminus1_gen_total"].replace(0, np.nan)
        )

# D-1 renewable generation
gen_renewable_cols = [
    "dminus1_gen_dammed_hydro",
    "dminus1_gen_river",
    "dminus1_gen_wind",
    "dminus1_gen_solar",
    "dminus1_gen_geothermal",
    "dminus1_gen_biomass"
]

existing_gen_renewable = [
    c for c in gen_renewable_cols
    if c in df.columns
]

df["dminus1_renewable_generation"] = (
    df[existing_gen_renewable].sum(axis=1)
)

df["dminus1_renewable_share"] = (
    df["dminus1_renewable_generation"]
    / df["dminus1_gen_total"].replace(0, np.nan)
)

# ============================================================
# D+1 vs D-1 DEĞİŞİMLER
# ============================================================

print("D+1 / D-1 değişim feature'ları oluşturuluyor...")

df["generation_change_vs_dminus1"] = (
    df["d1_kgup_total"]
    - df["dminus1_gen_total"]
)

df["generation_change_pct"] = (
    df["d1_kgup_total"]
    / df["dminus1_gen_total"].replace(0, np.nan)
    - 1
)

df["renewable_change"] = (
    df["d1_renewable_generation"]
    - df["dminus1_renewable_generation"]
)

# ============================================================
# PTF LAG FEATURELARI
# ============================================================

print("PTF lag feature'ları oluşturuluyor...")

# PTF geçmiş gerçekleşen değer.
# Hedef saat bazında geçmiş günler.
#
# Örn:
# 2024-01-02 14:00 hedefi
# → 2024-01-01 14:00 PTF
# → 2023-12-26 14:00 PTF

# ============================================================
# PTF LAG FEATURELARI
# ============================================================

print("PTF lag feature'ları oluşturuluyor...")

# Her target_datetime için bilinen D+1 PTF
ptf_history = (
    df[
        [
            "target_datetime",
            "d1_ptf"
        ]
    ]
    .drop_duplicates("target_datetime")
    .copy()
)

# Tarih index'i
ptf_history = ptf_history.set_index(
    "target_datetime"
)["d1_ptf"]

for days in [1, 2, 7]:

    lag_datetime = (
        df["target_datetime"]
        - pd.Timedelta(days=days)
    )

    df[f"ptf_lag_{days}d"] = (
        lag_datetime.map(ptf_history)
    )

# ============================================================
# SMF / SYSTEM DIRECTION ŞİMDİLİK EKLENMİYOR
# ============================================================

print(
    "SMF / YAL-YAT historical lag'leri "
    "publication-lag nedeniyle şimdilik dışarıda bırakılıyor."
)

# ============================================================
# TEMİZLEME
# ============================================================

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

# ============================================================
# KAYDET
# ============================================================

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# KONTROLLER
# ============================================================

print("\n" + "=" * 80)
print("FEATURE DATASET")
print("=" * 80)

print(f"Satır sayısı : {len(df):,}")
print(f"Sütun sayısı : {len(df.columns)}")

print(
    f"İlk hedef : "
    f"{df['target_datetime'].min()}"
)

print(
    f"Son hedef : "
    f"{df['target_datetime'].max()}"
)

print("\nDuplicate:")
print(
    df["target_datetime"]
    .duplicated()
    .sum()
)

print("\nÖnemli feature eksikleri:")
print("-" * 80)

check_cols = [
    "d1_ptf",
    "d1_kgup_total",
    "d1_load_forecast",
    "d1_supply_demand_gap",
    "d1_generation_load_ratio",
    "d1_renewable_share",
    "dminus1_gen_total",
    "generation_change_vs_dminus1",
    "ptf_lag_1d",
    "ptf_lag_2d",
    "ptf_lag_7d",
    "target_direction"
]

for col in check_cols:

    if col in df.columns:

        print(
            f"{col:<35}"
            f"{df[col].isna().sum():,}"
        )

print("\nTarget dağılımı:")
print("-" * 80)
print(
    df["target_direction"]
    .value_counts(dropna=False)
)

print("\nÖrnek feature'lar:")
print("-" * 80)

preview_cols = [
    "forecast_date",
    "target_datetime",
    "target_hour",
    "d1_ptf",
    "d1_kgup_total",
    "d1_load_forecast",
    "d1_supply_demand_gap",
    "d1_renewable_share",
    "dminus1_gen_total",
    "generation_change_vs_dminus1",
    "ptf_lag_1d",
    "ptf_lag_2d",
    "ptf_lag_7d",
    "target_direction"
]

print(
    df[preview_cols]
    .head(10)
    .to_string(index=False)
)

print("\nDataset hazır:")
print(OUTPUT_PATH)