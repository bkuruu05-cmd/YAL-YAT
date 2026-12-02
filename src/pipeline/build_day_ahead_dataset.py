import pandas as pd
from pathlib import Path

MASTER_PATH = Path("data/processed/master_market_data.csv")
OUTPUT_PATH = Path("data/processed/day_ahead_1700.csv")

print("Master dataset yükleniyor...")

df = pd.read_csv(MASTER_PATH)

df["datetime"] = pd.to_datetime(
    df["datetime"],
    errors="coerce"
)

df = df.sort_values("datetime").reset_index(drop=True)

# Saat bilgisini datetime'dan üret
df["hour"] = df["datetime"].dt.hour

# ============================================================
# GENERATION SÜTUNLARI
# ============================================================

generation_cols = [
    "gen_total",
    "gen_natural_gas",
    "gen_dammed_hydro",
    "gen_lignite",
    "gen_river",
    "gen_import_coal",
    "gen_wind",
    "gen_solar",
    "gen_fuel_oil",
    "gen_geothermal",
    "gen_asphaltite_coal",
    "gen_black_coal",
    "gen_biomass",
    "gen_naphtha",
    "gen_lng",
    "gen_import_export",
    "gen_waste_heat"
]

# ============================================================
# D+1 PTF / KGÜP / LOAD FORECAST
# ============================================================

print("D+1 PTF / KGÜP / Load Forecast hazırlanıyor...")

d1_cols = [
    "ptf",
    "ptf_usd",
    "ptf_eur",
    "kgup_total",
    "kgup_natural_gas",
    "kgup_wind",
    "kgup_lignite",
    "kgup_hard_coal",
    "kgup_import_coal",
    "kgup_fuel_oil",
    "kgup_geothermal",
    "kgup_dammed_hydro",
    "kgup_naphtha",
    "kgup_biomass",
    "kgup_river",
    "kgup_solar",
    "kgup_other",
    "load_forecast"
]

d1 = df[
    ["datetime"] + d1_cols
].copy()

# D+1 değişkenlerini isimlendir
d1 = d1.rename(
    columns={
        col: f"d1_{col}"
        for col in d1_cols
    }
)

# Bu saat hedef günün saati
d1["target_datetime"] = d1["datetime"]

# Tahminin yapıldığı gün = hedef günden 1 gün önce
d1["forecast_date"] = (
    d1["target_datetime"].dt.normalize()
    - pd.Timedelta(days=1)
)

# Hedef saat
d1["target_hour"] = (
    d1["target_datetime"].dt.hour
)

d1 = d1[
    [
        "forecast_date",
        "target_datetime",
        "target_hour"
    ]
    + [f"d1_{col}" for col in d1_cols]
]

# ============================================================
# D-1 GERÇEKLEŞEN GENERATION
# ============================================================

print("D-1 gerçekleşen generation hazırlanıyor...")

generation = df[
    ["datetime"] + generation_cols
].copy()

# D-1 gerçekleşen üretimi hedef saate taşıyoruz.
#
# Örneğin:
# 2026-09-07 14:00 gerçekleşen üretim
#        ↓
# 2026-09-08 14:00 tahmin satırına bağlanacak

generation["target_datetime"] = (
    generation["datetime"]
    + pd.Timedelta(days=1)
)

generation = generation.rename(
    columns={
        col: f"dminus1_{col}"
        for col in generation_cols
    }
)

generation = generation[
    ["target_datetime"]
    + [f"dminus1_{col}" for col in generation_cols]
]

# ============================================================
# TARGET
# ============================================================

print("Target hazırlanıyor...")

target = df[
    [
        "datetime",
        "target_direction",
        "system_direction",
        "smp_direction_id"
    ]
].copy()

target = target.rename(
    columns={
        "datetime": "target_datetime"
    }
)

# ============================================================
# BİRLEŞTİRME
# ============================================================

print("Dataset birleştiriliyor...")

day_ahead = d1.copy()

# D-1 generation
day_ahead = day_ahead.merge(
    generation,
    on="target_datetime",
    how="left",
    validate="one_to_one"
)

# Gerçekleşen target
day_ahead = day_ahead.merge(
    target,
    on="target_datetime",
    how="left",
    validate="one_to_one"
)

# ============================================================
# TAKVİM DEĞİŞKENLERİ
# ============================================================

day_ahead["forecast_year"] = (
    day_ahead["forecast_date"].dt.year
)

day_ahead["forecast_month"] = (
    day_ahead["forecast_date"].dt.month
)

day_ahead["forecast_dayofweek"] = (
    day_ahead["forecast_date"].dt.dayofweek
)

day_ahead["forecast_day"] = (
    day_ahead["forecast_date"].dt.day
)

day_ahead["is_weekend"] = (
    day_ahead["forecast_dayofweek"] >= 5
).astype(int)

# ============================================================
# GEÇERLİ BACKTEST & CANLI TAHMİN BAŞLANGICI
# ============================================================

# İlk gün (2024-01-01) hariç, son günlerde eksik D-1 generation varsa ffill ile tamamla (canlı tahmin için)
gen_dminus1_cols = [f"dminus1_{col}" for col in generation_cols]
day_ahead[gen_dminus1_cols] = day_ahead[gen_dminus1_cols].ffill()

# İlk 24 saatlik boundary bloğunu çıkar (2024-01-01)
day_ahead = day_ahead.iloc[24:].copy()

print("\nİlk 24 saatlik boundary bloğu çıkarıldı, canlı gün korundu.")

# ============================================================
# KAYDET
# ============================================================

day_ahead.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# KONTROLLER
# ============================================================

print("\n" + "=" * 80)
print("DAY-AHEAD 17:00 DATASET")
print("=" * 80)

print(f"Satır sayısı : {len(day_ahead):,}")
print(f"Sütun sayısı : {len(day_ahead.columns)}")

print(
    f"İlk forecast date : "
    f"{day_ahead['forecast_date'].min()}"
)

print(
    f"Son forecast date : "
    f"{day_ahead['forecast_date'].max()}"
)

# ------------------------------------------------------------
# Günlük satır sayısı
# ------------------------------------------------------------

hours_per_day = (
    day_ahead
    .groupby("forecast_date")
    .size()
)

print("\nGünlük saat sayısı:")
print("-" * 80)
print(
    hours_per_day
    .value_counts()
    .sort_index()
)

# ------------------------------------------------------------
# Duplicate
# ------------------------------------------------------------

print("\nDuplicate kontrolü:")
print("-" * 80)

duplicates = day_ahead.duplicated(
    subset=["target_datetime"]
).sum()

print(
    f"Duplicate target_datetime : "
    f"{duplicates}"
)

# ------------------------------------------------------------
# Target dağılımı
# ------------------------------------------------------------

print("\nTarget dağılımı:")
print("-" * 80)

print(
    day_ahead[
        "target_direction"
    ]
    .value_counts(dropna=False)
)

# ------------------------------------------------------------
# Kritik eksikler
# ------------------------------------------------------------

print("\nKritik eksikler:")
print("-" * 80)

check_cols = [
    "d1_ptf",
    "d1_kgup_total",
    "d1_load_forecast",
    "dminus1_gen_total",
    "target_direction"
]

for col in check_cols:

    print(
        f"{col:<25} "
        f"{day_ahead[col].isna().sum():,}"
    )

# ------------------------------------------------------------
# İlk 10 satır
# ------------------------------------------------------------

print("\nİlk 10 satır:")
print("-" * 80)

print(
    day_ahead[
        [
            "forecast_date",
            "target_datetime",
            "target_hour",
            "d1_ptf",
            "d1_kgup_total",
            "d1_load_forecast",
            "dminus1_gen_total",
            "target_direction"
        ]
    ]
    .head(10)
    .to_string(index=False)
)

print("\nDataset hazır:")
print(OUTPUT_PATH)