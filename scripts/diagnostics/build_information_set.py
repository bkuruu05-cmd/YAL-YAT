import pandas as pd
from pathlib import Path


# ============================================================
# PATH
# ============================================================

DATA_PATH = Path("data/processed/master_market_data.csv")
OUTPUT_PATH = Path("data/processed/information_set_1700.csv")


# ============================================================
# LOAD
# ============================================================

print("Master dataset yükleniyor...")

df = pd.read_csv(DATA_PATH)

df["datetime"] = pd.to_datetime(
    df["datetime"],
    errors="coerce"
)

df = df.sort_values("datetime").reset_index(drop=True)


# ============================================================
# DATE FEATURES
# ============================================================

df["date"] = df["datetime"].dt.date
df["hour"] = df["datetime"].dt.hour


# ============================================================
# D+1 TARGET DATE
# ============================================================

df["target_date"] = (
    df["datetime"] + pd.Timedelta(days=1)
).dt.date


# ============================================================
# D+1 INFORMATION
# ============================================================

# D+1 PTF
ptf_next_day = df[
    [
        "datetime",
        "ptf",
        "ptf_usd",
        "ptf_eur"
    ]
].copy()

ptf_next_day["target_datetime"] = (
    ptf_next_day["datetime"] - pd.Timedelta(days=1)
)

ptf_next_day = ptf_next_day.rename(columns={
    "ptf": "d1_ptf",
    "ptf_usd": "d1_ptf_usd",
    "ptf_eur": "d1_ptf_eur"
})

ptf_next_day = ptf_next_day[
    [
        "target_datetime",
        "d1_ptf",
        "d1_ptf_usd",
        "d1_ptf_eur"
    ]
]


# D+1 KGUP
kgup_cols = [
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
    "kgup_other"
]

kgup_next_day = df[
    ["datetime"] + kgup_cols
].copy()

kgup_next_day["target_datetime"] = (
    kgup_next_day["datetime"] - pd.Timedelta(days=1)
)

kgup_next_day = kgup_next_day.rename(
    columns={
        col: f"d1_{col}"
        for col in kgup_cols
    }
)

kgup_next_day = kgup_next_day[
    ["target_datetime"] +
    [f"d1_{col}" for col in kgup_cols]
]


# D+1 Load Forecast
load_next_day = df[
    [
        "datetime",
        "load_forecast"
    ]
].copy()

load_next_day["target_datetime"] = (
    load_next_day["datetime"] - pd.Timedelta(days=1)
)

load_next_day = load_next_day.rename(
    columns={
        "load_forecast": "d1_load_forecast"
    }
)

load_next_day = load_next_day[
    [
        "target_datetime",
        "d1_load_forecast"
    ]
]


# ============================================================
# MERGE D+1 INFORMATION
# ============================================================

info = df[
    [
        "datetime",
        "target_date",
        "hour",
        "ptf",
        "smf",
        "load_forecast",
        "target_direction"
    ]
].copy()

info = info.merge(
    ptf_next_day,
    left_on="datetime",
    right_on="target_datetime",
    how="left"
)

info = info.drop(columns=["target_datetime"])


info = info.merge(
    kgup_next_day,
    left_on="datetime",
    right_on="target_datetime",
    how="left"
)

info = info.drop(columns=["target_datetime"])


info = info.merge(
    load_next_day,
    left_on="datetime",
    right_on="target_datetime",
    how="left"
)

info = info.drop(columns=["target_datetime"])


# ============================================================
# D-1 REALIZED GENERATION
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

generation_lag = df[
    ["datetime"] + generation_cols
].copy()

generation_lag["target_datetime"] = (
    generation_lag["datetime"] + pd.Timedelta(days=1)
)

generation_lag = generation_lag.rename(
    columns={
        col: f"dminus1_{col}"
        for col in generation_cols
    }
)

generation_lag = generation_lag[
    ["target_datetime"] +
    [f"dminus1_{col}" for col in generation_cols]
]


info = info.merge(
    generation_lag,
    left_on="datetime",
    right_on="target_datetime",
    how="left"
)

info = info.drop(columns=["target_datetime"])


# ============================================================
# SAVE
# ============================================================

info.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# CHECK
# ============================================================

print("\n" + "=" * 80)
print("17:00 INFORMATION SET")
print("=" * 80)

print(f"Satır sayısı : {len(info):,}")
print(f"Sütun sayısı : {len(info.columns)}")

print(
    f"İlk tarih    : {info['datetime'].min()}"
)

print(
    f"Son tarih    : {info['datetime'].max()}"
)

print("\nD+1 bilgi eksikleri:")
print("-" * 80)

for col in [
    "d1_ptf",
    "d1_load_forecast",
    "d1_kgup_total",
    "dminus1_gen_total"
]:

    print(
        f"{col:<25} "
        f"{info[col].isna().sum():,}"
    )


print("\nDosya:")
print(OUTPUT_PATH)