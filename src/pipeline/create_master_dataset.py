import json
import pandas as pd
from pathlib import Path


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_json(filename):
    with open(RAW_DIR / filename, "r", encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


def standardize_datetime(df, date_col="date"):
    df = df.copy()

    df["datetime"] = (
        pd.to_datetime(
            df[date_col],
            errors="coerce",
            utc=True
        )
        .dt.tz_convert("Europe/Istanbul")
        .dt.tz_localize(None)
    )

    return df


def prepare_ptf():
    df = load_json("ptf_raw.json")

    df = standardize_datetime(df)

    df = df.rename(columns={
        "price": "ptf",
        "priceUsd": "ptf_usd",
        "priceEur": "ptf_eur"
    })

    df = df.drop_duplicates(subset=["datetime"], keep="last")

    return df[
        [
            "datetime",
            "ptf",
            "ptf_usd",
            "ptf_eur"
        ]
    ]


def prepare_smf():
    df = load_json("smf_raw.json")

    df = standardize_datetime(df)

    df = df.rename(columns={
        "systemMarginalPrice": "smf"
    })

    df = df.drop_duplicates(subset=["datetime"], keep="last")

    return df[
        [
            "datetime",
            "smf"
        ]
    ]


def prepare_kgup():
    df = load_json("kgup_raw.json")

    df = standardize_datetime(df)

    df = df.rename(columns={
        "toplam": "kgup_total",
        "dogalgaz": "kgup_natural_gas",
        "ruzgar": "kgup_wind",
        "linyit": "kgup_lignite",
        "tasKomur": "kgup_hard_coal",
        "ithalKomur": "kgup_import_coal",
        "fuelOil": "kgup_fuel_oil",
        "jeotermal": "kgup_geothermal",
        "barajli": "kgup_dammed_hydro",
        "nafta": "kgup_naphtha",
        "biokutle": "kgup_biomass",
        "akarsu": "kgup_river",
        "gunes": "kgup_solar",
        "diger": "kgup_other"
    })

    df = df.drop_duplicates(subset=["datetime"], keep="last")

    return df[
        [
            "datetime",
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
    ]


def prepare_generation():
    df = load_json("generation_raw.json")

    df = standardize_datetime(df)

    df = df.rename(columns={
        "total": "gen_total",
        "naturalGas": "gen_natural_gas",
        "dammedHydro": "gen_dammed_hydro",
        "lignite": "gen_lignite",
        "river": "gen_river",
        "importCoal": "gen_import_coal",
        "wind": "gen_wind",
        "sun": "gen_solar",
        "fueloil": "gen_fuel_oil",
        "geothermal": "gen_geothermal",
        "asphaltiteCoal": "gen_asphaltite_coal",
        "blackCoal": "gen_black_coal",
        "biomass": "gen_biomass",
        "naphta": "gen_naphtha",
        "lng": "gen_lng",
        "importExport": "gen_import_export",
        "wasteheat": "gen_waste_heat"
    })

    df = df.drop_duplicates(subset=["datetime"], keep="last")

    return df[
        [
            "datetime",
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
    ]


def prepare_load():
    df = load_json("load_forecast_raw.json")

    df = standardize_datetime(df)

    df = df.rename(columns={
        "lep": "load_forecast"
    })

    # Aynı saat için tekrar eden kayıtlar varsa tekilleştir
    df = df.drop_duplicates(subset=["datetime"])

    return df[
        [
            "datetime",
            "load_forecast"
        ]
    ]


def prepare_target():
    path = PROCESSED_DIR / "system_direction.csv"

    df = pd.read_csv(path)

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    ).dt.tz_localize(None)

    df = df.rename(columns={
        "systemDirection": "system_direction",
        "smpDirectionId": "smp_direction_id",
        "direction": "target_direction"
    })

    return df[
        [
            "datetime",
            "system_direction",
            "smp_direction_id",
            "target_direction"
        ]
    ]


# ============================================================
# DATASETS
# ============================================================

print("Veriler hazırlanıyor...")

ptf = prepare_ptf()
smf = prepare_smf()
kgup = prepare_kgup()
generation = prepare_generation()
load = prepare_load()
target = prepare_target()


# ============================================================
# MASTER
# ============================================================

# PTF eksiksiz olduğu için ana zaman eksenimiz PTF olacak.
master = ptf.copy()

for df in [
    smf,
    kgup,
    generation,
    load,
    target
]:
    master = master.merge(
        df,
        on="datetime",
        how="left"
    )


# ============================================================
# SORT & IMPUTATION
# ============================================================

master = master.sort_values("datetime").reset_index(drop=True)

# EPİAŞ kaynaklı eksik load forecast günleri (örn. 2026-05-12) için
# bir önceki günün aynı saati ile dolgu (diurnal profile)
if master["load_forecast"].isna().sum() > 0:
    missing_cnt = master["load_forecast"].isna().sum()
    print(f"\nload_forecast için {missing_cnt} eksik değer 24h lag ve interpolasyon ile dolduruluyor...")
    master["load_forecast"] = master["load_forecast"].fillna(master["load_forecast"].shift(24))
    master["load_forecast"] = master["load_forecast"].interpolate(method="linear")


# ============================================================
# SAVE
# ============================================================

output_path = PROCESSED_DIR / "master_market_data.csv"

master.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# CHECK
# ============================================================

print("\n" + "=" * 80)
print("MASTER DATASET")
print("=" * 80)

print(f"Satır sayısı : {len(master):,}")
print(f"Sütun sayısı : {len(master.columns)}")

print(f"İlk tarih    : {master['datetime'].min()}")
print(f"Son tarih    : {master['datetime'].max()}")

print("\nEksik değerler:")
print("-" * 80)

missing = master.isna().sum()

for col, count in missing.items():
    if count > 0:
        print(f"{col:<30} {count}")

print("\nTarget dağılımı:")
print("-" * 80)
print(master["target_direction"].value_counts(dropna=False))

print("\nMaster hazır:")
print(output_path)