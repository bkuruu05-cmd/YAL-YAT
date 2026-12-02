import pandas as pd
from pathlib import Path


DATA_PATH = Path("data/processed/information_set_1700.csv")


print("=" * 80)
print("17:00 INFORMATION SET - LEAKAGE TEST")
print("=" * 80)

df = pd.read_csv(DATA_PATH)

df["datetime"] = pd.to_datetime(df["datetime"])

# Tahmin günü
df["forecast_date"] = df["datetime"].dt.date

# Tahmin edilen saat
df["forecast_hour"] = df["datetime"].dt.hour


# ============================================================
# 1. D+1 DEĞERLERİN DOĞRU EŞLEŞTİRİLMESİ
# ============================================================

print("\n[1] D+1 DATA ALIGNMENT")
print("-" * 80)

# Her satır için D+1 verinin gerçekten ertesi güne ait
# olup olmadığını kontrol etmek için master'dan tekrar okuyacağız.

master_path = Path("data/processed/master_market_data.csv")

master = pd.read_csv(master_path)
master["datetime"] = pd.to_datetime(master["datetime"])

master["date"] = master["datetime"].dt.date


# ============================================================
# 2. TARGET LEAKAGE
# ============================================================

print("\n[2] TARGET LEAKAGE")
print("-" * 80)

# Hedefin kendisi feature olarak kullanılmamalı.
target_cols = [
    "target_direction"
]

for col in target_cols:
    if col in df.columns:
        print(f"⚠️ {col} information set içinde bulunuyor.")

print(
    "\nNOT: target_direction burada değerlendirme için tutuluyor; "
    "model feature'larına dahil edilmeyecek."
)


# ============================================================
# 3. D+1 REALIZED DATA KONTROLÜ
# ============================================================

print("\n[3] D+1 REALIZED DATA LEAKAGE")
print("-" * 80)

# Information set içerisinde gerçekleşmiş D+1 generation
# bulunmaması gerekiyor.

d1_realized_generation_cols = [
    col for col in df.columns
    if col.startswith("d1_gen_")
]

if d1_realized_generation_cols:

    print("❌ D+1 gerçekleşmiş generation kolonları bulundu:")

    for col in d1_realized_generation_cols:
        print("   ", col)

else:

    print(
        "✓ D+1 gerçekleşmiş generation feature'ı bulunmuyor."
    )


# ============================================================
# 4. D-1 GENERATION KONTROLÜ
# ============================================================

print("\n[4] D-1 GENERATION")
print("-" * 80)

generation_cols = [
    col for col in df.columns
    if col.startswith("dminus1_gen_")
]

print(
    f"D-1 generation feature sayısı: "
    f"{len(generation_cols)}"
)

if len(generation_cols) > 0:
    print("✓ D-1 generation information set'e dahil.")


# ============================================================
# 5. D+1 MARKET VARIABLES
# ============================================================

print("\n[5] D+1 MARKET VARIABLES")
print("-" * 80)

d1_market_cols = [
    "d1_ptf",
    "d1_ptf_usd",
    "d1_ptf_eur",
    "d1_load_forecast",
    "d1_kgup_total",
    "d1_kgup_natural_gas",
    "d1_kgup_wind",
    "d1_kgup_lignite",
    "d1_kgup_hard_coal",
    "d1_kgup_import_coal",
    "d1_kgup_fuel_oil",
    "d1_kgup_geothermal",
    "d1_kgup_dammed_hydro",
    "d1_kgup_naphtha",
    "d1_kgup_biomass",
    "d1_kgup_river",
    "d1_kgup_solar",
    "d1_kgup_other"
]

for col in d1_market_cols:

    if col in df.columns:
        print(
            f"✓ {col:<30} "
            f"missing={df[col].isna().sum():,}"
        )
    else:
        print(
            f"❌ {col:<30} BULUNAMADI"
        )


# ============================================================
# 6. FORWARD-LOOKING REALIZED VARIABLES
# ============================================================

print("\n[6] FORWARD LOOKING REALIZED VARIABLES")
print("-" * 80)

dangerous_cols = []

for col in df.columns:

    # D+1 gerçekleşmiş veriler
    if col.startswith("d1_gen_"):
        dangerous_cols.append(col)

    # D+1 SMF
    if col == "d1_smf":
        dangerous_cols.append(col)

    # D+1 target
    if col in [
        "d1_target_direction",
        "d1_system_direction"
    ]:
        dangerous_cols.append(col)


if dangerous_cols:

    print("❌ ŞÜPHELİ FEATURE'LAR:")

    for col in dangerous_cols:
        print("   ", col)

else:

    print(
        "✓ İleriye dönük gerçekleşmiş "
        "market/target feature'ı bulunamadı."
    )


# ============================================================
# 7. SAME-DAY REALIZED VARIABLES
# ============================================================

print("\n[7] SAME-DAY REALIZED VARIABLES")
print("-" * 80)

same_day_realized = [
    col for col in [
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
    if col in df.columns
]

if same_day_realized:

    print(
        "⚠️ Aynı gün gerçekleşmiş generation kolonları "
        "information set içerisinde bulunuyor:"
    )

    for col in same_day_realized:
        print("   ", col)

    print(
        "\nBunlar model feature'ı olarak KULLANILMAYACAK."
    )

else:

    print(
        "✓ Aynı gün gerçekleşmiş generation "
        "information set'e alınmamış."
    )


# ============================================================
# 8. TARGET DATE STRUCTURE
# ============================================================

print("\n[8] TARGET DATE STRUCTURE")
print("-" * 80)

print(
    f"Forecast başlangıcı : "
    f"{df['forecast_date'].min()}"
)

print(
    f"Forecast sonu       : "
    f"{df['forecast_date'].max()}"
)

print(
    f"Toplam satır        : "
    f"{len(df):,}"
)


# ============================================================
# 9. FINAL RESULT
# ============================================================

print("\n" + "=" * 80)
print("LEAKAGE TEST SONUCU")
print("=" * 80)

if dangerous_cols or d1_realized_generation_cols:

    print(
        "❌ TEST BAŞARISIZ — leakage riski var."
    )

else:

    print(
        "✓ TEMEL LEAKAGE KONTROLÜ GEÇTİ."
    )

print("=" * 80)