import pandas as pd
from pathlib import Path


INPUT_PATH = Path(
    "data/processed/features_1700_v2.csv"
)


print("17:00 leakage audit başlıyor...")

df = pd.read_csv(INPUT_PATH)

df["target_datetime"] = pd.to_datetime(
    df["target_datetime"],
    errors="coerce"
)

df["forecast_date"] = pd.to_datetime(
    df["forecast_date"],
    errors="coerce"
)

df["information_cutoff"] = pd.to_datetime(
    df["information_cutoff"],
    errors="coerce"
)


# ============================================================
# 1. TEMEL YAPISAL KONTROLLER
# ============================================================

print("\n" + "=" * 80)
print("1. YAPISAL KONTROLLER")
print("=" * 80)

assert df["target_datetime"].is_unique, (
    "target_datetime duplicate!"
)

assert (
    df["information_cutoff"]
    == df["forecast_date"] + pd.Timedelta(hours=13)
).all(), (
    "Information cutoff yanlış!"
)

print("target_datetime unique       : PASS")
print("information cutoff           : PASS")


# ============================================================
# 2. TARGET FUTURE INFORMATION
# ============================================================

print("\n" + "=" * 80)
print("2. TARGET KONTROLÜ")
print("=" * 80)

target_cols = [
    "target_direction",
    "system_direction",
    "smp_direction_id"
]

for col in target_cols:

    if col in df.columns:

        print(
            f"{col:<30}: "
            "evaluation-only"
        )


# ============================================================
# 3. SNAPSHOT MARKET DATETIME
# ============================================================

print("\n" + "=" * 80)
print("3. SNAPSHOT ZAMAN KONTROLÜ")
print("=" * 80)

# Scriptte market_datetime sonradan silindiği için
# information cutoff ile oluşturulan snapshot'ın
# temel değerlerini kontrol ediyoruz.

snapshot_cols = [
    "ptf_at_17",
    "smf_at_17"
]

for col in snapshot_cols:

    if col in df.columns:

        missing = df[col].isna().sum()

        print(
            f"{col:<30}: "
            f"{missing:,} missing"
        )


# ============================================================
# 4. D+1 DATA KONTROLÜ
# ============================================================

print("\n" + "=" * 80)
print("4. D+1 DATA KONTROLÜ")
print("=" * 80)

d1_cols = [
    "d1_ptf",
    "d1_ptf_usd",
    "d1_ptf_eur",
    "d1_kgup_total",
    "d1_load_forecast"
]

for col in d1_cols:

    if col in df.columns:

        print(
            f"{col:<30}: "
            f"{df[col].isna().sum():,} missing"
        )


# ============================================================
# 5. D-1 GENERATION KONTROLÜ
# ============================================================

print("\n" + "=" * 80)
print("5. D-1 GENERATION KONTROLÜ")
print("=" * 80)

gen_cols = [
    "dminus1_gen_total",
    "dminus1_gen_wind",
    "dminus1_gen_solar",
    "dminus1_gen_dammed_hydro"
]

for col in gen_cols:

    if col in df.columns:

        print(
            f"{col:<30}: "
            f"{df[col].isna().sum():,} missing"
        )


# ============================================================
# 6. INFORMATION CUTOFF vs TARGET
# ============================================================

print("\n" + "=" * 80)
print("6. FUTURE LEAKAGE KONTROLÜ")
print("=" * 80)

future_cutoff_violations = (
    df["information_cutoff"]
    >= df["target_datetime"]
).sum()

print(
    "Cutoff >= target datetime : "
    f"{future_cutoff_violations}"
)

assert future_cutoff_violations == 0


# ============================================================
# 7. HEDEF GÜN KONTROLÜ
# ============================================================

print("\n" + "=" * 80)
print("7. TARGET DAY KONTROLÜ")
print("=" * 80)

expected_target = (
    df["forecast_date"]
    + pd.Timedelta(days=1)
)

target_day_errors = (
    df["target_datetime"].dt.normalize()
    != expected_target
).sum()

print(
    "Target day alignment errors : "
    f"{target_day_errors}"
)

assert target_day_errors == 0


# ============================================================
# 8. SAAT KONTROLÜ
# ============================================================

expected_hour = (
    df["target_datetime"].dt.hour
)

hour_errors = (
    df["target_hour"] != expected_hour
).sum()

print(
    "Target hour errors : "
    f"{hour_errors}"
)

assert hour_errors == 0


# ============================================================
# 9. D+1 / D-1 MANTIK KONTROLÜ
# ============================================================

print("\n" + "=" * 80)
print("9. DAY-AHEAD MANTIK KONTROLÜ")
print("=" * 80)

print(
    "D+1 PTF / KGUP / Load Forecast : "
    "evaluation input"
)

print(
    "D-1 Generation                 : "
    "evaluation input"
)

print(
    "Target                         : "
    "evaluation-only"
)


# ============================================================
# 10. SONUÇ
# ============================================================

print("\n" + "=" * 80)
print("LEAKAGE AUDIT SONUCU")
print("=" * 80)

print(
    "PASS: Temel 17:00 zaman mimarisi "
    "ve target alignment kontrolleri başarılı."
)

print(
    "\nNot:"
)

print(
    "SMF/YAL/YAT publication lag varsayımı "
    "4 saatlik cutoff ile uygulanmaktadır."
)

print(
    "\nModel feature'larına target_direction "
    "ve diğer target kolonları kesinlikle "
    "dahil edilmemelidir."
)