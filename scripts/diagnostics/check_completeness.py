import json
from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


FILES = {
    "PTF": RAW_DIR / "ptf_raw.json",
    "SMF": RAW_DIR / "smf_raw.json",
    "KGUP": RAW_DIR / "kgup_raw.json",
    "GENERATION": RAW_DIR / "generation_raw.json",
    "LOAD_FORECAST": RAW_DIR / "load_forecast_raw.json",
}


START = pd.Timestamp("2024-01-01 00:00:00")
END = pd.Timestamp("2026-09-08 23:00:00")

EXPECTED = pd.date_range(
    START,
    END,
    freq="h"
)


def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_records(data):

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        return data.get("items", [])

    return []


def check_dataset(name, path):

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    data = load_json(path)
    records = get_records(data)

    df = pd.DataFrame(records)

    if "date" not in df.columns:

        print("date kolonu bulunamadı.")
        return

    df["datetime"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.tz_localize(None)

    unique_dates = pd.DatetimeIndex(
        df["datetime"].dropna().unique()
    ).sort_values()

    missing = EXPECTED.difference(unique_dates)

    print("Toplam kayıt:", len(df))
    print("Unique saat:", len(unique_dates))
    print("Eksik saat:", len(missing))

    if len(missing) > 0:

        missing_df = pd.DataFrame({
            "datetime": missing
        })

        missing_df["date"] = (
            missing_df["datetime"].dt.date
        )

        daily_missing = (
            missing_df
            .groupby("date")
            .size()
        )

        print("\nEksik saatlerin bulunduğu günler:")

        print(
            daily_missing
            .to_string()
        )

        print("\nİlk 30 eksik saat:")

        print(
            missing[:30]
        )

    else:

        print("Eksik saat yok.")


# ---------------------------------------------------------
# MARKET DATA
# ---------------------------------------------------------

for name, path in FILES.items():

    if name == "LOAD_FORECAST":
        continue

    check_dataset(name, path)


# ---------------------------------------------------------
# SYSTEM DIRECTION
# ---------------------------------------------------------

print("\n" + "=" * 80)
print("SYSTEM DIRECTION — GERÇEK TARGET")
print("=" * 80)

system_file = (
    PROCESSED_DIR /
    "system_direction.csv"
)

df = pd.read_csv(
    system_file,
    parse_dates=["datetime"]
)

unique_dates = pd.DatetimeIndex(
    df["datetime"].dropna().unique()
).sort_values()

missing = EXPECTED.difference(unique_dates)

print("Toplam kayıt:", len(df))
print("Unique saat:", len(unique_dates))
print("Eksik saat:", len(missing))

if len(missing) > 0:

    print("\nEksik saatler:")

    print(missing)


print("\n" + "=" * 80)
print("KONTROL TAMAMLANDI")
print("=" * 80)