import json
from pathlib import Path

import pandas as pd


FILE = Path("data/raw/load_forecast_raw.json")

START = pd.Timestamp("2024-01-01 00:00:00")
END = pd.Timestamp("2026-09-08 23:00:00")

EXPECTED = pd.date_range(
    START,
    END,
    freq="h"
)


with open(FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

if isinstance(data, dict):
    records = data.get("items", [])
else:
    records = data


df = pd.DataFrame(records)

df["datetime"] = pd.to_datetime(
    df["date"],
    errors="coerce"
).dt.tz_localize(None)


# Duplicate'leri unique saat bazında kaldır
unique_dates = (
    pd.DatetimeIndex(
        df["datetime"].dropna().unique()
    )
    .sort_values()
)


missing = EXPECTED.difference(unique_dates)


print("=" * 80)
print("LOAD FORECAST COMPLETENESS")
print("=" * 80)

print("Toplam kayıt:", len(df))
print("Unique saat:", len(unique_dates))
print("Beklenen saat:", len(EXPECTED))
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
    print(daily_missing.to_string())

    print("\nİlk 50 eksik saat:")
    print(missing[:50])

else:
    print("\nEksik saat yok.")


print("\n" + "=" * 80)
print("KONTROL TAMAMLANDI")
print("=" * 80)