import json
from pathlib import Path
from datetime import datetime, timedelta

from src.epias_api import EpiasAPI


RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

api = EpiasAPI()


def date_string(date, end_of_day=False):
    if end_of_day:
        return date.strftime("%Y-%m-%dT23:59:59+03:00")
    return date.strftime("%Y-%m-%dT00:00:00+03:00")


def download_chunk(start_date, end_date):

    print(
        f"\nLOAD FORECAST: "
        f"{start_date.date()} -> {end_date.date()}",
        end=" "
    )

    response = api.get_load_forecast(
        date_string(start_date),
        date_string(end_date, end_of_day=True)
    )

    items = response.get("items", [])

    print(f"✓ {len(items)} kayıt")

    output = (
        RAW_DIR
        / f"LOAD_repair_{start_date:%Y%m%d}_{end_date:%Y%m%d}.json"
    )

    with open(output, "w", encoding="utf-8") as f:
        json.dump(
            items,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"  -> {output}")

    return items


def download_range(start_date, end_date, chunk_days=6):

    current = start_date

    while current <= end_date:

        chunk_end = min(
            current + timedelta(days=chunk_days - 1),
            end_date
        )

        try:
            download_chunk(
                current,
                chunk_end
            )

        except Exception as e:
            print("✗ HATA")
            print(" ", repr(e))

        current = chunk_end + timedelta(days=1)


print("=" * 70)
print("LOAD FORECAST EKSİK VERİLERİ")
print("=" * 70)


# 1. Büyük blok
download_range(
    datetime(2025, 3, 24),
    datetime(2025, 5, 10)
)


# 2. Büyük blok
download_range(
    datetime(2025, 9, 15),
    datetime(2025, 9, 21)
)


# 3. Küçük blok
download_range(
    datetime(2026, 5, 12),
    datetime(2026, 5, 12)
)


print("\n" + "=" * 70)
print("LOAD FORECAST RE-DOWNLOAD TAMAMLANDI")
print("=" * 70)