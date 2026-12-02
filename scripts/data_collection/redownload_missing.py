import json
from pathlib import Path
from datetime import datetime, timedelta

from src.epias_api import EpiasAPI


OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

api = EpiasAPI()

# Eksik olduğu tespit edilen dönemler
PERIODS = [
    (
        datetime(2025, 7, 14),
        datetime(2025, 11, 30),
    ),
    (
        datetime(2026, 3, 7),
        datetime(2026, 3, 13),
    ),
]

new_data = []

for start_date, end_date in PERIODS:

    current_date = start_date

    while current_date <= end_date:

        chunk_end = min(
            current_date + timedelta(days=6),
            end_date
        )

        start_str = current_date.strftime(
            "%Y-%m-%dT00:00:00+03:00"
        )

        end_str = chunk_end.strftime(
            "%Y-%m-%dT23:59:59+03:00"
        )

        print(
            f"Çekiliyor: "
            f"{current_date.date()} → {chunk_end.date()}"
        )

        try:
            data = api.get_system_direction(
                start_str,
                end_str
            )

            items = data.get("items", [])

            print(f"  ✓ {len(items)} kayıt geldi")

            new_data.extend(items)

        except Exception as e:
            print("  ✗ HATA:", e)

        current_date = chunk_end + timedelta(days=1)


output_file = OUTPUT_DIR / "system_direction_missing.json"

with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        new_data,
        f,
        ensure_ascii=False,
        indent=2
    )


print("\n" + "=" * 60)
print("YENİDEN ÇEKME TAMAMLANDI")
print("=" * 60)
print("Toplam yeni kayıt:", len(new_data))
print("Dosya:", output_file)