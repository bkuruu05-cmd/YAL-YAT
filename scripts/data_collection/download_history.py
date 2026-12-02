import json
from pathlib import Path
from datetime import datetime, timedelta

from src.epias_api import EpiasAPI


# ---------------------------------------------------------
# AYARLAR
# ---------------------------------------------------------

START_DATE = datetime(2024, 1, 1)
END_DATE = datetime.now()

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# API
# ---------------------------------------------------------

api = EpiasAPI()


# ---------------------------------------------------------
# VERİYİ PARÇALAR HALİNDE ÇEK
# ---------------------------------------------------------

current_date = START_DATE
all_data = []

while current_date <= END_DATE:

    chunk_end = min(
        current_date + timedelta(days=6),
        END_DATE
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

        all_data.append(data)

        print("  ✓ Başarılı")

    except Exception as e:

        print("  ✗ HATA:", e)

    current_date = chunk_end + timedelta(days=1)


# ---------------------------------------------------------
# HAM VERİYİ KAYDET
# ---------------------------------------------------------

output_file = OUTPUT_DIR / "system_direction_raw.json"

with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        all_data,
        f,
        ensure_ascii=False,
        indent=2
    )


print("\n--------------------------------")
print("Veri toplama tamamlandı.")
print(f"Dosya: {output_file}")
print("--------------------------------")