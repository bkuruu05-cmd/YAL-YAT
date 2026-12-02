import json
from pathlib import Path
from datetime import datetime, timedelta

from src.epias_api import EpiasAPI


# =========================================================
# AYARLAR
# =========================================================

START_DATE = datetime(2024, 1, 1)

# Bugünü değil, dünü dahil ediyoruz.
# Böylece tamamlanmamış günlerle uğraşmıyoruz.
END_DATE = datetime.now() - timedelta(days=1)

CHUNK_DAYS = 6

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# API
# =========================================================

api = EpiasAPI()


# =========================================================
# YARDIMCI FONKSİYON
# =========================================================

def date_string(date, end_of_day=False):

    if end_of_day:
        return date.strftime(
            "%Y-%m-%dT23:59:59+03:00"
        )

    return date.strftime(
        "%Y-%m-%dT00:00:00+03:00"
    )


def download_dataset(name, function):

    print("\n" + "=" * 70)
    print(f"{name} VERİSİ İNDİRİLİYOR")
    print("=" * 70)

    all_items = []

    current_date = START_DATE

    while current_date <= END_DATE:

        chunk_end = min(
            current_date + timedelta(days=CHUNK_DAYS),
            END_DATE
        )

        start_str = date_string(current_date)
        end_str = date_string(chunk_end, end_of_day=True)

        print(
            f"{current_date.date()} → "
            f"{chunk_end.date()}",
            end=" "
        )

        try:

            response = function(
                start_str,
                end_str
            )

            items = response.get("items", [])

            print(f"✓ {len(items)} kayıt")

            all_items.extend(items)

        except Exception as e:

            print("✗ HATA")
            print("   ", repr(e))

        current_date = (
            chunk_end + timedelta(days=1)
        )

    output_file = RAW_DIR / f"{name}_raw.json"

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_items,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\nTamamlandı.")
    print("Toplam kayıt:", len(all_items))
    print("Dosya:", output_file)

    return all_items


# =========================================================
# VERİLERİ İNDİR
# =========================================================

download_dataset(
    "ptf",
    api.get_ptf
)

download_dataset(
    "smf",
    api.get_smf
)

download_dataset(
    "kgup",
    api.get_kgup
)

download_dataset(
    "load_forecast",
    api.get_load_forecast
)

download_dataset(
    "generation",
    api.get_realtime_generation
)


print("\n")
print("=" * 70)
print("TÜM VERİ TOPLAMA İŞLEMİ TAMAMLANDI")
print("=" * 70)