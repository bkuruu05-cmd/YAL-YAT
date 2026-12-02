import json
from pathlib import Path
from datetime import datetime

from src.epias_api import EpiasAPI


RAW_DIR = Path("data/raw")
api = EpiasAPI()


def date_string(date, end_of_day=False):
    if end_of_day:
        return date.strftime("%Y-%m-%dT23:59:59+03:00")
    return date.strftime("%Y-%m-%dT00:00:00+03:00")


def download_block(name, function, start_date, end_date):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)
    print(f"{start_date} -> {end_date}")

    response = function(
        date_string(start_date),
        date_string(end_date, end_of_day=True)
    )

    items = response.get("items", [])

    print("Gelen kayıt:", len(items))

    output = RAW_DIR / f"{name}_repair_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.json"

    with open(output, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    print("Kaydedildi:", output)

    return items


# ============================================================
# PTF
# ============================================================

download_block(
    "PTF",
    api.get_ptf,
    datetime(2026, 2, 16),
    datetime(2026, 4, 5)
)


# ============================================================
# SMF
# ============================================================

download_block(
    "SMF",
    api.get_smf,
    datetime(2024, 11, 18),
    datetime(2024, 11, 24)
)

download_block(
    "SMF",
    api.get_smf,
    datetime(2025, 9, 15),
    datetime(2025, 9, 21)
)

download_block(
    "SMF",
    api.get_smf,
    datetime(2026, 8, 3),
    datetime(2026, 8, 9)
)


# ============================================================
# KGÜP
# ============================================================

download_block(
    "KGUP",
    api.get_kgup,
    datetime(2025, 4, 21),
    datetime(2025, 9, 14)
)

download_block(
    "KGUP",
    api.get_kgup,
    datetime(2025, 11, 10),
    datetime(2025, 11, 16)
)

download_block(
    "KGUP",
    api.get_kgup,
    datetime(2026, 5, 18),
    datetime(2026, 5, 24)
)


print("\n" + "=" * 70)
print("EKSİK VERİLERİN YENİDEN ÇEKİLMESİ TAMAMLANDI")
print("=" * 70)