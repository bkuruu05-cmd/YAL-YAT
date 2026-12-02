import json
from pathlib import Path
from src.epias_api import EpiasAPI

RAW_DIR = Path("data/raw")
api = EpiasAPI()


def download(start, end, filename):
    print(f"\nİndiriliyor: {start} -> {end}")

    response = api.get_load_forecast(start, end)
    items = response.get("items", [])

    print(f"Gelen kayıt: {len(items)}")

    output = RAW_DIR / filename

    with open(output, "w", encoding="utf-8") as f:
        json.dump(
            items,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Kaydedildi: {output}")


# 2025-05-11 23:00
download(
    "2025-05-11T23:00:00+03:00",
    "2025-05-11T23:59:59+03:00",
    "LOAD_repair_20250511_23.json"
)


# 2026-05-12'ın tamamı + sınır tamponu
download(
    "2026-05-12T00:00:00+03:00",
    "2026-05-13T23:59:59+03:00",
    "LOAD_repair_20260512_final.json"
)


print("\nREPAIR TAMAMLANDI")