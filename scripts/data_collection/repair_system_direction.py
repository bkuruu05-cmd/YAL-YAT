import json
from pathlib import Path

from src.epias_api import EpiasAPI


RAW_DIR = Path("data/raw")

api = EpiasAPI()

start_date = "2026-03-14T00:00:00+03:00"
end_date = "2026-03-15T23:59:59+03:00"

print("=" * 70)
print("SYSTEM DIRECTION REPAIR")
print("=" * 70)

response = api.get_system_direction(
    start_date,
    end_date
)

items = response.get("items", [])

print("Gelen kayıt:", len(items))

output = RAW_DIR / "system_direction_repair_20260314_20260315.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(
        items,
        f,
        ensure_ascii=False,
        indent=2
    )

print("Kaydedildi:", output)
print("=" * 70)