import json
from pathlib import Path


file_path = Path("data/raw/system_direction_raw.json")

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)


print("=" * 60)
print("DOSYA TÜRÜ")
print("=" * 60)

print(type(data))


print("\n" + "=" * 60)
print("ANA YAPI")
print("=" * 60)

if isinstance(data, list):
    print("Liste uzunluğu:", len(data))

    if len(data) > 0:
        print("İlk elemanın tipi:", type(data[0]))
        print("İlk elemanın anahtarları:")

        if isinstance(data[0], dict):
            print(list(data[0].keys()))


elif isinstance(data, dict):
    print("Anahtarlar:")
    print(list(data.keys()))


print("\n" + "=" * 60)
print("İLK VERİ")
print("=" * 60)

print(json.dumps(data[0] if isinstance(data, list) else data,
                 ensure_ascii=False,
                 indent=2)[:10000])