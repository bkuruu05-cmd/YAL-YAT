import json
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

original_file = RAW_DIR / "system_direction_raw.json"
missing_file = RAW_DIR / "system_direction_missing.json"

# -----------------------------
# 1. Eski veriyi oku
# -----------------------------
with open(original_file, "r", encoding="utf-8") as f:
    original_data = json.load(f)

original_items = []

for response in original_data:
    if isinstance(response, dict) and "items" in response:
        original_items.extend(response["items"])


# -----------------------------
# 2. Yeni çekilen veriyi oku
# -----------------------------
with open(missing_file, "r", encoding="utf-8") as f:
    missing_items = json.load(f)


print("Eski kayıt:", len(original_items))
print("Yeni kayıt:", len(missing_items))


# -----------------------------
# 3. Birleştir
# -----------------------------
all_items = original_items + missing_items

df = pd.DataFrame(all_items)

print("Birleşik kayıt:", len(df))


# -----------------------------
# 4. Datetime oluştur
# -----------------------------
df["datetime"] = pd.to_datetime(
    df["date"],
    utc=True
).dt.tz_convert("Europe/Istanbul").dt.tz_localize(None)


# -----------------------------
# 5. Yön
# -----------------------------
direction_map = {
    "Enerji Açığı": "YAL",
    "Enerji Fazlası": "YAT",
    "Dengede": "DENGE"
}

df["direction"] = df["systemDirection"].map(direction_map)


# -----------------------------
# 6. Duplicate kontrolü
# -----------------------------
duplicate_count = df["datetime"].duplicated().sum()

print("Birleşim sonrası duplicate:", duplicate_count)


# -----------------------------
# 7. Duplicate temizle
# -----------------------------
df = (
    df.sort_values("datetime")
      .drop_duplicates(subset="datetime", keep="last")
      .reset_index(drop=True)
)


# -----------------------------
# 8. Eksik saat kontrolü
# -----------------------------
expected = pd.date_range(
    start=df["datetime"].min(),
    end=df["datetime"].max(),
    freq="h"
)

actual = pd.DatetimeIndex(df["datetime"])

missing = expected.difference(actual)

print("Son durumda mevcut kayıt:", len(df))
print("Son durumda eksik saat:", len(missing))


# -----------------------------
# 9. Yön dağılımı
# -----------------------------
print("\nYön dağılımı:")
print(df["direction"].value_counts(dropna=False))


# -----------------------------
# 10. Kaydet
# -----------------------------
output_file = OUTPUT_DIR / "system_direction.csv"

df = df[
    [
        "datetime",
        "hour",
        "systemDirection",
        "smpDirectionId",
        "direction"
    ]
]

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("BİRLEŞTİRME TAMAMLANDI")
print("=" * 60)
print("Dosya:", output_file)