import json
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------
# DOSYA YOLLARI
# ---------------------------------------------------------

input_file = Path("data/raw/system_direction_raw.json")
output_file = Path("data/processed/system_direction.csv")

output_file.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# JSON'U OKU
# ---------------------------------------------------------

with open(input_file, "r", encoding="utf-8") as f:
    raw_data = json.load(f)


# API cevabı:
# {
#     "items": [...]
# }

items = []

for response in raw_data:

    if isinstance(response, dict) and "items" in response:
        items.extend(response["items"])


print("Toplam ham kayıt:", len(items))


# ---------------------------------------------------------
# DATAFRAME
# ---------------------------------------------------------

df = pd.DataFrame(items)


# ---------------------------------------------------------
# TARİH
# ---------------------------------------------------------

df["datetime"] = pd.to_datetime(
    df["date"],
    utc=True
).dt.tz_convert("Europe/Istanbul").dt.tz_localize(None)


# ---------------------------------------------------------
# YÖNÜ STANDARTLAŞTIR
# ---------------------------------------------------------

direction_map = {
    "Enerji Açığı": "YAL",
    "Enerji Fazlası": "YAT",
    "Dengede": "DENGE"
}

df["direction"] = df["systemDirection"].map(direction_map)


# ---------------------------------------------------------
# SADECE GEREKLİ KOLONLAR
# ---------------------------------------------------------

df = df[
    [
        "datetime",
        "hour",
        "systemDirection",
        "smpDirectionId",
        "direction"
    ]
]


# ---------------------------------------------------------
# SIRALA VE TEKİLLEŞTİR
# ---------------------------------------------------------

df = df.sort_values("datetime").reset_index(drop=True)
df = df.drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)


# ---------------------------------------------------------
# TEKRARLARI KONTROL ET
# ---------------------------------------------------------

duplicates = df["datetime"].duplicated().sum()

print("Tekrarlanan datetime:", duplicates)


# ---------------------------------------------------------
# EKSİK SAATLERİ KONTROL ET
# ---------------------------------------------------------

expected_hours = pd.date_range(
    start=df["datetime"].min(),
    end=df["datetime"].max(),
    freq="h"
)

actual_hours = pd.DatetimeIndex(df["datetime"])

missing_hours = expected_hours.difference(actual_hours)

print("Beklenen saat:", len(expected_hours))
print("Mevcut saat:", len(actual_hours))
print("Eksik saat:", len(missing_hours))


# ---------------------------------------------------------
# SINIF DAĞILIMI
# ---------------------------------------------------------

print("\nYön dağılımı:")
print(df["direction"].value_counts(dropna=False))


# ---------------------------------------------------------
# KAYDET
# ---------------------------------------------------------

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\n--------------------------------")
print("Temizleme tamamlandı.")
print(f"Dosya: {output_file}")
print("--------------------------------")