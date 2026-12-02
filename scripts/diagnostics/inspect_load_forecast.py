import json
from pathlib import Path

import pandas as pd


FILE = Path("data/raw/load_forecast_raw.json")


with open(FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

if isinstance(data, dict):
    records = data.get("items", [])
else:
    records = data


df = pd.DataFrame(records)

print("=" * 80)
print("LOAD FORECAST İNCELEME")
print("=" * 80)

print("\nKolonlar:")
print(df.columns.tolist())

print("\nToplam kayıt:", len(df))

# ------------------------------------------------------------
# datetime oluştur
# ------------------------------------------------------------

df["target_datetime"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

# ------------------------------------------------------------
# Aynı target saatinde kaç tahmin var?
# ------------------------------------------------------------

counts = (
    df.groupby("target_datetime")
    .size()
    .sort_values(ascending=False)
)

print("\nAynı target saatine ait tahmin sayıları:")
print(counts.value_counts().sort_index())

print("\nÖrnek duplicate target saatler:")

duplicate_times = counts[counts > 1].index[:10]

for dt in duplicate_times:

    print("\n" + "-" * 70)
    print("TARGET:", dt)

    sample = df[
        df["target_datetime"] == dt
    ].copy()

    print(
        sample.to_string(index=False)
    )


# ------------------------------------------------------------
# Aynı target saat için LEP değerleri
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("LEP DEĞERLERİ")
print("=" * 80)

for dt in duplicate_times[:5]:

    sample = df[
        df["target_datetime"] == dt
    ][["target_datetime", "time", "lep"]]

    print("\nTARGET:", dt)
    print(sample.to_string(index=False))


# ------------------------------------------------------------
# TIME kolonu nasıl?
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("TIME KOLONU")
print("=" * 80)

print(df["time"].head(30).to_string(index=False))

print("\nTIME unique örnekleri:")
print(df["time"].drop_duplicates().head(30).to_string(index=False))


# ------------------------------------------------------------
# Tarih dağılımı
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("TARİH ARALIĞI")
print("=" * 80)

print("date min:", df["target_datetime"].min())
print("date max:", df["target_datetime"].max())

print("\nKONTROL TAMAMLANDI")