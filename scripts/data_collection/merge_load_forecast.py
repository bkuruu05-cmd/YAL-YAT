import json
from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw")

MAIN_FILE = RAW_DIR / "load_forecast_raw.json"


print("=" * 70)
print("LOAD FORECAST MERGE + DEDUPLICATION")
print("=" * 70)


# --------------------------------------------------
# 1. Ana dosyayı oku
# --------------------------------------------------

with open(MAIN_FILE, "r", encoding="utf-8") as f:
    main_data = json.load(f)

print(f"Ana veri: {len(main_data)} kayıt")


# --------------------------------------------------
# 2. Repair dosyalarını bul
# --------------------------------------------------

repair_files = sorted(
    RAW_DIR.glob("LOAD_repair_*.json")
)

print(f"Repair dosyası: {len(repair_files)}")


repair_data = []

for file in repair_files:

    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"  {file.name}: {len(data)} kayıt")

    repair_data.extend(data)


print(f"Toplam repair kayıt: {len(repair_data)}")


# --------------------------------------------------
# 3. Ana + repair
# --------------------------------------------------

all_data = main_data + repair_data

print(f"\nBirleşik kayıt sayısı: {len(all_data)}")


# --------------------------------------------------
# 4. DataFrame
# --------------------------------------------------

df = pd.DataFrame(all_data)

print("\nKolonlar:")
print(df.columns.tolist())


# --------------------------------------------------
# 5. Datetime oluştur
# --------------------------------------------------

df["datetime"] = pd.to_datetime(
    df["date"],
    errors="coerce"
).dt.floor("h")


# --------------------------------------------------
# 6. Bozuk datetime kontrolü
# --------------------------------------------------

bad_datetime = df["datetime"].isna().sum()

print(f"\nBozuk datetime: {bad_datetime}")


if bad_datetime > 0:
    print("HATA: Bozuk datetime bulundu.")
    raise ValueError("Datetime parse edilemedi.")


# --------------------------------------------------
# 7. Aynı datetime için farklı LEP var mı?
# --------------------------------------------------

conflicts = (
    df.groupby("datetime")["lep"]
    .nunique()
)

conflicts = conflicts[conflicts > 1]


print(f"Farklı LEP içeren datetime sayısı: {len(conflicts)}")


if len(conflicts) > 0:

    print("\n⚠️ ÇAKIŞMA BULUNDU!")

    print(
        df[
            df["datetime"].isin(conflicts.index)
        ]
        .sort_values("datetime")
        .head(30)
    )

    raise ValueError(
        "Aynı saat için farklı LEP değerleri var. "
        "Otomatik olarak silinmedi."
    )


# --------------------------------------------------
# 8. Duplicate temizle
# --------------------------------------------------

before = len(df)

df = (
    df
    .sort_values("datetime")
    .drop_duplicates(
        subset=["datetime"],
        keep="last"
    )
)


after = len(df)

print(f"\nDuplicate temizliği:")
print(f"  Önce : {before}")
print(f"  Sonra: {after}")
print(f"  Silinen: {before - after}")


# --------------------------------------------------
# 9. JSON formatına geri dön
# --------------------------------------------------

df["date"] = df["date"].astype(str)

output_columns = [
    "date",
    "time",
    "lep"
]

output_data = (
    df[output_columns]
    .to_dict(orient="records")
)


# --------------------------------------------------
# 10. Ana dosyanın üzerine yaz
# --------------------------------------------------

with open(MAIN_FILE, "w", encoding="utf-8") as f:

    json.dump(
        output_data,
        f,
        ensure_ascii=False,
        indent=2
    )


print("\n" + "=" * 70)
print("MERGE TAMAMLANDI")
print("=" * 70)

print(f"Final kayıt sayısı: {len(output_data)}")
print(f"Dosya: {MAIN_FILE}")