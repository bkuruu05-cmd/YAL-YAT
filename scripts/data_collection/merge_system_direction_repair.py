import json
from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

MAIN_FILE = PROCESSED_DIR / "system_direction.csv"
REPAIR_FILE = RAW_DIR / "system_direction_repair_20260314_20260315.json"


print("=" * 70)
print("SYSTEM DIRECTION REPAIR MERGE")
print("=" * 70)


# --------------------------------------------------
# 1. Ana dosyayı oku
# --------------------------------------------------

df_main = pd.read_csv(MAIN_FILE)

print(f"Ana veri: {len(df_main)} kayıt")
print("Ana kolonlar:")
print(df_main.columns.tolist())


# --------------------------------------------------
# 2. Repair dosyasını oku
# --------------------------------------------------

with open(REPAIR_FILE, "r", encoding="utf-8") as f:
    repair_data = json.load(f)

print(f"\nRepair veri: {len(repair_data)} kayıt")


df_repair = pd.DataFrame(repair_data)

print("Repair kolonları:")
print(df_repair.columns.tolist())


# --------------------------------------------------
# 3. Repair verisini ana formatla eşleştir
# --------------------------------------------------

df_repair["datetime"] = (
    pd.to_datetime(
        df_repair["date"],
        errors="coerce",
        utc=True
    )
    .dt.tz_convert("Europe/Istanbul")
    .dt.tz_localize(None)
)

df_repair["hour"] = df_repair["hour"].astype(str)

direction_map = {
    1: "YAL",
    2: "DENGE",
    3: "YAT"
}

df_repair["direction"] = (
    df_repair["smpDirectionId"]
    .map(direction_map)
)


# --------------------------------------------------
# 4. Ana datetime'i standardize et
# --------------------------------------------------

df_main["datetime"] = pd.to_datetime(
    df_main["datetime"],
    errors="coerce"
).dt.tz_localize(None)


# --------------------------------------------------
# 5. Repair'teki beklenen yönleri kontrol et
# --------------------------------------------------

print("\nRepair yön dağılımı:")
print(df_repair["direction"].value_counts(dropna=False))


if df_repair["direction"].isna().any():
    raise ValueError(
        "Repair verisinde tanınmayan smpDirectionId bulundu."
    )


# --------------------------------------------------
# 6. Aynı datetime zaten ana dosyada var mı?
# --------------------------------------------------

existing = df_main[
    df_main["datetime"].isin(df_repair["datetime"])
]

print(
    f"\nAna dosyada zaten bulunan repair saatleri: "
    f"{len(existing)}"
)


# --------------------------------------------------
# 7. Ana + repair
# --------------------------------------------------

df_repair_final = df_repair[
    ["datetime", "hour", "systemDirection", "smpDirectionId", "direction"]
].copy()

df_main_final = df_main.copy()


df_combined = pd.concat(
    [df_main_final, df_repair_final],
    ignore_index=True
)


# --------------------------------------------------
# 8. Duplicate kontrolü
# --------------------------------------------------

duplicates = (
    df_combined["datetime"]
    .duplicated(keep=False)
)

duplicate_count = duplicates.sum()

print(f"Toplam duplicate satır: {duplicate_count}")


# Aynı saat için farklı direction varsa DUR
if duplicate_count > 0:

    duplicate_df = (
        df_combined[duplicates]
        .sort_values("datetime")
    )

    direction_counts = (
        duplicate_df
        .groupby("datetime")["direction"]
        .nunique()
    )

    conflicts = direction_counts[
        direction_counts > 1
    ]

    if len(conflicts) > 0:

        print("\n⚠️ ÇAKIŞAN YÖN BULUNDU:")
        print(
            duplicate_df[
                duplicate_df["datetime"]
                .isin(conflicts.index)
            ]
        )

        raise ValueError(
            "Aynı datetime için farklı YAL/YAT yönü bulundu."
        )


# Duplicate varsa son kaydı tut
df_combined = (
    df_combined
    .sort_values("datetime")
    .drop_duplicates(
        subset=["datetime"],
        keep="last"
    )
    .reset_index(drop=True)
)


# --------------------------------------------------
# 9. Kaydet
# --------------------------------------------------

df_combined.to_csv(
    MAIN_FILE,
    index=False,
    encoding="utf-8-sig"
)


print("\n" + "=" * 70)
print("MERGE TAMAMLANDI")
print("=" * 70)

print(f"Final kayıt sayısı: {len(df_combined)}")
print(f"Dosya: {MAIN_FILE}")