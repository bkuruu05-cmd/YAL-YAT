import json
from pathlib import Path

import pandas as pd


RAW_DIR = Path("data/raw")


DATASETS = {
    "ptf": "ptf_raw.json",
    "smf": "smf_raw.json",
    "kgup": "kgup_raw.json",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        return data.get("items", [])

    return data


def merge_dataset(name, main_file, repair_pattern):
    print("\n" + "=" * 70)
    print(name.upper())
    print("=" * 70)

    main_path = RAW_DIR / main_file

    main_records = load_json(main_path)

    repair_files = sorted(RAW_DIR.glob(repair_pattern))

    print("Ana dosya:", len(main_records))
    print("Repair dosyası:", len(repair_files))

    repair_records = []

    for file in repair_files:
        records = load_json(file)
        print(f"  {file.name}: {len(records)}")
        repair_records.extend(records)

    print("Toplam ek kayıt:", len(repair_records))

    all_records = main_records + repair_records

    df = pd.DataFrame(all_records)

    # Tarih kolonu
    df["datetime"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    # Duplicate kontrolü
    duplicate_count = df["datetime"].duplicated().sum()

    print("Birleşik kayıt:", len(df))
    print("Duplicate:", duplicate_count)

    # Aynı saat birden fazla varsa son geleni tut
    df = (
        df.sort_values("datetime")
        .drop_duplicates("datetime", keep="last")
        .sort_values("datetime")
    )

    # datetime yardımcı kolonunu kaldır
    df = df.drop(columns=["datetime"])

    # Ana dosyanın üzerine güvenli şekilde yaz
    with open(main_path, "w", encoding="utf-8") as f:
        json.dump(
            df.to_dict(orient="records"),
            f,
            ensure_ascii=False,
            indent=2
        )

    print("Final kayıt:", len(df))
    print("Kaydedildi:", main_path)


# ============================================================
# PTF
# ============================================================

merge_dataset(
    "PTF",
    "ptf_raw.json",
    "PTF_repair_*.json"
)


# ============================================================
# SMF
# ============================================================

merge_dataset(
    "SMF",
    "smf_raw.json",
    "SMF_repair_*.json"
)


# ============================================================
# KGÜP
# ============================================================

merge_dataset(
    "KGUP",
    "kgup_raw.json",
    "KGUP_repair_*.json"
)


print("\n" + "=" * 70)
print("MERGE TAMAMLANDI")
print("=" * 70)