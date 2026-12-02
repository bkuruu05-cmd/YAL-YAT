import json
from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw")


FILES = {
    "PTF": "ptf_raw.json",
    "SMF": "smf_raw.json",
    "KGÜP": "kgup_raw.json",
    "LOAD FORECAST": "load_forecast_raw.json",
    "GENERATION": "generation_raw.json",
    "SYSTEM DIRECTION": "system_direction_missing.json",
}


def inspect_file(name, filename):

    path = RAW_DIR / filename

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    if not path.exists():
        print("DOSYA BULUNAMADI:", path)
        return

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Bazı dosyalar doğrudan liste,
    # system_direction_raw ise response listesi olabilir.
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = data.get("items", [])
    else:
        records = []

    df = pd.DataFrame(records)

    print("Kayıt sayısı:", len(df))
    print("Kolonlar:")
    print(list(df.columns))

    if "date" in df.columns and len(df) > 0:

        dates = pd.to_datetime(
            df["date"],
            errors="coerce"
        )

        print(
            "Başlangıç:",
            dates.min()
        )

        print(
            "Bitiş:",
            dates.max()
        )

        print(
            "Geçersiz tarih:",
            dates.isna().sum()
        )

        print(
            "Duplicate date:",
            df["date"].duplicated().sum()
        )

    print("\nİlk kayıt:")
    if len(df) > 0:
        print(df.iloc[0].to_dict())


for name, filename in FILES.items():
    inspect_file(name, filename)


print("\n" + "=" * 80)
print("KONTROL TAMAMLANDI")
print("=" * 80)