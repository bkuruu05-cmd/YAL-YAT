import json
from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


FILES = {
    "PTF": RAW_DIR / "ptf_raw.json",
    "SMF": RAW_DIR / "smf_raw.json",
    "KGUP": RAW_DIR / "kgup_raw.json",
    "GENERATION": RAW_DIR / "generation_raw.json",
    "LOAD": RAW_DIR / "load_forecast_raw.json",
    "TARGET": PROCESSED_DIR / "system_direction.csv",
}


print("=" * 80)
print("MASTER DATASET ÖNCESİ VERİ İNCELEME")
print("=" * 80)


for name, path in FILES.items():

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    if not path.exists():
        print(f"❌ DOSYA YOK: {path}")
        continue

    if path.suffix == ".json":

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        df = pd.DataFrame(data)

    else:

        df = pd.read_csv(path)

    print(f"Dosya: {path}")
    print(f"Kayıt sayısı: {len(df)}")

    print("\nKolonlar:")
    for col in df.columns:
        print(f"  - {col}")

    print("\nİlk kayıt:")
    print(df.head(1).to_dict("records"))