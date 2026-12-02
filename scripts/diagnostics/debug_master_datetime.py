import pandas as pd
from pathlib import Path


RAW_DIR = Path("data/raw")


def load_json(name):
    import json

    with open(RAW_DIR / name, "r", encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


def get_dates(filename):
    df = load_json(filename)

    dt = (
        pd.to_datetime(
            df["date"],
            errors="coerce",
            utc=True
        )
        .dt.tz_convert("Europe/Istanbul")
        .dt.tz_localize(None)
    )

    return set(dt)


datasets = {
    "PTF": get_dates("ptf_raw.json"),
    "SMF": get_dates("smf_raw.json"),
    "KGUP": get_dates("kgup_raw.json"),
    "GENERATION": get_dates("generation_raw.json"),
    "LOAD": get_dates("load_forecast_raw.json"),
}


all_dates = set().union(*datasets.values())

common_dates = set.intersection(*datasets.values())


print("=" * 80)
print("DATETIME DEBUG")
print("=" * 80)

print(f"Birleşik unique saat : {len(all_dates)}")
print(f"Ortak unique saat    : {len(common_dates)}")
print(f"Fark                  : {len(all_dates - common_dates)}")


print("\nORTAK OLMAYAN SAATLER:")
print("-" * 80)

for dt in sorted(all_dates - common_dates):
    print(dt)


print("\nSON 30 SAAT:")
print("-" * 80)

for dt in sorted(all_dates)[-30:]:
    print(dt)


print("\nDATASET SON TARİHLERİ:")
print("-" * 80)

for name, dates in datasets.items():
    print(
        f"{name:<12} "
        f"ilk={min(dates)} "
        f"son={max(dates)} "
        f"saat={len(dates)}"
    )