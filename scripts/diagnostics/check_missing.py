import pandas as pd

df = pd.read_csv(
    "data/processed/system_direction.csv",
    parse_dates=["datetime"]
)

df = df.sort_values("datetime")

expected = pd.date_range(
    df["datetime"].min(),
    df["datetime"].max(),
    freq="h"
)

actual = pd.DatetimeIndex(df["datetime"])

missing = expected.difference(actual)

print("Eksik saat sayısı:", len(missing))

print("\nEksik saatler:")
for dt in missing:
    print(dt)