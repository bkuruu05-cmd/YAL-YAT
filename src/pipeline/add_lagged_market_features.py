import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
from pathlib import Path


INPUT_PATH = Path(
    "data/processed/features_1700.csv"
)

OUTPUT_PATH = Path(
    "data/processed/features_1700_v2.csv"
)


print("Feature dataset yükleniyor...")

df = pd.read_csv(INPUT_PATH)

df["target_datetime"] = pd.to_datetime(
    df["target_datetime"],
    errors="coerce"
)

df["forecast_date"] = pd.to_datetime(
    df["forecast_date"],
    errors="coerce"
)

df = df.sort_values(
    "target_datetime"
).reset_index(drop=True)


# ============================================================
# MASTER MARKET DATA
# ============================================================

print("Master market data yükleniyor...")

master_path = Path(
    "data/processed/master_market_data.csv"
)

master = pd.read_csv(master_path)

master["datetime"] = pd.to_datetime(
    master["datetime"],
    errors="coerce"
)

master = master.sort_values(
    "datetime"
).reset_index(drop=True)


# ============================================================
# MARKET HISTORY
# ============================================================

market_cols = [
    "ptf",
    "smf",
    "system_direction",
    "target_direction",
    "smp_direction_id"
]

available_market_cols = [
    c for c in market_cols
    if c in master.columns
]

market = master[
    ["datetime"] + available_market_cols
].copy()


# ============================================================
# 17:00 INFORMATION CUTOFF
# ============================================================

print(
    "17:00 information cutoff "
    "feature'ları oluşturuluyor..."
)

# EPİAŞ publication lag:
#
# 17:00 tahmin anında güvenli son gerçekleşmiş
# market bilgisi yaklaşık 13:00'dır.
#
# Dolayısıyla her forecast_date için:
#
# forecast_date 13:00
#       ↓
# 17:00 snapshot
#
# kullanılabilir.


df["information_cutoff"] = (
    df["forecast_date"]
    + pd.Timedelta(hours=13)
)


# ============================================================
# AS-OF MARKET SNAPSHOT
# ============================================================

print(
    "Publication-lag kontrollü "
    "market snapshot oluşturuluyor..."
)


# Her target satırı için,
# information_cutoff zamanından daha eski/eşit
# olan EN SON market gözlemini bul.
#
# Bu merge gelecekteki verinin yanlışlıkla
# feature'a girmesini engeller.

market_for_merge = market.rename(
    columns={
        "datetime": "market_datetime",
        "ptf": "ptf_snapshot",
        "smf": "smf_snapshot",
        "system_direction": "system_direction_snapshot",
        "target_direction": "target_direction_snapshot",
        "smp_direction_id": "smp_direction_id_snapshot"
    }
)

market_for_merge = market_for_merge.sort_values(
    "market_datetime"
)

df = pd.merge_asof(
    df.sort_values("information_cutoff"),
    market_for_merge,
    left_on="information_cutoff",
    right_on="market_datetime",
    direction="backward"
)


# ============================================================
# SNAPSHOT FEATURELARI
# ============================================================

print("Snapshot feature'ları oluşturuluyor...")


if "ptf_snapshot" in df.columns:
    df["ptf_at_17"] = df["ptf_snapshot"]

if "smf_snapshot" in df.columns:
    df["smf_at_17"] = df["smf_snapshot"]

if "system_direction_snapshot" in df.columns:
    df["system_direction_at_17"] = (
        df["system_direction_snapshot"]
    )

if "smp_direction_id_snapshot" in df.columns:
    df["smp_direction_id_at_17"] = (
        df["smp_direction_id_snapshot"]
    )


# ============================================================
# SNAPSHOT'TAN DİĞER PTF KARŞILAŞTIRMALARI
# ============================================================

if (
    "ptf_at_17" in df.columns
    and "d1_ptf" in df.columns
):

    df["d1_ptf_vs_current_ptf"] = (
        df["d1_ptf"]
        - df["ptf_at_17"]
    )

    df["d1_ptf_change_pct"] = (
        df["d1_ptf"]
        / df["ptf_at_17"].replace(0, np.nan)
        - 1
    )


# ============================================================
# SMF - PTF SPREAD
# ============================================================

if (
    "smf_at_17" in df.columns
    and "ptf_at_17" in df.columns
):

    df["smf_ptf_spread_at_17"] = (
        df["smf_at_17"]
        - df["ptf_at_17"]
    )

    df["smf_ptf_ratio_at_17"] = (
        df["smf_at_17"]
        / df["ptf_at_17"].replace(0, np.nan)
    )


# ============================================================
# GEÇMİŞ MARKET LAGLERİ
# ============================================================

print(
    "Geçmiş market lag'leri oluşturuluyor..."
)


# Burada önemli nokta:
#
# Lag'ler TARGET DATETIME'a göre değil,
# 17:00 information cutoff'a göre hesaplanıyor.
#
# Böylece publication lag otomatik olarak korunuyor.


history = market.set_index(
    "datetime"
)


for days in [1, 2, 7]:

    lag_datetime = (
        df["information_cutoff"]
        - pd.Timedelta(days=days)
    )

    for col in [
        "ptf",
        "smf",
        "system_direction"
    ]:

        if col in history.columns:

            df[
                f"{col}_snapshot_lag_{days}d"
            ] = lag_datetime.map(
                history[col]
            )


# ============================================================
# GEÇMİŞ YAL/YAT DIRECTION
# ============================================================

print(
    "Geçmiş YAL/YAT direction "
    "feature'ları oluşturuluyor..."
)

if "target_direction" in history.columns:

    for days in [1, 2, 7]:

        lag_datetime = (
            df["information_cutoff"]
            - pd.Timedelta(days=days)
        )

        df[
            f"direction_snapshot_lag_{days}d"
        ] = lag_datetime.map(
            history["target_direction"]
        )


# ============================================================
# GEÇMİŞ YAL ORANI
# ============================================================

print(
    "Rolling YAL oranı oluşturuluyor..."
)


direction_binary = master["target_direction"].map(
    {
        "YAL": 1.0,
        "YAT": 0.0,
        "DENGE": 0.0
    }
)

direction_binary.index = master["datetime"]


# 24 saatlik ve 168 saatlik geçmiş YAL oranı
#
# ÖNEMLİ:
# Rolling değer yalnızca cutoff'tan önceki
# gerçekleşmiş verilerden oluşturuluyor.

for hours in [24, 168]:

    rolling_series = (
        direction_binary
        .rolling(hours, min_periods=hours)
        .mean()
    )

    df[
        f"yal_ratio_last_{hours}h"
    ] = (
        df["information_cutoff"]
        .map(
            rolling_series
        )
    )


# ============================================================
# SMF VOLATILITY
# ============================================================

print(
    "SMF volatility feature'ları oluşturuluyor..."
)

if "smf" in history.columns:

    smf_series = history["smf"]

    smf_change = (
        smf_series
        .diff()
    )

    smf_vol_24 = (
        smf_change
        .rolling(
            24,
            min_periods=24
        )
        .std()
    )

    smf_vol_168 = (
        smf_change
        .rolling(
            168,
            min_periods=168
        )
        .std()
    )

    df["smf_volatility_24h"] = (
        df["information_cutoff"]
        .map(smf_vol_24)
    )

    df["smf_volatility_168h"] = (
        df["information_cutoff"]
        .map(smf_vol_168)
    )


# ============================================================
# TEMİZLEME
# ============================================================

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# TEMPORARY MERGE COLUMNS
# ============================================================

drop_cols = [
    "market_datetime",
    "ptf_snapshot",
    "smf_snapshot",
    "system_direction_snapshot",
    "target_direction_snapshot",
    "smp_direction_id_snapshot"
]

df = df.drop(
    columns=[
        c for c in drop_cols
        if c in df.columns
    ]
)


# ============================================================
# HAVA DURUMU (OPEN-METEO) ÖZELLİKLERİ
# ============================================================

weather_file = Path("data/raw/weather_raw.csv")
if weather_file.exists():
    print("Hava durumu özellikleri birleştiriliyor...")
    weather_df = pd.read_csv(weather_file)
    weather_df["datetime"] = pd.to_datetime(weather_df["datetime"])
    
    weather_cols = [c for c in weather_df.columns if c != "datetime"]
    rename_weather = {c: f"d1_{c}" for c in weather_cols}
    weather_df = weather_df.rename(columns=rename_weather)
    
    df = df.merge(
        weather_df,
        left_on="target_datetime",
        right_on="datetime",
        how="left"
    )
    if "datetime" in df.columns:
        df = df.drop(columns=["datetime"])
    print(f"✓ {len(weather_cols)} adet D+1 hava durumu özelliği eklendi.")


# ============================================================
# SIRALAMA
# ============================================================

df = df.sort_values(
    "target_datetime"
).reset_index(drop=True)


# ============================================================
# KAYDET
# ============================================================

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# KONTROLLER
# ============================================================

print("\n" + "=" * 80)
print("LEAKAGE-CONTROLLED FEATURE DATASET")
print("=" * 80)

print(
    f"Satır sayısı : {len(df):,}"
)

print(
    f"Sütun sayısı : {len(df.columns)}"
)

print(
    f"İlk hedef : "
    f"{df['target_datetime'].min()}"
)

print(
    f"Son hedef : "
    f"{df['target_datetime'].max()}"
)

print("\nDuplicate:")
print(
    df["target_datetime"]
    .duplicated()
    .sum()
)


print("\n17:00 snapshot örneği:")
print("-" * 80)

preview_cols = [
    "forecast_date",
    "information_cutoff",
    "target_datetime",
    "d1_ptf",
    "ptf_at_17",
    "smf_at_17",
    "d1_ptf_vs_current_ptf",
    "smf_ptf_spread_at_17"
]

preview_cols = [
    c for c in preview_cols
    if c in df.columns
]

print(
    df[preview_cols]
    .head(10)
    .to_string(index=False)
)


print("\nYeni market feature eksikleri:")
print("-" * 80)

check_cols = [
    "ptf_at_17",
    "smf_at_17",
    "ptf_snapshot_lag_1d",
    "ptf_snapshot_lag_7d",
    "smf_snapshot_lag_1d",
    "smf_snapshot_lag_7d",
    "direction_snapshot_lag_1d",
    "direction_snapshot_lag_7d",
    "yal_ratio_last_24h",
    "yal_ratio_last_168h",
    "smf_volatility_24h",
    "smf_volatility_168h"
]

for col in check_cols:

    if col in df.columns:

        print(
            f"{col:<40}"
            f"{df[col].isna().sum():,}"
        )


print("\nDataset hazır:")
print(OUTPUT_PATH)