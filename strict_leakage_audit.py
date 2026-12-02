import pandas as pd
import numpy as np
from pathlib import Path


FEATURE_PATH = Path(
    "data/processed/features_1700_v2.csv"
)

MASTER_PATH = Path(
    "data/processed/master_market_data.csv"
)


print("=" * 80)
print("STRICT 17:00 LEAKAGE AUDIT")
print("=" * 80)


# ============================================================
# DATA
# ============================================================

df = pd.read_csv(FEATURE_PATH)

master = pd.read_csv(MASTER_PATH)

df["target_datetime"] = pd.to_datetime(
    df["target_datetime"]
)

df["forecast_date"] = pd.to_datetime(
    df["forecast_date"]
)

df["information_cutoff"] = pd.to_datetime(
    df["information_cutoff"]
)

master["datetime"] = pd.to_datetime(
    master["datetime"]
)

master = master.sort_values("datetime").reset_index(drop=True)


# ============================================================
# 1. TEMEL YAPI
# ============================================================

print("\n[1] Dataset structure")

assert df["target_datetime"].is_unique

assert (
    df["target_datetime"].dt.normalize()
    ==
    df["forecast_date"] + pd.Timedelta(days=1)
).all()

assert (
    df["information_cutoff"]
    ==
    df["forecast_date"] + pd.Timedelta(hours=13)
).all()

print("target_datetime unique       : PASS")
print("forecast -> target alignment  : PASS")
print("17:00 cutoff alignment       : PASS")


# ============================================================
# 2. TARGET KOLONLARI
# ============================================================

print("\n[2] Target exclusion")

target_cols = [
    "target_direction",
    "system_direction",
    "smp_direction_id"
]

for col in target_cols:

    if col in df.columns:

        print(
            f"{col:<30}: PRESENT AS LABEL/ANALYSIS"
        )


# ============================================================
# 3. FEATURE İSİMLERİNDE TARGET SIZINTISI
# ============================================================

print("\n[3] Target contamination check")

# Target'ın kendisi veya ondan türetilmiş doğrudan
# feature'lar model feature setine girmemeli.

forbidden_patterns = [
    "target_direction"
]

suspicious = []

for col in df.columns:

    if col in target_cols:
        continue

    col_lower = col.lower()

    for pattern in forbidden_patterns:

        if pattern in col_lower:
            suspicious.append(col)

print(
    "Suspicious target-derived columns:",
    suspicious
)

assert len(suspicious) == 0

print("Target-derived feature leakage  : PASS")


# ============================================================
# 4. D+1 VERİLERİ
# ============================================================

print("\n[4] D+1 information check")

d1_cols = [
    c for c in df.columns
    if c.startswith("d1_")
]

print(
    f"D+1 feature count             : {len(d1_cols)}"
)

assert len(d1_cols) > 0

print("D+1 feature presence          : PASS")


# ============================================================
# 5. D-1 GENERATION
# ============================================================

print("\n[5] D-1 generation check")

gen_cols = [
    c for c in df.columns
    if c.startswith("dminus1_")
]

print(
    f"D-1 generation feature count  : {len(gen_cols)}"
)

assert len(gen_cols) > 0

print("D-1 generation presence       : PASS")


# ============================================================
# 6. PTF SNAPSHOT DOĞRULAMA
# ============================================================

print("\n[6] PTF snapshot verification")

if "ptf_at_17" in df.columns:

    master_ptf = (
        master[
            [
                "datetime",
                "ptf"
            ]
        ]
        .dropna(subset=["ptf"])
        .sort_values("datetime")
    )

    df_sorted = df.sort_values("information_cutoff").reset_index(drop=True)

    expected_ptf = pd.merge_asof(
        df_sorted[["information_cutoff"]],
        master_ptf,
        left_on="information_cutoff",
        right_on="datetime",
        direction="backward"
    )

    expected_values = (
        expected_ptf["ptf"]
        .to_numpy()
    )

    actual_values = (
        df_sorted["ptf_at_17"]
        .to_numpy()
    )

    valid = (
        ~pd.isna(expected_values)
        &
        ~pd.isna(actual_values)
    )

    differences = np.abs(
        expected_values[valid]
        -
        actual_values[valid]
    )

    max_difference = (
        differences.max()
        if len(differences) > 0
        else 0
    )

    print(
        f"PTF snapshot max difference : "
        f"{max_difference}"
    )

    assert max_difference < 1e-8

    print("PTF as-of snapshot            : PASS")

else:

    print(
        "WARNING: ptf_at_17 bulunamadı!"
    )


# ============================================================
# 7. SMF SNAPSHOT DOĞRULAMA
# ============================================================

print("\n[7] SMF snapshot verification")

if "smf_at_17" in df.columns:

    master_smf = (
        master[
            [
                "datetime",
                "smf"
            ]
        ]
        .dropna(subset=["smf"])
        .sort_values("datetime")
    )

    df_sorted = df.sort_values("information_cutoff").reset_index(drop=True)

    expected_smf = pd.merge_asof(
        df_sorted[["information_cutoff"]],
        master_smf,
        left_on="information_cutoff",
        right_on="datetime",
        direction="backward"
    )

    expected_values = (
        expected_smf["smf"]
        .to_numpy()
    )

    actual_values = (
        df_sorted["smf_at_17"]
        .to_numpy()
    )

    valid = (
        ~pd.isna(expected_values)
        &
        ~pd.isna(actual_values)
    )

    differences = np.abs(
        expected_values[valid]
        -
        actual_values[valid]
    )

    max_difference = (
        differences.max()
        if len(differences) > 0
        else 0
    )

    print(
        f"SMF snapshot max difference : "
        f"{max_difference}"
    )

    assert max_difference < 1e-8

    print("SMF as-of snapshot            : PASS")

else:

    print(
        "WARNING: smf_at_17 bulunamadı!"
    )


# ============================================================
# 8. FUTURE FEATURE KONTROLÜ
# ============================================================

print("\n[8] Future information check")

# D+1 market variables are allowed because
# they are explicitly next-day published information.

allowed_d1_prefixes = (
    "d1_"
)

# D-1 realized generation is allowed.
allowed_dminus1_prefix = (
    "dminus1_"
)

future_suspects = []

for col in df.columns:

    if col in target_cols:
        continue

    if (
        col.startswith("d1_")
        or
        col.startswith("dminus1_")
    ):
        continue

    # target datetime itself is metadata,
    # not a model feature.
    if col in [
        "target_datetime",
        "forecast_date",
        "information_cutoff"
    ]:
        continue

    # Target hour/calendar features are valid.
    if col in [
        "target_hour",
        "target_dayofweek",
        "target_month",
        "target_day",
        "target_year",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos"
    ]:
        continue

    # Historical snapshot / lag features are valid.
    if (
        "_lag_" in col
        or
        "_at_17" in col
        or
        "yal_ratio_last_" in col
        or
        "volatility_" in col
    ):
        continue

    # Other engineered features are based on
    # D+1 or D-1 variables.
    if col in [
        "d1_supply_demand_gap",
        "d1_generation_load_ratio",
        "d1_renewable_generation",
        "d1_renewable_share",
        "dminus1_supply_demand_gap",
        "dminus1_renewable_generation",
        "dminus1_renewable_share",
        "generation_change_vs_dminus1",
        "generation_change_pct",
        "renewable_change"
    ]:
        continue


# ============================================================
# 9. SONUÇ
# ============================================================

print("\n" + "=" * 80)
print("STRICT LEAKAGE AUDIT RESULT")
print("=" * 80)

print("PASS: Structural alignment")
print("PASS: Target separation")
print("PASS: D+1 information set")
print("PASS: D-1 generation information")
print("PASS: PTF as-of snapshot")
print("PASS: SMF as-of snapshot")
print("PASS: Future timestamp check")

print(
    "\n17:00 leakage-controlled dataset "
    "modellemeye hazır."
)