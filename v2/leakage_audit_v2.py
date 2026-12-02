"""
Pertürbasyon tabanlı sızıntı denetimi (v2).

Fikir: D günü 17:00'de bilinemeyecek her veriyi rastgele boz, veri setini yeniden kur.
D+1 hedef satırlarındaki feature'lardan HİÇBİRİ değişmemeli. Değişen feature = sızıntı.

  - Gerçekleşen seriler (smf, gen_*, target_direction, system_direction): zaman > D CUTOFF_HOUR -> bozulur
  - Plan serileri (ptf, kgup_*, load_forecast): zaman > D+1 23:00 -> bozulur (D+1 planı 17:00'de biliniyor)
Kullanım: python -X utf8 v2/leakage_audit_v2.py --master data/processed/master_market_data.csv --n-days 6
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset_v2 import build, feature_columns, apply_system_direction_repairs, CUTOFF_HOUR  # noqa: E402

PLAN_PREFIX = ("ptf", "kgup_", "load_forecast")


def perturb(master, D, cutoff_hour, rng):
    m = master.copy()
    real_cut = D + pd.Timedelta(hours=cutoff_hour)
    plan_cut = D + pd.Timedelta(days=1, hours=23)
    for c in m.columns:
        if c == "datetime":
            continue
        is_plan = c.startswith(PLAN_PREFIX)
        mask = m["datetime"] > (plan_cut if is_plan else real_cut)
        if not mask.any():
            continue
        if not pd.api.types.is_numeric_dtype(m[c]):
            m.loc[mask, c] = rng.choice(["YAL", "YAT", "Enerji Açığı", "Enerji Fazlası"], mask.sum())
        else:
            m.loc[mask, c] = rng.normal(0, 1e4, mask.sum())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="data/processed/master_market_data.csv")
    ap.add_argument("--n-days", type=int, default=6)
    ap.add_argument("--cutoff-hour", type=int, default=CUTOFF_HOUR)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    master = pd.read_csv(a.master, parse_dates=["datetime"]).set_index("datetime")
    raw_dir = Path(a.master).resolve().parents[1] / "raw"
    master = apply_system_direction_repairs(master, raw_dir=raw_dir).reset_index()
    base = build(master, None, a.cutoff_hour)
    feats = feature_columns(base)
    days = pd.to_datetime(base["forecast_date"].drop_duplicates().iloc[30:-10].sample(a.n_days, random_state=1))
    leaks = {}
    for D in sorted(days):
        pert = build(perturb(master, D, a.cutoff_hour, rng), None, a.cutoff_hour)
        rows_b = base[base["forecast_date"] == D].set_index("target_datetime")[feats]
        rows_p = pert[pert["forecast_date"] == D].set_index("target_datetime")[feats]
        diff = ~np.isclose(rows_b.values.astype(float), rows_p.values.astype(float), equal_nan=True)
        bad = [f for f, d in zip(feats, diff.any(axis=0)) if d]
        print(f"D={D.date()}  satır={len(rows_b)}  değişen feature={len(bad)} {bad[:8]}")
        for f in bad:
            leaks[f] = leaks.get(f, 0) + 1
    print("\nSONUÇ:", "GEÇTİ — sızıntı yok" if not leaks else f"BAŞARISIZ — sızdıran feature'lar: {leaks}")
    sys.exit(0 if not leaks else 1)


if __name__ == "__main__":
    main()
