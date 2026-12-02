"""
YAL-YAT v2 — Sızıntısız (leakage-free) gün öncesi veri seti.

Karar anı : D günü 17:00 (TR saati). Hedef: D+1 günü 00:00-23:00, saatlik sistem yönü.

Bilgi kümesi kuralları (her feature bu kurallardan birine uymak ZORUNDA):
  [D1_PLAN]  D+1 için D günü 17:00'den önce yayınlanan planlar: PTF (GÖP ~14:00), KGÜP, yük tahmin planı.
  [D_REAL]   D günü gerçekleşen veriler, yalnızca saat başlangıcı <= CUTOFF_HOUR olan saatler
             (varsayılan 13 -> 13:00-14:00 saati; 17:00'ye 3 saat yayın payı).
  [PAST]     D-1 ve öncesi gerçekleşen tüm veriler (tamamen yayınlanmış).
  Hava durumu: SADECE tahmin (forecast) verisi kabul edilir; arşiv/gerçekleşen hava KULLANILMAZ.
             Geçmiş tahmin dosyası verilirse eklenir (bkz. download_weather_forecast_history.py).

Hedef: Resmi sistem yönü. Resmi yönün eksik olduğu saatlerde SMF-PTF işaretinden kurulur
       (SMF>PTF -> YAL, SMF<PTF -> YAT; mevcut veride bu kural %100 tutarlı). SMF=PTF ise boş kalır.

Kullanım:
  python -X utf8 v2/build_dataset_v2.py --master data/processed/master_market_data.csv \
        --out data/processed/features_v2_leakfree.csv [--weather-forecast data/raw/weather_forecast_hist.csv]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF_HOUR = 13

DIRECTION_MAP = {
    "Enerji Açığı": "YAL",
    "Enerji Fazlası": "YAT",
    "Dengede": "DENGE",
}

KGUP_FUELS = ["natural_gas", "wind", "lignite", "hard_coal", "import_coal", "fuel_oil", "geothermal",
              "dammed_hydro", "naphtha", "biomass", "river", "solar", "other"]
RENEW_KGUP = ["wind", "solar", "dammed_hydro", "river", "geothermal", "biomass"]
GEN_FUELS = ["natural_gas", "dammed_hydro", "lignite", "river", "import_coal", "wind", "solar",
             "geothermal", "biomass", "import_export"]


def _extract_direction_items(obj):
    items = []
    if isinstance(obj, list):
        for entry in obj:
            if isinstance(entry, dict) and "items" in entry:
                items.extend(entry["items"])
            elif isinstance(entry, dict) and "date" in entry:
                items.append(entry)
    elif isinstance(obj, dict) and "items" in obj:
        items.extend(obj["items"])
    return items


def apply_system_direction_repairs(m, raw_dir=None):
    """Fill missing target_direction in master DataFrame from existing raw repair JSONs."""
    if raw_dir is None:
        raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    else:
        raw_dir = Path(raw_dir)
    repair_files = []
    missing_file = raw_dir / "system_direction_missing.json"
    if missing_file.exists():
        repair_files.append(missing_file)
    repair_files.extend(sorted(raw_dir.glob("system_direction_repair_*.json")))
    if not repair_files:
        return m

    items = []
    for path in repair_files:
        with open(path, "r", encoding="utf-8") as f:
            items.extend(_extract_direction_items(json.load(f)))
    if not items:
        return m

    rep = pd.DataFrame(items)
    rep["datetime"] = (
        pd.to_datetime(rep["date"], utc=True)
        .dt.tz_convert("Europe/Istanbul")
        .dt.tz_localize(None)
    )
    rep["direction"] = rep["systemDirection"].map(DIRECTION_MAP)
    rep = rep.dropna(subset=["datetime", "direction"]).drop_duplicates("datetime", keep="last")
    rep_series = rep.set_index("datetime")["direction"]

    m = m.copy()
    miss_mask = m["target_direction"].isna()
    aligned = rep_series.reindex(m.index)
    fill_mask = miss_mask & aligned.notna()
    if fill_mask.any():
        m.loc[fill_mask, "target_direction"] = aligned.loc[fill_mask]
    return m


def load_master(path_or_df):
    if isinstance(path_or_df, pd.DataFrame):
        m = path_or_df.copy()
        from_disk = False
    else:
        m = pd.read_csv(path_or_df, parse_dates=["datetime"])
        from_disk = True
    m = m.sort_values("datetime").drop_duplicates("datetime").set_index("datetime")
    full = pd.date_range(m.index.min(), m.index.max(), freq="h")
    m = m.reindex(full)
    m.index.name = "datetime"
    if from_disk:
        raw_dir = Path(path_or_df).resolve().parents[1] / "raw"
        m = apply_system_direction_repairs(m, raw_dir=raw_dir)
    m["spread"] = m["smf"] - m["ptf"]
    # Spread işaretinden türetilen yön: geçmiş feature'lar ve hedef boşlukları için
    sgn = np.sign(m["spread"])
    m["dir_from_spread"] = np.where(sgn > 0, 1.0, np.where(sgn < 0, 0.0, np.nan))
    m.loc[m["spread"].isna(), "dir_from_spread"] = np.nan
    return m


def build_target(m):
    off = m["target_direction"].map({"YAL": 1.0, "YAT": 0.0})
    off[m["target_direction"] == "DENGE"] = np.nan
    rec = off.isna() & m["target_direction"].isna() & m["dir_from_spread"].notna()
    y = off.copy()
    y[rec] = m.loc[rec, "dir_from_spread"]
    return y, rec.astype(int)


def build(master_path, weather_fc_path=None, cutoff_hour=CUTOFF_HOUR):
    m = load_master(master_path)
    y, reconstructed = build_target(m)

    t = m.index.to_series()
    df = pd.DataFrame(index=m.index)
    df["target_datetime"] = t
    df["forecast_date"] = t.dt.normalize() - pd.Timedelta(days=1)
    df["information_cutoff"] = df["forecast_date"] + pd.Timedelta(hours=cutoff_hour)

    # ---------------- Takvim ----------------
    h = t.dt.hour
    df["target_hour"] = h
    df["target_dow"] = t.dt.dayofweek
    df["target_month"] = t.dt.month
    df["is_weekend"] = (df["target_dow"] >= 5).astype(int)
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    df["doy_sin"] = np.sin(2 * np.pi * t.dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * t.dt.dayofyear / 365.25)

    # ---------------- [D1_PLAN] D+1 planları (aynı satır) ----------------
    df["d1_ptf"] = m["ptf"]
    df["d1_kgup_total"] = m["kgup_total"]
    df["d1_load_forecast"] = m["load_forecast"]
    for f in KGUP_FUELS:
        df[f"d1_kgup_{f}"] = m[f"kgup_{f}"]
        df[f"d1_{f}_share"] = m[f"kgup_{f}"] / m["kgup_total"].replace(0, np.nan)
    df["d1_renewable"] = m[[f"kgup_{f}" for f in RENEW_KGUP]].sum(axis=1, min_count=1)
    df["d1_renewable_share"] = df["d1_renewable"] / m["kgup_total"].replace(0, np.nan)
    df["d1_gap"] = m["kgup_total"] - m["load_forecast"]
    df["d1_gap_ratio"] = m["kgup_total"] / m["load_forecast"].replace(0, np.nan)
    df["d1_residual_load"] = m["load_forecast"] - m["kgup_wind"] - m["kgup_solar"]

    # D+1 gün içi yapısı (tüm D+1 planı 17:00'de biliniyor)
    day = df["target_datetime"].dt.normalize()
    for col in ["d1_ptf", "d1_gap", "d1_load_forecast", "d1_residual_load"]:
        g = df.groupby(day)[col]
        df[f"{col}_dev_daymean"] = df[col] - g.transform("mean")
        df[f"{col}_rank_in_day"] = g.rank(pct=True)
    df["d1_ptf_day_max"] = df.groupby(day)["d1_ptf"].transform("max")
    df["d1_ptf_day_min"] = df.groupby(day)["d1_ptf"].transform("min")
    df["d1_ptf_at_cap"] = (df["d1_ptf"] >= df["d1_ptf_day_max"] - 1e-6).astype(int)
    for col in ["d1_gap", "d1_load_forecast", "d1_kgup_total", "d1_kgup_solar", "d1_ptf"]:
        # Ramp'ler D+1 içinde; gün sınırında D+1 00:00'ın önceki değeri D günü 23:00 planıdır (D-1'de yayınlanmış) -> güvenli
        df[f"{col}_ramp1"] = df[col].diff(1)
        df[f"{col}_ramp3"] = df[col].diff(3)
    df["d1_ptf_change_vs_d"] = df["d1_ptf"] - m["ptf"].shift(24)     # D günü aynı saat PTF (D-1'de yayınlandı)
    df["d1_gap_change_vs_d"] = df["d1_gap"] - df["d1_gap"].shift(24)

    # ---------------- [PAST] D-1 aynı saat (t-48h) gerçekleşmeler ----------------
    for lag_days in [2, 7]:
        sh = 24 * lag_days
        df[f"spread_sameh_lag{lag_days}d"] = m["spread"].shift(sh)
        df[f"dir_sameh_lag{lag_days}d"] = m["dir_from_spread"].shift(sh)
        df[f"smf_sameh_lag{lag_days}d"] = m["smf"].shift(sh)
    df["gen_total_sameh_lag2d"] = m["gen_total"].shift(48)
    for f in GEN_FUELS:
        df[f"gen_{f}_sameh_lag2d"] = m[f"gen_{f}"].shift(48)
    # D-1 için plan-gerçekleşme sapması (KGÜP - gerçekleşen üretim), aynı saat
    df["kgup_minus_gen_sameh_lag2d"] = (m["kgup_total"] - m["gen_total"]).shift(48)
    df["kgup_wind_minus_gen_sameh_lag2d"] = (m["kgup_wind"] - m["gen_wind"]).shift(48)
    df["kgup_solar_minus_gen_sameh_lag2d"] = (m["kgup_solar"] - m["gen_solar"]).shift(48)
    df["load_fc_minus_gen_sameh_lag2d"] = (m["load_forecast"] - m["gen_total"]).shift(48)

    # ---------------- [D_REAL] D günü cutoff'a kadar (as-of) ----------------
    # Her saat için "cutoff anında bilinen" seriler: önce zaman serisinde hesapla, sonra cutoff zamanına map et.
    asof = pd.DataFrame(index=m.index)
    asof["spread_now"] = m["spread"]
    asof["smf_now"] = m["smf"]
    asof["dir_now"] = m["dir_from_spread"]
    for w in [6, 24, 168]:
        asof[f"spread_mean_{w}h"] = m["spread"].rolling(w, min_periods=w // 2).mean()
        asof[f"yal_ratio_{w}h"] = m["dir_from_spread"].rolling(w, min_periods=w // 2).mean()
    asof["spread_std_24h"] = m["spread"].rolling(24, min_periods=12).std()
    asof["smf_vol_168h"] = m["smf"].diff().rolling(168, min_periods=84).std()
    dev = (m["kgup_total"] - m["gen_total"])
    asof["kgup_dev_mean_6h"] = dev.rolling(6, min_periods=3).mean()
    asof["kgup_dev_mean_24h"] = dev.rolling(24, min_periods=12).mean()
    asof["wind_dev_mean_6h"] = (m["kgup_wind"] - m["gen_wind"]).rolling(6, min_periods=3).mean()
    asof["load_fc_dev_mean_6h"] = (m["load_forecast"] - m["gen_total"]).rolling(6, min_periods=3).mean()
    cut = df["information_cutoff"]
    cut_feats = pd.DataFrame({f"cut_{c}": cut.map(asof[c]).values for c in asof.columns}, index=df.index)
    df = pd.concat([df, cut_feats], axis=1)

    # ---------------- Hava (yalnızca TAHMİN) ----------------
    if weather_fc_path and Path(weather_fc_path).exists():
        w = pd.read_csv(weather_fc_path, parse_dates=["datetime"]).drop_duplicates("datetime").set_index("datetime")
        w = w.add_prefix("wfc_")
        df = df.join(w, how="left")
        print(f"Hava tahmini eklendi: {w.shape[1]} kolon")
    else:
        print("Hava tahmini dosyası yok -> hava feature'ları DIŞARIDA (arşiv hava sızıntı olduğu için kullanılmaz).")

    # ---------------- Hedef ve değerlendirme kolonları (FEATURE DEĞİL) ----------------
    df["y"] = y
    df["target_reconstructed"] = reconstructed
    df["eval_spread"] = m["spread"]
    df["eval_direction_official"] = m["target_direction"]

    df = df.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    df = df.iloc[24 * 8:].reset_index(drop=True)  # 7 günlük lag'ler için ısınma
    return df


NON_FEATURES = {"target_datetime", "forecast_date", "information_cutoff", "y",
                "target_reconstructed", "eval_spread", "eval_direction_official"}


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="data/processed/master_market_data.csv")
    ap.add_argument("--out", default="data/processed/features_v2_leakfree.csv")
    ap.add_argument("--weather-forecast", default="data/raw/weather_forecast_hist.csv")
    ap.add_argument("--cutoff-hour", type=int, default=CUTOFF_HOUR)
    a = ap.parse_args()
    out = build(a.master, a.weather_forecast, a.cutoff_hour)
    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    n = out["y"].notna().sum()
    print(f"Kaydedildi: {a.out}  satır={len(out):,}  feature={len(feature_columns(out))}  "
          f"hedefli={n:,}  yeniden-kurulan hedef={int(out['target_reconstructed'].sum()):,}")
