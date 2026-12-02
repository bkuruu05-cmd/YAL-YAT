"""
YAL-YAT v2 — Canlı 17:00 Gün Öncesi Sistem Yönü (YAL/YAT) Tahmin Motoru.

D günü ~16:45-17:00'de D+1'in 24 saatlik sistem yönünü (YAL / YAT) sızıntısız v2 feature
hattı ve |SMF-PTF| ağırlıklı HistGradientBoostingClassifier modeliyle tahmin eder.

Kullanım:
  python -X utf8 v2/predict_tomorrow_v2.py
  python -X utf8 v2/predict_tomorrow_v2.py --target-date 2026-12-02 --retrain
  python -X utf8 v2/predict_tomorrow_v2.py --target-date 2026-09-22 --offline
"""
import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_dataset_v2 import (  # noqa: E402
    CUTOFF_HOUR,
    DIRECTION_MAP,
    build,
    feature_columns,
)
from download_weather_forecast_history import LOCATIONS  # noqa: E402
from src.epias_api import EpiasAPI  # noqa: E402

FEATURES_PATH = ROOT / "data" / "processed" / "features_v2_leakfree.csv"
WEATHER_HIST_PATH = ROOT / "data" / "raw" / "weather_forecast_hist.csv"
CACHE_DIR = ROOT / "data" / "raw" / "live_v2_cache"
MODEL_PATH = ROOT / "models" / "saved_models" / "v2_hgb_spread_weighted.joblib"
REPORTS_DIR = ROOT / "reports"

KGUP_RENAME = {
    "toplam": "kgup_total",
    "dogalgaz": "kgup_natural_gas",
    "ruzgar": "kgup_wind",
    "linyit": "kgup_lignite",
    "tasKomur": "kgup_hard_coal",
    "ithalKomur": "kgup_import_coal",
    "fuelOil": "kgup_fuel_oil",
    "jeotermal": "kgup_geothermal",
    "barajli": "kgup_dammed_hydro",
    "nafta": "kgup_naphtha",
    "biokutle": "kgup_biomass",
    "akarsu": "kgup_river",
    "gunes": "kgup_solar",
    "diger": "kgup_other",
}

GEN_RENAME = {
    "total": "gen_total",
    "naturalGas": "gen_natural_gas",
    "dammedHydro": "gen_dammed_hydro",
    "lignite": "gen_lignite",
    "river": "gen_river",
    "importCoal": "gen_import_coal",
    "wind": "gen_wind",
    "sun": "gen_solar",
    "geothermal": "gen_geothermal",
    "biomass": "gen_biomass",
    "importExport": "gen_import_export",
}

REQUIRED_MASTER_COLS = (
    ["datetime", "ptf", "smf", "load_forecast", "target_direction"]
    + list(KGUP_RENAME.values())
    + list(GEN_RENAME.values())
)


def _to_istanbul_naive(series):
    return (
        pd.to_datetime(series, errors="coerce", utc=True)
        .dt.tz_convert("Europe/Istanbul")
        .dt.tz_localize(None)
    )


def _extract_items(res):
    if isinstance(res, dict) and "items" in res:
        return res["items"]
    if isinstance(res, list):
        items = []
        for entry in res:
            if isinstance(entry, dict) and "items" in entry:
                items.extend(entry["items"])
            elif isinstance(entry, dict) and "date" in entry:
                items.append(entry)
        return items
    return []


def _fetch_chunked(fetch_fn, start_date, end_date, chunk_days=5, last_end_time="23:59:59"):
    items = []
    cur = start_date
    while cur <= end_date:
        nxt = min(cur + timedelta(days=chunk_days - 1), end_date)
        s_str = f"{cur:%Y-%m-%d}T00:00:00+03:00"
        end_t = last_end_time if nxt == end_date else "23:59:59"
        e_str = f"{nxt:%Y-%m-%d}T{end_t}+03:00"
        res = fetch_fn(s_str, e_str)
        items.extend(_extract_items(res))
        cur = nxt + timedelta(days=1)
        if cur <= end_date:
            time.sleep(0.25)
    return items


def _items_to_df(items, rename_map, extra_cols=None):
    if not items:
        cols = ["datetime"] + list(rename_map.values()) + (extra_cols or [])
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(items)
    df["datetime"] = _to_istanbul_naive(df["date"])
    df = df.rename(columns=rename_map)
    keep = ["datetime"] + [c for c in rename_map.values() if c in df.columns]
    if extra_cols:
        keep.extend([c for c in extra_cols if c in df.columns])
    df = df[keep].dropna(subset=["datetime"]).drop_duplicates("datetime", keep="last")
    return df


def _fetch_weather_forecast(start_date, end_date):
    if WEATHER_HIST_PATH.exists():
        hist = pd.read_csv(WEATHER_HIST_PATH, parse_dates=["datetime"])
        mask = (hist["datetime"].dt.date >= start_date) & (hist["datetime"].dt.date <= end_date)
        sub = hist.loc[mask].copy()
        target_mask = sub["datetime"].dt.date == end_date
        if target_mask.sum() == 24 and not sub.loc[target_mask].drop(columns=["datetime"]).isna().any().any():
            print(f"[Hava] Diskteki weather_forecast_hist.csv kullanıldı ({end_date}: 24/24 saat).")
            return sub

    print("[Hava] Open-Meteo /v1/forecast üzerinden tahmin çekiliyor...")
    merged = None
    for name, (lat, lon) in LOCATIONS.items():
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,wind_speed_100m,shortwave_radiation",
                "start_date": start_date.strftime("%Y-%m-%d"),
                "end_date": end_date.strftime("%Y-%m-%d"),
                "timezone": "Europe/Istanbul",
                "wind_speed_unit": "ms",
            },
            timeout=60,
        )
        r.raise_for_status()
        h = r.json()["hourly"]
        city_df = pd.DataFrame(
            {
                "datetime": pd.to_datetime(h["time"]),
                f"temp_{name}": h["temperature_2m"],
                f"wind100_{name}": h["wind_speed_100m"],
                f"ghi_{name}": h["shortwave_radiation"],
            }
        )
        merged = city_df if merged is None else merged.merge(city_df, on="datetime", how="outer")
        time.sleep(0.2)

    merged = merged.sort_values("datetime").drop_duplicates("datetime", keep="last").reset_index(drop=True)
    merged["temp_tr_weighted"] = (
        0.5 * merged["temp_istanbul"] + 0.3 * merged["temp_ankara"] + 0.2 * merged["temp_izmir"]
    )
    merged["wind100_res_avg"] = 0.6 * merged["wind100_canakkale"] + 0.4 * merged["wind100_izmir"]
    merged["hdd"] = np.maximum(0, 18 - merged["temp_tr_weighted"])
    merged["cdd"] = np.maximum(0, merged["temp_tr_weighted"] - 24)
    return merged


def fetch_live_window(target_date, cutoff_hour=CUTOFF_HOUR, use_cache=True):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    master_cache = CACHE_DIR / f"window_{target_date:%Y-%m-%d}_master.csv"
    weather_cache = CACHE_DIR / f"window_{target_date:%Y-%m-%d}_weather.csv"

    if use_cache and master_cache.exists() and weather_cache.exists():
        print(f"[Önbellek] Diskteki canlı pencere kullanıldı: {master_cache.name}")
        return pd.read_csv(master_cache, parse_dates=["datetime"]), weather_cache

    forecast_date = target_date - timedelta(days=1)
    window_start = forecast_date - timedelta(days=9)  # D-9..D+1 (11 gün = 264 saat, 7g lag + 168h rolling için yeterli)
    real_cutoff_dt = datetime(forecast_date.year, forecast_date.month, forecast_date.day, cutoff_hour, 0)

    now = datetime.now()
    if target_date > now.date() and now.hour < 14:
        print(
            f"[UYARI] Sistem saati {now:%H:%M}. EPİAŞ yarının ({target_date}) PTF/KGÜP verisini "
            "14:00-16:00 arası yayınlar; erken saatte API 400 veya eksik saat dönebilir."
        )

    print(f"[EPİAŞ] Pencere çekiliyor: {window_start} -> {target_date} (gerçekleşme cutoff: {real_cutoff_dt:%Y-%m-%d %H:%M})")
    api = EpiasAPI()

    plan_end_time = f"{now.hour:02d}:00:00" if (target_date == now.date() and now.hour < 14) else "23:59:59"
    plan_s = f"{window_start:%Y-%m-%d}T00:00:00+03:00"
    plan_e = f"{target_date:%Y-%m-%d}T{plan_end_time}+03:00"
    real_s = plan_s
    real_e = f"{real_cutoff_dt:%Y-%m-%dT%H:00:00+03:00}"

    ptf_df = _items_to_df(_extract_items(api.get_ptf(plan_s, plan_e)), {"price": "ptf"})
    kgup_df = _items_to_df(
        _fetch_chunked(api.get_kgup, window_start, target_date, last_end_time=plan_end_time),
        KGUP_RENAME,
    )
    load_df = _items_to_df(
        _fetch_chunked(api.get_load_forecast, window_start, target_date, last_end_time=plan_end_time),
        {"lep": "load_forecast"},
    )

    smf_df = _items_to_df(_extract_items(api.get_smf(real_s, real_e)), {"systemMarginalPrice": "smf"})
    sys_df = _items_to_df(
        _extract_items(api.get_system_direction(real_s, real_e)),
        {"systemDirection": "system_direction"},
    )
    if not sys_df.empty:
        sys_df["target_direction"] = sys_df["system_direction"].map(DIRECTION_MAP)
        sys_df = sys_df[["datetime", "target_direction"]]
    else:
        sys_df = pd.DataFrame(columns=["datetime", "target_direction"])

    gen_df = _items_to_df(
        _fetch_chunked(api.get_realtime_generation, window_start, forecast_date),
        GEN_RENAME,
    )

    # Sızıntı koruması: gerçekleşen serileri kesin olarak cutoff_hour ile sınırla
    for real_df in (smf_df, sys_df, gen_df):
        if not real_df.empty:
            real_df.drop(real_df[real_df["datetime"] > real_cutoff_dt].index, inplace=True)

    grid = pd.DataFrame({"datetime": pd.date_range(window_start, f"{target_date} 23:00:00", freq="h")})
    master = grid
    for part in (ptf_df, smf_df, kgup_df, gen_df, load_df, sys_df):
        master = master.merge(part, on="datetime", how="left")

    for col in REQUIRED_MASTER_COLS:
        if col not in master.columns:
            master[col] = np.nan

    weather_df = _fetch_weather_forecast(window_start, target_date)

    master.to_csv(master_cache, index=False, encoding="utf-8-sig")
    weather_df.to_csv(weather_cache, index=False, encoding="utf-8-sig")
    return master, weather_cache


def _train_hgb(train_df, feats):
    clf = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.04,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=42,
    )
    weights = np.clip(np.abs(train_df["eval_spread"].values), 1, None)
    clf.fit(train_df[feats], train_df["y"].astype(int), sample_weight=weights)
    return clf


def get_or_train_model(feats_df, forecast_date, feats, force_retrain=False):
    eligible = feats_df[feats_df["y"].notna() & (feats_df["target_datetime"] < pd.Timestamp(forecast_date))].copy()
    if eligible.empty:
        raise ValueError(f"{forecast_date} öncesi eğitilecek hedefli satır bulunamadı.")

    latest_hist = pd.Timestamp(feats_df.loc[feats_df["y"].notna(), "target_datetime"].max()).normalize()
    is_historical_eval = pd.Timestamp(forecast_date) <= latest_hist

    if is_historical_eval:
        print(f"[Model] Geçmiş tarih testi ({forecast_date}) için sızıntısız bellek içi eğitim ({len(eligible):,} satır)...")
        return _train_hgb(eligible, feats)

    if MODEL_PATH.exists() and not force_retrain:
        bundle = joblib.load(MODEL_PATH)
        age_days = (datetime.now() - datetime.fromisoformat(bundle["trained_at"])).days
        trained_before = pd.Timestamp(bundle["train_max_date"]) < pd.Timestamp(forecast_date)
        same_feats = bundle["feature_cols"] == feats
        if age_days <= 30 and trained_before and same_feats:
            print(
                f"[Model] Kayıtlı v2 modeli yüklendi: {MODEL_PATH.name} "
                f"(eğitim sonu: {bundle['train_max_date']}, yaş: {age_days} gün)"
            )
            return bundle["model"]

    print(f"[Model] v2 HGB |spread|-ağırlıklı model eğitiliyor ({len(eligible):,} satır)...")
    model = _train_hgb(eligible, feats)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_cols": feats,
            "train_max_date": str(eligible["target_datetime"].max()),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "n_train": len(eligible),
        },
        MODEL_PATH,
    )
    print(f"[Model] Kaydedildi: {MODEL_PATH}")
    return model


def format_and_save_report(day_df, probs, target_date):
    preds = (probs >= 0.5).astype(int)
    has_official = "eval_direction_official" in day_df.columns and day_df["eval_direction_official"].isin(["YAL", "YAT"]).any()

    rows = []
    for i, row in day_df.reset_index(drop=True).iterrows():
        pred_label = "YAL" if preds[i] == 1 else "YAT"
        ptf = row.get("d1_ptf", np.nan)
        kgup = row.get("d1_kgup_total", np.nan)
        load = row.get("d1_load_forecast", np.nan)
        gap = row.get("d1_gap", np.nan)

        item = {
            "Saat": pd.Timestamp(row["target_datetime"]).strftime("%H:00"),
            "D+1 PTF (TL)": f"{ptf:,.1f}" if pd.notna(ptf) else "-",
            "KGÜP (MWh)": f"{kgup:,.0f}" if pd.notna(kgup) else "-",
            "Yük (MWh)": f"{load:,.0f}" if pd.notna(load) else "-",
            "Arz-Talep Farkı": f"{gap:+,.0f}" if pd.notna(gap) else "-",
            "Tahmin Yönü": pred_label,
        }
        if has_official:
            real = row.get("eval_direction_official", np.nan)
            if pd.notna(real) and str(real) in ("YAL", "YAT"):
                item["Gerçekleşen"] = str(real)
                item["Doğruluk"] = "DOĞRU" if pred_label == str(real) else "YANLIŞ"
            elif pd.notna(real) and str(real) == "DENGE":
                item["Gerçekleşen"] = "DENGE"
                item["Doğruluk"] = "DENGE"
            else:
                item["Gerçekleşen"] = "-"
                item["Doğruluk"] = "-"
        rows.append(item)

    res_df = pd.DataFrame(rows)
    n_yal = int((preds == 1).sum())
    n_yat = int((preds == 0).sum())

    print("\n" + "=" * 95)
    print(f"YAL-YAT v2 | 17:00 GÜN ÖNCESİ SİSTEM YÖNÜ TAHMİNİ — HEDEF GÜN: {target_date:%Y-%m-%d}")
    print("Model: HistGradientBoosting (|spread|-ağırlıklı, sızıntısız v2, 117 feature)")
    print("=" * 95)
    print(res_df.to_string(index=False))
    print("-" * 95)
    print(f"Özet ({len(res_df)} saat): {n_yal} saat YAL | {n_yat} saat YAT")

    if has_official:
        ev = res_df[res_df["Doğruluk"].isin(["DOĞRU", "YANLIŞ"])]
        if len(ev):
            acc = (ev["Doğruluk"] == "DOĞRU").mean() * 100
            spreads = day_df.loc[day_df["eval_direction_official"].isin(["YAL", "YAT"]), "eval_spread"].values
            hits = (ev["Doğruluk"] == "DOĞRU").values
            sw = (np.abs(spreads) * hits).sum() / max(1e-9, np.abs(spreads).sum()) * 100
            print(f"Doğrulama ({len(ev)} yönlü saat): Acc = %{acc:.1f} | SpreadW-Acc = %{sw:.1f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = REPORTS_DIR / f"v2_forecast_{target_date:%Y-%m-%d}.csv"
    res_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Kaydedildi: {out_csv}")
    print("=" * 95)
    return res_df


def run(target_date_str=None, offline=False, retrain=False, no_cache=False, cutoff_hour=CUTOFF_HOUR):
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Eğitim feature dosyası yok: {FEATURES_PATH}. Önce v2/build_dataset_v2.py çalıştırın.")

    hist_df = pd.read_csv(FEATURES_PATH, parse_dates=["target_datetime", "forecast_date", "information_cutoff"])
    feats = feature_columns(hist_df)

    if target_date_str:
        target_date = pd.to_datetime(target_date_str).date()
    else:
        target_date = (datetime.now() + timedelta(days=1)).date()
    forecast_date = target_date - timedelta(days=1)

    model = get_or_train_model(hist_df, forecast_date, feats, force_retrain=retrain)

    if offline:
        day_df = hist_df[hist_df["target_datetime"].dt.date == target_date].sort_values("target_datetime").copy()
        if day_df.empty:
            raise ValueError(f"--offline modunda {target_date} tarihi {FEATURES_PATH.name} içinde bulunamadı.")
    else:
        live_master, live_weather = fetch_live_window(target_date, cutoff_hour=cutoff_hour, use_cache=not no_cache)
        built = build(live_master, weather_fc_path=live_weather, cutoff_hour=cutoff_hour)
        day_df = built[built["target_datetime"].dt.date == target_date].sort_values("target_datetime").copy()
        if day_df.empty:
            raise ValueError(f"Canlı pencere kuruldu ancak {target_date} için hedef satır üretilemedi.")
        missing_cols = [c for c in feats if c not in day_df.columns]
        for c in missing_cols:
            day_df[c] = np.nan

    probs = model.predict_proba(day_df[feats])[:, 1]
    return format_and_save_report(day_df, probs, target_date)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="YAL-YAT v2 Canlı 17:00 Gün Öncesi Tahmin Motoru")
    ap.add_argument("--target-date", type=str, default=None, help="Hedef gün YYYY-MM-DD (varsayılan: yarın)")
    ap.add_argument("--offline", action="store_true", help="Ağ çağrısı olmadan features_v2_leakfree.csv üzerinden tahmin et")
    ap.add_argument("--retrain", action="store_true", help="Modeli yeniden eğit ve kaydet")
    ap.add_argument("--no-cache", action="store_true", help="Diskteki canlı pencere önbelleğini yoksay")
    ap.add_argument("--cutoff-hour", type=int, default=CUTOFF_HOUR, help="D günü gerçekleşme kesim saati (varsayılan 13)")
    args = ap.parse_args()
    run(
        target_date_str=args.target_date,
        offline=args.offline,
        retrain=args.retrain,
        no_cache=args.no_cache,
        cutoff_hour=args.cutoff_hour,
    )
