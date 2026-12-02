"""
Geçmiş HAVA TAHMİNLERİNİ indirir (arşiv/gerçekleşen değil) — Open-Meteo Previous Runs API.

Neden: Eski download_weather.py arşiv (gerçekleşen) hava kullanıyordu; model eğitimde ertesi günün
havasını kusursuz biliyordu, canlıda ise tahmin görüyordu (eğitim/canlı uyumsuzluğu + sızıntı).

Karar anı D 17:00. "_previous_dayN" = geçerlilik zamanından N*24 saat önce yapılmış tahmin.
  D+1 saat h için previous_day1 tahmini ~ D günü h saatinde başlatılan koşudan gelir; model
  yayın gecikmesi (~6 saat) ile 17:00'de elde olması için h <= 10 olmalı.
  -> h <= 10 : previous_day1,  h >= 11 : previous_day2   (muhafazakâr; hiçbir zaman 17:00 sonrası bilgi yok)

Çıktı: data/raw/weather_forecast_hist.csv  (build_dataset_v2.py otomatik olarak bunu ekler)
Not: Bu script bu oturumda ağ erişimi olmadığı için ÇALIŞTIRILIP TEST EDİLMEDİ — ilk çalıştırmada
     çıktının ilk satırlarını kontrol et.
Kullanım: python -X utf8 v2/download_weather_forecast_history.py --start 2024-01-01 --end 2026-11-28
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://previous-runs-api.open-meteo.com/v1/forecast"
LOCATIONS = {
    "istanbul": (41.01, 28.98),
    "ankara": (39.93, 32.86),
    "izmir": (38.42, 27.13),
    "canakkale": (40.15, 26.41),
}
BASE_VARS = ["temperature_2m", "wind_speed_100m", "shortwave_radiation"]
SHORT = {"temperature_2m": "temp", "wind_speed_100m": "wind100", "shortwave_radiation": "ghi"}
DAY1_MAX_HOUR = 10


def fetch(name, lat, lon, start, end):
    hourly = [f"{v}_previous_day{d}" for v in BASE_VARS for d in (1, 2)]
    r = requests.get(API, params={"latitude": lat, "longitude": lon, "hourly": ",".join(hourly),
                                  "start_date": start, "end_date": end, "timezone": "Europe/Istanbul",
                                  "wind_speed_unit": "ms"}, timeout=120)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h).rename(columns={"time": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    hr = df["datetime"].dt.hour
    out = pd.DataFrame({"datetime": df["datetime"]})
    for v in BASE_VARS:
        out[f"{SHORT[v]}_{name}"] = np.where(hr <= DAY1_MAX_HOUR, df[f"{v}_previous_day1"], df[f"{v}_previous_day2"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    ap.add_argument("--out", default="data/raw/weather_forecast_hist.csv")
    a = ap.parse_args()
    merged = None
    for name, (lat, lon) in LOCATIONS.items():
        parts = []
        for s, e in [(p.strftime("%Y-%m-%d"), min(p + pd.DateOffset(months=6) - pd.Timedelta(days=1),
                                                   pd.Timestamp(a.end)).strftime("%Y-%m-%d"))
                     for p in pd.date_range(a.start, a.end, freq="6MS")]:
            print(f"[{name}] {s} -> {e}")
            parts.append(fetch(name, lat, lon, s, e))
            time.sleep(1)
        loc = pd.concat(parts).drop_duplicates("datetime")
        merged = loc if merged is None else merged.merge(loc, on="datetime", how="outer")
    m = merged.sort_values("datetime")
    m["temp_tr_weighted"] = 0.5 * m["temp_istanbul"] + 0.3 * m["temp_ankara"] + 0.2 * m["temp_izmir"]
    m["wind100_res_avg"] = 0.6 * m["wind100_canakkale"] + 0.4 * m["wind100_izmir"]
    m["hdd"] = np.maximum(0, 18 - m["temp_tr_weighted"])
    m["cdd"] = np.maximum(0, m["temp_tr_weighted"] - 24)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"Kaydedildi: {a.out}  satır={len(m):,}  eksik oranı={m.isna().mean().mean():.3%}")
    print(m.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
