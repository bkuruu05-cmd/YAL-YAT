import requests
import pandas as pd
import numpy as np
from pathlib import Path
import time

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = RAW_DIR / "weather_raw.csv"

START_DATE = "2024-01-01"
END_DATE = "2026-09-08"

# 4 Kritik İstasyon: İstanbul (Tüketim), Ankara (İç Karasal), İzmir (Ege Tüketim/Rüzgar), Çanakkale (Rüzgar Başkenti)
LOCATIONS = {
    "istanbul": {"latitude": 41.01, "longitude": 28.98},
    "ankara": {"latitude": 39.93, "longitude": 32.86},
    "izmir": {"latitude": 38.42, "longitude": 27.13},
    "canakkale": {"latitude": 40.15, "longitude": 26.41},
}

API_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_location_weather(name, coords):
    print(f"[{name.upper()}] İndiriliyor (lat={coords['latitude']}, lon={coords['longitude']})...")
    params = {
        "latitude": coords["latitude"],
        "longitude": coords["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ["temperature_2m", "wind_speed_100m", "direct_normal_irradiance"],
        "timezone": "Europe/Istanbul",
    }
    
    response = requests.get(API_URL, params=params, timeout=60)
    response.raise_for_status()
    data = response.json()
    
    hourly = data.get("hourly", {})
    df = pd.DataFrame({
        "datetime": pd.to_datetime(hourly["time"]),
        f"temp_{name}": hourly.get("temperature_2m"),
        f"wind_{name}_100m": hourly.get("wind_speed_100m"),
        f"solar_{name}": hourly.get("direct_normal_irradiance"),
    })
    print(f"  -> {len(df):,} saat başarıyla çekildi.")
    return df


def main():
    print("=" * 80)
    print("OPEN-METEO HAVA DURUMU VERİ TOPLAMA (2024-01-01 - 2026-09-08)")
    print("=" * 80)
    
    merged_df = None
    for name, coords in LOCATIONS.items():
        df_loc = fetch_location_weather(name, coords)
        if merged_df is None:
            merged_df = df_loc
        else:
            merged_df = merged_df.merge(df_loc, on="datetime", how="outer")
        time.sleep(1) # API rate limit nezaketi
        
    merged_df = merged_df.sort_values("datetime").reset_index(drop=True)
    
    # Türetilmiş / Ağırlıklı Özellikler
    print("\nMühendislik özellikleri hesaplanıyor...")
    # Tüketim ağırlıklı Türkiye ortalama sıcaklık: %50 İst + %30 Ank + %20 İzm
    merged_df["temp_turkey_weighted"] = (
        0.50 * merged_df["temp_istanbul"] +
        0.30 * merged_df["temp_ankara"] +
        0.20 * merged_df["temp_izmir"]
    )
    
    # Rüzgar üretim havzası ağırlıklı ortalama 100m rüzgar hızı: %60 Çanakkale + %40 İzmir
    merged_df["wind_res_avg_100m"] = (
        0.60 * merged_df["wind_canakkale_100m"] +
        0.40 * merged_df["wind_izmir_100m"]
    )
    
    # Isıtma ve Soğutma Derece Saatleri (HDD / CDD)
    merged_df["heating_degree"] = np.maximum(0, 18.0 - merged_df["temp_turkey_weighted"])
    merged_df["cooling_degree"] = np.maximum(0, merged_df["temp_turkey_weighted"] - 24.0)
    
    # Kaydet
    merged_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n✓ Hava durumu verisi kaydedildi: {OUTPUT_FILE}")
    print(f"  Toplam satır: {len(merged_df):,}")
    print(f"  Kolonlar: {merged_df.columns.tolist()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
