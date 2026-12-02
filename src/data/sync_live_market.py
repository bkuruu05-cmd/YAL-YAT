import sys
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import time
import requests
import subprocess
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.epias_api import EpiasAPI


def fetch_chunked(fetch_func, start_date, end_date, chunk_days=5):
    items = []
    curr = start_date
    while curr <= end_date:
        nxt = min(curr + timedelta(days=chunk_days), end_date)
        s_str = curr.strftime("%Y-%m-%dT00:00:00+03:00")
        e_str = nxt.strftime("%Y-%m-%dT23:59:59+03:00")
        try:
            res = fetch_func(s_str, e_str)
            if isinstance(res, dict) and "items" in res:
                items.extend(res["items"])
        except Exception as e:
            print(f"    [!] Chunk uyarısı ({s_str} - {e_str}): {e}")
        curr = nxt + timedelta(days=1)
        time.sleep(0.3)
    return items


def sync_live_data():
    print("=" * 80)
    print("CANLI PİYASA VERİ SENKRONİZASYONU (EPİAŞ & OPEN-METEO)")
    print("=" * 80)

    raw_dir = ROOT_DIR / "data" / "raw"
    api = EpiasAPI()

    now = datetime.now()
    today = now.date()
    yesterday = today - timedelta(days=1)
    tomorrow = today + timedelta(days=1)

    history_start = today - timedelta(days=14)
    start_date_str = history_start.strftime("%Y-%m-%dT00:00:00+03:00")

    # EPİAŞ Saat 14:00 Kuralı:
    # Saat 14:00'den önce yarının (D+1) PTF'si ve planları sorgulanamaz (HTTP 400 verir).
    if now.hour >= 14:
        ptf_end_str = tomorrow.strftime("%Y-%m-%dT23:59:59+03:00")
        plan_end = tomorrow
        weather_days = 3
    else:
        # Saat 14 öncesinde bugünün saatine kadar sorgulamak bugünün 24 saatini eksiksiz getirir
        ptf_end_str = now.strftime("%Y-%m-%dT%H:00:00+03:00")
        plan_end = today
        weather_days = 2

    # SMF ve Yön için kesin geçmiş zaman sınırı (Bugün 13:00 veya mevcut saat)
    cutoff_time = min(now, datetime(today.year, today.month, today.day, 13, 0))
    smf_end_str = cutoff_time.strftime("%Y-%m-%dT%H:00:00+03:00")
    yesterday_end_str = yesterday.strftime("%Y-%m-%dT23:59:59+03:00")

    print(f"Sistem Saati: {now.strftime('%Y-%m-%d %H:%M')}")
    print(f"PTF Bitiş   : {ptf_end_str}")
    print(f"SMF Bitiş   : {smf_end_str}")

    # 1. PTF
    print("\n[1/7] PTF Güncelleniyor...")
    with open(raw_dir / "ptf_raw.json", "r", encoding="utf-8") as f:
        ptf_raw = json.load(f)
    existing_ptf_dates = {item["date"] for item in ptf_raw if "date" in item}
    new_ptf = api.get_ptf(start_date_str, ptf_end_str).get("items", [])
    added_ptf = 0
    for item in new_ptf:
        if item["date"] not in existing_ptf_dates:
            ptf_raw.append(item)
            existing_ptf_dates.add(item["date"])
            added_ptf += 1
    with open(raw_dir / "ptf_raw.json", "w", encoding="utf-8") as f:
        json.dump(ptf_raw, f, ensure_ascii=False)
    print(f"  ✓ {added_ptf} yeni PTF saati eklendi (Toplam: {len(ptf_raw)}).")

    # 2. SMF
    print("\n[2/7] SMF Güncelleniyor...")
    with open(raw_dir / "smf_raw.json", "r", encoding="utf-8") as f:
        smf_raw = json.load(f)
    existing_smf_dates = {item["date"] for item in smf_raw if "date" in item}
    new_smf = api.get_smf(start_date_str, smf_end_str).get("items", [])
    added_smf = 0
    for item in new_smf:
        if item["date"] not in existing_smf_dates:
            smf_raw.append(item)
            existing_smf_dates.add(item["date"])
            added_smf += 1
    with open(raw_dir / "smf_raw.json", "w", encoding="utf-8") as f:
        json.dump(smf_raw, f, ensure_ascii=False)
    print(f"  ✓ {added_smf} yeni SMF saati eklendi (Toplam: {len(smf_raw)}).")

    # 3. Sistem Yönü
    print("\n[3/7] Sistem Yönü Güncelleniyor...")
    with open(raw_dir / "system_direction_raw.json", "r", encoding="utf-8") as f:
        sys_raw = json.load(f)
    existing_sys_dates = set()
    for block in sys_raw:
        if isinstance(block, dict) and "items" in block:
            for it in block["items"]:
                existing_sys_dates.add(it.get("date"))
    new_sys_res = api.get_system_direction(start_date_str, smf_end_str)
    new_items = [it for it in new_sys_res.get("items", []) if it.get("date") not in existing_sys_dates]
    if new_items:
        sys_raw.append({"items": new_items, "page": None})
        with open(raw_dir / "system_direction_raw.json", "w", encoding="utf-8") as f:
            json.dump(sys_raw, f, ensure_ascii=False)
        print(f"  ✓ {len(new_items)} yeni sistem yönü kaydı eklendi.")
    else:
        print("  ✓ Sistem yönü güncel.")

    # 4. KGÜP
    print("\n[4/7] KGÜP Güncelleniyor...")
    with open(raw_dir / "kgup_raw.json", "r", encoding="utf-8") as f:
        kgup_raw = json.load(f)
    existing_kgup_dates = {item["date"] for item in kgup_raw if "date" in item}
    new_kgup_items = fetch_chunked(api.get_kgup, history_start, plan_end, chunk_days=5)
    added_kgup = 0
    for item in new_kgup_items:
        if item["date"] not in existing_kgup_dates:
            kgup_raw.append(item)
            existing_kgup_dates.add(item["date"])
            added_kgup += 1
    with open(raw_dir / "kgup_raw.json", "w", encoding="utf-8") as f:
        json.dump(kgup_raw, f, ensure_ascii=False)
    print(f"  ✓ {added_kgup} yeni KGÜP saati eklendi (Toplam: {len(kgup_raw)}).")

    # 5. Yük Tahmini
    print("\n[5/7] Yük Tahmini Güncelleniyor...")
    with open(raw_dir / "load_forecast_raw.json", "r", encoding="utf-8") as f:
        load_raw = json.load(f)
    existing_load_dates = {item["date"] for item in load_raw if "date" in item}
    new_load_items = fetch_chunked(api.get_load_forecast, history_start, plan_end, chunk_days=5)
    added_load = 0
    for item in new_load_items:
        if item["date"] not in existing_load_dates:
            load_raw.append(item)
            existing_load_dates.add(item["date"])
            added_load += 1
    with open(raw_dir / "load_forecast_raw.json", "w", encoding="utf-8") as f:
        json.dump(load_raw, f, ensure_ascii=False)
    print(f"  ✓ {added_load} yeni Yük Tahmin saati eklendi (Toplam: {len(load_raw)}).")

    # 6. Gerçekleşen Üretim
    print("\n[6/7] Gerçekleşen Üretim Güncelleniyor...")
    with open(raw_dir / "generation_raw.json", "r", encoding="utf-8") as f:
        gen_raw = json.load(f)
    existing_gen_dates = {item["date"] for item in gen_raw if "date" in item}
    new_gen_items = fetch_chunked(api.get_realtime_generation, history_start, yesterday, chunk_days=5)
    added_gen = 0
    for item in new_gen_items:
        if item["date"] not in existing_gen_dates:
            gen_raw.append(item)
            existing_gen_dates.add(item["date"])
            added_gen += 1
    with open(raw_dir / "generation_raw.json", "w", encoding="utf-8") as f:
        json.dump(gen_raw, f, ensure_ascii=False)
    print(f"  ✓ {added_gen} yeni Gerçekleşen Üretim saati eklendi (Toplam: {len(gen_raw)}).")

    # 7. Hava Durumu (Open-Meteo)
    print("\n[7/7] Open-Meteo Hava Durumu Güncelleniyor...")
    w_path = raw_dir / "weather_raw.csv"
    df_w_old = pd.read_csv(w_path)
    df_w_old["datetime"] = pd.to_datetime(df_w_old["datetime"])

    locations = {
        "istanbul": {"latitude": 41.01, "longitude": 28.98},
        "ankara": {"latitude": 39.93, "longitude": 32.86},
        "izmir": {"latitude": 38.42, "longitude": 27.13},
        "canakkale": {"latitude": 40.15, "longitude": 26.41},
    }
    w_merged = None
    for city, coords in locations.items():
        res = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": coords["latitude"],
            "longitude": coords["longitude"],
            "hourly": ["temperature_2m", "wind_speed_100m", "direct_normal_irradiance"],
            "timezone": "Europe/Istanbul",
            "past_days": 14,
            "forecast_days": weather_days
        }, timeout=30)
        res_data = res.json().get("hourly", {})
        df_c = pd.DataFrame({
            "datetime": pd.to_datetime(res_data["time"]),
            f"temp_{city}": res_data.get("temperature_2m"),
            f"wind_{city}_100m": res_data.get("wind_speed_100m"),
            f"solar_{city}": res_data.get("direct_normal_irradiance"),
        })
        if w_merged is None:
            w_merged = df_c
        else:
            w_merged = w_merged.merge(df_c, on="datetime", how="outer")
        time.sleep(0.3)

    w_merged["temp_turkey_weighted"] = (
        0.50 * w_merged["temp_istanbul"] +
        0.30 * w_merged["temp_ankara"] +
        0.20 * w_merged["temp_izmir"]
    )
    w_merged["wind_res_avg_100m"] = (
        0.60 * w_merged["wind_canakkale_100m"] +
        0.40 * w_merged["wind_izmir_100m"]
    )
    w_merged["heating_degree"] = np.maximum(0, 18.0 - w_merged["temp_turkey_weighted"])
    w_merged["cooling_degree"] = np.maximum(0, w_merged["temp_turkey_weighted"] - 24.0)

    df_w_combined = pd.concat([df_w_old, w_merged], ignore_index=True)
    df_w_combined = df_w_combined.drop_duplicates(subset=["datetime"], keep="last").sort_values("datetime").reset_index(drop=True)
    df_w_combined.to_csv(w_path, index=False, encoding="utf-8-sig")
    print(f"  ✓ Hava durumu güncellendi (Yeni son saat: {df_w_combined['datetime'].max()}).")

    # Pipeline Otomasyonu
    print("\n" + "=" * 80)
    print("ÖZELLİK MÜHENDİSLİĞİ BORU HATTI ÇALIŞTIRILIYOR...")
    print("=" * 80)

    steps = [
        "src/pipeline/process_system_direction.py",
        "src/pipeline/create_master_dataset.py",
        "src/pipeline/build_day_ahead_dataset.py",
        "src/pipeline/build_features_1700.py",
        "src/pipeline/add_lagged_market_features.py"
    ]
    for step in steps:
        print(f"\n--> {step} çalıştırılıyor...")
        subprocess.run([sys.executable, str(ROOT_DIR / step)], check=True)

    print("\n" + "=" * 80)
    print("✓ TÜM VERİLER VE ÖZELLİK VEKTÖRLERİ GÜNCELLENDİ!")
    print("=" * 80)


if __name__ == "__main__":
    sync_live_data()
