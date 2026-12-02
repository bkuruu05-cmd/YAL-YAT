import sys
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference.predict_tomorrow import predict_for_date, train_and_save_model
import argparse
import subprocess

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="17:00 Gün Öncesi YAL/YAT Canlı Tahmin Motoru")
    parser.add_argument("--date", type=str, default=None, help="Tahmin edilecek hedef tarih (YYYY-MM-DD)")
    parser.add_argument("--threshold", type=float, default=0.55, help="Karar eşiği (varsayılan 0.55)")
    parser.add_argument("--sync", action="store_true", help="EPİAŞ ve Open-Meteo'dan en güncel canlı veriyi çek ve güncelle")
    parser.add_argument("--retrain", action="store_true", help="Modeli sıfırdan yeniden eğitip kaydet")
    args = parser.parse_args()
    
    if args.sync:
        sync_script = ROOT_DIR / "src" / "data" / "sync_live_market.py"
        print("[SENKRONİZASYON] EPİAŞ ve Open-Meteo güncel verileri senkronize ediliyor...")
        subprocess.run([sys.executable, str(sync_script)], check=True)

    if args.retrain:
        train_and_save_model()
        
    predict_for_date(args.date, args.threshold)
