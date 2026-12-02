import sys
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Workspace kök dizinini sys.path'e ekle
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import argparse
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.models.data_loader import load_data, METADATA_COLS
from src.models.baselines import get_models
from sklearn.impute import SimpleImputer

MODEL_DIR = Path("models/saved_models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = MODEL_DIR / "production_xgboost.joblib"
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def train_and_save_model():
    """
    Tüm geçmiş veriyi (2024-2026) kullanarak üretim (production) modelini eğitir ve kaydeder.
    """
    print("\n[EĞİTİM] Üretim modeli (Production XGBoost) tüm geçmiş veriyle eğitiliyor...")
    df, feature_cols = load_data(filter_denge=True)
    
    X = df[feature_cols].copy()
    y = df["target_binary"].values
    
    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols, index=X.index)
    
    pos_weight = np.sum(y == 0) / max(1, np.sum(y == 1))
    models = get_models(pos_weight=pos_weight)
    model = models["XGBoost"]
    model.fit(X_imp, y)
    
    payload = {
        "model": model,
        "imputer": imputer,
        "feature_cols": feature_cols,
        "train_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    joblib.dump(payload, MODEL_FILE)
    print(f"✓ Üretim modeli kaydedildi: {MODEL_FILE}")
    return payload


def get_production_model():
    if not MODEL_FILE.exists():
        return train_and_save_model()
    return joblib.load(MODEL_FILE)


def predict_for_date(target_date_str=None, threshold=0.55):
    """
    Belirli bir hedef günün (24 saatinin) YAL/YAT tahminlerini saat saat üretir.
    target_date_str: 'YYYY-MM-DD' formatında (varsayılan: veri setindeki son hedef gün)
    """
    artifacts = get_production_model()
    model = artifacts["model"]
    imputer = artifacts["imputer"]
    feature_cols = artifacts["feature_cols"]
    
    # Mevcut feature tablosundan hedef günü çek
    raw_features_df = pd.read_csv("data/processed/features_1700_v2.csv")
    raw_features_df["target_datetime"] = pd.to_datetime(raw_features_df["target_datetime"])
    
    if target_date_str is None:
        target_date = raw_features_df["target_datetime"].dt.date.max()
        target_date_str = str(target_date)
    else:
        target_date = pd.to_datetime(target_date_str).date()
        
    day_df = raw_features_df[raw_features_df["target_datetime"].dt.date == target_date].copy()
    
    if len(day_df) == 0:
        print(f"HATA: {target_date_str} tarihine ait veri bulunamadı.")
        return None
        
    day_df = day_df.sort_values("target_datetime").reset_index(drop=True)
    
    # Girdi matrisini hazırla
    from src.models.data_loader import encode_categorical_features
    day_df_encoded = encode_categorical_features(day_df)
    
    X = day_df_encoded[feature_cols].copy()
    X_imp = pd.DataFrame(imputer.transform(X), columns=feature_cols)
    
    # Tahmin üret
    probs = model.predict_proba(X_imp)[:, 1]
    preds = (probs >= threshold).astype(int)
    
    # Sonuç Tablosu
    results = []
    for i in range(len(day_df)):
        dt = day_df.loc[i, "target_datetime"]
        hour_str = dt.strftime("%H:00")
        prob_yal = probs[i]
        direction = "YAL (AÇIK)" if preds[i] == 1 else "YAT (FAZLA)"
        
        # Karar sinyali ve güven düzeyi
        if prob_yal >= 0.70:
            signal = "🔴 GÜÇLÜ YAL (Yüksek Açık Riski)"
        elif prob_yal >= threshold:
            signal = "🔼 YAL (Açık Eğilimli)"
        elif prob_yal >= 0.45:
            signal = "⚖️ NÖTR (Denge Yakın)"
        elif prob_yal >= 0.30:
            signal = "🔽 YAT (Fazla Enerji Eğilimi)"
        else:
            signal = "🟢 GÜÇLÜ YAT (Yüksek Fazlalık)"
            
        ptf = day_df.loc[i, "d1_ptf"] if "d1_ptf" in day_df.columns else np.nan
        kgup = day_df.loc[i, "d1_kgup_total"] if "d1_kgup_total" in day_df.columns else np.nan
        load = day_df.loc[i, "d1_load_forecast"] if "d1_load_forecast" in day_df.columns else np.nan
        gap = day_df.loc[i, "d1_supply_demand_gap"] if "d1_supply_demand_gap" in day_df.columns else np.nan
        temp = day_df.loc[i, "d1_temp_turkey_weighted"] if "d1_temp_turkey_weighted" in day_df.columns else np.nan
        wind = day_df.loc[i, "d1_wind_canakkale_100m"] if "d1_wind_canakkale_100m" in day_df.columns else np.nan
        
        row_dict = {
            "Saat": hour_str,
            "D+1 PTF (TL)": f"{ptf:,.1f}" if pd.notna(ptf) else "-",
            "KGÜP (MWh)": f"{kgup:,.0f}" if pd.notna(kgup) else "-",
            "Yük (MWh)": f"{load:,.0f}" if pd.notna(load) else "-",
            "Arz-Talep Farkı": f"{gap:+,.0f}" if pd.notna(gap) else "-",
            "Ort. Sıcaklık": f"{temp:.1f}°C" if pd.notna(temp) else "-",
            "Rüzgar (100m)": f"{wind:.1f} m/s" if pd.notna(wind) else "-",
            "P(YAL)": f"{prob_yal*100:.1f}%",
            "Tahmin Yönü": direction,
            "Piyasa Aksiyonu / Sinyal": signal
        }
        
        # Gerçekleşen yön bilgisi mevcutsa doğruluk ekle
        real_dir = day_df.loc[i, "target_direction"] if "target_direction" in day_df.columns else None
        if pd.notna(real_dir) and str(real_dir).strip() not in ["", "nan", "None"]:
            real_str = str(real_dir).strip()
            pred_code = "YAL" if preds[i] == 1 else "YAT"
            if real_str in ["YAL", "YAT"]:
                is_correct = (pred_code == real_str)
                row_dict["Gerçekleşen"] = real_str
                row_dict["Doğruluk"] = "✅ DOĞRU" if is_correct else "❌ YANLIŞ"
            else:
                row_dict["Gerçekleşen"] = "DENGE"
                row_dict["Doğruluk"] = "⚖️ DENGE"
                
        results.append(row_dict)
        
    res_df = pd.DataFrame(results)
    
    print("\n" + "=" * 125)
    print(f"⚡ GÜN ÖNCESİ 17:00 SİSTEM YÖNÜ TAHMİN RAPORU (HEDEF GÜN: {target_date_str})")
    print(f"Karar Eşiği (Optimal Threshold): {threshold:.2f} | Model: Production XGBoost")
    print("=" * 125)
    print(res_df.to_string(index=False))
    
    # Eğer doğruluk kontrolü yapıldıysa özet skor kartı yazdır (24 Saatin Tamamı)
    if "Doğruluk" in res_df.columns and any(res_df["Doğruluk"].str.contains("DOĞRU|YANLIŞ|DENGE", na=False)):
        total_hours = len(res_df)
        eval_rows = res_df[res_df["Doğruluk"].isin(["✅ DOĞRU", "❌ YANLIŞ"])]
        denge_rows = res_df[res_df["Doğruluk"].str.contains("DENGE", na=False)]
        
        direction_hours = len(eval_rows)
        denge_hours = len(denge_rows)
        
        correct_eval = (eval_rows["Doğruluk"] == "✅ DOĞRU").sum()
        acc = (correct_eval / direction_hours * 100) if direction_hours > 0 else 0
        
        yal_actual = (eval_rows["Gerçekleşen"] == "YAL").sum()
        yat_actual = (eval_rows["Gerçekleşen"] == "YAT").sum()
        yal_caught = ((eval_rows["Gerçekleşen"] == "YAL") & (eval_rows["Tahmin Yönü"].str.contains("YAL"))).sum()
        yal_recall = (yal_caught / yal_actual * 100) if yal_actual > 0 else 0
        
        fp = ((eval_rows["Gerçekleşen"] == "YAT") & (eval_rows["Tahmin Yönü"].str.contains("YAL"))).sum()
        fn = ((eval_rows["Gerçekleşen"] == "YAL") & (eval_rows["Tahmin Yönü"].str.contains("YAT"))).sum()
        
        denge_hours_list = denge_rows["Saat"].tolist() if denge_hours > 0 else []
        denge_hours_str = ", ".join(denge_hours_list) if denge_hours_list else "Yok"
        
        print("\n" + "-" * 70)
        print(f"📊 {target_date_str} GÜNLÜK DOĞRULAMA SKOR KARTI (24 SAATİN TAMAMI)")
        print("-" * 70)
        print(f"  Toplam Gün Saati                 : {total_hours} saat")
        print(f"  ├── Net Sistem Yönü Oluşan       : {direction_hours} saat ({yal_actual} YAL, {yat_actual} YAT)")
        print(f"  └── Sistem Dengede Kalan (DENGE) : {denge_hours} saat ({denge_hours_str})")
        print(f"  " + "-" * 66)
        print(f"  Yön Oluşan Saatlerde Doğruluk    : {correct_eval}/{direction_hours} (%{acc:.1f})")
        print(f"  Gerçekleşen YAL Sayısı           : {yal_actual} saat")
        print(f"  Yakalanan YAL (YAL Recall)       : {yal_caught}/{yal_actual} (%{yal_recall:.1f})")
        print(f"  Kaçırılan Açık (FN)              : {fn} saat")
        print(f"  Yanlış Alarm (FP)                : {fp} saat")
        if denge_hours > 0:
            print(f"\n  ℹ️ NOT: {denge_hours} saatte ({denge_hours_str}) EPİAŞ'ta SMF = PTF eşitliği")
            print(f"     oluşmuş ve sistem 'Dengede' kalmıştır. Bu saatlerde ceza/yön oluşmaz.")
        print("-" * 70)
    
    out_file = REPORTS_DIR / f"direction_forecast_{target_date_str}.csv"
    res_df.to_csv(out_file, index=False, encoding="utf-8-sig")
    print("\n" + "=" * 125)
    print(f"✓ 24 saatlik tahmin tablosu kaydedildi: {out_file}")
    print("=" * 125)
    
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="17:00 Gün Öncesi Canlı Tahmin Motoru")
    parser.add_argument("--date", type=str, default=None, help="Tahmin edilecek hedef tarih (YYYY-MM-DD)")
    parser.add_argument("--threshold", type=float, default=0.55, help="Karar eşiği (varsayılan 0.55)")
    parser.add_argument("--train-model", action="store_true", help="Modeli sıfırdan eğitip kaydet")
    args = parser.parse_args()
    
    if args.train_model:
        train_and_save_model()
        
    predict_for_date(args.date, args.threshold)
