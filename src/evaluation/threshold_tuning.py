import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from src.evaluation.metrics import evaluate_predictions

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def analyze_thresholds(y_true, y_prob, model_name="XGBoost", dataset_name="2025 Validation"):
    """
    Eşik taraması (0.35 -> 0.80) yapar ve Recall vs Precision ödünleşimini raporlar.
    """
    thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    records = []
    
    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        m = evaluate_predictions(y_true, y_pred, y_prob)
        records.append({
            "Eşik (Threshold)": f"{th:.2f}",
            "Accuracy": f"{m['accuracy']*100:.2f}%",
            "YAL Recall": f"{m['yal_recall']*100:.2f}%",
            "YAL Precision": f"{m['yal_precision']*100:.2f}%",
            "YAL F1": f"{m['yal_f1']*100:.2f}%",
            "YAL F2": f"{m['yal_f2']*100:.2f}%",
            "Doğru YAL (TP)": m["true_positives_yal"],
            "Yanlış Alarm (FP)": m["false_alarms_fp"],
            "Kaçırılan YAL (FN)": m["missed_yal_fn"],
            "_recall": m["yal_recall"],
            "_prec": m["yal_precision"],
            "_f1": m["yal_f1"],
            "_th": th
        })
        
    res_df = pd.DataFrame(records)
    
    print("\n" + "=" * 80)
    print(f"KARAR EŞİĞİ (THRESHOLD) OPTİMİZASYON TABLOSU [{model_name} - {dataset_name}]")
    print("=" * 80)
    display_cols = [c for c in res_df.columns if not c.startswith("_")]
    print(res_df[display_cols].to_string(index=False))
    
    # Grafik oluştur ve kaydet
    try:
        plt.figure(figsize=(10, 6))
        plt.plot(res_df["_th"], res_df["_recall"], marker="o", label="YAL Recall (Duyarlılık)", color="#d9534f", linewidth=2)
        plt.plot(res_df["_th"], res_df["_prec"], marker="s", label="YAL Precision (Kesinlik)", color="#0275d8", linewidth=2)
        plt.plot(res_df["_th"], res_df["_f1"], marker="^", label="YAL F1-Score", color="#5cb85c", linewidth=2)
        
        plt.title(f"Karar Eşiği Ödünleşimi ({model_name} - {dataset_name})", fontsize=14, fontweight="bold")
        plt.xlabel("Tahmin Olasılık Eşiği (Threshold P >= p_th)", fontsize=12)
        plt.ylabel("Skor", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        plt.xticks(thresholds)
        
        plot_path = REPORTS_DIR / f"threshold_tradeoff_{model_name.lower().replace(' ', '_')}.png"
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"\n✓ Eşik analiz grafiği kaydedildi: {plot_path}")
    except Exception as e:
        print(f"Grafik çizim hatası: {e}")
        
    return res_df
