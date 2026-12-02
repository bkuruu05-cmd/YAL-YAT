import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import xgboost as xgb

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def run_shap_analysis(model, X_sample, feature_names=None, max_display=15):
    """
    Model kararlarını açıklar ve SHAP grafikleri üretir.
    Windows AppLocker / llvmlite kısıtlamalarına karşı XGBoost C++ Native Tree SHAP
    (pred_contribs=True) algoritması kullanarak tam güvenli ve bağımsız çalışır.
    """
    print("\n" + "=" * 80)
    print("SHAP MODEL AÇIKLANABİLİRLİK ANALİZİ (TREE EXPLAINER)")
    print("=" * 80)
    
    underlying_model = model
    if hasattr(model, "named_steps"):
        underlying_model = model.named_steps.get("clf", model)
        
    print(f"Açıklanan model: {type(underlying_model).__name__}")
    print(f"Analiz edilen örneklem boyutu: {len(X_sample):,} saat")
    
    cols = list(feature_names if feature_names is not None else X_sample.columns)
    
    # 1. Native XGBoost Tree SHAP hesaplama (C++ Core - llvmlite bağımlılığı yok)
    if isinstance(underlying_model, xgb.XGBClassifier):
        booster = underlying_model.get_booster()
        dmat = xgb.DMatrix(X_sample[cols])
        # pred_contribs=True her satır için özelliklerin SHAP katkılarını üretir. Son kolon base_value'dur.
        contribs = booster.predict(dmat, pred_contribs=True)
        shap_values = contribs[:, :-1] # Son kolon bias/base value
    else:
        # Fallback: Feature Importances
        importances = getattr(underlying_model, "feature_importances_", np.ones(len(cols)))
        shap_values = np.tile(importances, (len(X_sample), 1))
        
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    importance_df = pd.DataFrame({
        "Özellik (Feature)": cols,
        "Ortalama |SHAP| Değeri": mean_abs_shap
    }).sort_values("Ortalama |SHAP| Değeri", ascending=False).reset_index(drop=True)
    
    print("\nEN ETKİLİ İLK 15 ÖZELLİK (TOP 15 DRIVERS OF YAL/YAT):")
    print("-" * 60)
    print(importance_df.head(max_display).to_string(index=False))
    
    # 1. SHAP Feature Importance Bar Grafiği
    try:
        plt.figure(figsize=(11, 7))
        top_df = importance_df.head(max_display).sort_values("Ortalama |SHAP| Değeri", ascending=True)
        y_pos = np.arange(len(top_df))
        
        bars = plt.barh(y_pos, top_df["Ortalama |SHAP| Değeri"], color="#2b5c8f", edgecolor="none", height=0.65)
        plt.yticks(y_pos, top_df["Özellik (Feature)"], fontsize=10)
        plt.title(f"En Etkili 15 Özellik (XGBoost Tree SHAP Importance)", fontsize=13, fontweight="bold", pad=12)
        plt.xlabel("Ortalama |SHAP Etkisi| (log-odds YAL yönüne etki)", fontsize=11)
        plt.grid(axis="x", linestyle="--", alpha=0.5)
        
        for bar in bars:
            w = bar.get_width()
            plt.text(w + 0.005, bar.get_y() + bar.get_height()/2, f"{w:.3f}", va="center", fontsize=9, color="#333333")
            
        bar_path = REPORTS_DIR / "shap_importance_bar.png"
        plt.tight_layout()
        plt.savefig(bar_path, dpi=300)
        plt.close()
        print(f"\n✓ SHAP önem derecesi grafiği kaydedildi: {bar_path}")
    except Exception as e:
        print(f"SHAP bar grafiği hatası: {e}")
        
    # 2. Beeswarm / Scatter Summary Plot (Matplotlib ile Native Çizim)
    try:
        plt.figure(figsize=(11, 8))
        top_indices = importance_df.head(max_display).index
        top_cols = importance_df.head(max_display)["Özellik (Feature)"].tolist()
        
        y_positions = np.arange(len(top_cols))[::-1]
        
        for i, col_name in enumerate(top_cols):
            col_idx = cols.index(col_name)
            vals = shap_values[:, col_idx]
            feature_vals = X_sample[col_name].values
            
            # Normalleştirilmiş özellik rengi (Mavi: Düşük değer, Kırmızı: Yüksek değer)
            norm_feat = (feature_vals - np.nanmin(feature_vals)) / max(1e-8, (np.nanmax(feature_vals) - np.nanmin(feature_vals)))
            colors = plt.cm.coolwarm(norm_feat)
            
            # Jitter
            jitter = np.random.normal(0, 0.08, size=len(vals))
            plt.scatter(vals, y_positions[i] + jitter, c=colors, alpha=0.6, s=16, edgecolors="none")
            
        plt.yticks(y_positions, top_cols, fontsize=10)
        plt.axvline(x=0, color="grey", linestyle="--", alpha=0.7)
        plt.title("SHAP Değer Dağılımı ve Yön Etkisi (Summary Plot)", fontsize=13, fontweight="bold", pad=12)
        plt.xlabel("SHAP Değeri (Negatif: YAT Eğilimi, Pozitif: YAL Eğilimi)", fontsize=11)
        plt.grid(axis="x", linestyle="--", alpha=0.5)
        
        # Colorbar göstergesi
        sm = plt.cm.ScalarMappable(cmap=plt.cm.coolwarm, norm=plt.Normalize(vmin=0, vmax=1))
        cbar = plt.colorbar(sm, ax=plt.gca(), orientation="vertical", fraction=0.03, pad=0.04)
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(["Düşük Değer", "Yüksek Değer"])
        
        summary_path = REPORTS_DIR / "shap_summary_plot.png"
        plt.tight_layout()
        plt.savefig(summary_path, dpi=300)
        plt.close()
        print(f"✓ SHAP özet dağılım grafiği kaydedildi: {summary_path}")
    except Exception as e:
        print(f"SHAP summary grafiği hatası: {e}")
        
    return importance_df
