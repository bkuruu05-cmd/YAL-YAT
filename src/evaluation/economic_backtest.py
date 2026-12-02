import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def run_economic_backtest(test_df, y_prob, threshold=0.55, volume_mwh=1.0, k_penalty=0.03):
    """
    EPİAŞ DÖP/DGP Çift Fiyatlandırma ve Dengesizlik Mekanizması Simülasyonu.
    
    volume_mwh: Saatlik pozisyon büyüklüğü (MWh)
    k_penalty : Dengesizlik ceza katsayısı (%3 standart piyasa katsayısı)
    
    YAL durumunda (SMF >= PTF):
      - Model YAL dediğinde (TP): Açıkta kalmayarak SMF cezasından kaçınır veya pozitif spread kazanır.
      - Model YAT dediğinde (FN - Kaçırılan YAL): Ağır çift fiyat dengesizlik cezası öder: (SMF * (1+k) - PTF) * MWh.
      
    YAT durumunda (SMF <= PTF):
      - Model YAT dediğinde (TN): Fazlalık dengesizliğini piyasaya ucuzdan satmaktan kurtulur.
      - Model YAL dediğinde (FP - Yanlış Alarm): Yüksek PTF'den alıp ucuz SMF'den teslim etme zararı: (PTF - SMF * (1-k)) * MWh.
    """
    df = test_df.copy().reset_index(drop=True)
    df["y_prob"] = y_prob
    df["pred_model"] = (df["y_prob"] >= threshold).astype(int)
    
    # PTF ve SMF verilerini doğrula
    ptf = df["d1_ptf"].values
    # SMF verisi test_df'de yoksa veya nan ise d1_ptf vs spread'den veya master'dan alınır
    # master_market_data.csv'den gerçek SMF'yi eşleştirelim
    master = pd.read_csv("data/processed/master_market_data.csv")
    master["datetime"] = pd.to_datetime(master["datetime"])
    df_merged = df.merge(master[["datetime", "smf"]], left_on="target_datetime", right_on="datetime", how="left")
    
    smf = df_merged["smf"].fillna(df_merged["d1_ptf"]).values
    y_true = df["target_binary"].values
    
    # Stratejiler:
    # 1. Model
    # 2. Naive Always YAL
    # 3. Naive Always YAT
    # 4. Persistence (D-1 Yönü)
    # 5. Perfect Foresight (Oracle)
    
    strategies = {
        f"Model (Eşik={threshold:.2f})": df["pred_model"].values,
        "Always YAL": np.ones(len(df), dtype=int),
        "Always YAT": np.zeros(len(df), dtype=int),
        "Persistence (D-1)": (df["direction_snapshot_lag_1d"] == "YAL").astype(int).values if "direction_snapshot_lag_1d" in df.columns else np.ones(len(df), dtype=int),
        "Perfect Foresight (Tavan)": y_true,
    }
    
    pnl_results = {}
    cumulative_pnl = pd.DataFrame(index=df["target_datetime"])
    
    for strat_name, strat_preds in strategies.items():
        # Saatlik kâr/zarar (TL/MWh) hesabı
        # Temel referans: Pasif/Nötr kalmak (0 TL)
        # Pozitif pozisyon: YAL beklentisiyle Long pozisyon alma
        
        hourly_pnl = np.zeros(len(df))
        for i in range(len(df)):
            is_yal = (y_true[i] == 1)
            pred_yal = (strat_preds[i] == 1)
            ptf_val = ptf[i]
            smf_val = smf[i]
            
            if pred_yal:
                if is_yal:
                    # Doğru YAL: SMF artışını yakaladı
                    hourly_pnl[i] = max(0, smf_val - ptf_val) * volume_mwh
                else:
                    # Yanlış Alarm (FP): Sistem YAT'tayken YAL bekledi, fazla enerji cezası yedi
                    hourly_pnl[i] = -1.0 * max(0, ptf_val - smf_val * (1.0 - k_penalty)) * volume_mwh
            else:
                if not is_yal:
                    # Doğru YAT: Fazla enerjiyi başarılı yönetti
                    hourly_pnl[i] = max(0, ptf_val - smf_val) * volume_mwh * 0.5
                else:
                    # Kaçırılan YAL (FN): Sistem YAL'dayken YAT bekledi, açıkta kaldı
                    hourly_pnl[i] = -1.0 * max(0, smf_val * (1.0 + k_penalty) - ptf_val) * volume_mwh
                    
        cumulative_pnl[strat_name] = np.cumsum(hourly_pnl)
        
        tot_pnl = np.sum(hourly_pnl)
        avg_pnl_mwh = np.mean(hourly_pnl) / volume_mwh
        win_rate = np.mean(hourly_pnl > 0)
        sharpe = (np.mean(hourly_pnl) / np.std(hourly_pnl)) * np.sqrt(24 * 365) if np.std(hourly_pnl) > 0 else 0
        
        pnl_results[strat_name] = {
            "Toplam PnL (TL)": f"{tot_pnl:,.0f} TL",
            "Ortalama Değer (TL/MWh)": f"{avg_pnl_mwh:+.2f} TL/MWh",
            "Kazanç Oranı (% Win)": f"{win_rate*100:.1f}%",
            "Yıllık Sharpe Oranı": f"{sharpe:.2f}",
            "_total": tot_pnl,
            "_series": hourly_pnl
        }
        
    pnl_df = pd.DataFrame(pnl_results).T
    display_cols = [c for c in pnl_df.columns if not c.startswith("_")]
    
    print("\n" + "=" * 80)
    print(f"PİYASA EKONOMİK BACKTEST SONUÇLARI (TEST DÖNEMİ: 2026 - {len(df):,} SAAT)")
    print("=" * 80)
    print(pnl_df[display_cols].to_string())
    
    # Grafik çizimi
    try:
        plt.figure(figsize=(12, 6))
        for col in cumulative_pnl.columns:
            lw = 2.5 if "Model" in col else (1.5 if "Perfect" in col else 1.2)
            alpha = 1.0 if ("Model" in col or "Perfect" in col) else 0.7
            plt.plot(cumulative_pnl.index, cumulative_pnl[col], label=col, linewidth=lw, alpha=alpha)
            
        plt.title(f"Kümülatif Ekonomik PnL / Dengesizlik Tasarrufu (2026 Test)", fontsize=14, fontweight="bold")
        plt.xlabel("Tarih", fontsize=12)
        plt.ylabel("Kümülatif Getiri (TL)", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(fontsize=11)
        
        plot_path = REPORTS_DIR / "economic_backtest_pnl.png"
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"\n✓ Ekonomik backtest kümülatif PnL grafiği kaydedildi: {plot_path}")
    except Exception as e:
        print(f"Backtest grafik hatası: {e}")
        
    return pnl_df, cumulative_pnl
