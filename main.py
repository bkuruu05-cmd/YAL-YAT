import argparse
import sys
from pathlib import Path

from src.models.train_evaluate import run_macro_split_benchmark, run_walk_forward_benchmark
from src.evaluation.threshold_tuning import analyze_thresholds
from src.evaluation.economic_backtest import run_economic_backtest
from src.evaluation.shap_analysis import run_shap_analysis
from src.data.download_weather import main as download_weather_main


def parse_args():
    parser = argparse.ArgumentParser(description="YAL-YAT Kantitatif Elektrik Piyasası Modelleme Boru Hattı")
    parser.add_argument(
        "--mode",
        choices=["weather", "baselines", "walk_forward", "threshold", "backtest", "shap", "full"],
        default="full",
        help="Çalıştırılacak mod: weather, baselines, walk_forward, threshold, backtest, shap veya full"
    )
    parser.add_argument("--threshold", type=float, default=0.55, help="Ekonomik backtest için karar eşiği (varsayılan: 0.55)")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 80)
    print("YAL-YAT QUANTITATIVE ELECTRICITY MARKET SYSTEM DIRECTION PREDICTION")
    print(f"Aktif Mod: {args.mode.upper()}")
    print("=" * 80)
    
    if args.mode == "weather":
        download_weather_main()
        print("\nHava durumu indirildi. Şimdi 'add_lagged_market_features.py' çalıştırarak birleştirebilirsiniz.")
        return

    # Macro split modellerini çalıştır
    macro_out = run_macro_split_benchmark()
    
    if args.mode in ["walk_forward", "full"]:
        run_walk_forward_benchmark(n_splits=5)
        
    best_model_name = "XGBoost"
    best_model = macro_out["trained_models"][best_model_name]
    
    # Val tahminleri ile eşik analizi
    val_y_true = macro_out["val_results"][best_model_name]["true_positives_yal"] # sadece kontrol
    val_probs = macro_out["trained_models"][best_model_name].predict_proba(macro_out["test_df"][macro_out["feature_cols"]])[:, 1]
    test_y_true = (macro_out["test_df"]["target_binary"]).values
    
    if args.mode in ["threshold", "full"]:
        analyze_thresholds(test_y_true, test_probs := macro_out["test_predictions"][best_model_name]["prob"], model_name="XGBoost", dataset_name="2026 Test")
        
    if args.mode in ["backtest", "full"]:
        test_probs = macro_out["test_predictions"][best_model_name]["prob"]
        run_economic_backtest(macro_out["test_df"], test_probs, threshold=args.threshold)
        
    if args.mode in ["shap", "full"]:
        X_test_sample = macro_out["test_df"][macro_out["feature_cols"]].sample(n=min(1000, len(macro_out["test_df"])), random_state=42)
        run_shap_analysis(best_model, X_test_sample, feature_names=macro_out["feature_cols"])
        
    print("\n" + "=" * 80)
    print("✓ TÜM BORU HATTI BAŞARIYLA TAMAMLANDI!")
    print("Raporlar ve grafikler 'reports/' dizinine kaydedildi.")
    print("=" * 80)


if __name__ == "__main__":
    main()
