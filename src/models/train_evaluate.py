import pandas as pd
import numpy as np
from src.models.data_loader import load_data, get_macro_splits, get_walk_forward_folds
from src.models.baselines import get_models
from src.evaluation.metrics import evaluate_predictions, format_metrics_table


def run_macro_split_benchmark():
    """
    2024 Train -> 2025 Val -> 2026 Test Aşamalı Kıyaslama
    """
    print("\n" + "=" * 80)
    print("AŞAMALI REFERANS MODEL KIYASLAMASI (MACRO TIME SPLIT)")
    print("Eğitim: 2024 | Doğrulama: 2025 | Test: 2026")
    print("=" * 80)
    
    df, feature_cols = load_data(filter_denge=True)
    splits = get_macro_splits(df, feature_cols)
    
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    X_test, y_test, _ = splits["test"]
    
    # Sınıf ağırlığı: YAT / YAL oranı
    pos_weight = np.sum(y_train == 0) / max(1, np.sum(y_train == 1))
    models = get_models(pos_weight=pos_weight)
    
    val_results = {}
    test_results = {}
    trained_models = {}
    test_predictions = {}
    
    for name, model in models.items():
        print(f"\nModel eğitiliyor: {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Val değerlendirmesi (2025)
        val_pred = model.predict(X_val)
        val_prob = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None
        val_results[name] = evaluate_predictions(y_val, val_pred, val_prob)
        
        # Test değerlendirmesi (2026 - Out-of-Sample)
        test_pred = model.predict(X_test)
        test_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        test_results[name] = evaluate_predictions(y_test, test_pred, test_prob)
        test_predictions[name] = {"pred": test_pred, "prob": test_prob}
        
    val_table = format_metrics_table(val_results)
    test_table = format_metrics_table(test_results)
    
    print("\n" + "=" * 80)
    print("2025 DOĞRULAMA (VALIDATION) SONUÇLARI:")
    print("=" * 80)
    print(val_table.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("2026 OUT-OF-SAMPLE TEST SONUÇLARI (NİHAİ GENELLEME & REJİM TESTİ):")
    print("=" * 80)
    print(test_table.to_string(index=False))
    
    return {
        "val_results": val_results,
        "test_results": test_results,
        "val_table": val_table,
        "test_table": test_table,
        "trained_models": trained_models,
        "test_predictions": test_predictions,
        "test_df": splits["test"][2],
        "feature_cols": feature_cols
    }


def run_walk_forward_benchmark(n_splits=5):
    """
    Expanding Window Walk-Forward TimeSeries CV Kıyaslaması
    """
    print("\n" + "=" * 80)
    print(f"EXPANDING WINDOW WALK-FORWARD CROSS-VALIDATION ({n_splits} KATMANLI)")
    print("=" * 80)
    
    df, feature_cols = load_data(filter_denge=True)
    folds = get_walk_forward_folds(df, feature_cols, n_splits=n_splits)
    
    # Kıyaslanacak ana modeller
    model_names = ["Majority Class", "Persistence", "Logistic Regression", "Random Forest", "XGBoost"]
    fold_metrics = {name: [] for name in model_names}
    
    for fold_info in folds:
        fold_idx = fold_info["fold"]
        print(f"\n--- Fold {fold_idx}: Train [{fold_info['train_start'].strftime('%Y-%m')} -> {fold_info['train_end'].strftime('%Y-%m')}] "
              f"-> Test [{fold_info['test_start'].strftime('%Y-%m')} -> {fold_info['test_end'].strftime('%Y-%m')}] ---")
        
        X_tr, y_tr = fold_info["X_train"], fold_info["y_train"]
        X_te, y_te = fold_info["X_test"], fold_info["y_test"]
        
        pos_weight = np.sum(y_tr == 0) / max(1, np.sum(y_tr == 1))
        models = get_models(pos_weight=pos_weight)
        
        for name in model_names:
            clf = models[name]
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)
            y_prob = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else None
            m = evaluate_predictions(y_te, y_pred, y_prob)
            fold_metrics[name].append(m)
            
    # Ortalama sonuçları hesapla
    avg_results = {}
    for name in model_names:
        metrics_list = fold_metrics[name]
        avg_results[name] = {
            "accuracy": np.mean([m["accuracy"] for m in metrics_list]),
            "yal_recall": np.mean([m["yal_recall"] for m in metrics_list]),
            "yal_precision": np.mean([m["yal_precision"] for m in metrics_list]),
            "yal_f1": np.mean([m["yal_f1"] for m in metrics_list]),
            "roc_auc": np.mean([m["roc_auc"] for m in metrics_list if pd.notna(m.get("roc_auc"))]),
            "pr_auc": np.mean([m["pr_auc"] for m in metrics_list if pd.notna(m.get("pr_auc"))]),
            "brier_score": np.mean([m["brier_score"] for m in metrics_list if pd.notna(m.get("brier_score"))]),
            "true_positives_yal": int(np.sum([m["true_positives_yal"] for m in metrics_list])),
            "false_alarms_fp": int(np.sum([m["false_alarms_fp"] for m in metrics_list])),
            "missed_yal_fn": int(np.sum([m["missed_yal_fn"] for m in metrics_list])),
        }
        
    avg_table = format_metrics_table(avg_results)
    print("\n" + "=" * 80)
    print("WALK-FORWARD CV GENEL ORTALAMA SONUÇLARI (OOF):")
    print("=" * 80)
    print(avg_table.to_string(index=False))
    
    return avg_results, avg_table
