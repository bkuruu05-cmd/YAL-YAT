import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)


def evaluate_predictions(y_true, y_pred, y_prob=None):
    """
    Kapsamlı YAL/YAT değerlendirme metrikleri hesaplar.
    Pozitif sınıf = 1 (YAL)
    """
    acc = accuracy_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2, pos_label=1, zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        "accuracy": acc,
        "yal_recall": recall,
        "yal_precision": prec,
        "yal_f1": f1,
        "yal_f2": f2,
        "true_positives_yal": int(tp),
        "false_alarms_fp": int(fp),
        "missed_yal_fn": int(fn),
        "true_negatives_yat": int(tn),
    }
    
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        except Exception:
            metrics["roc_auc"] = np.nan
        try:
            metrics["pr_auc"] = average_precision_score(y_true, y_prob)
        except Exception:
            metrics["pr_auc"] = np.nan
        try:
            metrics["brier_score"] = brier_score_loss(y_true, y_prob)
        except Exception:
            metrics["brier_score"] = np.nan
            
    return metrics


def format_metrics_table(results_dict):
    """
    Sonuç sözlüğünü okunabilir bir DataFrame tablosuna dönüştürür.
    """
    rows = []
    for model_name, m in results_dict.items():
        rows.append({
            "Model": model_name,
            "Accuracy": f"{m['accuracy']*100:.2f}%",
            "YAL Recall": f"{m['yal_recall']*100:.2f}%",
            "YAL Precision": f"{m['yal_precision']*100:.2f}%",
            "YAL F1": f"{m['yal_f1']*100:.2f}%",
            "PR-AUC": f"{m.get('pr_auc', 0)*100:.2f}%" if pd.notna(m.get('pr_auc')) else "-",
            "ROC-AUC": f"{m.get('roc_auc', 0)*100:.2f}%" if pd.notna(m.get('roc_auc')) else "-",
            "Brier Score": f"{m.get('brier_score', 0):.4f}" if pd.notna(m.get('brier_score')) else "-",
            "TP (YAL)": m["true_positives_yal"],
            "FP (Yanlış Alarm)": m["false_alarms_fp"],
            "FN (Kaçırılan YAL)": m["missed_yal_fn"],
        })
    return pd.DataFrame(rows)
