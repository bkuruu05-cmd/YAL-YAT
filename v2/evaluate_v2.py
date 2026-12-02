"""
YAL-YAT v2 — Dürüst taban çizgisi değerlendirmesi.

Test kümesi: 2026, YALNIZCA resmi yönü olan saatler (yeniden kurulan hedefler testte kullanılmaz).
Metrikler:
  AUC, Brier, Accuracy (0.5 eşik)
  SpreadW-Acc : |SMF-PTF| ağırlıklı isabet = doğru tarafta olunan dengesizlik fiyat farkının payı.
                Portföy dengesizliğini azaltma amacı için ana metrik (0.5 = yazı-tura).
Modlar:
  static : <=2025 ile bir kez eğit, 2026'nın tamamını tahmin et
  monthly: 2026'da her ayın başında o ana kadarki tüm veriyle yeniden eğit (canlı kullanımın birebir taklidi)

Kullanım: python -X utf8 v2/evaluate_v2.py --features data/processed/features_v2_leakfree.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset_v2 import feature_columns  # noqa: E402


def hgb():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=42)


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000))


def metrics(name, y, p, spread):
    pred = (p >= 0.5).astype(int)
    hit = pred == y
    a = np.abs(spread)
    return dict(model=name, n=len(y),
                AUC=roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
                Brier=brier_score_loss(y, p), Acc=accuracy_score(y, pred),
                SpreadW_Acc=np.nansum(a * hit) / np.nansum(a))


def fit_predict(make, tr, te, feats, weight=None):
    clf = make()
    kw = {}
    if weight is not None:
        key = "histgradientboostingclassifier__sample_weight" if hasattr(clf, "steps") else "sample_weight"
        kw[key] = weight
    clf.fit(tr[feats], tr["y"].astype(int), **kw)
    return clf.predict_proba(te[feats])[:, 1]


def run(df, feats, mode, make, weight_fn=None):
    df = df[df["y"].notna()].copy()
    is_test = (df["target_datetime"].dt.year == 2026) & (df["target_reconstructed"] == 0)
    test = df[is_test]
    if mode == "static":
        tr = df[df["target_datetime"].dt.year <= 2025]
        p = fit_predict(make, tr, test, feats, weight_fn(tr) if weight_fn else None)
        return test, p
    preds = []
    for month, te in test.groupby(test["target_datetime"].dt.to_period("M")):
        # Ay başındaki karar anında hedefi bilinen satırlar: forecast_date < ayın ilk günü - 1
        first_fd = te["forecast_date"].min()
        tr = df[df["target_datetime"] < first_fd]  # D günü 17:00'de D-1 ve öncesinin hedefi kesin biliniyor
        preds.append(pd.Series(fit_predict(make, tr, te, feats, weight_fn(tr) if weight_fn else None), index=te.index))
    p = pd.concat(preds).loc[test.index].values
    return test, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features_v2_leakfree.csv")
    ap.add_argument("--out", default="reports/v2_baseline_metrics.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.features, parse_dates=["target_datetime", "forecast_date", "information_cutoff"])
    feats = feature_columns(df)
    rows = []

    # ---- Naif taban çizgileri ----
    t = df[(df["y"].notna()) & (df["target_datetime"].dt.year == 2026) & (df["target_reconstructed"] == 0)]
    tr = df[(df["y"].notna()) & (df["target_datetime"].dt.year <= 2025)]
    maj = float(tr["y"].mean() >= 0.5)
    rows.append(metrics("Çoğunluk sınıfı (train)", t["y"].values, np.full(len(t), maj), t["eval_spread"].values))
    pers = t["dir_sameh_lag2d"].fillna(0.5).values
    rows.append(metrics("Persistence (D-1 aynı saat)", t["y"].values, pers, t["eval_spread"].values))

    w_spread = lambda d: np.clip(np.abs(d["eval_spread"].values), 1, None)  # noqa: E731
    for mode in ["static", "monthly"]:
        for name, make, wf in [("Logistic", logit, None), ("HGB", hgb, None), ("HGB |spread|-ağırlıklı", hgb, w_spread)]:
            te, p = run(df, feats, mode, make, wf)
            rows.append(metrics(f"{name} [{mode}]", te["y"].values, p, te["eval_spread"].values))
            print(rows[-1])

    res = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False, encoding="utf-8-sig")
    print("\n" + res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
