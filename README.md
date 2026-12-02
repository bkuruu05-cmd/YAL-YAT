# YAL-YAT: Day-Ahead Electricity Market System Direction Prediction (EPİAŞ DGP) ⚡🇹🇷

![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![ML](https://img.shields.io/badge/ML-HistGradientBoosting%20%7C%20XGBoost%20%7C%20LightGBM-green.svg)
![Market](https://img.shields.io/badge/Energy%20Market-EPİAŞ%20%2F%20TEİAŞ-orange.svg)
![Leakage](https://img.shields.io/badge/v2%20Perturbation%20Audit-0%20Leaks%20(6%2F6%20Days)-brightgreen.svg)

Predicting hourly system direction (**YAL**: Energy Deficit / Up-Regulation vs. **YAT**: Energy Surplus / Down-Regulation) for the Turkish Balancing Power Market (DGP) **by 17:00 on Day D** for all 24 hours of **Day D+1** — built for day-ahead portfolio imbalance reduction before Intraday Market (GİP) opens at 18:00.

> **v2 Update:** The project has been rebuilt under [`v2/`](v2/README_v2.md) after uncovering two subtle data leakages in `v1` and switching to a **cost-weighted objective (`|SMF − PTF|` Spread-Weighted Accuracy)**. Every `v2` feature passes a perturbation-based zero-leakage audit.

---

## 🎯 Commercial Motivation & 17:00 Operational Constraint

In the Turkish electricity market (EPİAŞ / TEİAŞ):
- **YAL (`SMF > PTF`, Enerji Açığı):** System demand exceeds supply; balancing upward reserves are activated and System Marginal Price (`SMF`) settles above Day-Ahead Price (`PTF`).
- **YAT (`SMF < PTF`, Enerji Fazlası):** System supply exceeds demand; `SMF` settles below `PTF`.
- **Why 17:00?** Day-Ahead Market (GÖP) closes at ~12:30, `PTF` is published around 14:00, and Final Daily Production Plans (`KGÜP`) finalize by 16:00. Energy traders need next-day (`D+1` 00:00–23:00) directional guidance **before 17:00** to manage portfolio imbalance before GİP contracts open at 18:00.
- **Why Spread-Weighted Accuracy?** Around 20% of hours have `|SMF − PTF| ≈ 0` (negligible imbalance cost). Standard Accuracy and ROC-AUC reward easy zero-spread hours while underperforming on expensive hours. `v2` evaluates and trains directly on **Spread-Weighted Accuracy (`SpreadW-Acc`)** — the share of total `|SMF − PTF|` predicted on the right side.

---

## 🔍 v1 → v2 Engineering Evolution (Honest Leakage Fixes)

During a strict audit of the initial `v1` pipeline, two hidden leakages and one metric flaw were identified and fixed in `v2/`:

| Issue Found in `v1` | Root Cause | Fix Implemented in `v2` |
|---|---|---|
| **Weather archive leakage** | Training used Open-Meteo *realized archive* weather (`archive-api`), while live inference used *forecasts* (`/v1/forecast`). | `v2` uses **only historical forecasts** via Open-Meteo Previous Runs API (`previous_day1` for `h ≤ 10`, `previous_day2` for `h ≥ 11`). |
| **Day D generation leakage** | `dminus1_gen_*` mapped Day D hour `h` realized generation to `D+1` hour `h`, which is not yet published at 17:00 for `h ≥ 13`. | Replaced with Day `D-1` same-hour lags (`t − 48h`) and Day `D ≤ 13:00` rolling summary features (`cut_*`). |
| **Missing official directions** | `~3,360` hours in 2025-07…2025-11 & 2026-03 were missing in `master_market_data.csv` despite existing raw repair JSONs. | Automatically patched from raw `system_direction_missing.json` & `system_direction_repair_*.json` (`0` mismatches, `0` reconstructed targets needed). |
| **Insensitive audit** | `v1` timestamp audit only checked raw table timestamps, missing derived feature leakage. | [`v2/leakage_audit_v2.py`](v2/leakage_audit_v2.py) **randomly perturbs all data unavailable at D 17:00** and verifies `0` feature changes across test days. |

---

## 📊 2026 Out-of-Sample Benchmark (`n = 6,287` Official Hours)

Evaluated chronologically on unseen 2026 data with monthly walk-forward retraining (`HistGradientBoostingClassifier`, `117` leak-free features, `sample_weight = max(|SMF − PTF|, 1)`):

| Model / Strategy | Test Hours (`n`) | ROC-AUC | Accuracy | SpreadW-Acc (Primary) |
|---|:---:|:---:|:---:|:---:|
| `v1` Pipeline (with leakage, static) | 6,125 | 0.7270 | 0.6430 | 0.4730 |
| Naive Persistence (`D-1` same hour) | 6,287 | 0.5260 | 0.5212 | 0.4882 |
| Always Predict `YAL` (Majority) | 6,287 | 0.5000 | 0.5196 | 0.5301 |
| `v2` HGB Unweighted [monthly, weather + repair] | 6,287 | **0.7180** | **0.6626** | 0.4962 |
| `v2` HGB \|spread\|-weighted [monthly, no weather] | 6,287 | 0.5360 | 0.5293 | 0.6400 |
| **`v2` HGB \|spread\|-weighted [monthly, weather + repair]`** | **6,287** | **0.5591** | **0.5451** | **0.6559** |

> **Key Takeaway:** Weighting by `|SMF − PTF|` intentionally trades off unweighted AUC (`0.718 → 0.559`) to focus capacity on high-cost hours, lifting `SpreadW-Acc` from `0.473` (`v1`) and `0.530` (always-YAL baseline) to **`0.656`**. Probabilities are uncalibrated due to sample weighting (`Brier = 0.290`), so the live engine outputs discrete `YAL` / `YAT` directions only.

---

## 🔐 EPİAŞ API Credentials & Security Setup (`.env`)

**Never commit your `.env` file or credentials.** Personal EPİAŞ Transparency Platform credentials are excluded via `.gitignore`.

To run live data downloads or daily 17:00 predictions with your own account:
1. Copy the template file:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` with your own [EPİAŞ Şeffaflık Platformu](https://seffaflik.epias.com.tr/) credentials:
   ```env
   EPIAS_USERNAME=your_epias_email@example.com
   EPIAS_PASSWORD=your_epias_password
   ```
3. Keep `.env` local — `src/epias_api.py` loads it automatically via `python-dotenv`.

---

## 🚀 Quickstart (`v2` Pipeline & Live 17:00 Forecast)

### 1. Install Dependencies
```bash
git clone https://github.com/bkuruu05-cmd/YAL-YAT.git
cd YAL-YAT
pip install -r requirements.txt
```

### 2. Build Leak-Free Dataset, Audit & Evaluate
```powershell
# 1. Download historical weather forecasts (Open-Meteo Previous Runs API)
python -X utf8 v2/download_weather_forecast_history.py

# 2. Build 117 leak-free features -> data/processed/features_v2_leakfree.csv
python -X utf8 v2/build_dataset_v2.py

# 3. Run perturbation leakage audit (must print "GEÇTİ — sızıntı yok")
python -X utf8 v2/leakage_audit_v2.py

# 4. Run 2026 static & monthly walk-forward evaluation -> reports/v2_baseline_metrics.csv
python -X utf8 v2/evaluate_v2.py
```

### 3. Daily 17:00 Live Prediction (D+1 24-Hour `YAL / YAT` Direction)
Run after ~16:30 once EPİAŞ finalizes `D+1` PTF, KGÜP, and Load Forecast:
```powershell
# Live prediction for tomorrow (pulls 11-day EPİAŞ window + Open-Meteo forecast)
python -X utf8 v2/predict_tomorrow_v2.py

# Force retrain the |spread|-weighted model before predicting
python -X utf8 v2/predict_tomorrow_v2.py --retrain

# Offline test on any historical date in features_v2_leakfree.csv
python -X utf8 v2/predict_tomorrow_v2.py --target-date 2026-09-22 --offline
```
Outputs are saved to `reports/v2_forecast_YYYY-MM-DD.csv`.

---

## 📁 Repository Structure

```text
YAL-YAT/
├── v2/                                  # Leak-free v2 pipeline & live engine
│   ├── build_dataset_v2.py              # 117-feature D 17:00 information-set builder
│   ├── leakage_audit_v2.py              # Perturbation-based zero-leakage validator
│   ├── evaluate_v2.py                   # Static & monthly walk-forward evaluation
│   ├── download_weather_forecast_history.py  # Open-Meteo Previous Runs forecast fetcher
│   ├── check_kgup_revisions.py          # 16:45 vs post-settlement KGÜP revision checker
│   ├── predict_tomorrow_v2.py           # Live 17:00 D+1 YAL/YAT prediction CLI
│   └── README_v2.md                     # Detailed Turkish v2 technical notes
├── src/                                 # EPİAŞ API client & legacy v1 pipeline modules
│   ├── epias_api.py                     # EPİAŞ CAS/TGT authenticated REST client
│   ├── data/                            # Weather & live sync utilities
│   ├── pipeline/                        # v1 dataset builders
│   ├── models/                          # v1 baselines & loaders
│   └── evaluation/                      # Threshold tuning, PnL backtest & SHAP (v1)
├── reports/                             # Benchmark CSVs & historical v1/v2 figures
├── .env.example                         # Safe credential template (copy to .env locally)
├── .gitignore                           # Excludes .env, raw dumps, caches & .joblib binaries
├── requirements.txt
└── README.md
```

---

## ⚠️ Known Limitations & Next Verification Steps
- **KGÜP Post-Settlement Revisions:** Historical KGÜP queries via EPİAŞ API may reflect post-intraday revisions rather than the exact 16:00–17:00 snapshot. Use `v2/check_kgup_revisions.py snapshot` around 16:45 across several days followed by `compare` to quantify revision drift.
- **Data Scope:** Local raw datasets are excluded from Git tracking via `.gitignore`; run `sync` / weather scripts with your own `.env` credentials to reproduce locally.

---

## 📜 License
MIT License. Developed for quantitative electricity market analytics and day-ahead balancing direction forecasting.
