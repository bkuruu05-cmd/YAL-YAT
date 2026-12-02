# YAL-YAT v2 — Sızıntısız taban çizgisi (Aşama A)

Amaç: kendi portföy dengesizliğini azaltmak için D günü 17:00'de D+1'in saatlik sistem yönünü (YAL/YAT) tahmin etmek.
Eski pipeline'a dokunulmadı; v2 bağımsız çalışır ve sadece `data/processed/master_market_data.csv` okur.

## Çalıştırma (proje kökünden, PowerShell)
```powershell
python -X utf8 v2/build_dataset_v2.py          # -> data/processed/features_v2_leakfree.csv
python -X utf8 v2/leakage_audit_v2.py          # pertürbasyon testi, "GEÇTİ" yazmalı
python -X utf8 v2/evaluate_v2.py               # -> reports/v2_baseline_metrics.csv  (~3 dk)

# Canlı 17:00 tahmin motoru (yarının 24 saatlik YAL/YAT yönü)
python -X utf8 v2/predict_tomorrow_v2.py
python -X utf8 v2/predict_tomorrow_v2.py --target-date 2026-09-22 --offline

# Ağ gerektiren yardımcı scriptler:
python -X utf8 v2/download_weather_forecast_history.py   # geçmiş hava TAHMİNLERİ -> data/raw/weather_forecast_hist.csv
python -X utf8 v2/check_kgup_revisions.py snapshot        # her gün ~16:45, birkaç gün
python -X utf8 v2/check_kgup_revisions.py compare         # 2-3 gün sonra
```
Bu klasördeki model sklearn `HistGradientBoostingClassifier`'dır (XGBoost ile aynı aile; analiz ortamında xgboost yoktu).

## Eski pipeline'da bulunan sorunlar
| # | Sorun | Etki |
|---|---|---|
| 1 | Hava: eğitimde **arşiv (gerçekleşen)**, canlıda **tahmin** | Sızıntı + eğitim/canlı uyumsuzluğu |
| 2 | `dminus1_gen_*`: D+1 h saatine D günü h saatinin gerçekleşen üretimi; h ≥ 13 için 17:00'de yok | Sızıntı; canlıda `ffill` ile doldurulduğu için uyumsuzluk |
| 3 | 2025-07 … 2025-11 arası **sistem yönü verisi yok** (~3.400 saat) | Eğitim verisinin büyük kısmı kayıp |
| 4 | `strict_leakage_audit.py` 1 ve 2'yi yakalamıyor | "%100 doğrulandı" iddiası geçersiz |
| 5 | Doğruluk metrikleri saat sayar; saatlerin ~%20'sinde \|SMF−PTF\| ≈ 0 (maliyetsiz) | Model "bedava" saatlerde iyi, pahalı saatlerde yazı-turadan kötü |

## v2'de yapılanlar
- Her feature üç bilgi kuralından birine uyar: D+1 planları (PTF, KGÜP, yük tahmini) / D günü ≤13:00 gerçekleşmeler / D-1 ve öncesi.
- Hedef boşlukları **SMF−PTF işaretinden** kuruldu (SMF>PTF ⇒ YAL, SMF<PTF ⇒ YAT; mevcut veride %100 tutarlı). Test kümesinde sadece resmi yön kullanılır.
- `leakage_audit_v2.py`: 17:00'de bilinemeyecek tüm veriyi rastgele bozar, feature'lar değişmemeli. Negatif kontrol: kasıtlı eklenen iki sızıntıyı her gün yakaladı.
- Hava feature'ları, geçmiş tahmin dosyası gelene kadar **dışarıda**.

## Sonuçlar — 2026 test (6.287 saat, resmi yön + repair)
SpreadW-Acc = doğru tarafta olunan |SMF−PTF| payı (ana metrik; 0,5 ≈ yazı-tura).

| Model | AUC | Acc | SpreadW-Acc |
|---|---|---|---|
| Eski feature seti (sızıntılı, `n=6.125`) | 0,727 | 0,643 | 0,473 |
| Her saat "YAL" | 0,500 | 0,520 | 0,530 |
| Persistence (D-1 aynı saat) | 0,526 | 0,521 | 0,488 |
| v2 HGB, aylık (hava + repair) | 0,718 | 0,663 | 0,496 |
| v2 HGB, \|spread\| ağırlıklı, aylık (havasız, repair) | 0,536 | 0,529 | 0,640 |
| **v2 HGB, \|spread\| ağırlıklı, aylık (hava + repair)** | 0,559 | 0,545 | **0,656** |

Yorum: Ağırlıklı modelin AUC'si düşük, çünkü maliyetsiz saatleri umursamıyor. Portföy kararı için doğru hedef bu.
Olasılıkları kalibre değil (Brier 0,290); canlı çıktıda (`v2/predict_tomorrow_v2.py`) yalnızca yön (YAL/YAT) verilir.

## Açık kalanlar (doğrulama gerekiyor)
- KGÜP'ün sonradan revize edilip edilmediği → `check_kgup_revisions.py` (saat ~16:45'te snapshot alınmalı).
- 13:00 cutoff'unun gerçek yayın gecikmesine göre (SMF, gerçek zamanlı üretim) sıkılaştırılması.
