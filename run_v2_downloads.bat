@echo off
cd /d "%~dp0"
if not exist reports mkdir reports
(
echo === BASLANGIC %date% %time%
where python
python --version
echo --- HAVA TAHMINI INDIRME ---
python -X utf8 v2\download_weather_forecast_history.py
echo --- KGUP FOTOGRAF ---
python -X utf8 v2\check_kgup_revisions.py snapshot
echo === BITIS %date% %time%
) > reports\v2_run_log.txt 2>&1
