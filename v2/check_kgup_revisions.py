"""
KGÜP revizyon kontrolü — 17:00'de görülen KGÜP ile sonradan indirilen KGÜP aynı mı?

Risk: Geçmiş KGÜP verisi sonradan çekildiğinde GİP sonrası güncellenmiş hâli gelebilir; 17:00'de
masada olan ise ilk hâlidir. Fark büyükse eğitimdeki d1_kgup_* feature'ları sızıntı içerir.

Adım 1 (her gün ~16:45-17:00, birkaç gün): yarının KGÜP fotoğrafını al
   python -X utf8 v2/check_kgup_revisions.py snapshot
Adım 2 (en az 2-3 gün sonra): aynı günleri yeniden indir ve karşılaştır
   python -X utf8 v2/check_kgup_revisions.py compare
Mevcut src/epias_api.py (EpiasAPI.get_kgup) kullanılır; kimlik bilgileri .env'den okunur.
Not: Bu oturumda ağ erişimi olmadığı için ÇALIŞTIRILIP TEST EDİLMEDİ.
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.epias_api import EpiasAPI  # noqa: E402

SNAP_DIR = ROOT / "data" / "raw" / "kgup_snapshots"


def day_range(d):
    return f"{d}T00:00:00+03:00", f"{d}T23:00:00+03:00"


def snapshot():
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    target = (now + timedelta(days=1)).strftime("%Y-%m-%d")
    data = EpiasAPI().get_kgup(*day_range(target))
    f = SNAP_DIR / f"kgup_{target}_taken_{now:%Y%m%d_%H%M}.json"
    f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"Fotoğraf kaydedildi: {f.name}  (saat {now:%H:%M}; 17:00'den sonraysa karşılaştırma anlamını yitirir)")


def compare():
    api = EpiasAPI()
    rows = []
    for f in sorted(SNAP_DIR.glob("kgup_*_taken_*.json")):
        target = f.name.split("_")[1]
        snap = pd.DataFrame(json.loads(f.read_text(encoding="utf-8")).get("items", []))
        now = pd.DataFrame(api.get_kgup(*day_range(target)).get("items", []))
        if snap.empty or now.empty:
            print(f"{target}: veri yok, atlandı")
            continue
        j = snap.merge(now, on="date", suffixes=("_17", "_sonra"))
        d = (j["toplam_sonra"] - j["toplam_17"])
        rows.append({"hedef_gun": target, "fotograf": f.name.split("taken_")[1][:-5],
                     "ort_mutlak_fark_MWh": d.abs().mean(), "max_mutlak_fark_MWh": d.abs().max(),
                     "ort_toplam_MWh": j["toplam_17"].mean()})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False) if len(res) else "Karşılaştırılacak fotoğraf yok.")
    if len(res):
        rel = (res["ort_mutlak_fark_MWh"] / res["ort_toplam_MWh"]).mean()
        print(f"\nOrtalama göreli fark: {rel:.3%}  ->  "
              + ("ÖNEMSİZ (<%0.5) — mevcut KGÜP verisi güvenle kullanılabilir" if rel < 0.005
                 else "ÖNEMLİ — geçmiş KGÜP revize edilmiş; ilk versiyon verisi gerekli"))


if __name__ == "__main__":
    {"snapshot": snapshot, "compare": compare}[sys.argv[1] if len(sys.argv) > 1 else "snapshot"]()
