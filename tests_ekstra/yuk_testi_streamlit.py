"""
yuk_testi_streamlit.py — Streamlit paneli için yük testi.

1, 3 ve 5 eşzamanlı tarayıcı oturumunu simüle eder ve sayfa yanıt süresini ölçer.
Her sanal oturum bir tarayıcının yaptığını tekrarlar:
  1) GET /                       → HTML iskeleti (statik)
  2) WebSocket /_stcore/stream   → "streamlit" alt protokolüyle yeni oturum
  3) BackMsg.rerun_script        → app.py bu oturum için baştan sona çalışır
  4) ForwardMsg.script_finished  → sayfa tamamlandı
Ölçülen süreler: HTML yanıtı, ilk içerik (ilk "delta" mesajı) ve tam sayfa (script_finished).
Ayrıca sayfada hata (exception) öğesi olup olmadığı ve sunucu sürecinin en yüksek belleği kaydedilir.

Gerçek bir tarayıcı JavaScript'i çalıştırıp grafikleri çizer; bu süre ölçüme dahil değildir.
Ölçülen, sunucu tarafının sayfayı üretme süresidir.

Sunucu projenin geçici bir kopyasından 8599 portunda başlatılır (bkz. _sunucu.py); projedeki
panel.db değişmez, çalışan bir panel (8501) varsa etkilenmez.

Çalıştırma (proje kökünden):  .venv\\Scripts\\python.exe tests_ekstra\\yuk_testi_streamlit.py
Çıktı: tests_ekstra/sonuclar/streamlit_yuk.json
"""
import asyncio
import json
import shutil
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from websockets.asyncio.client import connect
from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _sunucu  # noqa: E402

PORT = 8599
OTURUMLAR = [1, 3, 5]
TEKRAR = 5
SONUC_DIR = Path(__file__).resolve().parent / "sonuclar"


def _html_getir():
    a = time.perf_counter()
    govde = urlopen(f"http://127.0.0.1:{PORT}/", timeout=60).read()
    return time.perf_counter() - a, len(govde)


async def oturum(zaman_asimi=900):
    """Tek bir tarayıcı oturumu. Süreler saniye cinsinden."""
    a = time.perf_counter()
    html_sn, _ = await asyncio.to_thread(_html_getir)
    sonuc = {"html_sn": html_sn, "ilk_icerik_sn": None, "tam_sayfa_sn": None,
             "mesaj": 0, "bayt": 0, "hata_ogesi": 0, "bitis": None}
    b = time.perf_counter()
    async with connect(f"ws://127.0.0.1:{PORT}/_stcore/stream", subprotocols=["streamlit"],
                       max_size=None, open_timeout=60) as ws:
        msg = BackMsg()
        msg.rerun_script.query_string = ""
        msg.rerun_script.page_script_hash = ""
        await ws.send(msg.SerializeToString())
        while True:
            veri = await asyncio.wait_for(ws.recv(), timeout=zaman_asimi)
            fm = ForwardMsg()
            fm.ParseFromString(veri)
            sonuc["mesaj"] += 1
            sonuc["bayt"] += len(veri)
            tur = fm.WhichOneof("type")
            if tur == "delta":
                if sonuc["ilk_icerik_sn"] is None:
                    sonuc["ilk_icerik_sn"] = html_sn + time.perf_counter() - b
                if fm.delta.WhichOneof("type") == "new_element" and fm.delta.new_element.WhichOneof("type") == "exception":
                    sonuc["hata_ogesi"] += 1
                    sonuc.setdefault("hata_metni", fm.delta.new_element.exception.message[:300])
            elif tur == "script_finished":
                sonuc["tam_sayfa_sn"] = time.perf_counter() - a
                sonuc["bitis"] = ForwardMsg.ScriptFinishedStatus.Name(fm.script_finished)
                break
    return sonuc


async def es_zamanli(n):
    a = time.perf_counter()
    sonuclar = await asyncio.gather(*(oturum() for _ in range(n)), return_exceptions=True)
    duvar = time.perf_counter() - a
    hatalar = [repr(s) for s in sonuclar if isinstance(s, BaseException)]
    return [s for s in sonuclar if not isinstance(s, BaseException)], hatalar, duvar


def ozet(liste, anahtar):
    v = np.array([s[anahtar] for s in liste if s.get(anahtar) is not None]) * 1000
    if not len(v):
        return {}
    return {"ort_ms": float(v.mean()), "p95_ms": float(np.percentile(v, 95)), "en_kotu_ms": float(v.max())}


def main():
    SONUC_DIR.mkdir(exist_ok=True)
    klasor = _sunucu.kopya_olustur()
    proc = _sunucu.baslat(klasor, PORT)
    rapor = {"tarih": time.strftime("%Y-%m-%d %H:%M"), "port": PORT, "tekrar": TEKRAR}
    try:
        rapor["sunucu_acilis_sn"] = _sunucu.bekle(PORT)
        pid = _sunucu.dinleyenler(PORT)[0][1]
        rapor["bellek_acilista_mb"] = _sunucu.surec_bellek_mb(pid)[0]

        print("Soğuk başlangıç: ilk oturum (model yükleme + tüm test kümesi için risk hesabı)…", flush=True)
        ilk = asyncio.run(oturum())
        rapor["soguk_baslangic"] = ilk
        print(f"  tam sayfa {ilk['tam_sayfa_sn']:.1f} sn, bitiş: {ilk['bitis']}, hata öğesi: {ilk['hata_ogesi']}", flush=True)

        rapor["olcumler"] = []
        for n in OTURUMLAR:
            tum, hatalar, duvarlar = [], [], []
            for _ in range(TEKRAR):
                s, h, d = asyncio.run(es_zamanli(n))
                tum += s
                hatalar += h
                duvarlar.append(d)
            satir = {"eszamanli_oturum": n, "olcum_sayisi": len(tum),
                     "html": ozet(tum, "html_sn"), "ilk_icerik": ozet(tum, "ilk_icerik_sn"),
                     "tam_sayfa": ozet(tum, "tam_sayfa_sn"),
                     "tur_suresi_ort_ms": float(np.mean(duvarlar) * 1000),
                     "basarisiz_baglanti": len(hatalar), "baglanti_hatalari": hatalar[:3],
                     "hata_ogesi_olan_oturum": sum(s["hata_ogesi"] > 0 for s in tum),
                     "hata_ornekleri": sorted({s["hata_metni"] for s in tum if "hata_metni" in s})[:3],
                     "basarili_bitis": sum(s["bitis"] == "FINISHED_SUCCESSFULLY" for s in tum),
                     "sayfa_boyutu_kb": float(np.mean([s["bayt"] for s in tum]) / 1024) if tum else None,
                     "sunucu_tepe_bellek_mb": _sunucu.surec_bellek_mb(pid)[1]}
            rapor["olcumler"].append(satir)
            print(f"{n} oturum: tam sayfa ort {satir['tam_sayfa'].get('ort_ms', float('nan')):.0f} ms, "
                  f"p95 {satir['tam_sayfa'].get('p95_ms', float('nan')):.0f} ms | ilk içerik ort "
                  f"{satir['ilk_icerik'].get('ort_ms', float('nan')):.0f} ms | başarılı {satir['basarili_bitis']}/{n * TEKRAR}"
                  f" | hata öğeli oturum {satir['hata_ogesi_olan_oturum']} | bağlantı hatası {len(hatalar)}", flush=True)
    finally:
        log = _sunucu.durdur(proc, PORT)
        rapor["sunucu_logunda_traceback"] = _sunucu.traceback_var_mi(log)
        rapor["sunucu_log_son"] = log[-3000:]
        shutil.rmtree(klasor, ignore_errors=True)
    (SONUC_DIR / "streamlit_yuk.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Sunucu logunda Traceback:", "VAR" if rapor["sunucu_logunda_traceback"] else "yok")
    print("Kaydedildi:", SONUC_DIR / "streamlit_yuk.json")


if __name__ == "__main__":
    main()
