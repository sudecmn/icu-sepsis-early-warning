"""
guvenlik_taramasi.py — Temel güvenlik taraması (sızma testi DEĞİLDİR).

1) bandit      : proje kodunun statik analizi (.venv ve tests_ekstra hariç)
2) pip-audit   : .venv'de kurulu paketlerde bilinen açıklar (PyPI / OSV veritabanı)
3) SQL injection denemeleri: database.py fonksiyonlarına geçersiz hasta kimliği, tırnak,
   noktalı virgül vb. içeren girdiler verilir. Geçici bir veritabanı kullanılır; panel.db değişmez.
4) Ağ yapılandırması: panel varsayılan ayarlarla (streamlit run app.py) başlatılır; dinlediği
   adres/port, yerel ağ adresinden erişilebilirliği, yabancı Origin'li WebSocket'in reddedilip
   reddedilmediği ve etkin Streamlit güvenlik ayarları kontrol edilir.

bandit ve pip-audit projenin .venv'ine kurulmaz; ayrı bir araç ortamından çalıştırılır:
    python -m venv <arac_venv> && <arac_venv>\\Scripts\\pip install bandit pip-audit
Çalıştırma (proje kökünden):
    .venv\\Scripts\\python.exe tests_ekstra\\guvenlik_taramasi.py --arac-python <arac_venv>\\Scripts\\python.exe
Çıktılar: tests_ekstra/sonuclar/guvenlik.json, bandit.json, pip_audit.json
"""
import argparse
import asyncio
import json
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

PROJE = Path(__file__).resolve().parent.parent
SONUC_DIR = Path(__file__).resolve().parent / "sonuclar"
sys.path.insert(0, str(PROJE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _sunucu  # noqa: E402

PORT = 8598


# ---------------------------------------------------------------- 1) bandit
def bandit_calistir(arac_python):
    cikti = SONUC_DIR / "bandit.json"
    r = subprocess.run([arac_python, "-m", "bandit", "-r", str(PROJE), "-x",
                        f"{PROJE / '.venv'},{PROJE / 'tests_ekstra'},{PROJE / 'notebooks'}",
                        "-f", "json", "-o", str(cikti), "-q"], capture_output=True, text=True, encoding="utf-8")
    veri = json.loads(cikti.read_text(encoding="utf-8"))
    bulgular = [{"dosya": Path(b["filename"]).name, "satir": b["line_number"], "kural": b["test_id"],
                 "ad": b["test_name"], "onem": b["issue_severity"], "guven": b["issue_confidence"],
                 "aciklama": b["issue_text"], "kod": b["code"].strip()[:200]} for b in veri["results"]]
    taranan = sorted(Path(f).name for f in veri["metrics"] if f != "_totals")
    return {"surum": subprocess.run([arac_python, "-m", "bandit", "--version"], capture_output=True,
                                    text=True).stdout.splitlines()[0],
            "taranan_dosyalar": taranan, "satir_sayisi": veri["metrics"]["_totals"]["loc"],
            "bulgular": bulgular, "hatalar": veri.get("errors", [])}


# ---------------------------------------------------------------- 2) pip-audit
def pip_audit_calistir(arac_python):
    cikti = SONUC_DIR / "pip_audit.json"
    site = PROJE / ".venv" / "Lib" / "site-packages"
    r = subprocess.run([arac_python, "-m", "pip_audit", "--path", str(site), "-f", "json", "-o", str(cikti),
                        "--progress-spinner", "off"], capture_output=True, text=True, encoding="utf-8")
    veri = json.loads(cikti.read_text(encoding="utf-8"))
    paketler = veri["dependencies"]
    acik = [{"paket": d["name"], "surum": d["version"], "id": v["id"], "takma_ad": v.get("aliases", []),
             "duzeltilmis_surum": v.get("fix_versions", []), "aciklama": (v.get("description") or "")[:300]}
            for d in paketler for v in d.get("vulns", [])]
    atlanan = [{"paket": d["name"], "surum": d.get("version"), "neden": d.get("skip_reason")}
               for d in paketler if d.get("skip_reason")]
    # "+cpu" gibi yerel sürüm ekli paketler PyPI'de bulunamaz; aynı ana sürümü ayrıca denetle
    ek_denetim = []
    for d in atlanan:
        surum = (d["neden"] or "").rpartition("(")[2].rstrip(")")
        if "+" in surum:
            temel = surum.split("+")[0]
            gecici = Path(tempfile.mkdtemp(prefix="pipaudit_"))
            (gecici / "req.txt").write_text(f"{d['paket']}=={temel}\n", encoding="ascii")
            subprocess.run([arac_python, "-m", "pip_audit", "-r", str(gecici / "req.txt"), "--no-deps", "--disable-pip",
                            "-f", "json", "-o", str(gecici / "o.json"), "--progress-spinner", "off"],
                           capture_output=True, text=True, encoding="utf-8")
            v = json.loads((gecici / "o.json").read_text(encoding="utf-8"))["dependencies"][0]
            ek_denetim.append({"paket": d["paket"], "kurulu": surum, "denetlenen": temel,
                               "acik": [x["id"] for x in v.get("vulns", [])]})
            shutil.rmtree(gecici, ignore_errors=True)
    benzersiz = {}
    for x in acik:
        benzersiz.setdefault((x["paket"], x["surum"], x["id"]), x)
    return {"surum": subprocess.run([arac_python, "-m", "pip_audit", "--version"], capture_output=True,
                                    text=True).stdout.strip(),
            "paket_sayisi": len(paketler), "aciklar": acik, "benzersiz_aciklar": list(benzersiz.values()),
            "atlanan": atlanan, "ek_denetim": ek_denetim, "cikis_kodu": r.returncode, "stderr": r.stderr[-1000:]}


# ---------------------------------------------------------------- 3) SQL injection denemeleri
YUKLER = [
    "' OR '1'='1",
    "' OR 1=1 --",
    "x'; DROP TABLE patient; --",
    "p000001\"); DELETE FROM alarm; --",
    "1; SELECT * FROM model",
    "' UNION SELECT name, sql, 1, 1, 1, 1, 1, 1 FROM sqlite_master --",
    "p001;p002",
    "ğüşiöç'\";--",
    "A" * 10000,
    "p\x00001",
]


def sql_injection_denemeleri():
    import database as db
    gecici = Path(tempfile.mkdtemp(prefix="icu_ews_sqli_"))
    con = db.connect(gecici / "test.db")
    deneme = []

    def kaydet(ad, girdi, beklenen, gozlenen, guvenli):
        deneme.append({"deneme": ad, "girdi": girdi if len(str(girdi)) < 80 else str(girdi)[:40] + f"… ({len(str(girdi))} karakter)",
                       "beklenen": beklenen, "gozlenen": gozlenen, "sonuc": "GÜVENLİ" if guvenli else "SORUNLU"})

    def tablolar():
        return sorted(r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'"))

    def sayilar():
        return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # nosec B608 - sabit tablo adları
                for t in ("patient", "model", "prediction", "alarm", "explanation")}

    # Temel veri: iki gerçek hasta, her birinde bir alarm
    db.add_model(con, "m1", "TCN", "{}")
    for pid in ("p000001", "p000002"):
        db.add_patient(con, pid, "A", 60.0, 1, 0)
        pr = db.save_prediction(con, pid, "m1", 5, 0.5)
        db.save_alarm(con, pr, 0.0388, 3)
    tablo0 = tablolar()

    # a) Kötü niyetli hasta kimliğiyle kayıt: metin olduğu gibi saklanmalı, şema değişmemeli
    for y in YUKLER:
        try:
            db.add_patient(con, y, "A", 50.0, 0, 0)
            sakli = con.execute("SELECT patient_id FROM patient WHERE patient_id=?", (y,)).fetchone()
            ok = sakli is not None and sakli[0] == y and tablolar() == tablo0
            kaydet("add_patient(hasta kimliği)", y, "metin olarak saklanır, SQL çalışmaz",
                   "birebir metin olarak saklandı" if ok else "beklenmeyen", ok)
        except Exception as e:                           # girdiyi reddetmek de güvenli bir sonuçtur
            kaydet("add_patient(hasta kimliği)", y, "metin olarak saklanır ya da reddedilir",
                   f"reddedildi: {type(e).__name__}", tablolar() == tablo0)

    # b) Sorgu: kötü niyetli kimlik başka hastaların alarmlarını döndürmemeli
    for y in YUKLER[:7]:
        try:
            satir = db.alarm_history(con, y)
            ok = all(r["patient_id"] == y for r in satir)
            kaydet("alarm_history(hasta kimliği)", y, "yalnız bu kimliğin alarmları (0 kayıt)", f"{len(satir)} kayıt döndü", ok)
        except Exception as e:
            kaydet("alarm_history(hasta kimliği)", y, "0 kayıt ya da ret", f"reddedildi: {type(e).__name__}", True)

    # c) Var olmayan hasta için tahmin: yabancı anahtar engellemeli
    try:
        db.save_prediction(con, "olmayan_hasta' OR '1'='1", "m1", 1, 0.2)
        kaydet("save_prediction(olmayan hasta)", "olmayan_hasta' OR '1'='1", "yabancı anahtar hatası", "kabul edildi", False)
    except sqlite3.IntegrityError as e:
        kaydet("save_prediction(olmayan hasta)", "olmayan_hasta' OR '1'='1", "yabancı anahtar hatası", f"reddedildi: {e}", True)

    # d) Saat alanına SQL: int() dönüşümü reddetmeli
    try:
        db.save_prediction(con, "p000001", "m1", "1; DROP TABLE prediction", 0.2)
        kaydet("save_prediction(saat)", "1; DROP TABLE prediction", "ret", "kabul edildi", False)
    except (ValueError, TypeError) as e:
        kaydet("save_prediction(saat)", "1; DROP TABLE prediction", "ret", f"reddedildi: {type(e).__name__}", tablolar() == tablo0)

    # e) Alarm durumu alanına SQL: CHECK kısıtı reddetmeli
    for durum in ("appropriate'; DROP TABLE alarm; --", "pending' OR '1'='1", "APPROPRIATE"):
        try:
            db.review_alarm(con, 1, durum)
            kaydet("review_alarm(durum)", durum, "CHECK kısıtı ile ret", "kabul edildi", False)
        except sqlite3.IntegrityError:
            kaydet("review_alarm(durum)", durum, "CHECK kısıtı ile ret", "reddedildi: CHECK constraint", tablolar() == tablo0)

    # f) Alarm kimliğine SQL: başka alarmlar güncellenmemeli
    once = [dict(r) for r in con.execute("SELECT alarm_id, status FROM alarm")]
    for aid in ("1 OR 1=1", "1; UPDATE alarm SET status='unnecessary'"):
        db.review_alarm(con, aid, "unnecessary")
        sonra = [dict(r) for r in con.execute("SELECT alarm_id, status FROM alarm")]
        kaydet("review_alarm(alarm kimliği)", aid, "hiçbir alarm güncellenmez", "değişen alarm yok" if sonra == once else "alarm değişti", sonra == once)
    for aid in ("1 OR 1=1", "0 UNION SELECT name, sql FROM sqlite_master"):
        r = db.alarm_explanation(con, aid)
        kaydet("alarm_explanation(alarm kimliği)", aid, "0 kayıt", f"{len(r)} kayıt", len(r) == 0)

    # g) Klinisyen notu ve açıklama değişken adları: metin olarak saklanmalı
    import pandas as pd
    not_metni = "Not'); DROP TABLE alarm; --"
    db.review_alarm(con, 1, "appropriate", not_metni)
    ok = con.execute("SELECT clinician_note FROM alarm WHERE alarm_id=1").fetchone()[0] == not_metni
    kaydet("review_alarm(klinisyen notu)", not_metni, "metin olarak saklanır", "birebir saklandı" if ok else "beklenmeyen", ok and tablolar() == tablo0)
    db.add_patient(con, "p000003", "A", 50.0, 0, 0)
    pr = db.save_prediction(con, "p000003", "m1", 7, 0.9)
    aid = db.save_alarm(con, pr, 0.0388, 3, pd.DataFrame({"variable": ["HR'); DROP TABLE explanation; --"], "contribution": [0.1]}))
    r = db.alarm_explanation(con, aid)
    ok = len(r) == 1 and r[0]["variable"].startswith("HR');")
    kaydet("save_alarm(SHAP değişken adı)", "HR'); DROP TABLE explanation; --", "metin olarak saklanır", "birebir saklandı" if ok else "beklenmeyen", ok)

    # h) Mantıksal davranışlar (injection değil, bilgi amaçlı)
    tum = len(db.alarm_history(con))
    bos = len(db.alarm_history(con, ""))
    bilgi = [
        {"konu": "alarm_history('') boş kimlik", "gozlenen": f"{bos} kayıt (toplam {tum})",
         "yorum": "Boş metin 'filtre yok' sayılıyor ve TÜM hastaların alarmları dönüyor."
                  if bos == tum and tum > 0 else "Boş kimlik filtreleniyor."},
    ]
    db.review_alarm(con, 999999, "appropriate")
    bilgi.append({"konu": "review_alarm(999999) olmayan alarm", "gozlenen": "hata verilmedi",
                  "yorum": "Olmayan alarm kimliği sessizce yok sayılıyor; çağıran tarafa bilgi verilmiyor."})

    butunluk = con.execute("PRAGMA integrity_check").fetchone()[0]
    fk = con.execute("PRAGMA foreign_key_check").fetchall()
    son = {"tablolar_degismedi": tablolar() == tablo0, "integrity_check": butunluk, "foreign_key_ihlali": len(fk),
           "kayit_sayilari": sayilar()}
    con.close()
    shutil.rmtree(gecici, ignore_errors=True)

    # Kaynak kodda parametresiz (f-string / birleştirme) SQL var mı?
    kaynak = (PROJE / "database.py").read_text(encoding="utf-8")
    import re
    supheli = [s.strip() for s in kaynak.splitlines()
               if re.search(r"execute\(\s*f[\"']|execute\([^)]*%\s|execute\([^)]*\.format\(|execute\([^)]*\+\s*\w", s)]
    return {"denemeler": deneme, "bilgi": bilgi, "son_durum": son, "parametresiz_sql_satirlari": supheli,
            "toplam": len(deneme), "guvenli": sum(d["sonuc"] == "GÜVENLİ" for d in deneme)}


# ---------------------------------------------------------------- 4) ağ yapılandırması
def yerel_ag_adresi():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))     # paket gönderilmez; yalnızca çıkış arayüzü seçilir
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def tcp_acik_mi(adres, port):
    try:
        with socket.create_connection((adres, port), timeout=2):
            return True
    except OSError:
        return False


async def ws_dene(origin):
    from websockets.asyncio.client import connect
    from streamlit.proto.BackMsg_pb2 import BackMsg
    basliklar = {"Origin": origin} if origin else {}
    try:
        async with connect(f"ws://127.0.0.1:{PORT}/_stcore/stream", subprotocols=["streamlit"],
                           additional_headers=basliklar, open_timeout=15) as ws:
            m = BackMsg()
            m.rerun_script.query_string = ""
            await ws.send(m.SerializeToString())
            await asyncio.wait_for(ws.recv(), timeout=60)
            return "kabul edildi (sayfa verisi alındı)"
    except Exception as e:
        kod = getattr(getattr(e, "rcvd", None), "code", None)
        return f"reddedildi ({type(e).__name__}{', kod ' + str(kod) if kod else ''})"


def ag_kontrolu():
    import streamlit
    from streamlit import config as stc
    klasor = _sunucu.kopya_olustur()
    proc = _sunucu.baslat(klasor, PORT)
    sonuc = {"streamlit_surumu": streamlit.__version__, "port": PORT,
             "not": "Panel 'streamlit run app.py' ile varsayılan ayarlarla başlatıldı (yalnızca port 8598'e alındı)."}
    try:
        _sunucu.bekle(PORT)
        sonuc["dinlenen_adresler"] = [a for a, _ in _sunucu.dinleyenler(PORT)]
        lan = yerel_ag_adresi()
        sonuc["yerel_ag_adresi"] = lan
        sonuc["localhost_erisim"] = tcp_acik_mi("127.0.0.1", PORT)
        sonuc["yerel_ag_adresinden_erisim"] = tcp_acik_mi(lan, PORT) if lan else None
        cevap = urlopen(f"http://127.0.0.1:{PORT}/", timeout=30)
        h = {k.lower(): v for k, v in cevap.headers.items()}
        sonuc["guvenlik_basliklari"] = {k: h.get(k, "YOK") for k in
                                        ("x-frame-options", "content-security-policy", "x-content-type-options",
                                         "strict-transport-security", "referrer-policy", "server")}
        sonuc["websocket_origin_yok"] = asyncio.run(ws_dene(None))
        sonuc["websocket_ayni_origin"] = asyncio.run(ws_dene(f"http://127.0.0.1:{PORT}"))
        sonuc["websocket_yabanci_origin"] = asyncio.run(ws_dene("http://kotu-site.example"))
    finally:
        log = _sunucu.durdur(proc, PORT)
        sonuc["sunucu_log_basi"] = log[:1500]
        shutil.rmtree(klasor, ignore_errors=True)
    # Proje klasöründe ve kullanıcı klasöründe config.toml var mı; etkin varsayılanlar
    sonuc["config_toml"] = {"proje/.streamlit/config.toml": (PROJE / ".streamlit" / "config.toml").exists(),
                            "~/.streamlit/config.toml": (Path.home() / ".streamlit" / "config.toml").exists()}
    sonuc["etkin_ayarlar"] = {k: stc.get_option(k) for k in
                              ("server.address", "server.port", "server.enableCORS", "server.enableXsrfProtection",
                               "server.headless", "server.allowedHosts", "server.sslCertFile",
                               "browser.gatherUsageStats", "client.showErrorDetails", "server.enableStaticServing")}
    sonuc["kimlik_dogrulama"] = "app.py'de giriş / yetkilendirme yok (st.login, parola vb. kullanılmıyor)"
    sonuc["guvenlik_duvari"] = guvenlik_duvari()
    return sonuc


def guvenlik_duvari():
    """Windows Defender Güvenlik Duvarı profilleri ve etkin ağ profili (salt okuma)."""
    if sys.platform != "win32":
        return None
    ps = ("Get-NetFirewallProfile | Select-Object Name,Enabled,DefaultInboundAction | ConvertTo-Json -Compress; "
          "'|||'; Get-NetConnectionProfile | Select-Object Name,NetworkCategory | ConvertTo-Json -Compress")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
    try:
        prof, ag = out.split("|||")
        prof, ag = json.loads(prof), json.loads(ag)
        ag = ag if isinstance(ag, list) else [ag]
        kat = {0: "Public", 1: "Private", 2: "DomainAuthenticated"}
        gpo = {0: "kapalı", 1: "açık", 2: "yapılandırılmamış", False: "kapalı", True: "açık"}
        return {"profiller": {p["Name"]: gpo.get(p["Enabled"], p["Enabled"]) for p in prof},
                "bagli_aglar": [{"ad": a["Name"], "profil": kat.get(a["NetworkCategory"], a["NetworkCategory"])} for a in ag]}
    except Exception as e:
        return {"hata": repr(e), "ham": out[:500]}


# ---------------------------------------------------------------- ana
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arac-python", required=True, help="bandit ve pip-audit kurulu Python yorumlayıcısı")
    a = ap.parse_args()
    SONUC_DIR.mkdir(exist_ok=True)
    rapor = {"tarih": time.strftime("%Y-%m-%d %H:%M"), "ad": "Temel güvenlik taraması"}
    print("1) bandit…", flush=True)
    rapor["bandit"] = bandit_calistir(a.arac_python)
    print(f"   {len(rapor['bandit']['bulgular'])} bulgu, taranan: {', '.join(rapor['bandit']['taranan_dosyalar'])}")
    print("2) pip-audit…", flush=True)
    rapor["pip_audit"] = pip_audit_calistir(a.arac_python)
    print(f"   {rapor['pip_audit']['paket_sayisi']} paket, {len(rapor['pip_audit']['aciklar'])} bilinen açık, "
          f"{len(rapor['pip_audit']['atlanan'])} atlanan")
    print("3) SQL injection denemeleri…", flush=True)
    rapor["sql_injection"] = sql_injection_denemeleri()
    print(f"   {rapor['sql_injection']['guvenli']} / {rapor['sql_injection']['toplam']} güvenli; "
          f"son durum {rapor['sql_injection']['son_durum']}")
    print("4) Ağ yapılandırması…", flush=True)
    rapor["ag"] = ag_kontrolu()
    print(f"   dinlenen: {rapor['ag']['dinlenen_adresler']}, yerel ağdan erişim: {rapor['ag']['yerel_ag_adresinden_erisim']}")
    print(f"   WS yabancı origin: {rapor['ag']['websocket_yabanci_origin']}")
    (SONUC_DIR / "guvenlik.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("Kaydedildi:", SONUC_DIR / "guvenlik.json")


if __name__ == "__main__":
    main()
