"""
rapor_olustur.py — sonuclar/*.json dosyalarından tests_ekstra/test_sonuclari.md raporunu üretir.

Çalıştırma (proje kökünden):  .venv\\Scripts\\python.exe tests_ekstra\\rapor_olustur.py
"""
import json
from collections import Counter
from pathlib import Path

KLASOR = Path(__file__).resolve().parent
SONUC = KLASOR / "sonuclar"


def oku(ad):
    return json.loads((SONUC / ad).read_text(encoding="utf-8"))


def tablo(basliklar, satirlar):
    out = ["| " + " | ".join(basliklar) + " |", "|" + "|".join("---" for _ in basliklar) + "|"]
    out += ["| " + " | ".join(str(h) for h in s) + " |" for s in satirlar]
    return "\n".join(out)


def ms(v):
    return f"{v:.0f}" if v is not None else "—"


def main():
    c, s, g = oku("cekirdek_yuk.json"), oku("streamlit_yuk.json"), oku("guvenlik.json")
    o = c["ortam"]
    md = []
    md.append("# Test sonuçları: performans, yük ve temel güvenlik taraması\n")
    md.append(f"Sepsis erken uyarı paneli (Streamlit + SQLite + PyTorch CPU). Ölçüm tarihi: {c['tarih']} (çekirdek), "
              f"{s['tarih']} (Streamlit), {g['tarih']} (güvenlik).\n")
    md.append(f"**Ortam:** {o['islemci']}, {o['mantiksal_cekirdek']} mantıksal çekirdek · Python {o['python']} · "
              f"torch {o.get('torch', '?')} · Streamlit {g['ag']['streamlit_surumu']} · Windows 11. "
              "İstemci ve sunucu aynı bilgisayarda çalıştı.\n")
    md.append("Testler mevcut kodu değiştirmez. Streamlit testleri projenin geçici bir kopyasından başlatılan sunucuyla "
              "yapıldı; projedeki `panel.db` dosyasına kayıt yazılmadı.\n")

    # ------------------------------------------------------------ 1
    m0 = c["olcumler"][0]
    md.append("## 1. Çekirdek (core.py) performans / yük testi\n")
    md.append(f"Her eşzamanlılık düzeyinde aynı **{m0['tekrar_basina_hasta']} test hastası** (seed 0; "
              f"{m0['hasta_saat_min']}–{m0['hasta_saat_max']} saat, ortalama {m0['hasta_saat_ort']:.0f} saat) "
              f"**{m0['tekrar']} kez** işlendi. Bu, düzey başına {m0['olcum_sayisi']} ölçüm eder. Hasta başına süre şunları kapsar: "
              "`preprocess` + `risk` + son saat için `explain` (SHAP). Eşzamanlılık, Streamlit'teki gibi tek bir "
              "`SepsisSystem` nesnesini paylaşan iş parçacıklarıyla sağlandı. Her düzey ayrı bir süreçte çalıştı. "
              f"Bellek, sürecin en yüksek çalışma kümesidir (Windows *Peak Working Set*). torch iş parçacığı sayısı: "
              f"{m0['torch_is_parcacigi']}.\n")
    md.append(tablo(["Eşzamanlı hasta", "Ort. süre (ms)", "p50 (ms)", "p95 (ms)", "En kötü (ms)",
                     "Hasta / sn (ort ± ss)", "Model yüklü bellek (MB)", "En yüksek bellek (MB)"],
                    [[r["eszamanli_hasta"], ms(r["ort_ms"]), ms(r["p50_ms"]), ms(r["p95_ms"]), ms(r["en_kotu_ms"]),
                      f"{r['hasta_per_sn_ort']:.2f} ± {r['hasta_per_sn_ss']:.2f}", ms(r["bellek_yuklu_mb"]),
                      ms(r["tepe_bellek_mb"])] for r in c["olcumler"]]))
    en_iyi = max(c["olcumler"], key=lambda r: r["hasta_per_sn_ort"])
    md.append(f"\n- Saniyedeki hasta sayısı en yüksek **{en_iyi['eszamanli_hasta']} eşzamanlı hastada** "
              f"({en_iyi['hasta_per_sn_ort']:.1f} hasta/sn). Daha fazla eşzamanlılık verimi artırmıyor, yalnızca "
              "bekleme süresini uzatıyor.")
    son = c["olcumler"][-1]
    md.append(f"- {son['eszamanli_hasta']} eşzamanlı hastada ortalama süre {ms(son['ort_ms'])} ms, p95 değeri "
              f"{ms(son['p95_ms'])} ms. Verimin standart sapması da büyüyor ({son['hasta_per_sn_ss']:.2f}). Bunun nedeni şu: "
              f"her torch çağrısı {son['torch_is_parcacigi']} iş parçacığı açıyor. "
              f"{son['eszamanli_hasta']} × {son['torch_is_parcacigi']} iş parçacığı, {o['mantiksal_cekirdek']} "
              "mantıksal çekirdeği aşıyor (CPU aşırı yüklenmesi).")
    md.append(f"- Tek hastada ortalama {ms(m0['ort_ms'])} ms ölçüldü; `test_core.py`'deki < 1 sn ölçütü rahatça "
              "sağlanıyor. Bellek, eşzamanlı hasta sayısıyla birlikte artıyor (SHAP, referans kümesinin tamamı için "
              "gradyan hesaplıyor).\n")

    # ------------------------------------------------------------ 2
    sg = s["soguk_baslangic"]
    md.append("## 2. Streamlit yük testi\n")
    md.append("Her sanal oturum bir tarayıcının yaptıklarını tekrarlar. Önce `GET /` ile HTML iskeleti alınır. "
              "Ardından `/_stcore/stream` WebSocket'i `streamlit` alt protokolüyle açılır. Oturum `rerun_script` "
              "isteği gönderir ve `script_finished` mesajını bekler. Ölçülen üç süre var. **HTML**, iskeletin "
              "gelme süresidir. **İlk içerik**, ilk `delta` mesajının gelme süresidir. **Tam sayfa**, app.py'nin bu "
              "oturum için sonuna kadar çalışma süresidir. Tarayıcının grafikleri çizme süresi bunlara dahil değildir. "
              f"Her düzey **{s['tekrar']} kez** tekrarlandı ve her turda oturumlar aynı anda başlatıldı. Sayfa, "
              "varsayılan ayarlarla açılan ana ekrandır (değerlendirme modu açık, ilk hasta, saat 0).\n")
    md.append(f"**Soğuk başlangıç (sunucu açıldıktan sonraki ilk oturum):** tam sayfa **{sg['tam_sayfa_sn']:.1f} sn**, "
              f"ilk içerik {sg['ilk_icerik_sn']:.1f} sn. Bu sürenin çoğu, test kümesindeki tüm hastaların riskinin "
              "bir kez hesaplanmasıdır (`cohort_risks`); sonraki oturumlar önbellekten yararlanır. "
              f"Sunucunun açılması {s['sunucu_acilis_sn']:.1f} sn sürdü.\n")
    md.append(tablo(["Eşzamanlı oturum", "Ölçüm", "HTML ort / p95 (ms)", "İlk içerik ort / p95 (ms)",
                     "Tam sayfa ort / p95 (ms)", "En kötü (ms)", "Başarılı", "Hata öğesi", "Sunucu en yüksek bellek (MB)"],
                    [[r["eszamanli_oturum"], r["olcum_sayisi"], f"{ms(r['html']['ort_ms'])} / {ms(r['html']['p95_ms'])}",
                      f"{ms(r['ilk_icerik']['ort_ms'])} / {ms(r['ilk_icerik']['p95_ms'])}",
                      f"{ms(r['tam_sayfa']['ort_ms'])} / {ms(r['tam_sayfa']['p95_ms'])}", ms(r["tam_sayfa"]["en_kotu_ms"]),
                      f"{r['basarili_bitis']}/{r['olcum_sayisi'] + r['basarisiz_baglanti']}", r["hata_ogesi_olan_oturum"],
                      ms(r["sunucu_tepe_bellek_mb"])] for r in s["olcumler"]]))
    tek = s["olcumler"][0]["tam_sayfa"]["ort_ms"]
    md.append(f"\n- Bütün oturumlar `FINISHED_SUCCESSFULLY` ile bitti. Hiçbir sayfada hata öğesi oluşmadı ve sunucu "
              f"logunda Traceback {'**VAR**' if s['sunucu_logunda_traceback'] else 'yok'}. Sayfa başına yaklaşık "
              f"{s['olcumler'][0]['sayfa_boyutu_kb']:.0f} KB veri gönderildi.")
    md.append(f"- Tam sayfa süresi oturum sayısıyla neredeyse doğrusal artıyor: 1 oturumda {ms(tek)} ms, 5 oturumda "
              f"{ms(s['olcumler'][-1]['tam_sayfa']['ort_ms'])} ms. Streamlit oturumları aynı Python sürecinde "
              "çalışıyor ve Python'ın GIL kilidi yüzünden fiilen sırayla işleniyor.")
    md.append("- Ölçülen şey tek bir sayfa yüklemesidir. **▶ Başla** ile akış açıldığında her oturum, seçilen hızda "
              "(varsayılan saniyede 5 saat) sayfayı sürekli yeniden çalıştırır. Bu nedenle aynı anda akış yapan "
              "birkaç oturum, bu tablodakinden çok daha fazla yük oluşturur ve akış seçilen hızın gerisinde kalabilir.\n")

    # ------------------------------------------------------------ 3
    b, pa, sq, ag = g["bandit"], g["pip_audit"], g["sql_injection"], g["ag"]
    md.append("## 3. Temel güvenlik taraması\n")
    md.append("> Bu bölüm bir **temel güvenlik taramasıdır**, sızma testi değildir. Otomatik araçlarla statik analiz "
              "ve bağımlılık kontrolü yapıldı, veritabanı katmanı kontrollü girdilerle denendi ve ağ yapılandırması "
              "incelendi. Saldırgan bakış açısıyla elle yapılan kapsamlı bir deneme yapılmadı.\n")
    md.append("bandit ve pip-audit, projenin `.venv`'ine kurulmadı; ayrı bir araç ortamından çalıştırıldı.\n")

    md.append(f"### 3.1 Statik analiz (bandit {b['surum'].split()[-1] if b['surum'] else ''})\n")
    md.append(f"Taranan dosyalar: {', '.join('`' + f + '`' for f in b['taranan_dosyalar'])} ({b['satir_sayisi']} satır). "
              "`.venv`, `notebooks` ve `tests_ekstra` tarama dışında tutuldu.\n")
    if b["bulgular"]:
        md.append(tablo(["Dosya:satır", "Kural", "Önem / güven", "Açıklama"],
                        [[f"`{x['dosya']}:{x['satir']}`", f"{x['kural']} ({x['ad']})", f"{x['onem']} / {x['guven']}",
                          x["aciklama"]] for x in b["bulgular"]]))
    else:
        md.append("Bulgu yok.")
    md.append("\nbandit başka bir sorun bulmadı: `eval`/`exec`, `pickle`, `subprocess`, sabit kodlanmış parola ya da "
              "metin birleştirerek kurulan SQL yok.\n")

    md.append(f"### 3.2 Bağımlılık açıkları (pip-audit {pa['surum'].split()[-1] if pa['surum'] else ''})\n")
    say = Counter((x["paket"], x["surum"]) for x in pa["benzersiz_aciklar"])
    duz = {}
    for x in pa["benzersiz_aciklar"]:
        duz.setdefault((x["paket"], x["surum"]), set()).update(x["duzeltilmis_surum"])
    md.append(f"`.venv` içindeki {pa['paket_sayisi']} paket denetlendi. pip-audit {len(pa['aciklar'])} kayıt bildirdi. "
              f"Tekrarlar ayıklanınca **{len(pa['benzersiz_aciklar'])} benzersiz açık** kalıyor ve bunların hepsi "
              f"**{len(say)} pakette**.\n")
    rol = {"filelock": "torch'un dolaylı bağımlılığı (dosya kilitleme); panel kodu doğrudan kullanmıyor",
           "pip": "paket kurulum aracı; panel çalışırken kullanılmıyor",
           "setuptools": "paket kurulum aracı; panel çalışırken kullanılmıyor"}
    surum_sirala = lambda v: tuple(int(p) if p.isdigit() else 0 for p in v.split("."))
    md.append(tablo(["Paket", "Kurulu sürüm", "Benzersiz açık", "Tümünü kapatan sürüm", "Paneldeki rolü"],
                    [[p, v, n, max(duz[(p, v)], key=surum_sirala) if duz[(p, v)] else "—", rol.get(p, "—")]
                     for (p, v), n in sorted(say.items(), key=lambda t: -t[1])]))
    for e in pa.get("ek_denetim", []):
        md.append(f"\n`{e['paket']} {e['kurulu']}` PyPI'de bu adla bulunmadığı için pip-audit onu atladı. Aynı ana sürüm "
                  f"(`{e['paket']}=={e['denetlenen']}`) ayrıca denetlendi: "
                  f"{'bilinen açık yok' if not e['acik'] else ', '.join(e['acik'])}.")
    md.append("\nAçık kimliklerinin tam listesi `tests_ekstra/sonuclar/pip_audit.json` dosyasında. "
              "streamlit, pandas, numpy, pyarrow, plotly, protobuf, uvicorn, starlette ve websockets için bilinen "
              "açık bulunmadı.\n")

    md.append("### 3.3 SQL injection denemeleri (database.py)\n")
    md.append("Geçici bir veritabanında iki hasta ve iki alarm oluşturuldu. Ardından database.py'nin dışarıya açık "
              "fonksiyonlarına tırnak, noktalı virgül, `OR 1=1`, `UNION SELECT`, `DROP TABLE`, NUL karakteri ve "
              "10.000 karakterlik girdiler verildi. Bir deneme iki koşulla **güvenli** sayıldı: girdi ya olduğu gibi "
              "metin olarak saklanmalı ya da reddedilmeli, ayrıca şema ve başka kayıtlar değişmemeli.\n")
    gruplar = {}
    for d in sq["denemeler"]:
        gr = gruplar.setdefault(d["deneme"], {"n": 0, "ok": 0, "gozlenen": Counter(), "beklenen": d["beklenen"]})
        gr["n"] += 1
        gr["ok"] += d["sonuc"] == "GÜVENLİ"
        gr["gozlenen"][d["gozlenen"].split(":")[0]] += 1
    md.append(tablo(["Fonksiyon (alan)", "Deneme", "Beklenen", "Gözlenen", "Sonuç"],
                    [[f"`{k}`", v["n"], v["beklenen"], "; ".join(f"{a} ({n})" if v["n"] > 1 else a for a, n in v["gozlenen"].items()),
                      f"{v['ok']}/{v['n']} güvenli"] for k, v in gruplar.items()]))
    sd = sq["son_durum"]
    md.append(f"\n**Toplam: {sq['guvenli']} / {sq['toplam']} deneme güvenli.** Denemelerden sonra tablolar "
              f"{'değişmedi' if sd['tablolar_degismedi'] else 'DEĞİŞTİ'}, `PRAGMA integrity_check` = `{sd['integrity_check']}`, "
              f"yabancı anahtar ihlali sayısı {sd['foreign_key_ihlali']}. database.py'deki bütün sorgular `?` "
              "parametreleriyle yazılmış; f-string ya da birleştirme ile kurulan SQL satırı "
              f"{'yok' if not sq['parametresiz_sql_satirlari'] else 'VAR: ' + str(sq['parametresiz_sql_satirlari'])}. "
              "Ayrıca panelde kullanıcı serbest metin girmiyor; hasta kimliği bir listeden seçiliyor.\n")
    md.append("Bilgi amaçlı gözlemler (injection değil, mantıksal davranış):\n")
    for x in sq["bilgi"]:
        md.append(f"- `{x['konu']}` → {x['gozlenen']}. {x['yorum']}")
    md.append("- Hasta kimliğinin biçimi doğrulanmıyor: NUL karakteri ya da 10.000 karakterlik kimlik de kaydediliyor.\n")

    md.append("### 3.4 Port, adres ve sunucu ayarları\n")
    md.append(f"Panel `streamlit run app.py` ile varsayılan ayarlarla başlatıldı (test için yalnızca port {ag['port']} "
              "seçildi). Projede ve kullanıcı klasöründe `.streamlit/config.toml` yok, yani tüm ayarlar varsayılan.\n")
    gd = ag.get("guvenlik_duvari") or {}
    prof = gd.get("profiller", {})
    aglar = ", ".join(f"{a['ad']} ({a['profil']})" for a in gd.get("bagli_aglar", []))
    md.append(tablo(["Kontrol", "Sonuç", "Değerlendirme"], [
        ["Dinlenen adres", ", ".join(f"`{a}`" for a in ag["dinlenen_adresler"]) + " (varsayılan port 8501)",
         "Tüm ağ arayüzleri dinleniyor; yalnız bu bilgisayar değil"],
        ["Yerel ağ adresinden bağlantı", f"{ag['yerel_ag_adresi']}:{ag['port']} → "
         f"{'bağlantı kabul edildi' if ag['yerel_ag_adresinden_erisim'] else 'kapalı'}", "Panel ağ arayüzünden erişilebilir"],
        ["Windows Güvenlik Duvarı", ", ".join(f"{k}: {v}" for k, v in prof.items()) or "—",
         f"Bağlı ağ: {aglar or '—'}. Bu ağın profilinde güvenlik duvarı kapalı"],
        ["Kimlik doğrulama", "yok", "Panele ulaşan herkes alarmları görebilir ve geri bildirim yazabilir"],
        ["HTTPS", "yok (`server.sslCertFile` boş)", "Trafik şifresiz"],
        ["XSRF koruması", str(ag["etkin_ayarlar"]["server.enableXsrfProtection"]), "Açık (iyi)"],
        ["CORS koruması", str(ag["etkin_ayarlar"]["server.enableCORS"]), "Açık (iyi)"],
        ["WebSocket, yabancı Origin", ag["websocket_yabanci_origin"], "Başka bir siteden bağlantı engelleniyor (iyi)"],
        ["WebSocket, Origin yok", ag["websocket_origin_yok"], "Tarayıcı dışı istemciler bağlanabiliyor (Streamlit'in tasarımı)"],
        ["Hata ayrıntısı", f"`client.showErrorDetails = {ag['etkin_ayarlar']['client.showErrorDetails']}`",
         "Hata olursa tarayıcıda Traceback ve dosya yolları görünür"],
        ["Kullanım istatistiği", f"`browser.gatherUsageStats = {ag['etkin_ayarlar']['browser.gatherUsageStats']}`",
         "Streamlit'e anonim kullanım istatistiği gönderiliyor (hasta verisi değil)"],
        ["Güvenlik başlıkları", ", ".join(f"{k}: {v}" for k, v in ag["guvenlik_basliklari"].items() if k != "server"),
         "Clickjacking / MIME koruması başlıkları yok"],
    ]))
    md.append("\n")

    # ------------------------------------------------------------ 4
    md.append("## 4. Bulgular ve düzeltme önerileri\n")
    md.append("Mevcut kodda hiçbir değişiklik yapılmadı. Aşağıdakiler öneridir ve uygulanmaları onaya bağlıdır.\n")
    md.append(tablo(["#", "Önem", "Bulgu", "Öneri"], [
        ["G1", "Yüksek", "Panel tüm ağ arayüzlerini dinliyor (`0.0.0.0` / `::`). Kimlik doğrulama yok. Bağlı olunan "
         "ağda (Ortak profil) Windows Güvenlik Duvarı kapalı. Bu durumda aynı ağdaki herkes paneli açabilir, alarm "
         "geri bildirimini değiştirebilir ve `panel.db`'ye kayıt yazdırabilir. Kullanılan veri açık PhysioNet verisi "
         "olduğu için gizlilik etkisi şimdilik sınırlı; gerçek hasta verisiyle bu kabul edilemez.",
         "Proje köküne `.streamlit/config.toml` ekleyip `[server]` altına `address = \"127.0.0.1\"` yazmak (ya da "
         "`streamlit run app.py --server.address 127.0.0.1` ile başlatmak). Windows Güvenlik Duvarı'nı Ortak profilde "
         "açmak. Ağdan erişim gerçekten gerekiyorsa kimlik doğrulama (`st.login` / OIDC) ve HTTPS sağlayan bir ters "
         "vekil (reverse proxy) kullanmak."],
        ["G2", "Orta", "`client.showErrorDetails = full`: bir hata olursa Traceback, dosya yolları ve kod satırları "
         "tarayıcıda görünür.", "`config.toml` içinde `[client]` altına `showErrorDetails = \"type\"` (ya da `\"none\"`) yazmak."],
        ["G3", "Düşük", "bandit B614: `core.py:109` satırında `torch.load` çağrısında `weights_only` belirtilmemiş. "
         "Kurulu torch 2.15'te varsayılan `weights_only=True` olduğu için şu an güvenli. Ancak `requirements.txt` "
         "`torch>=2.2` sürümlerine izin veriyor. 2.2–2.5 sürümlerinde varsayılan `False`; bu sürümlerde değiştirilmiş "
         "bir model dosyası kod çalıştırabilir.",
         "`torch.load(..., weights_only=True)` değerini açıkça yazmak (model ve çıktı değişmez) ya da "
         "`requirements.txt` içinde `torch>=2.6` istemek."],
        ["G4", "Düşük", "Bağımlılık açıkları: filelock 4.2.4 (30), pip 24.0 (6), setuptools 78.1.0 (3). pip ve "
         "setuptools panel çalışırken kullanılmıyor. filelock torch tarafından dolaylı olarak kullanılıyor. "
         "`requirements.txt` yalnızca alt sınır veriyor; kurulum tekrar edilebilir değil.",
         "`.venv\\Scripts\\python.exe -m pip install -U filelock pip setuptools` komutunu çalıştırıp iki test "
         "dosyasını yeniden çalıştırmak. Ayrıca `pip freeze > requirements-lock.txt` ile tam sürümleri saklamak."],
        ["G5", "Düşük", "HTTP güvenlik başlıkları (X-Frame-Options, CSP, X-Content-Type-Options) ve HTTPS yok.",
         "Yalnız yerelde kullanılacaksa G1 yeterli. Ağa açılacaksa başlıkları ve HTTPS'i ters vekilde eklemek."],
        ["G6", "Düşük", "`browser.gatherUsageStats = true`: Streamlit'e anonim kullanım istatistiği gönderiliyor.",
         "`config.toml` içinde `[browser]` altına `gatherUsageStats = false` yazmak."],
        ["G7", "Düşük", "Tek SQLite bağlantısı (`check_same_thread=False`, `st.cache_resource`) tüm oturumlar arasında "
         "kilitsiz paylaşılıyor. Yük testindeki 45 oturumda hata çıkmadı; ancak eşzamanlı yazmalar arttıkça "
         "`database is locked` ya da imleç hataları görülebilir.",
         "Yazma işlemlerini bir `threading.Lock` ile sarmak ya da her oturum için ayrı bağlantı açmak."],
        ["G8", "Bilgi", f"SQL injection: {sq['guvenli']}/{sq['toplam']} deneme güvenli; tüm sorgular parametreli. "
         "Mantıksal kenar durumları: `alarm_history('')` tüm hastaların alarmlarını döndürüyor, `review_alarm` "
         "olmayan kimlikte sessiz kalıyor, hasta kimliğinin biçimi doğrulanmıyor.",
         "`if patient_id:` yerine `if patient_id is not None:` yazmak; `review_alarm` içinde `rowcount == 0` "
         "kontrolü eklemek; isteğe bağlı olarak kimlik biçimini doğrulamak (ör. `^p\\d{6}$`)."],
        ["G9", "Bilgi (performans)", f"Çekirdekte verim {en_iyi['eszamanli_hasta']} eşzamanlı hastada doyuyor. "
         f"{son['eszamanli_hasta']} hastada p95 {ms(son['p95_ms'])} ms'ye çıkıyor (CPU aşırı yüklenmesi). Streamlit'te "
         f"soğuk başlangıç {sg['tam_sayfa_sn']:.0f} sn.",
         "Gerekirse `torch.set_num_threads(2)` gibi bir sınırlamanın etkisini ölçmek. Ayrıca test kümesi risklerini "
         "bir kez dosyaya kaydedip açılışta okumak ya da sunucu açılırken önbelleği ısıtmak."],
    ]))
    md.append("\n## 5. Yöntem notları ve sınırlılıklar\n")
    md.append("- İstemci ile sunucu aynı bilgisayarda çalıştı. Ağ gecikmesi ve tarayıcıda çizim süresi ölçüme dahil değil.")
    md.append("- Streamlit oturumları gerçek tarayıcı yerine Streamlit'in WebSocket/protobuf protokolüyle simüle edildi. "
              "Sunucu açısından bu, bir tarayıcının sayfayı açmasıyla aynı işi yaptırır.")
    md.append("- Bellek değerleri Windows *Working Set* değeridir (fiziksel bellekte tutulan sayfalar).")
    md.append("- Yerel ağ erişimi aynı bilgisayardan, ağ adresine bağlanılarak denendi. Başka bir bilgisayardan "
              "deneme yapılmadı.")
    md.append("- pip-audit sonuçları, PyPI/OSV veritabanının tarama günündeki durumunu yansıtır.\n")
    md.append("## 6. Uygulanan düzeltmeler\n")
    md.append("Tarama sonrasında (2026-12-11) proje köküne `.streamlit/config.toml` eklendi. Model, ön işleme, eşik "
              "ve alarm kuralı değişmedi.\n")
    md.append(tablo(["Bulgu", "Ayar", "Doğrulama"], [
        ["G1", "`[server] address = \"127.0.0.1\"`", "Panel yalnızca `127.0.0.1` adresini dinliyor. "
         "127.0.0.1'den bağlantı kabul ediliyor, yerel ağ adresinden (<yerel-ag-adresi>) bağlantı reddediliyor."],
        ["G2", "`[client] showErrorDetails = \"type\"`", "Etkin ayar `type` olarak okundu."],
        ["G6", "`[browser] gatherUsageStats = false`", "Etkin ayar `False` olarak okundu."],
    ]))
    md.append("\nDüzeltmeden sonra `test_database.py` 8/8 ve `test_core.py` 6/6 geçti. Bölüm 3.4'teki tablo "
              "düzeltmeden **önceki** durumu gösterir. G3, G4, G5, G7, G8 ve G9 henüz uygulanmadı. Windows Güvenlik "
              "Duvarı ayarı (G1'in ikinci önerisi) bu projenin dışında olduğu için değiştirilmedi.\n")
    md.append("## 7. Yeniden çalıştırma\n")
    md.append("Proje kökünden:\n")
    md.append("```powershell\n"
              ".venv\\Scripts\\python.exe tests_ekstra\\yuk_testi_cekirdek.py\n"
              ".venv\\Scripts\\python.exe tests_ekstra\\yuk_testi_streamlit.py\n"
              "# bandit ve pip-audit ayrı bir ortamda: python -m venv <arac_venv>; <arac_venv>\\Scripts\\pip install bandit pip-audit\n"
              ".venv\\Scripts\\python.exe tests_ekstra\\guvenlik_taramasi.py --arac-python <arac_venv>\\Scripts\\python.exe\n"
              ".venv\\Scripts\\python.exe tests_ekstra\\rapor_olustur.py\n"
              "```\n")
    md.append("Ham sonuçlar `tests_ekstra/sonuclar/` klasöründe: `cekirdek_yuk.json`, `streamlit_yuk.json`, "
              "`guvenlik.json`, `bandit.json`, `pip_audit.json`.\n")
    (KLASOR / "test_sonuclari.md").write_text("\n".join(md), encoding="utf-8")
    print("Yazıldı:", KLASOR / "test_sonuclari.md")


if __name__ == "__main__":
    main()
