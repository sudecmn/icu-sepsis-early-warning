# Test sonuçları: performans, yük ve temel güvenlik taraması

Sepsis erken uyarı paneli (Streamlit + SQLite + PyTorch CPU). Ölçüm tarihi: 2026-12-11 14:07 (çekirdek), 2026-12-11 14:08 (Streamlit), 2026-12-11 14:12 (güvenlik).

**Ortam:** Intel64 Family 6 Model 154 Stepping 3, GenuineIntel, 12 mantıksal çekirdek · Python 3.11.9 · torch 2.15.0+cpu · Streamlit 1.67.0 · Windows 11. İstemci ve sunucu aynı bilgisayarda çalıştı.

Testler mevcut kodu değiştirmez. Streamlit testleri projenin geçici bir kopyasından başlatılan sunucuyla yapıldı; projedeki `panel.db` dosyasına kayıt yazılmadı.

## 1. Çekirdek (core.py) performans / yük testi

Her eşzamanlılık düzeyinde aynı **48 test hastası** (seed 0; 12–307 saat, ortalama 45 saat) **5 kez** işlendi. Bu, düzey başına 240 ölçüm eder. Hasta başına süre şunları kapsar: `preprocess` + `risk` + son saat için `explain` (SHAP). Eşzamanlılık, Streamlit'teki gibi tek bir `SepsisSystem` nesnesini paylaşan iş parçacıklarıyla sağlandı. Her düzey ayrı bir süreçte çalıştı. Bellek, sürecin en yüksek çalışma kümesidir (Windows *Peak Working Set*). torch iş parçacığı sayısı: 8.

| Eşzamanlı hasta | Ort. süre (ms) | p50 (ms) | p95 (ms) | En kötü (ms) | Hasta / sn (ort ± ss) | Model yüklü bellek (MB) | En yüksek bellek (MB) |
|---|---|---|---|---|---|---|---|
| 1 | 141 | 139 | 181 | 273 | 7.10 ± 0.40 | 511 | 607 |
| 2 | 231 | 222 | 323 | 433 | 8.62 ± 0.38 | 449 | 746 |
| 4 | 409 | 401 | 545 | 706 | 9.67 ± 0.26 | 445 | 916 |
| 8 | 1014 | 940 | 1780 | 2337 | 8.13 ± 1.74 | 444 | 1226 |

- Saniyedeki hasta sayısı en yüksek **4 eşzamanlı hastada** (9.7 hasta/sn). Daha fazla eşzamanlılık verimi artırmıyor, yalnızca bekleme süresini uzatıyor.
- 8 eşzamanlı hastada ortalama süre 1014 ms, p95 değeri 1780 ms. Verimin standart sapması da büyüyor (1.74). Bunun nedeni şu: her torch çağrısı 8 iş parçacığı açıyor. 8 × 8 iş parçacığı, 12 mantıksal çekirdeği aşıyor (CPU aşırı yüklenmesi).
- Tek hastada ortalama 141 ms ölçüldü; `test_core.py`'deki < 1 sn ölçütü rahatça sağlanıyor. Bellek, eşzamanlı hasta sayısıyla birlikte artıyor (SHAP, referans kümesinin tamamı için gradyan hesaplıyor).

## 2. Streamlit yük testi

Her sanal oturum bir tarayıcının yaptıklarını tekrarlar. Önce `GET /` ile HTML iskeleti alınır. Ardından `/_stcore/stream` WebSocket'i `streamlit` alt protokolüyle açılır. Oturum `rerun_script` isteği gönderir ve `script_finished` mesajını bekler. Ölçülen üç süre var. **HTML**, iskeletin gelme süresidir. **İlk içerik**, ilk `delta` mesajının gelme süresidir. **Tam sayfa**, app.py'nin bu oturum için sonuna kadar çalışma süresidir. Tarayıcının grafikleri çizme süresi bunlara dahil değildir. Her düzey **5 kez** tekrarlandı ve her turda oturumlar aynı anda başlatıldı. Sayfa, varsayılan ayarlarla açılan ana ekrandır (değerlendirme modu açık, ilk hasta, saat 0).

**Soğuk başlangıç (sunucu açıldıktan sonraki ilk oturum):** tam sayfa **29.7 sn**, ilk içerik 6.4 sn. Bu sürenin çoğu, test kümesindeki tüm hastaların riskinin bir kez hesaplanmasıdır (`cohort_risks`); sonraki oturumlar önbellekten yararlanır. Sunucunun açılması 4.6 sn sürdü.

| Eşzamanlı oturum | Ölçüm | HTML ort / p95 (ms) | İlk içerik ort / p95 (ms) | Tam sayfa ort / p95 (ms) | En kötü (ms) | Başarılı | Hata öğesi | Sunucu en yüksek bellek (MB) |
|---|---|---|---|---|---|---|---|---|
| 1 | 5 | 9 / 20 | 74 / 84 | 420 / 427 | 427 | 5/5 | 0 | 816 |
| 3 | 15 | 30 / 134 | 337 / 1113 | 1106 / 1182 | 1182 | 15/15 | 0 | 816 |
| 5 | 25 | 158 / 1124 | 1270 / 1824 | 1735 / 1864 | 1868 | 25/25 | 0 | 816 |

- Bütün oturumlar `FINISHED_SUCCESSFULLY` ile bitti. Hiçbir sayfada hata öğesi oluşmadı ve sunucu logunda Traceback yok. Sayfa başına yaklaşık 250 KB veri gönderildi.
- Tam sayfa süresi oturum sayısıyla neredeyse doğrusal artıyor: 1 oturumda 420 ms, 5 oturumda 1735 ms. Streamlit oturumları aynı Python sürecinde çalışıyor ve Python'ın GIL kilidi yüzünden fiilen sırayla işleniyor.
- Ölçülen şey tek bir sayfa yüklemesidir. **▶ Başla** ile akış açıldığında her oturum, seçilen hızda (varsayılan saniyede 5 saat) sayfayı sürekli yeniden çalıştırır. Bu nedenle aynı anda akış yapan birkaç oturum, bu tablodakinden çok daha fazla yük oluşturur ve akış seçilen hızın gerisinde kalabilir.

## 3. Temel güvenlik taraması

> Bu bölüm bir **temel güvenlik taramasıdır**, sızma testi değildir. Otomatik araçlarla statik analiz ve bağımlılık kontrolü yapıldı, veritabanı katmanı kontrollü girdilerle denendi ve ağ yapılandırması incelendi. Saldırgan bakış açısıyla elle yapılan kapsamlı bir deneme yapılmadı.

bandit ve pip-audit, projenin `.venv`'ine kurulmadı; ayrı bir araç ortamından çalıştırıldı.

### 3.1 Statik analiz (bandit 1.9.4)

Taranan dosyalar: `app.py`, `core.py`, `database.py`, `performance.py`, `test_core.py`, `test_database.py`, `test_performance.py` (851 satır). `.venv`, `notebooks` ve `tests_ekstra` tarama dışında tutuldu.

| Dosya:satır | Kural | Önem / güven | Açıklama |
|---|---|---|---|
| `core.py:109` | B614 (pytorch_load) | MEDIUM / HIGH | Use of unsafe PyTorch load |

bandit başka bir sorun bulmadı: `eval`/`exec`, `pickle`, `subprocess`, sabit kodlanmış parola ya da metin birleştirerek kurulan SQL yok.

### 3.2 Bağımlılık açıkları (pip-audit 2.10.1)

`.venv` içindeki 43 paket denetlendi. pip-audit 47 kayıt bildirdi. Tekrarlar ayıklanınca **39 benzersiz açık** kalıyor ve bunların hepsi **3 pakette**.

| Paket | Kurulu sürüm | Benzersiz açık | Tümünü kapatan sürüm | Paneldeki rolü |
|---|---|---|---|---|
| filelock | 4.2.4 | 30 | 4.3.0 | torch'un dolaylı bağımlılığı (dosya kilitleme); panel kodu doğrudan kullanmıyor |
| pip | 24.0 | 6 | 26.2 | paket kurulum aracı; panel çalışırken kullanılmıyor |
| setuptools | 78.1.0 | 3 | 84.1.0 | paket kurulum aracı; panel çalışırken kullanılmıyor |

`torch 2.15.0+cpu` PyPI'de bu adla bulunmadığı için pip-audit onu atladı. Aynı ana sürüm (`torch==2.15.0`) ayrıca denetlendi: bilinen açık yok.

Açık kimliklerinin tam listesi `tests_ekstra/sonuclar/pip_audit.json` dosyasında. streamlit, pandas, numpy, pyarrow, plotly, protobuf, uvicorn, starlette ve websockets için bilinen açık bulunmadı.

### 3.3 SQL injection denemeleri (database.py)

Geçici bir veritabanında iki hasta ve iki alarm oluşturuldu. Ardından database.py'nin dışarıya açık fonksiyonlarına tırnak, noktalı virgül, `OR 1=1`, `UNION SELECT`, `DROP TABLE`, NUL karakteri ve 10.000 karakterlik girdiler verildi. Bir deneme iki koşulla **güvenli** sayıldı: girdi ya olduğu gibi metin olarak saklanmalı ya da reddedilmeli, ayrıca şema ve başka kayıtlar değişmemeli.

| Fonksiyon (alan) | Deneme | Beklenen | Gözlenen | Sonuç |
|---|---|---|---|---|
| `add_patient(hasta kimliği)` | 10 | metin olarak saklanır, SQL çalışmaz | birebir metin olarak saklandı (10) | 10/10 güvenli |
| `alarm_history(hasta kimliği)` | 7 | yalnız bu kimliğin alarmları (0 kayıt) | 0 kayıt döndü (7) | 7/7 güvenli |
| `save_prediction(olmayan hasta)` | 1 | yabancı anahtar hatası | reddedildi | 1/1 güvenli |
| `save_prediction(saat)` | 1 | ret | reddedildi | 1/1 güvenli |
| `review_alarm(durum)` | 3 | CHECK kısıtı ile ret | reddedildi (3) | 3/3 güvenli |
| `review_alarm(alarm kimliği)` | 2 | hiçbir alarm güncellenmez | değişen alarm yok (2) | 2/2 güvenli |
| `alarm_explanation(alarm kimliği)` | 2 | 0 kayıt | 0 kayıt (2) | 2/2 güvenli |
| `review_alarm(klinisyen notu)` | 1 | metin olarak saklanır | birebir saklandı | 1/1 güvenli |
| `save_alarm(SHAP değişken adı)` | 1 | metin olarak saklanır | birebir saklandı | 1/1 güvenli |

**Toplam: 28 / 28 deneme güvenli.** Denemelerden sonra tablolar değişmedi, `PRAGMA integrity_check` = `ok`, yabancı anahtar ihlali sayısı 0. database.py'deki bütün sorgular `?` parametreleriyle yazılmış; f-string ya da birleştirme ile kurulan SQL satırı yok. Ayrıca panelde kullanıcı serbest metin girmiyor; hasta kimliği bir listeden seçiliyor.

Bilgi amaçlı gözlemler (injection değil, mantıksal davranış):

- `alarm_history('') boş kimlik` → 3 kayıt (toplam 3). Boş metin 'filtre yok' sayılıyor ve TÜM hastaların alarmları dönüyor.
- `review_alarm(999999) olmayan alarm` → hata verilmedi. Olmayan alarm kimliği sessizce yok sayılıyor; çağıran tarafa bilgi verilmiyor.
- Hasta kimliğinin biçimi doğrulanmıyor: NUL karakteri ya da 10.000 karakterlik kimlik de kaydediliyor.

### 3.4 Port, adres ve sunucu ayarları

Panel `streamlit run app.py` ile varsayılan ayarlarla başlatıldı (test için yalnızca port 8598 seçildi). Projede ve kullanıcı klasöründe `.streamlit/config.toml` yok, yani tüm ayarlar varsayılan.

| Kontrol | Sonuç | Değerlendirme |
|---|---|---|
| Dinlenen adres | `0.0.0.0`, `[::]` (varsayılan port 8501) | Tüm ağ arayüzleri dinleniyor; yalnız bu bilgisayar değil |
| Yerel ağ adresinden bağlantı | <yerel-ag-adresi>:8598 → bağlantı kabul edildi | Panel ağ arayüzünden erişilebilir |
| Windows Güvenlik Duvarı | Domain: açık, Private: kapalı, Public: kapalı | Bağlı ağ: sau.net (Public). Bu ağın profilinde güvenlik duvarı kapalı |
| Kimlik doğrulama | yok | Panele ulaşan herkes alarmları görebilir ve geri bildirim yazabilir |
| HTTPS | yok (`server.sslCertFile` boş) | Trafik şifresiz |
| XSRF koruması | True | Açık (iyi) |
| CORS koruması | True | Açık (iyi) |
| WebSocket, yabancı Origin | reddedildi (InvalidStatus) | Başka bir siteden bağlantı engelleniyor (iyi) |
| WebSocket, Origin yok | kabul edildi (sayfa verisi alındı) | Tarayıcı dışı istemciler bağlanabiliyor (Streamlit'in tasarımı) |
| Hata ayrıntısı | `client.showErrorDetails = full` | Hata olursa tarayıcıda Traceback ve dosya yolları görünür |
| Kullanım istatistiği | `browser.gatherUsageStats = True` | Streamlit'e anonim kullanım istatistiği gönderiliyor (hasta verisi değil) |
| Güvenlik başlıkları | x-frame-options: YOK, content-security-policy: YOK, x-content-type-options: YOK, strict-transport-security: YOK, referrer-policy: YOK | Clickjacking / MIME koruması başlıkları yok |


## 4. Bulgular ve düzeltme önerileri

Mevcut kodda hiçbir değişiklik yapılmadı. Aşağıdakiler öneridir ve uygulanmaları onaya bağlıdır.

| # | Önem | Bulgu | Öneri |
|---|---|---|---|
| G1 | Yüksek | Panel tüm ağ arayüzlerini dinliyor (`0.0.0.0` / `::`). Kimlik doğrulama yok. Bağlı olunan ağda (Ortak profil) Windows Güvenlik Duvarı kapalı. Bu durumda aynı ağdaki herkes paneli açabilir, alarm geri bildirimini değiştirebilir ve `panel.db`'ye kayıt yazdırabilir. Kullanılan veri açık PhysioNet verisi olduğu için gizlilik etkisi şimdilik sınırlı; gerçek hasta verisiyle bu kabul edilemez. | Proje köküne `.streamlit/config.toml` ekleyip `[server]` altına `address = "127.0.0.1"` yazmak (ya da `streamlit run app.py --server.address 127.0.0.1` ile başlatmak). Windows Güvenlik Duvarı'nı Ortak profilde açmak. Ağdan erişim gerçekten gerekiyorsa kimlik doğrulama (`st.login` / OIDC) ve HTTPS sağlayan bir ters vekil (reverse proxy) kullanmak. |
| G2 | Orta | `client.showErrorDetails = full`: bir hata olursa Traceback, dosya yolları ve kod satırları tarayıcıda görünür. | `config.toml` içinde `[client]` altına `showErrorDetails = "type"` (ya da `"none"`) yazmak. |
| G3 | Düşük | bandit B614: `core.py:109` satırında `torch.load` çağrısında `weights_only` belirtilmemiş. Kurulu torch 2.15'te varsayılan `weights_only=True` olduğu için şu an güvenli. Ancak `requirements.txt` `torch>=2.2` sürümlerine izin veriyor. 2.2–2.5 sürümlerinde varsayılan `False`; bu sürümlerde değiştirilmiş bir model dosyası kod çalıştırabilir. | `torch.load(..., weights_only=True)` değerini açıkça yazmak (model ve çıktı değişmez) ya da `requirements.txt` içinde `torch>=2.6` istemek. |
| G4 | Düşük | Bağımlılık açıkları: filelock 4.2.4 (30), pip 24.0 (6), setuptools 78.1.0 (3). pip ve setuptools panel çalışırken kullanılmıyor. filelock torch tarafından dolaylı olarak kullanılıyor. `requirements.txt` yalnızca alt sınır veriyor; kurulum tekrar edilebilir değil. | `.venv\Scripts\python.exe -m pip install -U filelock pip setuptools` komutunu çalıştırıp iki test dosyasını yeniden çalıştırmak. Ayrıca `pip freeze > requirements-lock.txt` ile tam sürümleri saklamak. |
| G5 | Düşük | HTTP güvenlik başlıkları (X-Frame-Options, CSP, X-Content-Type-Options) ve HTTPS yok. | Yalnız yerelde kullanılacaksa G1 yeterli. Ağa açılacaksa başlıkları ve HTTPS'i ters vekilde eklemek. |
| G6 | Düşük | `browser.gatherUsageStats = true`: Streamlit'e anonim kullanım istatistiği gönderiliyor. | `config.toml` içinde `[browser]` altına `gatherUsageStats = false` yazmak. |
| G7 | Düşük | Tek SQLite bağlantısı (`check_same_thread=False`, `st.cache_resource`) tüm oturumlar arasında kilitsiz paylaşılıyor. Yük testindeki 45 oturumda hata çıkmadı; ancak eşzamanlı yazmalar arttıkça `database is locked` ya da imleç hataları görülebilir. | Yazma işlemlerini bir `threading.Lock` ile sarmak ya da her oturum için ayrı bağlantı açmak. |
| G8 | Bilgi | SQL injection: 28/28 deneme güvenli; tüm sorgular parametreli. Mantıksal kenar durumları: `alarm_history('')` tüm hastaların alarmlarını döndürüyor, `review_alarm` olmayan kimlikte sessiz kalıyor, hasta kimliğinin biçimi doğrulanmıyor. | `if patient_id:` yerine `if patient_id is not None:` yazmak; `review_alarm` içinde `rowcount == 0` kontrolü eklemek; isteğe bağlı olarak kimlik biçimini doğrulamak (ör. `^p\d{6}$`). |
| G9 | Bilgi (performans) | Çekirdekte verim 4 eşzamanlı hastada doyuyor. 8 hastada p95 1780 ms'ye çıkıyor (CPU aşırı yüklenmesi). Streamlit'te soğuk başlangıç 30 sn. | Gerekirse `torch.set_num_threads(2)` gibi bir sınırlamanın etkisini ölçmek. Ayrıca test kümesi risklerini bir kez dosyaya kaydedip açılışta okumak ya da sunucu açılırken önbelleği ısıtmak. |

## 5. Yöntem notları ve sınırlılıklar

- İstemci ile sunucu aynı bilgisayarda çalıştı. Ağ gecikmesi ve tarayıcıda çizim süresi ölçüme dahil değil.
- Streamlit oturumları gerçek tarayıcı yerine Streamlit'in WebSocket/protobuf protokolüyle simüle edildi. Sunucu açısından bu, bir tarayıcının sayfayı açmasıyla aynı işi yaptırır.
- Bellek değerleri Windows *Working Set* değeridir (fiziksel bellekte tutulan sayfalar).
- Yerel ağ erişimi aynı bilgisayardan, ağ adresine bağlanılarak denendi. Başka bir bilgisayardan deneme yapılmadı.
- pip-audit sonuçları, PyPI/OSV veritabanının tarama günündeki durumunu yansıtır.

## 6. Uygulanan düzeltmeler

Tarama sonrasında (2026-12-11) proje köküne `.streamlit/config.toml` eklendi. Model, ön işleme, eşik ve alarm kuralı değişmedi.

| Bulgu | Ayar | Doğrulama |
|---|---|---|
| G1 | `[server] address = "127.0.0.1"` | Panel yalnızca `127.0.0.1` adresini dinliyor. 127.0.0.1'den bağlantı kabul ediliyor, yerel ağ adresinden (<yerel-ag-adresi>) bağlantı reddediliyor. |
| G2 | `[client] showErrorDetails = "type"` | Etkin ayar `type` olarak okundu. |
| G6 | `[browser] gatherUsageStats = false` | Etkin ayar `False` olarak okundu. |

Düzeltmeden sonra `test_database.py` 8/8 ve `test_core.py` 6/6 geçti. Bölüm 3.4'teki tablo düzeltmeden **önceki** durumu gösterir. G3, G4, G5, G7, G8 ve G9 henüz uygulanmadı. Windows Güvenlik Duvarı ayarı (G1'in ikinci önerisi) bu projenin dışında olduğu için değiştirilmedi.

## 7. Yeniden çalıştırma

Proje kökünden:

```powershell
.venv\Scripts\python.exe tests_ekstra\yuk_testi_cekirdek.py
.venv\Scripts\python.exe tests_ekstra\yuk_testi_streamlit.py
# bandit ve pip-audit ayrı bir ortamda: python -m venv <arac_venv>; <arac_venv>\Scripts\pip install bandit pip-audit
.venv\Scripts\python.exe tests_ekstra\guvenlik_taramasi.py --arac-python <arac_venv>\Scripts\python.exe
.venv\Scripts\python.exe tests_ekstra\rapor_olustur.py
```

Ham sonuçlar `tests_ekstra/sonuclar/` klasöründe: `cekirdek_yuk.json`, `streamlit_yuk.json`, `guvenlik.json`, `bandit.json`, `pip_audit.json`.
