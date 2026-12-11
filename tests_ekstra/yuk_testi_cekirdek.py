"""
yuk_testi_cekirdek.py — core.py performans / yük testi.

1, 2, 4 ve 8 eşzamanlı hasta için hasta başına "ön işleme + risk + SHAP açıklaması" süresini
(ortalama, p95), saniyedeki hasta sayısını ve sürecin en yüksek bellek kullanımını ölçer.

- Eşzamanlılık iş parçacıklarıyla (thread) sağlanır; Streamlit de oturumları aynı süreçte ayrı
  iş parçacıklarında çalıştırır ve SepsisSystem tek bir kopya olarak paylaşılır (st.cache_resource).
- Her eşzamanlılık düzeyi ayrı bir alt süreçte çalışır; böylece "en yüksek bellek" değerleri
  birbirinden etkilenmez.
- Her düzeyde aynı 48 hasta (seed 0) TEKRAR kez işlenir (varsayılan 5).
- SHAP, test_core.py'deki gibi hastanın son saati için hesaplanır.

Çalıştırma (proje kökünden):  .venv\\Scripts\\python.exe tests_ekstra\\yuk_testi_cekirdek.py
Çıktı: tests_ekstra/sonuclar/cekirdek_yuk.json
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJE = Path(__file__).resolve().parent.parent
SONUC_DIR = Path(__file__).resolve().parent / "sonuclar"
ESZAMANLILIK = [1, 2, 4, 8]
TEKRAR = 5
HASTA_SAYISI = 48          # 1, 2, 4 ve 8'e tam bölünür


# ---------------------------------------------------------------- bellek ölçümü (ek paket gerektirmez)
def bellek_mb():
    """(şu anki, en yüksek) çalışma kümesi, MB."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20
    import resource                                     # Linux / macOS
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
    return float("nan"), peak


# ---------------------------------------------------------------- alt süreç: tek bir eşzamanlılık düzeyi
def isci(n_eszamanli, tekrar):
    sys.path.insert(0, str(PROJE))
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import torch
    from core import SepsisSystem, load_patients

    t0 = time.perf_counter()
    s = SepsisSystem()
    raw = load_patients()
    yukleme_sn = time.perf_counter() - t0
    gruplar = dict(tuple(raw.groupby("patient_id")))
    ids = sorted(gruplar)
    secilen = np.random.default_rng(0).choice(ids, HASTA_SAYISI, replace=False)
    hastalar = [gruplar[p] for p in secilen]
    saatler = [len(h) for h in hastalar]

    def bir_hasta(df):
        a = time.perf_counter()
        X = s.preprocess(df).values
        s.risk(X)
        s.explain(X, len(X) - 1)
        return time.perf_counter() - a

    for df in hastalar[:3]:                             # ısınma (ilk çağrı maliyetleri ölçüme girmesin)
        bir_hasta(df)
    bellek_yuklu, _ = bellek_mb()

    sureler, verim = [], []
    with ThreadPoolExecutor(max_workers=n_eszamanli) as havuz:
        for _ in range(tekrar):
            a = time.perf_counter()
            sonuc = list(havuz.map(bir_hasta, hastalar))
            duvar = time.perf_counter() - a
            sureler.extend(sonuc)
            verim.append(len(hastalar) / duvar)
    _, tepe = bellek_mb()
    ms = np.array(sureler) * 1000
    return {
        "eszamanli_hasta": n_eszamanli, "tekrar": tekrar, "tekrar_basina_hasta": len(hastalar),
        "olcum_sayisi": len(ms),
        "ort_ms": float(ms.mean()), "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
        "en_kotu_ms": float(ms.max()),
        "hasta_per_sn_ort": float(np.mean(verim)), "hasta_per_sn_ss": float(np.std(verim, ddof=1)) if tekrar > 1 else 0.0,
        "bellek_yuklu_mb": bellek_yuklu, "tepe_bellek_mb": tepe,
        "model_yukleme_sn": yukleme_sn, "torch_is_parcacigi": torch.get_num_threads(),
        "hasta_saat_ort": float(np.mean(saatler)), "hasta_saat_min": int(min(saatler)), "hasta_saat_max": int(max(saatler)),
    }


# ---------------------------------------------------------------- ana süreç
def main():
    SONUC_DIR.mkdir(exist_ok=True)
    satirlar = []
    for n in ESZAMANLILIK:
        print(f"{n} eşzamanlı hasta ölçülüyor ({TEKRAR} tekrar × {HASTA_SAYISI} hasta)…", flush=True)
        cikti = subprocess.run([sys.executable, __file__, "--isci", str(n), str(TEKRAR)],
                               capture_output=True, text=True, encoding="utf-8", cwd=PROJE, check=True)
        r = json.loads(cikti.stdout.strip().splitlines()[-1])
        satirlar.append(r)
        print(f"  ort {r['ort_ms']:.0f} ms | p95 {r['p95_ms']:.0f} ms | {r['hasta_per_sn_ort']:.2f} ± "
              f"{r['hasta_per_sn_ss']:.2f} hasta/sn | tepe bellek {r['tepe_bellek_mb']:.0f} MB", flush=True)
    ortam = {"python": sys.version.split()[0], "islemci": os.environ.get("PROCESSOR_IDENTIFIER", ""),
             "mantiksal_cekirdek": os.cpu_count()}
    try:
        import torch
        ortam["torch"] = torch.__version__
    except ImportError:
        pass
    (SONUC_DIR / "cekirdek_yuk.json").write_text(
        json.dumps({"ortam": ortam, "olcumler": satirlar, "tarih": time.strftime("%Y-%m-%d %H:%M")},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("Kaydedildi:", SONUC_DIR / "cekirdek_yuk.json")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--isci":
        print(json.dumps(isci(int(sys.argv[2]), int(sys.argv[3]))))
    else:
        main()
