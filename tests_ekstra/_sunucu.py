"""
_sunucu.py — Testler için Streamlit sunucusunu yalıtılmış bir kopyadan başlatır.

Panel, ilk açılışta ve her oturumda panel.db'ye kayıt yazar. Testler projedeki gerçek panel.db'yi
değiştirmesin diye app.py, core.py, database.py, performance.py ve data/ geçici bir klasöre
kopyalanır; sunucu oradan çalışır ve sonunda klasör silinir. Projedeki hiçbir dosya değişmez.
"""
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

PROJE = Path(__file__).resolve().parent.parent
KOPYALANACAK = ["app.py", "core.py", "database.py", "performance.py"]


def kopya_olustur() -> Path:
    hedef = Path(tempfile.mkdtemp(prefix="icu_ews_test_"))
    for f in KOPYALANACAK:
        shutil.copy2(PROJE / f, hedef / f)
    shutil.copytree(PROJE / "data", hedef / "data")
    return hedef


def baslat(klasor: Path, port: int, ek_ayarlar=()) -> subprocess.Popen:
    """Sunucuyu varsayılan adres ayarıyla başlatır (kullanıcının 'streamlit run app.py' komutundaki gibi)."""
    komut = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port),
             "--server.headless", "true", "--browser.gatherUsageStats", "false",
             "--server.fileWatcherType", "none", *ek_ayarlar]
    log = open(klasor / "sunucu.log", "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(komut, cwd=klasor, stdout=log, stderr=subprocess.STDOUT)
    proc.log_dosyasi, proc.log_yolu = log, klasor / "sunucu.log"
    return proc


def bekle(port: int, zaman_asimi=120.0) -> float:
    a = time.perf_counter()
    while time.perf_counter() - a < zaman_asimi:
        try:
            if urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2).read() == b"ok":
                return time.perf_counter() - a
        except OSError:
            time.sleep(0.3)
    raise TimeoutError(f"Sunucu {zaman_asimi} sn içinde açılmadı (port {port})")


def dinleyenler(port: int):
    """netstat çıktısından bu portu dinleyen (adres, pid) çiftleri."""
    cikti = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True).stdout
    cikti += subprocess.run(["netstat", "-ano", "-p", "TCPv6"], capture_output=True, text=True).stdout
    sonuc = []
    for satir in cikti.splitlines():
        parca = satir.split()
        if len(parca) >= 5 and parca[0] == "TCP" and parca[3] == "LISTENING":
            adres, _, p = parca[1].rpartition(":")
            if p == str(port):
                sonuc.append((adres, int(parca[4])))
    return sorted(set(sonuc))


def surec_bellek_mb(pid: int):
    """Başka bir sürecin (şu anki, en yüksek) çalışma kümesi, MB (yalnız Windows)."""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("e", ctypes.c_size_t), ("f", ctypes.c_size_t)]

    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.OpenProcess(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED_INFORMATION | VM_READ
    if not h:
        return float("nan"), float("nan")
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
    k32.CloseHandle(h)
    return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20


def durdur(proc: subprocess.Popen, port: int):
    """Yalnızca testin başlattığı sunucuyu durdurur (Popen nesnesi ve onun portu dinleyen alt süreci)."""
    pidler = {pid for _, pid in dinleyenler(port)}
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
    for pid in pidler:                       # venv başlatıcısının alt süreci kaldıysa
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
    proc.log_dosyasi.close()
    return proc.log_yolu.read_text(encoding="utf-8", errors="replace")


def traceback_var_mi(log: str) -> bool:
    return bool(re.search(r"Traceback \(most recent call last\)", log))
