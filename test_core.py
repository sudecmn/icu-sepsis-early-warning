"""test_core.py — correctness tests of the panel core.  Run: python test_core.py"""
import time
import numpy as np
import pandas as pd
import torch
from core import SepsisSystem, alarm_series, alarm_starts, load_patients, DATA_DIR

results = []
def record(name, passed, detail):
    results.append((name, "GEÇTİ" if passed else "KALDI", detail))
    print(f"[{'GEÇTİ' if passed else 'KALDI'}] {name}: {detail}")

s = SepsisSystem()
print("Model:", s.config["source_model"], "| özellik:", len(s.features), "| eşik (%10):", round(s.config["threshold_10pct"], 4))
raw = load_patients()
ref = pd.read_parquet(DATA_DIR / "test_hastalar_ozellik.parquet")
ids = raw["patient_id"].unique()
rng = np.random.default_rng(0)
sample = rng.choice(ids, min(300, len(ids)), replace=False)
raw_by_id, ref_by_id = dict(tuple(raw.groupby("patient_id"))), dict(tuple(ref.groupby("patient_id")))

# 1) Preprocessing: are the panel's features identical to the Colab features?
max_dx = max_dp = 0.0
for pid in sample:
    X = s.preprocess(raw_by_id[pid]).values
    R = ref_by_id[pid].sort_values("t")[s.features].values
    max_dx = max(max_dx, float(np.abs(X - R).max()))
    max_dp = max(max_dp, float(np.abs(s.risk(X) - s.risk(R)).max()))
record("Ön işleme tutarlılığı", max_dx < 1e-3, f"{len(sample)} hasta, en büyük özellik farkı {max_dx:.2e}")
record("Risk tutarlılığı", max_dp < 1e-4, f"Colab özellikleriyle risk farkı en fazla {max_dp:.2e}")

# 2) Causality: risk computed from data up to hour t equals the risk computed from all data
longest = max(sample, key=lambda p: len(raw_by_id[p]))
X_full = s.preprocess(raw_by_id[longest]).values
p_full = s.risk(X_full)
max_dc = max(abs(s.risk(s.preprocess(raw_by_id[longest].sort_values("ICULOS").iloc[:t + 1]).values)[-1] - p_full[t])
             for t in range(0, len(X_full), max(1, len(X_full) // 20)))
record("Nedensellik (canlı akış = toplu hesap)", max_dc < 1e-5,
       f"hasta {longest}, {len(X_full)} saat, en büyük fark {max_dc:.2e}")

# 3) Alarm rule unit test
p = np.array([.1, .9, .1, .9, .9, .9, .9, .1, .9, .9, .9])
alarm = alarm_series(p, .5, 3)
expected = [False, False, False, False, False, True, True, False, False, False, True]
record("Alarm kuralı (3 saat art arda)", alarm.tolist() == expected and alarm_starts(alarm) == [5, 10],
       f"alarm saatleri {np.flatnonzero(alarm).tolist()}, başlangıçlar {alarm_starts(alarm)}")

# 4) SHAP completeness: sum of contributions ≈ f(x) - E[f(baseline)]
pairs = []
for pid in sample[:30]:
    X = s.preprocess(raw_by_id[pid]).values
    t = len(X) - 1
    L = min(t + 1, s.max_history)
    e = s.explain(X, t)["contribution"].sum()
    with torch.no_grad():
        fx = s.model(torch.tensor(X[t + 1 - L:t + 1]).unsqueeze(0))[0, -1].item()
        fb = s.model(s.baselines[:, -L:])[:, -1].mean().item()
    pairs.append((e, fx - fb))
r = np.corrcoef(np.array(pairs).T)[0, 1]
record("SHAP tamlığı", r > 0.9, f"30 hasta, korelasyon r = {r:.3f}")

# 5) Speed: preprocessing + prediction + explanation for one patient < 1 s
t0 = time.time()
for pid in sample[:20]:
    X = s.preprocess(raw_by_id[pid]).values
    s.risk(X)
    s.explain(X, len(X) - 1)
elapsed = (time.time() - t0) / 20
record("Hız (CPU)", elapsed < 1.0, f"hasta başına ön işleme + risk + açıklama {elapsed * 1000:.0f} ms")

print("\nÖzet:", sum(g == "GEÇTİ" for _, g, _ in results), "/", len(results), "test geçti")
pd.DataFrame(results, columns=["test", "result", "detail"]).to_csv("test_results.csv", index=False, encoding="utf-8-sig")
