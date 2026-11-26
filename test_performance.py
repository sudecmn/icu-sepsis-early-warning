"""test_performance.py — the panel's test-cohort metrics must reproduce notebook 05_final_test.
Run: python test_performance.py"""
import time
from core import SepsisSystem
from performance import batch_risks, patient_outcomes, summary, CATEGORIES

s = SepsisSystem()
t0 = time.time()
ids, risks, labels = batch_risks(s)
out = patient_outcomes(ids, risks, labels, s.config["threshold_10pct"], s.config["consecutive_hours"])
m = summary(out)
print(f"{m['n_patients']} test hastası, {time.time() - t0:.1f} sn")

# Expected values: notebook 05_final_test output (point estimates)
expected = {"caught_pct": 63.228, "early4_pct": 58.201, "window_pct": 52.116,
            "false_alarm_pct": 14.133, "alarms_per_100_days": 14.090}
ok = 0
for key, exp in expected.items():
    passed = abs(m[key] - exp) < 0.1
    ok += passed
    print(f"[{'GEÇTİ' if passed else 'KALDI'}] {key}: panel {m[key]:.3f} | Colab {exp:.3f}")
cat_ok = set(out.category) <= set(CATEGORIES) and out.category.notna().all()
ok += cat_ok
print(f"[{'GEÇTİ' if cat_ok else 'KALDI'}] Her hasta bir kategoride: {out.category.value_counts().to_dict()}")
print(f"\nÖzet: {ok} / {len(expected) + 1} test geçti")
