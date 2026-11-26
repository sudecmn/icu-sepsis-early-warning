"""test_performance.py — the panel's test-cohort metrics must reproduce notebook 05_final_test.
Run: python test_performance.py"""
import time
from core import SepsisSystem
from core import load_patients
from performance import batch_risks, patient_outcomes, summary, subgroup_table, patient_attributes, CATEGORIES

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

# Subgroup analysis: the "all patients" row reproduces the final test AUROC / AUPRC,
# and every subgroup family (hospital, age group, gender) covers each patient exactly once.
table = subgroup_table(ids, risks, labels, out, patient_attributes(load_patients()))
overall = table.iloc[0]
disc_ok = abs(overall["AUROC"] - 0.827) < 0.002 and abs(overall["AUPRC"] - 0.131) < 0.002
ok += disc_ok
print(f"[{'GEÇTİ' if disc_ok else 'KALDI'}] Tüm hastalar: AUROC {overall['AUROC']:.4f} (Colab 0.827), "
      f"AUPRC {overall['AUPRC']:.4f} (Colab 0.131)")
sizes = table[table.Grup != "Tümü"].groupby("Grup")["Hasta"].sum()
cover_ok = bool((sizes == len(ids)).all())
ok += cover_ok
print(f"[{'GEÇTİ' if cover_ok else 'KALDI'}] Alt gruplar tüm hastaları bir kez kapsıyor: {sizes.to_dict()}")
print("\n" + table[["Alt grup", "Hasta", "Sepsis", "AUROC", "AUPRC", "≥4 saat önce alarm (%)", "Yanlış alarm (%)"]]
      .round(3).to_string(index=False))
print(f"\nÖzet: {ok} / {len(expected) + 3} test geçti")