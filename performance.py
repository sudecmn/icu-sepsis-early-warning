"""
performance.py — Test cohort evaluation for the panel's "Model performansı" tab.

Risks are computed once for all test patients from the precomputed features
(test_hastalar_ozellik.parquet), which test_core.py shows are identical to the
panel's own preprocessing. Patient-level metrics follow notebook 05_final_test.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from core import DATA_DIR, alarm_series

# Final test results from notebook 05_final_test (main model, threshold 0.0388, 3 hours in a row).
# Shown in the panel as fixed reference values; bootstrap CIs over 1000 patient resamples.
FINAL_TEST = pd.DataFrame([
    ("AUPRC", 0.131, 0.114, 0.154),
    ("AUROC", 0.827, 0.811, 0.843),
    ("Utility (PhysioNet)", 0.353, 0.315, 0.391),
    ("Yakalanan sepsis (%)", 63.2, 58.0, 68.4),
    ("≥4 saat önce alarm (%)", 58.2, 53.5, 63.4),
    ("4–12 saat penceresinde alarm (%)", 52.1, 46.9, 57.3),
    ("Yanlış alarmlı sağlıklı hasta (%)", 14.1, 13.2, 15.1),
    ("Alarm / 100 hasta-gün", 14.1, 13.1, 15.1),
], columns=["Ölçüt", "Değer", "%95 GA alt", "%95 GA üst"])

MODEL_COMPARISON = pd.DataFrame([
    ("HGB (referans)", 0.130, 0.848, "—"),
    ("GRU", 0.119, 0.820, "1 seed"),
    ("TCN-5 v1 (112 özellik)", 0.124, 0.830, "3 seed"),
    ("Transformer (63 saat)", 0.132, 0.833, "3 seed"),
    ("TCN-5 v2 (ana model, 103 özellik)", 0.124, 0.823, "3 seed"),
], columns=["Model", "Test AUPRC", "Test AUROC", "Not"])

CATEGORIES = [
    "Hedef pencerede yakalandı (4–12 saat önce)",
    "Erken alarm (12 saatten önce)",
    "Geç alarm (4 saatten az önce)",
    "Kaçırılan sepsis",
    "İlk kayıttan itibaren sepsis",
    "Yanlış alarm (sepsis yok)",
    "Alarmsız (sepsis yok)",
]


@torch.no_grad()
def batch_risks(system, data_dir=DATA_DIR, batch_size=256):
    """Hourly risk for every test patient -> (patient ids, list of risk arrays, list of label arrays)."""
    feats = pd.read_parquet(Path(data_dir) / "test_hastalar_ozellik.parquet").sort_values(["patient_id", "t"])
    ids, xs, ys = [], [], []
    for pid, g in feats.groupby("patient_id", sort=True):
        ids.append(pid)
        xs.append(torch.tensor(g[system.features].values, dtype=torch.float32))
        ys.append(g["SepsisLabel"].values.astype(bool))
    risks = []
    for i in range(0, len(xs), batch_size):
        chunk = xs[i:i + batch_size]
        p = torch.sigmoid(system.model(pad_sequence(chunk, batch_first=True))).numpy()
        risks += [p[j, :len(chunk[j])] for j in range(len(chunk))]
    return ids, risks, ys


def patient_outcomes(ids, risks, labels, threshold, k):
    """One row per patient: alarm behaviour and the category used for example-patient selection."""
    rows = []
    for pid, p, lab in zip(ids, risks, labels):
        alarm = alarm_series(p, threshold, k)
        n = len(lab)
        row = {"patient_id": pid, "septic": bool(lab.any()), "evaluable": bool(lab.any() and not lab[0]),
               "hours": n, "alarm_count": int(alarm[0]) + int((alarm[1:] & ~alarm[:-1]).sum()),
               "any_alarm": bool(alarm.any()), "caught": False, "lead": np.nan, "early4": False, "window": False}
        if row["evaluable"]:
            onset = int(np.argmax(lab)) + 6                     # clinical sepsis time (PhysioNet definition)
            before = np.flatnonzero(alarm[:min(onset, n)])
            if len(before):
                lead = onset - before[0]
                row.update(caught=True, lead=lead, early4=lead >= 4,
                           window=bool(((before >= onset - 12) & (before <= onset - 4)).any()))
        row["category"] = _category(row)
        rows.append(row)
    return pd.DataFrame(rows)


def _category(r):
    if r["septic"] and not r["evaluable"]:
        return CATEGORIES[4]
    if r["septic"]:
        if r["window"]:
            return CATEGORIES[0]
        if not r["caught"]:
            return CATEGORIES[3]
        return CATEGORIES[1] if r["lead"] > 12 else CATEGORIES[2]
    return CATEGORIES[5] if r["any_alarm"] else CATEGORIES[6]


def summary(outcomes):
    ev, neg = outcomes[outcomes.evaluable], outcomes[~outcomes.septic]
    return {
        "caught_pct": 100 * ev.caught.mean(),
        "early4_pct": 100 * ev.early4.mean(),
        "window_pct": 100 * ev.window.mean(),
        "median_lead": float(ev.lead.median()) if ev.caught.any() else float("nan"),
        "false_alarm_pct": 100 * neg.any_alarm.mean(),
        "alarms_per_100_days": 100 * neg.alarm_count.sum() / (neg.hours.sum() / 24),
        "n_patients": len(outcomes), "n_septic": int(outcomes.septic.sum()), "n_evaluable": len(ev),
    }


def threshold_curve(ids, risks, labels, k, n_points=25):
    """Trade-off between early warning and false alarms over a range of thresholds (for the given k)."""
    all_p = np.concatenate(risks)
    thresholds = np.unique(np.quantile(all_p, np.linspace(0.70, 0.99, n_points)))
    rows = []
    for th in thresholds:
        s = summary(patient_outcomes(ids, risks, labels, th, k))
        rows.append({"threshold": float(th), "hour_alarm_pct": 100 * float((all_p >= th).mean()), **s})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- subgroup analysis
AGE_BINS = [0, 50, 65, 80, 200]
AGE_LABELS = ["<50", "50–64", "65–79", "≥80"]
GENDER_LABELS = {0: "Kadın", 1: "Erkek"}          # PhysioNet 2019: Gender 1 = male, 0 = female


def patient_attributes(raw):
    """One row per patient: hospital, age group and gender (from the first hour)."""
    first = raw.sort_values("ICULOS").groupby("patient_id").first()
    attrs = pd.DataFrame(index=first.index)
    attrs["Hastane"] = "Hastane " + first["hosp_set"].astype(str)
    attrs["Yaş grubu"] = pd.cut(first["Age"], AGE_BINS, labels=AGE_LABELS, right=False).astype(str)
    if "Gender" in first:
        attrs["Cinsiyet"] = first["Gender"].map(GENDER_LABELS).fillna("Bilinmiyor")
    return attrs


def wilson_interval(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n, in percent."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def auroc(y, p):
    """Area under the ROC curve (rank formulation, ties averaged)."""
    y = np.asarray(y, bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(p).rank().values
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc(y, p):
    """Average precision (step-wise area under the precision-recall curve)."""
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(p), kind="mergesort")
    y_sorted, p_sorted = y[order], np.asarray(p)[order]
    tp = np.cumsum(y_sorted)
    last_of_tie = np.r_[p_sorted[1:] != p_sorted[:-1], True]   # evaluate at distinct thresholds only
    tp, k = tp[last_of_tie], np.flatnonzero(last_of_tie) + 1
    precision, recall = tp / k, tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def subgroup_table(ids, risks, labels, outcomes, attrs):
    """Hourly discrimination and patient-level alarm metrics per subgroup (same threshold and rule for all)."""
    index = {pid: i for i, pid in enumerate(ids)}
    out = outcomes.set_index("patient_id")
    groups = [("Tümü", "Tüm test hastaları", list(ids))]
    for column in attrs.columns:
        present = attrs[column].unique()
        ordered = [v for v in AGE_LABELS if v in present] if column == "Yaş grubu" else sorted(present)
        for value in ordered + sorted(set(present) - set(ordered)):
            members = attrs.index[attrs[column] == value]
            groups.append((column, value, [pid for pid in members if pid in index]))
    rows = []
    for column, value, members in groups:
        o = out.loc[members]
        y = np.concatenate([labels[index[pid]] for pid in members])
        p = np.concatenate([risks[index[pid]] for pid in members])
        s = summary(o.reset_index())
        ev, neg = o[o.evaluable], o[~o.septic]
        early_lo, early_hi = wilson_interval(int(ev.early4.sum()), len(ev))
        fa_lo, fa_hi = wilson_interval(int(neg.any_alarm.sum()), len(neg))
        rows.append({
            "Grup": column, "Alt grup": value, "Hasta": len(o), "Sepsis": int(o.septic.sum()),
            "AUROC": auroc(y, p), "AUPRC": auprc(y, p), "Pozitif saat (%)": 100 * float(y.mean()),
            "≥4 saat önce alarm (%)": s["early4_pct"], "early4_lo": early_lo, "early4_hi": early_hi,
            "Yanlış alarm (%)": s["false_alarm_pct"], "false_alarm_lo": fa_lo, "false_alarm_hi": fa_hi,
            "Alarm / 100 hasta-gün": s["alarms_per_100_days"],
        })
    return pd.DataFrame(rows)