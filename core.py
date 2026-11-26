"""
core.py — Core of the sepsis early-warning panel: model, preprocessing, risk, explanation, alarm rule.

Model and preprocessing parameters are read from data/. Preprocessing is identical to the
Colab notebook 02_onisleme_baseline and only uses statistics computed on the training set
(preproc_stats_v1.json).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DATA_DIR = Path(__file__).parent / "data"

# Variable names shown in the panel (Turkish, user-facing)
DISPLAY_NAMES = {
    "HR": "Nabız (HR)", "O2Sat": "Oksijen satürasyonu", "Temp": "Ateş", "SBP": "Sistolik basınç",
    "MAP": "Ortalama arter basıncı", "DBP": "Diyastolik basınç", "Resp": "Solunum hızı",
    "BaseExcess": "Baz fazlası", "HCO3": "Bikarbonat (HCO3)", "FiO2": "Verilen oksijen (FiO2)",
    "pH": "pH", "PaCO2": "PaCO2", "SaO2": "Arteriyel O2 sat.", "AST": "AST (karaciğer)",
    "BUN": "BUN (böbrek)", "Alkalinephos": "Alkalen fosfataz", "Calcium": "Kalsiyum",
    "Chloride": "Klor", "Creatinine": "Kreatinin", "Bilirubin_direct": "Direkt bilirubin",
    "Glucose": "Glukoz", "Lactate": "Laktat", "Magnesium": "Magnezyum", "Phosphate": "Fosfat",
    "Potassium": "Potasyum", "Bilirubin_total": "Total bilirubin", "TroponinI": "Troponin I",
    "Hct": "Hematokrit", "Hgb": "Hemoglobin", "PTT": "PTT (pıhtılaşma)", "WBC": "Lökosit (WBC)",
    "Fibrinogen": "Fibrinojen", "Platelets": "Trombosit", "Age": "Yaş", "Gender": "Cinsiyet",
    "ICULOS": "Yoğun bakımdaki saat", "HospAdmTime": "Hastaneye yatıştan geçen süre",
}


# ---------------------------------------------------------------- model
class CausalBlock(nn.Module):
    def __init__(self, c_in, c_out, k, dilation, dropout):
        super().__init__()
        self.pad = (k - 1) * dilation               # left padding only: the future is never seen
        self.c1 = nn.Conv1d(c_in, c_out, k, dilation=dilation)
        self.c2 = nn.Conv1d(c_out, c_out, k, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        h = self.drop(torch.relu(self.c2(nn.functional.pad(h, (self.pad, 0)))))
        return torch.relu(h + self.res(x))


class TCNModel(nn.Module):
    def __init__(self, n_in, hidden=64, layers=5, dropout=0.2, k=3):
        super().__init__()
        blocks, c = [], n_in
        for i in range(layers):
            blocks.append(CausalBlock(c, hidden, k, 2 ** i, dropout))
            c = hidden
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                           # x: (batch, hours, features)
        return self.head(self.blocks(x.transpose(1, 2)).transpose(1, 2)).squeeze(-1)


# Weights were saved in Colab with the attribute names "tcn" and "cikis"
_STATE_DICT_RENAMES = {"tcn.": "blocks.", "cikis.": "head."}

def _rename_state_dict(state):
    out = {}
    for key, value in state.items():
        for old, new in _STATE_DICT_RENAMES.items():
            if key.startswith(old):
                key = new + key[len(old):]
        out[key] = value
    return out


def _read_config(path):
    """panel_config.json (written by Colab with Turkish keys) -> config with English keys."""
    raw = json.load(open(path, encoding="utf-8"))
    return {
        "model_file": raw["model_dosyasi"],
        "source_model": raw["kaynak_model"],
        "n_features": raw["n_ozellik"],
        "hidden": raw["hid"],
        "layers": raw["katman"],
        "dropout": raw["dropout"],
        "kernel_size": raw.get("cekirdek", 3),
        "max_history": raw["L_MAX"],
        "threshold_5pct": raw["esik_yuzde5"],
        "threshold_10pct": raw["esik_yuzde10"],
        "consecutive_hours": raw.get("ardisik_saat", 3),
    }


# ---------------------------------------------------------------- system
class SepsisSystem:
    """Holds the model, configuration, preprocessing statistics and SHAP reference set."""

    def __init__(self, data_dir=DATA_DIR):
        data_dir = Path(data_dir)
        self.config = _read_config(data_dir / "panel_config.json")
        self.features = json.load(open(data_dir / "ozellik_v2.json", encoding="utf-8"))["V2"]
        stats = json.load(open(data_dir / "preproc_stats_v1.json", encoding="utf-8"))
        self.raw_vars = list(stats["median"])       # raw variables, in Colab order
        self.dynamic_vars = stats["dyn"]            # variables that can be missing
        self.clip_lo, self.clip_hi = pd.Series(stats["clip_lo"]), pd.Series(stats["clip_hi"])
        self.median, self.mean, self.std = (pd.Series(stats[k]) for k in ("median", "mean", "std"))
        c = self.config
        self.model = TCNModel(c["n_features"], c["hidden"], c["layers"], c["dropout"], c["kernel_size"])
        state = torch.load(data_dir / c["model_file"], map_location="cpu")
        self.model.load_state_dict(_rename_state_dict(state))
        self.model.eval()
        self.baselines = torch.tensor(np.load(data_dir / "shap_referans.npy"))
        self.max_history = c["max_history"]

    # ------------------------------------------------------------ preprocessing
    def preprocess(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Raw hourly records of one patient (sorted by ICULOS) -> the model's features."""
        raw = raw.sort_values("ICULOS")
        values = raw[self.raw_vars].astype("float32").copy()
        numeric = list(self.clip_lo.index)          # clipped numeric variables
        values[numeric] = values[numeric].clip(self.clip_lo, self.clip_hi, axis=1)
        measured = values[self.dynamic_vars].notna()
        mask = measured.astype("float32")
        mask.columns = [c + "_m" for c in self.dynamic_vars]
        last_seen = measured.mul(raw["ICULOS"], axis=0).where(measured).ffill()
        delta = (raw["ICULOS"].values[:, None] - last_seen).fillna(72).clip(upper=72).astype("float32")
        delta.columns = [c + "_d" for c in self.dynamic_vars]
        filled = values.ffill().fillna(self.median).astype("float32")
        z = ((filled - self.mean) / self.std).astype("float32")
        return pd.concat([z, mask, delta], axis=1)[self.features].reset_index(drop=True)

    # ------------------------------------------------------------ prediction
    @torch.no_grad()
    def risk(self, X: np.ndarray) -> np.ndarray:
        """Sepsis risk (0-1) for every hour. The model is causal: hour t only sees hours 0..t."""
        x = torch.tensor(np.asarray(X, dtype="float32")).unsqueeze(0)
        return torch.sigmoid(self.model(x))[0].numpy()

    # ------------------------------------------------------------ explanation
    def explain(self, X: np.ndarray, t: int, seed: int = 0) -> pd.DataFrame:
        """Expected Gradients (gradient-based SHAP) for the risk at hour t.
        Returns the logit contribution per variable (value + mask + delta summed)."""
        L = min(t + 1, self.max_history)
        x = torch.tensor(np.asarray(X[t + 1 - L: t + 1], dtype="float32"))
        gen = torch.Generator().manual_seed(seed)
        b = self.baselines[:, -L:]
        alpha = torch.rand(len(b), 1, 1, generator=gen)
        xx = (b + alpha * (x.unsqueeze(0) - b)).requires_grad_(True)
        grad, = torch.autograd.grad(self.model(xx)[:, -1].sum(), xx)
        attr = ((x.unsqueeze(0) - b) * grad).mean(0).sum(0).numpy()
        root = [c[:-2] if c.endswith(("_m", "_d")) else c for c in self.features]
        df = pd.DataFrame({"feature": self.features, "variable": root, "contribution": attr})
        d = df.groupby("variable", sort=False)["contribution"].sum().reset_index()
        d["name"] = d["variable"].map(DISPLAY_NAMES).fillna(d["variable"])
        return d.sort_values("contribution", key=abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- alarm rule
def alarm_series(p: np.ndarray, threshold: float, k: int = 3) -> np.ndarray:
    """Alarm state at hour t: risk >= threshold in each of the last k hours."""
    above = (np.asarray(p) >= threshold).astype(int)
    if k <= 1:
        return above.astype(bool)
    return np.convolve(above, np.ones(k, int), "full")[:len(above)] == k


def alarm_starts(alarm: np.ndarray) -> list:
    """Hours where an alarm switches on. No new alarm is raised while one is still on."""
    alarm = np.asarray(alarm, bool)
    return [int(i) for i in np.flatnonzero(alarm & ~np.r_[False, alarm[:-1]])]


def load_patients(data_dir=DATA_DIR) -> pd.DataFrame:
    """Raw data of the test patients."""
    return pd.read_parquet(Path(data_dir) / "test_hastalar_ham.parquet")
