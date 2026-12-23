import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CLASS_ORDER, NOMINAL_COLS, TARGET

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "data.csv"
SELECTED_PATH = ROOT / "sonuclar" / "oznitelik_secimi" / "secilen_oznitelikler.json"

# Deneyler iki öznitelik kümesiyle yapılır; her birinin çıktıları ayrı klasördedir
SETS = {
    "tum": ("Tüm öznitelikler", "1_tum_oznitelikler"),
    "secilmis": ("Seçilmiş öznitelikler", "2_secilmis_oznitelikler"),
}


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, sep=";")
    # bazı sütun adlarının sonunda tab/boşluk var
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Marital Status": "Marital status"})
    return df


def split_xy(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)}).to_numpy()
    return X, y


def select_columns(X, kume):
    if kume == "tum":
        return X
    chosen = json.loads(SELECTED_PATH.read_text(encoding="utf-8"))["secilenler"]
    return X[[c for c in X.columns if c in chosen]]


def output_dirs(kume):
    """(grafik klasörü, tablo klasörü, model klasörü)"""
    folder = SETS[kume][1]
    dirs = (ROOT / "sonuclar" / folder / "grafikler", ROOT / "sonuclar" / folder / "tablolar",
            ROOT / "modeller" / folder)
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return dirs


# Ablasyon ve SHAP/LIME iki deney türünde de yapılır
TESTS = {"disarida_tutma": "Dışarıda tutma", "capraz_dogrulama": "10 katlı ÇD"}


def make_splits(X, y, deney, seed=42):
    """experiments.py ile aynı bölmeler: [(eğitim indeksleri, test indeksleri), ...]"""
    if deney == "disarida_tutma":
        return [tuple(train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=seed))]
    return list(StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y))


def build_preprocessor(X, one_hot=True, scale=True):
    """
    Nominal değişkenlere one-hot, sayısal değişkenlere standartlaştırma uygular.
    one_hot / scale yalnızca ablasyon çalışmasında kapatılır.
    """
    nominal = [c for c in X.columns if c in NOMINAL_COLS] if one_hot else []
    numeric = [c for c in X.columns if c not in nominal]
    parts = []
    if nominal:
        parts.append(("kat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal))
    if numeric:
        parts.append(("say", StandardScaler() if scale else "passthrough", numeric))
    return ColumnTransformer(parts)
