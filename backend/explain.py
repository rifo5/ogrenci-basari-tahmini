"""
Model açıklamaları: SHAP, LIME ve "ne olurdu" (karşı-olgusal) senaryoları.
Hem explain_experiments.py hem de masaüstü arayüzü bu fonksiyonları kullanır.

Açıklamalar one-hot sütunları üzerinden değil, orijinal değişkenler üzerinden hesaplanır:
model tek bir fonksiyon gibi görülür (girdi: ham değişkenler, çıktı: sınıf olasılıkları).
"""
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from features import CLASS_ORDER, CLASS_TR, FIELDS, SHORT_TR
from models import SEED

KIND = {f[0]: f[2] for f in FIELDS}
OPTIONS = {f[0]: f[3] for f in FIELDS}


def value_text(col, v):
    """Kodlanmış değeri okunur hale getirir (ör. 9119 -> Bilgisayar Mühendisliği)."""
    if KIND[col] in ("cat", "bin"):
        return OPTIONS[col].get(int(v), str(v))
    return f"{float(v):.2f}".rstrip("0").rstrip(".")


class Explainer:
    def __init__(self, model, X_ref, background=100):
        self.model = model
        self.X_ref = X_ref
        self.cols = list(X_ref.columns)
        bg = X_ref.sample(min(background, len(X_ref)), random_state=SEED).to_numpy(float)
        self.masker = shap.maskers.Independent(bg, max_samples=len(bg))
        self.lime = None

    def proba(self, arr):
        return self.model.predict_proba(pd.DataFrame(arr, columns=self.cols))

    def shap(self, X, permutations=4):
        """SHAP değerleri: (örnek, öznitelik, sınıf) dizisi ve taban olasılıklar."""
        exp = shap.explainers.Permutation(self.proba, self.masker, seed=SEED)
        out = exp(X.to_numpy(float), max_evals=permutations * (2 * len(self.cols) + 1), silent=True)
        return out.values, out.base_values

    def lime_explain(self, x, cls, num_samples=5000):
        """Tek öğrenci için LIME ağırlıkları (sınıf: cls)."""
        if self.lime is None:
            cat = [i for i, c in enumerate(self.cols) if KIND[c] in ("cat", "bin")]
            self.lime = LimeTabularExplainer(
                self.X_ref.to_numpy(float), feature_names=self.cols, class_names=[CLASS_TR[c] for c in CLASS_ORDER],
                categorical_features=cat, discretize_continuous=True, random_state=SEED)
        self.lime.random_state = np.random.RandomState(SEED)
        self.lime.base.random_state = self.lime.random_state
        exp = self.lime.explain_instance(x.to_numpy(float), self.proba, labels=[cls],
                                         num_features=len(self.cols), num_samples=num_samples)
        w = np.zeros(len(self.cols))
        for i, v in exp.as_map()[cls]:
            w[i] = v
        return w, exp.score

    def table(self, x, cls):
        """Tek öğrenci için SHAP ve LIME sonuçları yan yana, SHAP etkisine göre sıralı."""
        sv, _ = self.shap(x.to_frame().T)
        lw, _ = self.lime_explain(x, cls)
        df = pd.DataFrame({
            "Öznitelik": self.cols,
            "Ad": [SHORT_TR[c] for c in self.cols],
            "Değer": [value_text(c, x[c]) for c in self.cols],
            "SHAP": sv[0, :, cls],
            "LIME": lw,
        })
        return df.reindex(df["SHAP"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    def what_if(self, x):
        """Değiştirilebilir koşullar farklı olsaydı modelin vereceği olasılıklar."""
        rows = []
        base = self.proba(x.to_numpy(float)[None, :])[0]
        for name, new in scenarios(x):
            p = self.proba(new.to_numpy(float)[None, :])[0]
            rows.append({"Senaryo": name, **{CLASS_TR[c]: p[i] for i, c in enumerate(CLASS_ORDER)},
                         "Bırakma riski farkı": p[0] - base[0]})
        return pd.DataFrame(rows)


def scenarios(x):
    out = []
    if x.get("Tuition fees up to date") == 0:
        out.append(("Harç ödemeleri güncel olsaydı", x.copy()))
        out[-1][1]["Tuition fees up to date"] = 1
    if x.get("Debtor") == 1:
        out.append(("Borcu olmasaydı", x.copy()))
        out[-1][1]["Debtor"] = 0
    if x.get("Scholarship holder") == 0:
        out.append(("Burs alsaydı", x.copy()))
        out[-1][1]["Scholarship holder"] = 1
    for sem, label in (("1st", "1. dönemde"), ("2nd", "2. dönemde")):
        app, enr = f"Curricular units {sem} sem (approved)", f"Curricular units {sem} sem (enrolled)"
        if app in x and enr in x and x[app] < x[enr]:
            new = x.copy()
            new[app] = new[enr]
            grade, evals = f"Curricular units {sem} sem (grade)", f"Curricular units {sem} sem (evaluations)"
            if grade in x and new[grade] < 10:
                new[grade] = 12  # hiç ders geçmemişse not 0'dır; geçen öğrencilerin tipik notu verilir
            if evals in x:
                new[evals] = max(new[evals], new[enr])
            out.append((f"{label} aldığı tüm dersleri geçseydi", new))
    return out
