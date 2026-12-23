"""
Ablasyon çalışması

A) Öznitelik grubu ablasyonu: her seferinde bir öznitelik grubu çıkarılır, başarıdaki değişime bakılır.
B) Bileşen ablasyonu: ön işleme adımları ve YSA'nın parçaları (gizli katman, L2) tek tek çıkarılır.

Dışarıda tutma ve 10 katlı çapraz doğrulama ile ayrı ayrı yapılır. Bütün yapılandırmalar aynı
bölmeler üzerinde ölçülür, tam model ile fark McNemar testiyle sınanır.
Hiperparametreler experiments.py'den alınır, ablasyonda yeniden aranmaz.

Çalıştırma:  python backend/ablation.py tum|secilmis
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

import evaluation as ev
from data_utils import TESTS, build_preprocessor, load_data, make_splits, output_dirs, select_columns, split_xy
from features import FIELDS
from models import MODEL_NAMES, SEED, base_models, load_params

N_JOBS = -1
MODELS = ["LR", "YSA", "RO", "GB"]
FULL = "Tam model"

TAB_OF = {f[0]: f[4] for f in FIELDS}
MONEY = ["Scholarship holder", "Debtor", "Tuition fees up to date"]
MACRO = ["Unemployment rate", "Inflation rate", "GDP"]
GROUPS = {
    "1. dönem dersleri": [c for c, t in TAB_OF.items() if t == "1. Dönem"],
    "2. dönem dersleri": [c for c, t in TAB_OF.items() if t == "2. Dönem"],
    "Her iki dönem": [c for c, t in TAB_OF.items() if t in ("1. Dönem", "2. Dönem")],
    "Burs / borç / harç": MONEY,
    "Makroekonomik": MACRO,
    "Aile (eğitim, meslek)": [c for c in TAB_OF if "other's" in c or "ather's" in c],
    "Bölüm ve başvuru": [c for c, t in TAB_OF.items() if t == "Başvuru"],
    "Kişisel bilgiler": [c for c, t in TAB_OF.items() if t == "Kişisel"],
}


def configs(X):
    """(tür, ad, model kodları, sütunlar, ön işleme seçenekleri, sınıflandırıcı değişiklikleri)"""
    cols = list(X.columns)
    out = [("-", FULL, MODELS, cols, {}, {})]
    for name, group in GROUPS.items():
        if any(c in cols for c in group):
            out.append(("Öznitelik grubu", f"{name} çıkarıldı", MODELS, [c for c in cols if c not in group], {}, {}))
    out += [
        ("Bileşen", "Ölçekleme yok", MODELS, cols, {"scale": False}, {}),
        ("Bileşen", "One-hot kodlama yok", MODELS, cols, {"one_hot": False}, {}),
        ("Bileşen", "YSA: gizli katman yok", ["YSA"], cols, {}, {"hidden_layer_sizes": ()}),
        ("Bileşen", "YSA: L2 düzenlileştirme yok", ["YSA"], cols, {}, {"alpha": 0.0}),
    ]
    return out


def fit_predict(X, y, tr, va, code, params, pre_opts, clf_opts):
    pipe = Pipeline([("pre", build_preprocessor(X, **pre_opts)), ("clf", base_models()[code])]).set_params(**params)
    if code == "RO":
        pipe.set_params(clf__n_jobs=1)
    pipe.set_params(**{f"clf__{k}": v for k, v in clf_opts.items()})
    return pipe.fit(X.iloc[tr], y[tr]).predict(X.iloc[va])


def plot(df, deney, FIG):
    d = df[df["Yapılandırma"] != FULL]
    order = list(dict.fromkeys(d["Yapılandırma"]))
    mat = d.pivot(index="Yapılandırma", columns="Model", values="F1 farkı").reindex(order)[MODELS]
    sig = d.pivot(index="Yapılandırma", columns="Model", values="Anlamlı (α=0.05)").reindex(order)[MODELS]
    text = [["" if pd.isna(v) else f"{v:+.3f}{'*' if s == 'Evet' else ''}" for v, s in zip(a, b)]
            for a, b in zip(mat.to_numpy(), sig.to_numpy())]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(order) + 1.8))
    ax.set_facecolor("white")
    ax.grid(False)
    sns.heatmap(mat, annot=np.array(text), fmt="", cmap="RdBu", center=0, vmin=-0.1, vmax=0.1, ax=ax, linewidths=0.5,
                cbar_kws={"label": "Makro F1 farkı (tam modele göre)"}, xticklabels=[MODEL_NAMES[c].split(" (")[0] for c in MODELS])
    ax.set_title(f"Ablasyon çalışması ({df['Öznitelik sayısı'].max()} öznitelik) - {TESTS[deney]}\n(* : McNemar p < 0.05)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.savefig(FIG / "ablasyon" / f"ablasyon_{deney}.png")
    plt.close(fig)
    return text, order


def main(kume="tum", deney="capraz_dogrulama"):
    FIG, TAB, _ = output_dirs(kume)
    (FIG / "ablasyon").mkdir(exist_ok=True)
    X, y = split_xy(load_data())
    X = select_columns(X, kume)
    params = load_params(kume)
    splits = make_splits(X, y, deney, SEED)
    tested = np.concatenate([va for _, va in splits])  # tahmin edilen öğrenciler

    cfgs = configs(X)
    jobs = [(i, code, f) for i, c in enumerate(cfgs) for code in c[2] for f in range(len(splits))]
    preds = Parallel(n_jobs=N_JOBS)(
        delayed(fit_predict)(X[cfgs[i][3]], y, *splits[f], code, params[code], cfgs[i][4], cfgs[i][5])
        for i, code, f in jobs)

    oof = {}
    for (i, code, f), p in zip(jobs, preds):
        oof.setdefault((i, code), np.zeros(len(y), dtype=int))[splits[f][1]] = p

    rows = []
    for (i, code), p in oof.items():
        kind, name, _, cols, _, _ = cfgs[i]
        # kat ortalamaları, ana deney tablosuyla aynı şekilde hesaplanır
        f1 = np.mean([f1_score(y[va], p[va], average="macro") for _, va in splits])
        acc = np.mean([accuracy_score(y[va], p[va]) for _, va in splits])
        row = {"Tür": kind, "Yapılandırma": name, "Model": code, "Öznitelik sayısı": len(cols),
               "Doğruluk": acc, "F1-skoru": f1}
        if i > 0:
            test, _ = ev.mcnemar_tables(y[tested], {"tam": oof[(0, code)][tested], "ablasyon": p[tested]})
            row["McNemar p"] = test["p-değeri"][0]
        rows.append(row)
    df = pd.DataFrame(rows)
    base = df[df["Yapılandırma"] == FULL].set_index("Model")
    df["Doğruluk farkı"] = df["Doğruluk"] - df["Model"].map(base["Doğruluk"])
    df["F1 farkı"] = df["F1-skoru"] - df["Model"].map(base["F1-skoru"])
    df["Anlamlı (α=0.05)"] = ["-" if pd.isna(p) else ("Evet" if p < 0.05 else "Hayır") for p in df["McNemar p"]]
    df.round(4).to_csv(TAB / f"ablasyon_{deney}.csv", index=False, encoding="utf-8-sig")

    text, order = plot(df, deney, FIG)
    print(f"\n{TESTS[deney]}")
    print(base[["Doğruluk", "F1-skoru"]].round(4).to_string())
    print(pd.DataFrame(text, index=order, columns=MODELS).to_string())


if __name__ == "__main__":
    if len(sys.argv) > 2:
        N_JOBS = int(sys.argv[2])
    for deney in TESTS:
        main(sys.argv[1] if len(sys.argv) > 1 else "tum", deney)
