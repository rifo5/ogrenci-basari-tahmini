"""
Öznitelik seçimi (yalnızca %80'lik eğitim kümesinde yapılır, test kümesi hiç kullanılmaz)

1) Permütasyon önemi: bir sütunun değerleri karıştırılır, makro F1'deki düşüş o sütunun önemidir.
   LR, RO ve GB modellerinin 5 katlı ortalaması alınır, böylece sıralama tek modele bağlı kalmaz.
2) En önemli k öznitelikle 5 katlı F1 hesaplanır. En iyi sonuca bir standart hata kadar yakın olan
   en küçük k seçilir (bir standart hata kuralı).

Çalıştırma:  python backend/feature_selection.py
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

import evaluation as ev  # noqa: F401  (grafik ayarları)
from data_utils import SELECTED_PATH, build_preprocessor, load_data, split_xy
from features import SHORT_TR
from models import SEED

OUT = SELECTED_PATH.parent
N_JOBS = -1
K_VALUES = [3, 5, 8, 10, 12, 15, 18, 20, 25, 30, 36]


def rankers():
    return {
        "LR": LogisticRegression(max_iter=3000),
        "RO": RandomForestClassifier(200, random_state=SEED, n_jobs=1),
        "GB": GradientBoostingClassifier(random_state=SEED),
    }


def fold_importance(X, y, tr, va, name):
    pipe = Pipeline([("pre", build_preprocessor(X)), ("clf", rankers()[name])]).fit(X.iloc[tr], y[tr])
    r = permutation_importance(pipe, X.iloc[va], y[va], scoring="f1_macro", n_repeats=10, random_state=SEED)
    return name, r.importances_mean


def fold_score(X, y, tr, va, name, cols, k):
    pipe = Pipeline([("pre", build_preprocessor(X[cols])), ("clf", rankers()[name])]).fit(X[cols].iloc[tr], y[tr])
    return k, name, f1_score(y[va], pipe.predict(X[cols].iloc[va]), average="macro")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, y = split_xy(load_data())
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr))
    res = Parallel(n_jobs=N_JOBS)(delayed(fold_importance)(X_tr, y_tr, tr, va, n) for tr, va in folds for n in rankers())
    imp = pd.DataFrame({n: np.mean([v for m, v in res if m == n], axis=0) for n in rankers()}, index=X.columns)
    imp["Ortalama"] = imp.mean(axis=1)
    imp = imp.sort_values("Ortalama", ascending=False)

    # öznitelik sayısını seçmek için farklı bir kat bölmesi kullanılır
    folds2 = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(X_tr, y_tr))
    res = Parallel(n_jobs=N_JOBS)(delayed(fold_score)(X_tr, y_tr, tr, va, n, list(imp.index[:k]), k)
                              for k in K_VALUES for tr, va in folds2 for n in rankers())
    scores = pd.DataFrame(res, columns=["k", "Model", "F1"])
    scores["kat"] = scores.groupby(["k", "Model"]).cumcount()
    per_fold = scores.groupby(["k", "kat"])["F1"].mean().unstack()
    mean, se = per_fold.mean(axis=1), per_fold.std(axis=1) / np.sqrt(per_fold.shape[1])
    limit = mean.max() - se[mean.idxmax()]
    k = int(mean[mean >= limit].index.min())
    chosen = list(imp.index[:k])

    table = imp.round(5).rename_axis("Öznitelik").reset_index()
    table.insert(1, "Türkçe adı", table["Öznitelik"].map(SHORT_TR))
    table.insert(0, "Sıra", range(1, len(table) + 1))
    table["Seçildi"] = ["Evet" if c in chosen else "Hayır" for c in table["Öznitelik"]]
    table.to_csv(OUT / "oznitelik_siralamasi.csv", index=False, encoding="utf-8-sig")
    curve = scores.groupby(["k", "Model"])["F1"].mean().unstack()
    curve["Ortalama"], curve["Standart hata"] = mean, se
    curve.round(4).to_csv(OUT / "oznitelik_sayisi_f1.csv", encoding="utf-8-sig")
    SELECTED_PATH.write_text(json.dumps({"k": k, "secilenler": chosen}, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 10))
    d = imp["Ortalama"][::-1]
    ax.barh([SHORT_TR[c] for c in d.index], d, color=["#2e86c1" if c in chosen else "#c8ced6" for c in d.index])
    ax.set_xlabel("Permütasyon önemi (makro F1'deki ortalama düşüş)")
    ax.set_title(f"Öznitelik sıralaması (mavi: seçilen {k} öznitelik)", fontweight="bold")
    fig.savefig(OUT / "oznitelik_siralamasi.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for n in rankers():
        ax.plot(curve.index, curve[n], marker="o", ms=4, lw=1.2, alpha=0.7, label=n)
    ax.errorbar(mean.index, mean, yerr=se, color="black", marker="o", lw=2, capsize=3, label="Ortalama ± standart hata")
    ax.axhline(limit, color="grey", ls=":", label="Bir standart hata sınırı")
    ax.axvline(k, color="#c0392b", ls="--", label=f"Seçilen: k = {k}")
    ax.set_xlabel("Öznitelik sayısı")
    ax.set_ylabel("Makro F1 (eğitim kümesinde 5 katlı ÇD)")
    ax.set_title("Öznitelik sayısının başarıya etkisi", fontweight="bold")
    ax.legend()
    fig.savefig(OUT / "oznitelik_sayisi_f1.png")
    plt.close(fig)

    print(curve.round(4).to_string())
    print(f"\nSeçilen {k} öznitelik:")
    print(table.head(k).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        N_JOBS = int(sys.argv[1])
    main()
