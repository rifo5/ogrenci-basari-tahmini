"""
SHAP ve LIME analizi (en iyi model)

Dışarıda tutma: model %80 ile eğitilir, test kümesindeki öğrenciler açıklanır.
Çapraz doğrulama: her katta model yeniden eğitilir, o katın doğrulama öğrencileri açıklanır; katlar birleştirilir.

Çalıştırma:  python backend/explain_experiments.py tum|secilmis
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline

import evaluation as ev
from data_utils import TESTS, build_preprocessor, load_data, make_splits, output_dirs, select_columns, split_xy
from explain import Explainer
from features import CLASS_ORDER, CLASS_TR, NOMINAL_COLS, SHORT_TR
from models import MODEL_NAMES, SEED, base_models, load_params

N_JOBS = -1
N_SAMPLES = 300  # genel SHAP analizindeki öğrenci sayısı (çapraz doğrulamada katlara eşit bölünür)
N_AGREE = 60  # SHAP ile LIME uyumuna bakılan öğrenci sayısı


def local_plot(table, title, path, top=10):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, col in zip(axes, ("SHAP", "LIME")):
        d = table.reindex(table[col].abs().sort_values(ascending=False).index).head(top)[::-1]
        ax.barh([f"{a} = {v}" for a, v in zip(d["Ad"], d["Değer"])], d[col],
                color=["#2e86c1" if v > 0 else "#c0392b" for v in d[col]])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("Katkı\n(mavi: destekler, kırmızı: karşı çıkar)")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fit_explainer(X, y, tr, best, params):
    model = Pipeline([("pre", build_preprocessor(X)), ("clf", base_models()[best])])
    model.set_params(**params).fit(X.iloc[tr], y[tr])
    return Explainer(model, X.iloc[tr])


def agree(ex, x, k):
    """Bir öğrencide SHAP ile LIME'ın uyumu."""
    t = ex.table(x, k)
    s5, l5 = set(t.head(5)["Ad"]), set(t.reindex(t["LIME"].abs().sort_values(ascending=False).index).head(5)["Ad"])
    return len(s5 & l5), t["SHAP"].corr(t["LIME"], method="spearman"), ex.lime_explain(x, k)[1]


def main(kume="tum", deney="disarida_tutma"):
    FIG, TAB, MODEL_DIR = output_dirs(kume)
    SHAP_DIR, LIME_DIR = FIG / "shap" / deney, FIG / "lime" / deney
    for d in (SHAP_DIR, LIME_DIR):
        d.mkdir(parents=True, exist_ok=True)
    X, y = split_xy(load_data())
    X = select_columns(X, kume)
    n_feat = f"({X.shape[1]} öznitelik) - {TESTS[deney]}"
    best = json.loads((MODEL_DIR / "model_bilgisi.json").read_text(encoding="utf-8"))["en_iyi_model"]
    params = load_params(kume)[best]
    splits = make_splits(X, y, deney, SEED)
    exs = Parallel(n_jobs=N_JOBS)(delayed(fit_explainer)(X, y, tr, best, params) for tr, _ in splits)
    name = MODEL_NAMES[best].split(" (")[0]
    labels = [CLASS_TR[c] for c in CLASS_ORDER]

    # --- SHAP: genel
    per_fold = N_SAMPLES // len(splits)
    samples = [X.iloc[va].sample(per_fold, random_state=SEED) for _, va in splits]
    parts = [(f, p) for f in range(len(splits)) for p in np.array_split(np.arange(per_fold), max(1, 12 // len(splits)))]
    res = Parallel(n_jobs=N_JOBS)(delayed(exs[f].shap)(samples[f].iloc[p]) for f, p in parts)
    sample = pd.concat(samples)
    sv = np.concatenate([r[0] for r in res])
    base = np.concatenate([r[1] for r in res])
    gap = np.abs(base + sv.sum(1) - np.concatenate([ex.model.predict_proba(s) for ex, s in zip(exs, samples)])).max()
    print(f"Toplanabilirlik kontrolü (en büyük sapma): {gap:.2e}")

    imp = pd.DataFrame(np.abs(sv).mean(0), columns=labels, index=sample.columns)
    imp["Toplam"] = imp.sum(axis=1)
    if len(splits) > 1:  # sıralama katlara göre ne kadar değişiyor?
        folds = np.abs(sv).reshape(len(splits), per_fold, *sv.shape[1:]).mean(1).sum(-1)
        imp["Katlar arası std"] = folds.std(0, ddof=1)
        imp["İlk 5'e girdiği kat"] = (pd.DataFrame(folds).rank(axis=1, ascending=False) <= 5).sum().to_numpy()
    imp = imp.sort_values("Toplam", ascending=False)
    out = imp.round(5).rename_axis("Öznitelik").reset_index()
    out.insert(1, "Türkçe adı", out["Öznitelik"].map(SHORT_TR))
    out.to_csv(TAB / f"shap_onemleri_{deney}.csv", index=False, encoding="utf-8-sig")

    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    left = np.zeros(len(top))
    for lab, color in zip(labels, ev.CLASS_COLORS):
        ax.barh([SHORT_TR[c] for c in top.index], top[lab], left=left, color=color, label=lab)
        left += top[lab].to_numpy()
    ax.set_xlabel("Ortalama |SHAP değeri| (olasılığa katkı)")
    ax.set_title(f"SHAP öznitelik önemleri - {name} {n_feat}", fontweight="bold")
    ax.legend(loc="lower right")
    fig.savefig(SHAP_DIR / "shap_onem.png")
    plt.close(fig)

    names = [SHORT_TR[c] + (" [kategorik]" if c in NOMINAL_COLS else "") for c in sample.columns]
    for k, lab in enumerate(labels):
        plt.figure()
        shap.summary_plot(sv[:, :, k], sample.to_numpy(float), feature_names=names, max_display=15, show=False,
                          plot_size=(9.5, 6.5), color_bar_label="Değişkenin değeri", rng=np.random.default_rng(SEED))
        ax = plt.gca()
        ax.set_title(f"SHAP özet grafiği - {lab} {n_feat}", fontweight="bold")
        ax.set_xlabel(f"SHAP değeri ({lab} olasılığına katkı)")
        cb = plt.gcf().axes[-1]
        cb.set_yticklabels(["Düşük", "Yüksek"])
        plt.savefig(SHAP_DIR / f"shap_ozet_{CLASS_ORDER[k]}.png")
        plt.close("all")

    # --- Tek öğrenci örnekleri: her sınıftan doğru tahmin edilen, olasılığı ortanca olan öğrenci + bir hatalı tahmin
    rows_te = np.concatenate([va for _, va in splits])
    fold_of = np.concatenate([[f] * len(va) for f, (_, va) in enumerate(splits)])
    X_te, y_te = X.iloc[rows_te], y[rows_te]
    proba = np.concatenate([ex.model.predict_proba(X.iloc[va]) for ex, (_, va) in zip(exs, splits)])
    pred = proba.argmax(1)
    cases = []
    for k in range(3):
        idx = np.where((pred == k) & (y_te == k))[0]
        cases.append((f"dogru_{CLASS_ORDER[k]}", idx[np.argsort(proba[idx, k])[len(idx) // 2]]))
    wrong = np.where((pred == 2) & (y_te == 0))[0]
    cases.append(("hatali_tahmin", wrong[np.argmax(proba[wrong, 2])]))
    rows, what = [], []
    for case, i in cases:
        ex, x, k = exs[fold_of[i]], X_te.iloc[i], int(pred[i])
        t = ex.table(x, k)
        title = f"Gerçek: {labels[y_te[i]]}  |  Tahmin: {labels[k]} (%{100 * proba[i, k]:.0f})"
        local_plot(t, f"{title}  {n_feat}", LIME_DIR / f"shap_lime_{case}.png")
        t.insert(0, "Örnek", f"{case} - {title}")
        rows.append(t)
        w = ex.what_if(x)
        w.insert(0, "Örnek", case)
        what.append(w)
    pd.concat(rows).round(4).to_csv(TAB / f"shap_lime_ornekler_{deney}.csv", index=False, encoding="utf-8-sig")
    pd.concat(what).round(4).to_csv(TAB / f"ne_olurdu_ornekler_{deney}.csv", index=False, encoding="utf-8-sig")

    # --- SHAP ile LIME ne kadar uyuşuyor
    rng = np.random.default_rng(SEED)
    pick = np.concatenate([rng.choice(np.where(fold_of == f)[0], N_AGREE // len(splits), replace=False)
                           for f in range(len(splits))])
    ag = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(agree)(exs[fold_of[i]], X_te.iloc[i], int(pred[i])) for i in pick),
                      columns=["Ortak öznitelik (ilk 5)", "Spearman korelasyonu", "LIME yerel R²"])
    ag.describe().loc[["mean", "std", "min", "max"]].round(3).to_csv(TAB / f"shap_lime_uyumu_{deney}.csv", encoding="utf-8-sig")

    print(f"Model: {name} - {TESTS[deney]}")
    print(out.head(12)[["Türkçe adı"] + labels + ["Toplam"]].to_string(index=False))
    print(ag.mean().round(3).to_string())
    print(pd.concat(what).round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        N_JOBS = int(sys.argv[2])
    for deney in TESTS:
        main(sys.argv[1] if len(sys.argv) > 1 else "tum", deney)
