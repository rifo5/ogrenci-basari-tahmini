"""
Deneysel çalışmalar

1) Veri ön inceleme grafikleri
2) Hiperparametre seçimi (eğitim kümesi üzerinde 5 katlı ızgara araması)
3) Dışarıda tutma (hold-out, %80 eğitim / %20 test)
4) 10 katlı tabakalı çapraz doğrulama
5) McNemar testi
6) Tüm veriyle son modellerin eğitilip kaydedilmesi (arayüz bu modelleri kullanır)

Deneyler iki öznitelik kümesi için ayrı ayrı çalıştırılır:
    python backend/experiments.py tum         36 özniteliğin tamamı
    python backend/experiments.py secilmis    feature_selection.py ile seçilenler
"""
import json
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

import evaluation as ev
from data_utils import SETS, build_preprocessor, load_data, output_dirs, select_columns, split_xy
from features import CLASS_ORDER, CLASS_TR, NOMINAL_COLS, SHORT_TR
from models import (EPOCHS, MODEL_NAMES, PARAM_GRIDS, SEED, base_models,
                    train_mlp_with_history)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

TEST_SIZE = 0.20
K_FOLDS = 10
N_JOBS = -1  # aynı anda kullanılacak işlemci çekirdeği (-1: hepsi)
METRIC_COLS = ["Doğruluk", "Kesinlik", "Duyarlılık", "Özgüllük", "F1-skoru", "AUC"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_pipeline(X, clf):
    return Pipeline([("pre", build_preprocessor(X)), ("clf", clf)])


def mlp_params(pipe_params):
    p = {k.replace("clf__", ""): v for k, v in pipe_params.items()}
    p.update(batch_size=64, random_state=SEED)
    return p


# ---------------------------------------------------------------- ön inceleme
def eda(df, FIG, TAB):
    import matplotlib.pyplot as plt
    import seaborn as sns

    counts = df["Target"].map(CLASS_TR).value_counts().reindex([CLASS_TR[c] for c in CLASS_ORDER])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(counts.index, counts.values, color=ev.CLASS_COLORS)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v}\n(%{100 * v / len(df):.1f})", ha="center")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_ylabel("Öğrenci sayısı")
    ax.set_title("Hedef değişkenin sınıf dağılımı", fontweight="bold")
    fig.savefig(FIG / "on_inceleme" / "sinif_dagilimi.png")
    plt.close(fig)

    d = df.copy()
    d["Sınıf"] = d["Target"].map(CLASS_TR)
    order = [CLASS_TR[c] for c in CLASS_ORDER]
    cols = ["Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
            "Curricular units 1st sem (approved)", "Admission grade", "Age at enrollment",
            "Curricular units 1st sem (grade)"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.ravel(), cols):
        sns.boxplot(data=d, x="Sınıf", y=c, order=order, hue="Sınıf", hue_order=order,
                    palette=dict(zip(order, ev.CLASS_COLORS)), ax=ax, legend=False)
        ax.set_title(SHORT_TR[c], fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Önemli sayısal değişkenlerin sınıflara göre dağılımı", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "on_inceleme" / "degisken_kutu_grafikleri.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, c in zip(axes, ["Tuition fees up to date", "Scholarship holder", "Debtor"]):
        tab = pd.crosstab(d[c].map({0: "Hayır", 1: "Evet"}), d["Sınıf"], normalize="index")[order]
        tab.plot(kind="bar", stacked=True, color=ev.CLASS_COLORS, ax=ax, legend=False, rot=0)
        ax.set_title(SHORT_TR[c], fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Oran")
    axes[-1].legend(title="Sınıf", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("İkili değişkenlere göre sınıf oranları", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "on_inceleme" / "ikili_degiskenler.png")
    plt.close(fig)

    num = d.drop(columns=NOMINAL_COLS + ["Target", "Sınıf"])
    corr = num.rename(columns=SHORT_TR).corr()
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, square=True, cbar_kws={"shrink": 0.7})
    ax.set_title("Sayısal değişkenler arası korelasyon matrisi", fontweight="bold")
    fig.savefig(FIG / "on_inceleme" / "korelasyon_matrisi.png")
    plt.close(fig)

    desc = df.drop(columns=NOMINAL_COLS + ["Target"]).describe().T.round(2)
    desc.index = [SHORT_TR.get(i, i) for i in desc.index]
    desc.to_csv(TAB / "betimsel_istatistikler.csv", encoding="utf-8-sig")


# ---------------------------------------------------------------- çapraz doğrulama
def tuned_pipeline(X, code, params):
    pipe = make_pipeline(X, base_models()[code]).set_params(**params)
    if code == "RO":
        pipe.set_params(clf__n_jobs=1)  # katlar zaten paralel çalışıyor
    return pipe


def run_fold(X, y, tr_idx, va_idx, best_params):
    """Tek bir katta 7 modeli eğitir; doğrulama olasılıklarını ve YSA geçmişini döndürür."""
    Xa, Xb, ya, yb = X.iloc[tr_idx], X.iloc[va_idx], y[tr_idx], y[va_idx]
    probas, hist = {}, None
    for code in MODEL_NAMES:
        if code == "YSA":
            pre = build_preprocessor(X).fit(Xa)
            mlp, hist = train_mlp_with_history(mlp_params(best_params[code]), pre.transform(Xa), ya,
                                               pre.transform(Xb), yb)
            probas[code] = mlp.predict_proba(pre.transform(Xb))
        else:
            probas[code] = tuned_pipeline(X, code, best_params[code]).fit(Xa, ya).predict_proba(Xb)
    return probas, hist


# ---------------------------------------------------------------- ana akış
def main(kume="tum"):
    FIG, TAB, MODEL_DIR = output_dirs(kume)
    for sub in ("disarida_tutma", "capraz_dogrulama", "mcnemar"):
        (FIG / sub).mkdir(exist_ok=True)
    df = load_data()
    X, y = split_xy(df)
    X = select_columns(X, kume)
    n_feat = f"({X.shape[1]} öznitelik)"  # iki kümenin grafikleri karışmasın diye başlıklara eklenir
    log(f"Öznitelik kümesi: {SETS[kume][0]}")
    log(f"Veri: {X.shape[0]} örnek, {X.shape[1]} öznitelik, sınıflar: {np.bincount(y)}")
    if kume == "tum":
        (FIG / "on_inceleme").mkdir(exist_ok=True)
        eda(df, FIG, TAB)
        log("Ön inceleme grafikleri kaydedildi")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)

    # --- 1. Hiperparametre seçimi (yalnızca eğitim kümesi kullanılır)
    best_params = {}
    tuning_rows = []
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for code, clf in base_models().items():
        t0 = time.time()
        gs = GridSearchCV(make_pipeline(X, clf), PARAM_GRIDS[code], cv=inner, scoring="f1_macro", n_jobs=N_JOBS)
        gs.fit(X_tr, y_tr)
        best_params[code] = gs.best_params_
        tuning_rows.append({"Model": MODEL_NAMES[code],
                            "En iyi parametreler": ", ".join(f"{k.replace('clf__estimator__', '').replace('clf__', '')}={v}" for k, v in gs.best_params_.items()),
                            "İç CV F1 (makro)": round(gs.best_score_, 4)})
        log(f"{code:4s} ızgara araması bitti ({time.time() - t0:.0f} sn): {gs.best_params_}")
    pd.DataFrame(tuning_rows).to_csv(TAB / "hiperparametreler.csv", index=False, encoding="utf-8-sig")

    # --- 2. Dışarıda tutma
    log("Dışarıda tutma deneyi başlıyor")
    ho_metrics, ho_preds, ho_probas, ho_cms = {}, {}, {}, {}
    for code in MODEL_NAMES:
        if code == "YSA":
            pre = build_preprocessor(X).fit(X_tr)
            mlp, hist = train_mlp_with_history(mlp_params(best_params[code]), pre.transform(X_tr), y_tr,
                                               pre.transform(X_te), y_te)
            pipe = Pipeline([("pre", pre), ("clf", mlp)])
            ev.plot_history(hist, f"YSA - Dışarıda tutma, {EPOCHS} epoch {n_feat}",
                            FIG / "disarida_tutma" / "ysa_egitim_kayip.png",
                            eval_name="Test")  # izleme amaçlı, model seçiminde kullanılmadı
            pd.DataFrame(hist).rename_axis("epoch").to_csv(TAB / "ysa_disarida_tutma_gecmis.csv", encoding="utf-8-sig")
        else:
            pipe = tuned_pipeline(X, code, best_params[code]).fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)
        pred = proba.argmax(1)
        name = MODEL_NAMES[code]
        ho_preds[code], ho_probas[name] = pred, proba
        ho_metrics[code] = ev.compute_metrics(y_te, pred, proba)
        ho_cms[name] = confusion_matrix(y_te, pred)
        log(f"  {code:4s} doğruluk={ho_metrics[code]['Doğruluk']:.4f}  F1={ho_metrics[code]['F1-skoru']:.4f}")

    ho_df = pd.DataFrame(ho_metrics).T[METRIC_COLS].rename_axis("Model")
    ev.plot_confusion_grid(ho_cms, f"Karışıklık matrisleri - Dışarıda tutma, %20 test {n_feat}",
                           FIG / "disarida_tutma" / "karisiklik_matrisleri.png")
    ev.plot_confusion_grid(ho_cms, f"Normalize karışıklık matrisleri - Dışarıda tutma {n_feat}",
                           FIG / "disarida_tutma" / "karisiklik_matrisleri_normalize.png", normalize=True)
    ev.plot_roc_grid(y_te, ho_probas, f"ROC eğrileri, bire karşı hepsi - Dışarıda tutma {n_feat}",
                     FIG / "disarida_tutma" / "roc_egrileri.png")
    ev.plot_roc_comparison(y_te, ho_probas, f"Makro ortalama ROC - Dışarıda tutma {n_feat}",
                           FIG / "disarida_tutma" / "roc_karsilastirma.png")
    ev.plot_metric_bars(ho_df, f"Model performansları - Dışarıda tutma {n_feat}", FIG / "disarida_tutma" / "metrik_karsilastirma.png")

    # --- 3. 10 katlı çapraz doğrulama
    log(f"{K_FOLDS} katlı çapraz doğrulama başlıyor")
    skf = StratifiedKFold(K_FOLDS, shuffle=True, random_state=SEED)
    oof_proba = {c: np.zeros((len(y), 3)) for c in MODEL_NAMES}
    fold_rows = []
    mlp_histories = []
    splits = list(skf.split(X, y))
    results = Parallel(n_jobs=N_JOBS)(delayed(run_fold)(X, y, tr, va, best_params) for tr, va in splits)
    for fold, ((_, va_idx), (probas, hist)) in enumerate(zip(splits, results), 1):
        mlp_histories.append(hist)
        for code, proba in probas.items():
            oof_proba[code][va_idx] = proba
            m = ev.compute_metrics(y[va_idx], proba.argmax(1), proba)
            fold_rows.append({"Kat": fold, "Model": code, **m})

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(TAB / "capraz_dogrulama_kat_sonuclari.csv", index=False, encoding="utf-8-sig")
    cv_mean = folds.groupby("Model")[METRIC_COLS].mean().reindex(list(MODEL_NAMES))
    cv_std = folds.groupby("Model")[METRIC_COLS].std().reindex(list(MODEL_NAMES))

    cv_preds, cv_probas, cv_cms = {}, {}, {}
    for code in MODEL_NAMES:
        name = MODEL_NAMES[code]
        cv_preds[code] = oof_proba[code].argmax(1)
        cv_probas[name] = oof_proba[code]
        cv_cms[name] = confusion_matrix(y, cv_preds[code])
    ev.plot_confusion_grid(cv_cms, f"Karışıklık matrisleri - {K_FOLDS} katlı çapraz doğrulama, tüm katlar {n_feat}",
                           FIG / "capraz_dogrulama" / "karisiklik_matrisleri.png")
    ev.plot_confusion_grid(cv_cms, f"Normalize karışıklık matrisleri - {K_FOLDS} katlı çapraz doğrulama {n_feat}",
                           FIG / "capraz_dogrulama" / "karisiklik_matrisleri_normalize.png", normalize=True)
    ev.plot_roc_grid(y, cv_probas, f"ROC eğrileri, bire karşı hepsi - {K_FOLDS} katlı çapraz doğrulama {n_feat}",
                     FIG / "capraz_dogrulama" / "roc_egrileri.png")
    ev.plot_roc_comparison(y, cv_probas, f"Makro ortalama ROC - {K_FOLDS} katlı ÇD {n_feat}",
                           FIG / "capraz_dogrulama" / "roc_karsilastirma.png")
    ev.plot_cv_histories(mlp_histories, f"YSA - {K_FOLDS} katlı çapraz doğrulama, {EPOCHS} epoch {n_feat}",
                         FIG / "capraz_dogrulama" / "ysa_egitim_kayip.png")
    ev.plot_metric_bars(cv_mean.rename_axis("Model"), f"Model performansları - {K_FOLDS} katlı çapraz doğrulama ortalaması {n_feat}",
                        FIG / "capraz_dogrulama" / "metrik_karsilastirma.png")

    # --- 4. McNemar testi
    mc_ho, p_ho = ev.mcnemar_tables(y_te, ho_preds)
    mc_cv, p_cv = ev.mcnemar_tables(y, cv_preds)
    ev.plot_mcnemar_heatmap(p_ho, f"McNemar testi p-değerleri - Dışarıda tutma {n_feat}", FIG / "mcnemar" / "mcnemar_disarida_tutma.png")
    ev.plot_mcnemar_heatmap(p_cv, f"McNemar testi p-değerleri - {K_FOLDS} katlı ÇD {n_feat}", FIG / "mcnemar" / "mcnemar_capraz_dogrulama.png")

    # --- 5. Tablolar
    def fmt_table(mean_df, std_df=None):
        out = mean_df.copy()
        out.insert(0, "Tür", ["Topluluk öğrenmesi" if c in ("RO", "GB") else "Sınıflandırıcı" for c in out.index])
        out.insert(0, "Model adı", [MODEL_NAMES[c] for c in out.index])
        if std_df is not None:
            for col in METRIC_COLS:
                out[col] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(mean_df[col], std_df[col])]
        else:
            out[METRIC_COLS] = out[METRIC_COLS].round(4)
        return out

    ho_table = fmt_table(ho_df)
    cv_table = fmt_table(cv_mean, cv_std)
    ho_table.to_csv(TAB / "disarida_tutma_sonuclari.csv", encoding="utf-8-sig")
    cv_table.to_csv(TAB / "capraz_dogrulama_sonuclari.csv", encoding="utf-8-sig")
    mc_ho.round(4).to_csv(TAB / "mcnemar_disarida_tutma.csv", index=False, encoding="utf-8-sig")
    mc_cv.round(4).to_csv(TAB / "mcnemar_capraz_dogrulama.csv", index=False, encoding="utf-8-sig")

    best = cv_mean["F1-skoru"].idxmax()
    log(f"En iyi model (10 katlı ÇD makro F1'e göre): {best}")
    best_cls_ho = ev.per_class_table(y_te, ho_preds[best], ho_probas[MODEL_NAMES[best]]).round(4)
    best_cls_cv = ev.per_class_table(y, cv_preds[best], cv_probas[MODEL_NAMES[best]]).round(4)
    best_cls_ho.to_csv(TAB / "en_iyi_model_sinif_bazli_disarida_tutma.csv", index=False, encoding="utf-8-sig")
    best_cls_cv.to_csv(TAB / "en_iyi_model_sinif_bazli_capraz_dogrulama.csv", index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(TAB / "tum_sonuclar.xlsx") as xw:
        ho_table.to_excel(xw, sheet_name="Dışarıda tutma")
        cv_table.to_excel(xw, sheet_name="10 katlı ÇD")
        folds.round(4).to_excel(xw, sheet_name="ÇD kat sonuçları", index=False)
        pd.DataFrame(tuning_rows).to_excel(xw, sheet_name="Hiperparametreler", index=False)
        mc_ho.round(4).to_excel(xw, sheet_name="McNemar (DT)", index=False)
        mc_cv.round(4).to_excel(xw, sheet_name="McNemar (ÇD)", index=False)
        best_cls_ho.to_excel(xw, sheet_name="En iyi - sınıf (DT)", index=False)
        best_cls_cv.to_excel(xw, sheet_name="En iyi - sınıf (ÇD)", index=False)

    # --- 6. Son modeller: tüm veri ile eğitilip kaydedilir
    log("Son modeller tüm veriyle eğitiliyor")
    for code in MODEL_NAMES:
        pipe = tuned_pipeline(X, code, best_params[code])
        pipe.fit(X, y)
        joblib.dump(pipe, MODEL_DIR / f"{code}.joblib", compress=3)

    # öznitelik önemleri (Rastgele Orman)
    (FIG / "on_inceleme").mkdir(exist_ok=True)
    import matplotlib.pyplot as plt
    rf = joblib.load(MODEL_DIR / "RO.joblib")
    names = rf.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names)
    # one-hot sütunlarını ana değişken altında topla
    grouped = {}
    for n, v in imp.items():
        kind, col = n.split("__", 1)
        if kind == "kat":
            col = next(c for c in NOMINAL_COLS if col.startswith(c + "_"))
        grouped[SHORT_TR.get(col, col)] = grouped.get(SHORT_TR.get(col, col), 0) + v
    top = pd.Series(grouped).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    top.plot(kind="barh", color="#2e86c1", ax=ax)
    ax.set_xlabel("Önem (ortalama safsızlık azalması)")
    ax.set_title(f"Rastgele Orman - en önemli {len(top)} değişken {n_feat}", fontweight="bold")
    fig.savefig(FIG / "on_inceleme" / "oznitelik_onemleri.png")
    plt.close(fig)

    defaults = {}
    for c in X.columns:
        defaults[c] = int(X[c].mode()[0]) if c in NOMINAL_COLS or X[c].nunique() <= 2 else float(X[c].median())
    meta = {
        "veri_seti": "UCI - Predict Students' Dropout and Academic Success (id=697)",
        "en_iyi_model": best,
        "model_adlari": MODEL_NAMES,
        "sinif_sirasi": CLASS_ORDER,
        "oznitelik_kumesi": SETS[kume][0],
        "oznitelikler": list(X.columns),
        "varsayilanlar": defaults,
        "cv_sonuclari": {c: {k: round(float(v), 4) for k, v in cv_mean.loc[c].items()} for c in MODEL_NAMES},
        "disarida_tutma_sonuclari": {c: {k: round(float(v), 4) for k, v in ho_df.loc[c].items()} for c in MODEL_NAMES},
        "hiperparametreler": {c: {k.replace("clf__estimator__", "").replace("clf__", ""): str(v) for k, v in p.items()} for c, p in best_params.items()},
    }
    (MODEL_DIR / "model_bilgisi.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Dışarıda tutma ===")
    print(ho_df.round(4).to_string())
    print(f"\n=== {K_FOLDS} katlı çapraz doğrulama (ortalama) ===")
    print(cv_mean.round(4).to_string())
    print("\n=== McNemar (ÇD) ===")
    print(mc_cv.round(4).to_string())
    log("Bitti.")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        N_JOBS = int(sys.argv[2])
    main(sys.argv[1] if len(sys.argv) > 1 else "tum")
