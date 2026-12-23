"""
Öznitelik seçiminden önce ve sonraki modellerin karşılaştırılması

Her model 36 öznitelikle ve seçilmiş özniteliklerle aynı 10 kat üzerinde eğitilir;
aynı öğrenciler için verdikleri tahminler McNemar testiyle karşılaştırılır.

Çalıştırma:  python backend/compare_sets.py
"""
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

import evaluation as ev
from data_utils import SETS, load_data, output_dirs, select_columns, split_xy
from experiments import K_FOLDS, run_fold
from models import MODEL_NAMES, SEED, load_params

N_JOBS = -1


def fold(X, y, tr, va, params):
    warnings.filterwarnings("ignore")
    return {c: p.argmax(axis=1) for c, p in run_fold(X, y, tr, va, params)[0].items()}


def main():
    X, y = split_xy(load_data())
    splits = list(StratifiedKFold(K_FOLDS, shuffle=True, random_state=SEED).split(X, y))
    data = {k: (select_columns(X, k), load_params(k)) for k in SETS}
    jobs = [(k, i) for k in SETS for i in range(K_FOLDS)]
    out = Parallel(n_jobs=N_JOBS)(delayed(fold)(data[k][0], y, *splits[i], data[k][1]) for k, i in jobs)
    preds = {k: {c: np.zeros(len(y), dtype=int) for c in MODEL_NAMES} for k in SETS}
    for (k, i), res in zip(jobs, out):
        for c, p in res.items():
            preds[k][c][splits[i][1]] = p

    folds = {k: pd.read_csv(output_dirs(k)[1] / "capraz_dogrulama_sonuclari.csv", index_col=0) for k in SETS}
    hold = {k: pd.read_csv(output_dirs(k)[1] / "disarida_tutma_sonuclari.csv", index_col=0) for k in SETS}
    mean = {k: folds[k].map(lambda v: float(str(v).split(" ± ")[0]) if "±" in str(v) else v) for k in SETS}
    std = {k: folds[k].map(lambda v: float(str(v).split(" ± ")[1]) if "±" in str(v) else v) for k in SETS}
    rows = []
    for c in MODEL_NAMES:
        test, _ = ev.mcnemar_tables(y, {"36": preds["tum"][c], "secilmis": preds["secilmis"][c]})
        row = {"Model": c}
        for m in ("Doğruluk", "F1-skoru"):
            for name, src in (("ÇD", mean), ("Dışarıda tutma", hold)):
                a, b = float(src["tum"].loc[c, m]), float(src["secilmis"].loc[c, m])
                row.update({f"{name} {m} (36)": a, f"{name} {m} (15)": b, f"{name} {m} farkı": round(b - a, 4)})
        row["McNemar p (ÇD)"] = test["p-değeri"][0]
        row["Anlamlı (α=0.05)"] = "Evet" if test["p-değeri"][0] < 0.05 else "Hayır"
        rows.append(row)
    df = pd.DataFrame(rows)
    # yeniden üretilen tahminler ana deneydekilerle aynı mı?
    for k in SETS:
        for c in MODEL_NAMES:
            acc = np.mean([(preds[k][c][va] == y[va]).mean() for _, va in splits])
            assert abs(acc - float(mean[k].loc[c, "Doğruluk"])) < 1e-3, (k, c, acc)

    folder = output_dirs("tum")[1].parent.parent / "oznitelik_secimi"
    df.round(4).to_csv(folder / "once_sonra_karsilastirma.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    pos = np.arange(len(MODEL_NAMES))
    for i, (k, color) in enumerate(zip(SETS, ("#7f8c8d", "#2e86c1"))):
        vals = [mean[k].loc[c, "F1-skoru"] for c in MODEL_NAMES]
        errs = [std[k].loc[c, "F1-skoru"] for c in MODEL_NAMES]
        bars = ax.bar(pos + (i - 0.5) * 0.38, vals, 0.36, yerr=errs, capsize=3, color=color,
                      label=f"{SETS[k][0]} ({data[k][0].shape[1]})")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, 0.515, f"{v:.3f}", ha="center", color="white", fontsize=9)
    ax.set_xticks(pos, [MODEL_NAMES[c].split(" (")[0].replace(" ", "\n", 1) for c in MODEL_NAMES])
    ax.set_ylim(0.5, 0.8)
    ax.set_ylabel("Makro F1 (10 katlı ÇD, ± std)")
    ax.set_title("Öznitelik seçiminden önce ve sonra", fontweight="bold")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2)
    fig.savefig(folder / "once_sonra_karsilastirma.png")
    plt.close(fig)
    print(df.to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        N_JOBS = int(sys.argv[1])
    main()
