import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from statsmodels.stats.contingency_tables import mcnemar

from features import CLASS_ORDER, CLASS_TR

CLASS_LABELS = [CLASS_TR[c] for c in CLASS_ORDER]
CLASS_LABELS_WRAP = [lbl.replace(" ", "\n") for lbl in CLASS_LABELS]  # dar grafikler için
N_CLASSES = len(CLASS_ORDER)
CLASS_COLORS = ["#c0392b", "#e6a117", "#2e86c1"]

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})


# ------------------------------------------------------------------ metrikler
def specificity_per_class(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=range(N_CLASSES))
    spec = []
    for k in range(N_CLASSES):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        spec.append(tn / (tn + fp) if (tn + fp) else 0.0)
    return np.array(spec)


def compute_metrics(y_true, y_pred, proba):
    """Çok sınıflı problem için makro ortalamalı metrikler."""
    return {
        "Doğruluk": accuracy_score(y_true, y_pred),
        "Kesinlik": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Duyarlılık": recall_score(y_true, y_pred, average="macro"),
        "Özgüllük": specificity_per_class(y_true, y_pred).mean(),
        "F1-skoru": f1_score(y_true, y_pred, average="macro"),
        "AUC": roc_auc_score(y_true, proba, multi_class="ovr", average="macro"),
    }


def per_class_table(y_true, y_pred, proba):
    y_bin = label_binarize(y_true, classes=range(N_CLASSES))
    rows = []
    spec = specificity_per_class(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, average=None)
    f1 = f1_score(y_true, y_pred, average=None)
    for k in range(N_CLASSES):
        rows.append(
            {
                "Sınıf": CLASS_LABELS[k],
                "Kesinlik": prec[k],
                "Duyarlılık": rec[k],
                "Özgüllük": spec[k],
                "F1-skoru": f1[k],
                "AUC": roc_auc_score(y_bin[:, k], proba[:, k]),
                "Örnek sayısı": int((y_true == k).sum()),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ McNemar
def mcnemar_tables(y_true, preds: dict):
    """Tüm model çiftleri için McNemar testi. preds: {model_adı: tahminler}"""
    names = list(preds)
    pmat = pd.DataFrame(np.ones((len(names), len(names))), index=names, columns=names)
    rows = []
    for a, b in itertools.combinations(names, 2):
        ca = preds[a] == y_true
        cb = preds[b] == y_true
        n00 = int(np.sum(ca & cb))
        n01 = int(np.sum(ca & ~cb))  # a doğru, b yanlış
        n10 = int(np.sum(~ca & cb))  # a yanlış, b doğru
        n11 = int(np.sum(~ca & ~cb))
        exact = (n01 + n10) < 25
        res = mcnemar([[n00, n01], [n10, n11]], exact=exact, correction=True)
        stat = np.nan if exact else res.statistic
        pmat.loc[a, b] = pmat.loc[b, a] = res.pvalue
        rows.append(
            {
                "Model A": a,
                "Model B": b,
                "A doğru / B yanlış": n01,
                "A yanlış / B doğru": n10,
                "Ki-kare": stat,
                "p-değeri": res.pvalue,
                "Sonuç (α=0.05)": "Anlamlı fark var" if res.pvalue < 0.05 else "Anlamlı fark yok",
            }
        )
    return pd.DataFrame(rows), pmat


# ------------------------------------------------------------------ grafikler
def plot_confusion_grid(cms: dict, title, path, normalize=False):
    n = len(cms)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.1 * rows))
    axes = axes.ravel()
    for ax, (name, cm) in zip(axes, cms.items()):
        data = cm / cm.sum(1, keepdims=True) if normalize else cm
        sns.heatmap(
            data, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", cbar=False,
            xticklabels=CLASS_LABELS_WRAP, yticklabels=CLASS_LABELS_WRAP, ax=ax, annot_kws={"size": 11},
        )
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Tahmin edilen")
        ax.set_ylabel("Gerçek")
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _macro_roc(y_bin, proba):
    grid = np.linspace(0, 1, 300)
    tprs = []
    for k in range(N_CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, k], proba[:, k])
        tprs.append(np.interp(grid, fpr, tpr))
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[0] = 0.0
    return grid, mean_tpr, auc(grid, mean_tpr)


def plot_roc_grid(y_true, probas: dict, title, path):
    y_bin = label_binarize(y_true, classes=range(N_CLASSES))
    n = len(probas)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.3 * rows))
    axes = axes.ravel()
    for ax, (name, proba) in zip(axes, probas.items()):
        for k in range(N_CLASSES):
            fpr, tpr, _ = roc_curve(y_bin[:, k], proba[:, k])
            ax.plot(fpr, tpr, color=CLASS_COLORS[k], lw=1.6,
                    label=f"{CLASS_LABELS[k]} (AUC={auc(fpr, tpr):.3f})")
        g, m, a = _macro_roc(y_bin, proba)
        ax.plot(g, m, "k--", lw=1.6, label=f"Makro ort. (AUC={a:.3f})")
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Yanlış pozitif oranı (1 - Özgüllük)")
        ax.set_ylabel("Doğru pozitif oranı (Duyarlılık)")
        ax.legend(fontsize=7.5, loc="lower right")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_roc_comparison(y_true, probas: dict, title, path):
    y_bin = label_binarize(y_true, classes=range(N_CLASSES))
    fig, ax = plt.subplots(figsize=(7, 6))
    pal = sns.color_palette("tab10", len(probas))
    for c, (name, proba) in zip(pal, probas.items()):
        g, m, a = _macro_roc(y_bin, proba)
        ax.plot(g, m, color=c, lw=1.8, label=f"{name} (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Yanlış pozitif oranı (1 - Özgüllük)")
    ax.set_ylabel("Doğru pozitif oranı (Duyarlılık)")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def plot_history(hist, title, path, eval_name="Doğrulama"):
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    a1.plot(ep, hist["train_loss"], label="Eğitim kaybı", color="#2e86c1", lw=1.8)
    a1.plot(ep, hist["val_loss"], label=f"{eval_name} kaybı", color="#c0392b", lw=1.8)
    a1.set_xlabel("Epoch")
    a1.set_ylabel("Kayıp (çapraz entropi)")
    a1.set_title("Kayıp grafiği", fontweight="bold")
    a1.legend()
    a2.plot(ep, hist["train_acc"], label="Eğitim doğruluğu", color="#2e86c1", lw=1.8)
    a2.plot(ep, hist["val_acc"], label=f"{eval_name} doğruluğu", color="#c0392b", lw=1.8)
    a2.set_xlabel("Epoch")
    a2.set_ylabel("Doğruluk")
    a2.set_title("Eğitim (doğruluk) grafiği", fontweight="bold")
    a2.legend()
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cv_histories(histories, title, path):
    """k-katlı çapraz doğrulamadaki tüm katların eğrileri + ortalama."""
    keys = [("train_loss", "val_loss", "Kayıp (çapraz entropi)", "Kayıp grafiği"),
            ("train_acc", "val_acc", "Doğruluk", "Eğitim (doğruluk) grafiği")]
    ep = np.arange(1, len(histories[0]["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (tk, vk, ylab, ttl) in zip(axes, keys):
        tr = np.array([h[tk] for h in histories])
        va = np.array([h[vk] for h in histories])
        for i in range(len(histories)):
            ax.plot(ep, tr[i], color="#2e86c1", alpha=0.15, lw=0.8)
            ax.plot(ep, va[i], color="#c0392b", alpha=0.15, lw=0.8)
        ax.plot(ep, tr.mean(0), color="#2e86c1", lw=2, label="Eğitim (katların ortalaması)")
        ax.plot(ep, va.mean(0), color="#c0392b", lw=2, label="Doğrulama (katların ortalaması)")
        ax.fill_between(ep, va.mean(0) - va.std(0), va.mean(0) + va.std(0), color="#c0392b", alpha=0.12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylab)
        ax.set_title(ttl, fontweight="bold")
        ax.legend()
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_metric_bars(df, title, path):
    cols = ["Doğruluk", "Duyarlılık", "Özgüllük", "F1-skoru", "AUC"]
    long = df[cols].reset_index().melt(id_vars="Model", var_name="Metrik", value_name="Değer")
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(data=long, x="Model", y="Değer", hue="Metrik", ax=ax, palette="Set2")
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("")
    ax.set_title(title, fontweight="bold")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    fig.savefig(path)
    plt.close(fig)


def plot_mcnemar_heatmap(pmat, title, path):
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    mask = np.eye(len(pmat), dtype=bool)
    text = pmat.map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
    ax.set_facecolor("white")
    ax.grid(False)
    sns.heatmap(pmat, annot=text, fmt="", cmap="RdYlGn", vmin=0, vmax=0.1, mask=mask,
                cbar_kws={"label": "p-değeri"}, ax=ax, linewidths=0.5)
    ax.set_title(title, fontweight="bold")
    ax.tick_params(axis="y", rotation=0)
    fig.savefig(path)
    plt.close(fig)
