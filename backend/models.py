import ast
import json
import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
EPOCHS = 150  # YSA için epoch sayısı (ödevde >= 100 isteniyor)

# kısa ad -> (uzun Türkçe ad, tür)
MODEL_NAMES = {
    "LR": "Lojistik Regresyon",
    "KNN": "K-En Yakın Komşu",
    "DVM": "Destek Vektör Makinesi",
    "KA": "Karar Ağacı",
    "YSA": "Yapay Sinir Ağı (MLP)",
    "RO": "Rastgele Orman",
    "GB": "Gradyan Artırma",
}
ENSEMBLES = {"RO", "GB"}


def base_models():
    return {
        "LR": LogisticRegression(max_iter=3000, random_state=SEED),
        "KNN": KNeighborsClassifier(),
        # DVM olasılık üretmediği için Platt ölçeklemesiyle kalibre edilir (predict_proba için)
        "DVM": CalibratedClassifierCV(SVC(kernel="rbf", random_state=SEED), method="sigmoid", ensemble=False),
        "KA": DecisionTreeClassifier(random_state=SEED),
        # erken durdurma kapalı: ızgara araması da grafiklerdeki gibi tam EPOCHS epoch eğitir
        "YSA": MLPClassifier(max_iter=EPOCHS, n_iter_no_change=EPOCHS, tol=0.0, batch_size=64, random_state=SEED),
        "RO": RandomForestClassifier(n_jobs=-1, random_state=SEED),
        "GB": GradientBoostingClassifier(random_state=SEED),
    }


# Eğitim kümesi üzerinde 5 katlı ızgara araması için parametre uzayları
PARAM_GRIDS = {
    "LR": {"clf__C": [0.01, 0.1, 1, 10]},
    "KNN": {"clf__n_neighbors": [5, 11, 15, 21, 31], "clf__weights": ["uniform", "distance"]},
    "DVM": {"clf__estimator__C": [0.5, 1, 3], "clf__estimator__gamma": ["scale", 0.01]},
    "KA": {"clf__max_depth": [4, 6, 8, 12], "clf__min_samples_leaf": [1, 5, 10]},
    "YSA": {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-2, 1e-1, 1.0], "clf__learning_rate_init": [1e-3, 3e-4]},
    "RO": {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 12], "clf__min_samples_leaf": [1, 3]},
    "GB": {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]},
}


def train_mlp_with_history(params, X_tr, y_tr, X_val, y_val, epochs=EPOCHS):
    """
    MLP'yi partial_fit ile epoch epoch eğitir; her epoch sonunda eğitim ve doğrulama
    kümesindeki kayıp (log-loss) ve doğruluk değerlerini kaydeder.
    """
    mlp = MLPClassifier(**params)
    classes = np.unique(y_tr)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for _ in range(epochs):
            mlp.partial_fit(X_tr, y_tr, classes=classes)
            p_tr = mlp.predict_proba(X_tr)
            p_val = mlp.predict_proba(X_val)
            hist["train_loss"].append(log_loss(y_tr, p_tr, labels=classes))
            hist["val_loss"].append(log_loss(y_val, p_val, labels=classes))
            hist["train_acc"].append(accuracy_score(y_tr, p_tr.argmax(1)))
            hist["val_acc"].append(accuracy_score(y_val, p_val.argmax(1)))
    return mlp, hist


def load_params(kume):
    """experiments.py'nin seçtiği hiperparametreleri okur."""
    from data_utils import output_dirs

    meta = json.loads((output_dirs(kume)[2] / "model_bilgisi.json").read_text(encoding="utf-8"))
    out = {}
    for code, params in meta["hiperparametreler"].items():
        prefix = "clf__estimator__" if code == "DVM" else "clf__"
        out[code] = {}
        for k, v in params.items():
            try:
                v = ast.literal_eval(v)
            except ValueError:
                pass  # "scale" gibi metin değerler olduğu gibi kalır
            out[code][prefix + k] = v
    return out
