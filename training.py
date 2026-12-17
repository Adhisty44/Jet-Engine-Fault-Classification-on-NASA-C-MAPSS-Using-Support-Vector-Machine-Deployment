"""
Modul pelatihan dan evaluasi model klasifikasi kesehatan mesin jet (C-MAPSS FD001).
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVC

from preprocessing import NAMA_KELAS, OPSI_MODEL


def latih_svm_biner(X, y, C):
    """SVM linear bentuk dual: alpha diambil dari SVC, lalu w dan b dihitung manual."""
    engine = SVC(kernel="linear", C=C, tol=1e-3, random_state=42).fit(X, y)
    alphas = np.zeros(len(X))
    alphas[engine.support_] = engine.dual_coef_[0] * y[engine.support_]
    w = (alphas * y) @ X
    margin = (alphas > 0) & (alphas < C - 1e-8)
    pakai = margin if margin.any() else alphas > 0
    b = float(np.mean(y[pakai] - X[pakai] @ w))
    return w, b


class SVMOneVsRest:
    """Multikelas one-vs-rest dari SVM dual form buatan sendiri (seperti di notebook)."""

    def __init__(self, C=0.01):
        self.C = C

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        hasil = [latih_svm_biner(X, np.where(y == k, 1, -1), self.C) for k in self.classes_]
        self.W = np.array([h[0] for h in hasil])
        self.B = np.array([h[1] for h in hasil])
        return self

    def predict(self, X):
        return self.classes_[np.argmax(X @ self.W.T + self.B, axis=1)]


def buat_model(nama_model):
    """Membuat instance model sesuai pilihan pengguna."""
    if nama_model == OPSI_MODEL[0]:
        return SVMOneVsRest(C=0.01)
    if nama_model == OPSI_MODEL[1]:
        return SVC(kernel="linear", C=1.0, class_weight="balanced")
    return RandomForestClassifier(n_estimators=100, random_state=42)


def latih_dan_evaluasi(data, nama_model):
    """Melatih model pada data hasil preprocessing dan menghitung metrik evaluasi."""
    sensor = data["sensor"]
    scaler = data["scaler"]
    train = data["train_df"].copy()

    model = buat_model(nama_model).fit(data["X_train"], data["y_train"])
    train["pred"] = model.predict(scaler.transform(train[sensor])).astype(int)

    val_pred = model.predict(data["X_val"]).astype(int)
    acc_val = accuracy_score(data["y_val"], val_pred)

    hasil = {
        "sensor": sensor,
        "u_latih": data["u_latih"],
        "u_val": data["u_val"],
        "acc_val": acc_val,
        "test": None,
        "acc_test": None,
        "cm": None,
        "laporan": None,
        "train": train,
    }

    if data["test_df"] is not None:
        test = data["test_df"].copy()
        test["pred"] = model.predict(scaler.transform(test[sensor])).astype(int)
        hasil["test"] = test
        hasil["acc_test"] = accuracy_score(test["status_id"], test["pred"])
        hasil["cm"] = confusion_matrix(
            test["status_id"], test["pred"], labels=[0, 1, 2]
        ).tolist()
        hasil["laporan"] = classification_report(
            test["status_id"],
            test["pred"],
            labels=[0, 1, 2],
            target_names=NAMA_KELAS,
            digits=4,
            zero_division=0,
        )

    return hasil
