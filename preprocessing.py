"""
Modul preprocessing data C-MAPSS FD001 untuk Pemantau Kesehatan Mesin Jet.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
NAMA_KELAS = ["Normal", "Waspada", "Kritis"]
THRESHOLD = [30, 80]  # sama dengan notebook: RUL <= 30 Kritis, <= 80 Waspada
OPSI_MODEL = ["SVM dual form", "SVM library (sklearn)", "Random Forest"]


def rul_ke_status(rul):
    """Konversi nilai Remaining Useful Life (RUL) menjadi label kelas (0, 1, 2)."""
    rul = np.asarray(rul)
    return np.where(rul <= THRESHOLD[0], 2, np.where(rul <= THRESHOLD[1], 1, 0))


def baca(bytes_data):
    """Membaca file teks C-MAPSS FD001 dari bytes menjadi DataFrame."""
    return pd.read_csv(io.BytesIO(bytes_data), sep=r"\s+", header=None, names=COLS)


def ambil_bytes(upload, nama_file, folder):
    """Mengambil bytes file dari widget upload Streamlit atau dari folder lokal."""
    if upload is not None:
        return upload.getvalue()
    p = Path(folder) / nama_file
    return p.read_bytes() if p.exists() else None


def siapkan_data(train_b, test_b=None, rul_b=None):
    """Memproses dataset train dan test (opsional) hingga siap dilatih."""
    train = baca(train_b)
    train["RUL"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    train["status_id"] = rul_ke_status(train["RUL"])

    # pemilihan sensor seperti notebook: buang yang konstan atau korelasi |r| < 0.2 dengan RUL
    sensor = [
        c for c in COLS[5:]
        if train[c].std() > 1e-5 and abs(train[c].corr(train["RUL"])) >= 0.2
    ]

    # pembagian 80/20 berdasarkan unit (seed 42, sama dengan notebook)
    unit = np.array(sorted(train["unit"].unique()))
    np.random.default_rng(42).shuffle(unit)
    n_latih = int(0.8 * len(unit))
    u_latih, u_val = set(unit[:n_latih]), set(unit[n_latih:])
    tr = train[train["unit"].isin(u_latih)]
    va = train[train["unit"].isin(u_val)]

    scaler = StandardScaler().fit(tr[sensor])
    X_train = scaler.transform(tr[sensor])
    y_train = tr["status_id"].to_numpy()
    X_val = scaler.transform(va[sensor])
    y_val = va["status_id"].to_numpy()

    test = None
    if test_b is not None and rul_b is not None:
        test = baca(test_b)
        rul_akhir = pd.read_csv(io.BytesIO(rul_b), sep=r"\s+", header=None)[0].to_numpy()
        peta = dict(zip(range(1, len(rul_akhir) + 1), rul_akhir))
        test["RUL"] = (
            test.groupby("unit")["cycle"].transform("max")
            - test["cycle"]
            + test["unit"].map(peta)
        )
        test["status_id"] = rul_ke_status(test["RUL"])

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "train_df": train,
        "val_df": va,
        "test_df": test,
        "sensor": sensor,
        "u_latih": sorted(map(int, u_latih)),
        "u_val": sorted(map(int, u_val)),
        "scaler": scaler,
    }
