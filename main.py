"""
Skrip pengecekan pipeline preprocessing dan pelatihan model (SVM dual form & SVM library)
menggunakan dataset C-MAPSS FD001 dari folder datasets/.
"""
from pathlib import Path

from preprocessing import OPSI_MODEL, ambil_bytes, siapkan_data
from training import latih_dan_evaluasi


def main():
    data_dir = Path(__file__).parent / "datasets"
    train_b = ambil_bytes(None, "train_FD001.txt", data_dir)
    test_b = ambil_bytes(None, "test_FD001.txt", data_dir)
    rul_b = ambil_bytes(None, "RUL_FD001.txt", data_dir)

    if train_b is None or test_b is None or rul_b is None:
        raise FileNotFoundError(
            f"File dataset C-MAPSS FD001 tidak lengkap di folder: {data_dir}"
        )

    print("=== 1. PREPROCESSING ===")
    data = siapkan_data(train_b, test_b, rul_b)
    print(f"Sensor terpilih ({len(data['sensor'])}): {data['sensor']}")
    print(f"Jumlah unit latih / validasi: {len(data['u_latih'])} / {len(data['u_val'])}")
    print(f"Shape X_train: {data['X_train'].shape}, X_val: {data['X_val'].shape}")
    print(f"Jumlah baris train_df: {len(data['train_df'])}, test_df: {len(data['test_df'])}")

    for nama_model in [OPSI_MODEL[0], OPSI_MODEL[1]]:
        print(f"\n=== 2. PELATIHAN & EVALUASI: {nama_model} ===")
        hasil = latih_dan_evaluasi(data, nama_model)
        print(f"Akurasi Validasi : {hasil['acc_val']:.4f}")
        print(f"Akurasi Test     : {hasil['acc_test']:.4f}")
        print("Confusion Matrix :", hasil["cm"])
        print("Classification Report:\n" + hasil["laporan"])


if __name__ == "__main__":
    main()
