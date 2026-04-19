import pandas as pd
import numpy as np

ordinal_map = {
    'Tidak Layak': 0,
    'Kurang Layak': 1,
    'Agak Layak': 2,
    'Menuju Layak': 3,
    'Layak': 4
}

ordinal_cols = [
    'Pondasi',
    'Kondisi Kolom',
    'Kondisi Rangka Atap',
    'Kondisi Plafon',
    'Kondisi Balok',
    'Kondisi Sloof',
    'Kondisi Jendela',
    'Kondisi Ventilasi',
    'Kondisi Lantai',
    'Kondisi Dinding',
    'Kondisi Atap'
]

def preprocess_input(input_dict, feature_columns):
    df = pd.DataFrame([input_dict])

    # ubah numerik
    df["Luas Rumah (M2)"] = pd.to_numeric(df["Luas Rumah (M2)"], errors="coerce")
    df["Jumlah Penghuni (jiwa)"] = pd.to_numeric(df["Jumlah Penghuni (jiwa)"], errors="coerce")

    # mapping ordinal
    for col in ordinal_cols:
        if col in df.columns:
            df[col] = df[col].map(ordinal_map)

    # feature engineering
    df["luas_perkapita"] = df["Luas Rumah (M2)"] / df["Jumlah Penghuni (jiwa)"].replace(0, np.nan)

    df["skor_struktur"] = (
        df["Pondasi"] + df["Kondisi Kolom"] + df["Kondisi Balok"] + df["Kondisi Sloof"]
    )

    df["skor_atap"] = (
        df["Kondisi Atap"] + df["Kondisi Rangka Atap"] + df["Kondisi Plafon"]
    )

    df["skor_hunian"] = (
        df["Kondisi Lantai"] + df["Kondisi Dinding"] + df["Kondisi Jendela"] + df["Kondisi Ventilasi"]
    )

    df["kondisi_kritis"] = (
        (df["Pondasi"] <= 1) | (df["Kondisi Kolom"] <= 1)
    ).astype(int)

    df["total_score_rtlh"] = (
        df["skor_struktur"] + df["skor_atap"] + df["skor_hunian"]
    )

    df["luas_perkapita"] = df["luas_perkapita"].replace([np.inf, -np.inf], np.nan)

    # encoding kategorikal
    df_encoded = pd.get_dummies(df, drop_first=True)

    # samakan kolom dengan training
    for col in feature_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    df_encoded = df_encoded[feature_columns]

    return df_encoded