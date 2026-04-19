from flask import Flask, render_template, request
import joblib
import pandas as pd
from pathlib import Path
from utils_preprocess import preprocess_input

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

model = joblib.load(MODELS_DIR / "model_rtlh.pkl")
imputer = joblib.load(MODELS_DIR / "imputer.pkl")
feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    input_data = {
        "Luas Rumah (M2)": request.form.get("luas_rumah"),
        "Jumlah Penghuni (jiwa)": request.form.get("jumlah_penghuni"),
        "Pondasi": request.form.get("pondasi"),
        "Kondisi Kolom": request.form.get("kondisi_kolom"),
        "Kondisi Rangka Atap": request.form.get("kondisi_rangka_atap"),
        "Kondisi Plafon": request.form.get("kondisi_plafon"),
        "Kondisi Balok": request.form.get("kondisi_balok"),
        "Kondisi Sloof": request.form.get("kondisi_sloof"),
        "Kondisi Jendela": request.form.get("kondisi_jendela"),
        "Kondisi Ventilasi": request.form.get("kondisi_ventilasi"),
        "Kondisi Lantai": request.form.get("kondisi_lantai"),
        "Kondisi Dinding": request.form.get("kondisi_dinding"),
        "Kondisi Atap": request.form.get("kondisi_atap"),
        "Material Atap Terluas": request.form.get("material_atap"),
        "Material Dinding Terluas": request.form.get("material_dinding"),
        "Material Lantai Terluas": request.form.get("material_lantai"),
        "Sumber Air Minum": request.form.get("sumber_air"),
        "Jarak Sumber Air Minum ke Tempat Pembuangan Air Tinja": request.form.get("jarak_air"),
        "Kamar mandi dan jamban": request.form.get("kamar_mandi"),
        "Jenis Jamban atau Kloset": request.form.get("jenis_jamban"),
        "Jenis TPA Tinja": request.form.get("jenis_tpa"),
    }

    X_input = preprocess_input(input_data, feature_columns)
    X_input_imp = pd.DataFrame(imputer.transform(X_input), columns=X_input.columns)

    pred = model.predict(X_input_imp)[0]

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_input_imp)[0][1]
    else:
        prob = None

    hasil = "Layak Huni" if pred == 1 else "Tidak Layak Huni"

    return render_template("result.html", prediction=hasil, probability=prob)

if __name__ == "__main__":
    app.run(debug=True)