import os
import json
import numpy as np
from flask import Flask, render_template, request, jsonify

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
MODEL_PATH = os.path.join(BASE_DIR, 'model_weights.json')

app = Flask(__name__, template_folder=TEMPLATE_DIR)

with open(MODEL_PATH, 'r', encoding='utf-8') as f:
    MODEL_DATA = json.load(f)

FEATURE_COLUMNS = MODEL_DATA['feature_columns']
SCALER_MEAN = np.array(MODEL_DATA['scaler_mean'], dtype=np.float64)
SCALER_SCALE = np.array(MODEL_DATA['scaler_scale'], dtype=np.float64)
WEIGHTS = [np.array(w, dtype=np.float64) for w in MODEL_DATA['weights']]
BIASES = [np.array(b, dtype=np.float64) for b in MODEL_DATA['biases']]
METRICS = MODEL_DATA.get('metrics', {})


def relu(x):
    return np.maximum(0.0, x)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def predict_ann(feature_vector):
    x_scaled = (feature_vector - SCALER_MEAN) / SCALER_SCALE
    a = x_scaled
    for i in range(len(WEIGHTS) - 1):
        z = np.dot(a, WEIGHTS[i]) + BIASES[i]
        a = relu(z)
    z_out = np.dot(a, WEIGHTS[-1]) + BIASES[-1]
    prob = float(sigmoid(z_out)[0])
    return prob


def build_feature_vector(payload):
    raw_map = {col: 0.0 for col in FEATURE_COLUMNS}

    raw_map['Age'] = float(payload.get('Age', 50))
    raw_map['RestingBP'] = float(payload.get('RestingBP', 120))
    raw_map['Cholesterol'] = float(payload.get('Cholesterol', 200))
    raw_map['FastingBS'] = float(payload.get('FastingBS', 0))
    raw_map['MaxHR'] = float(payload.get('MaxHR', 150))
    raw_map['Oldpeak'] = float(payload.get('Oldpeak', 0.0))

    sex_key = f"Sex_{payload.get('Sex', 'M')}"
    cp_key = f"ChestPainType_{payload.get('ChestPainType', 'ATA')}"
    ecg_key = f"RestingECG_{payload.get('RestingECG', 'Normal')}"
    angina_key = f"ExerciseAngina_{payload.get('ExerciseAngina', 'N')}"
    slope_key = f"ST_Slope_{payload.get('ST_Slope', 'Up')}"

    for key in [sex_key, cp_key, ecg_key, angina_key, slope_key]:
        if key in raw_map:
            raw_map[key] = 1.0

    return np.array([raw_map[col] for col in FEATURE_COLUMNS], dtype=np.float64)


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', metrics=METRICS)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json(force=True)
        vec = build_feature_vector(data)
        prob = predict_ann(vec)
        prediction = 1 if prob >= 0.5 else 0

        if prob >= 0.75:
            risk_level = "Risiko Tinggi"
            advice = "Terdeteksi indikator klinis dengan probabilitas tinggi terhadap gangguan kardiovaskular. Segera konsultasikan dengan dokter spesialis jantung untuk pemeriksaan lanjutan."
        elif prob >= 0.5:
            risk_level = "Risiko Sedang–Tinggi"
            advice = "Model memprediksi adanya kecenderungan risiko penyakit jantung. Disarankan melakukan pemeriksaan medis rutin serta menjaga pola makan dan aktivitas fisik."
        elif prob >= 0.25:
            risk_level = "Risiko Rendah–Sedang"
            advice = "Hasil prediksi berada di bawah ambang risiko, namun tetap perhatikan faktor tekanan darah, kadar kolesterol, dan gaya hidup sehat."
        else:
            risk_level = "Normal / Risiko Rendah"
            advice = "Parameter klinis menunjukkan kondisi jantung yang relatif normal. Pertahankan pola hidup sehat dan olahraga teratur."

        return jsonify({
            "success": True,
            "prediction": prediction,
            "probability": round(prob * 100, 2),
            "risk_level": risk_level,
            "advice": advice
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5000)
