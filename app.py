from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
CORS(app)  # ✅ Allow requests from your frontend

multi_model = joblib.load("alert_model.pkl")
binary_model = joblib.load("binary_model.pkl")

@app.route('/')
def home():
    return "✅ Earthquake Prediction API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = [[
        data['magnitude'],
        data['depth'],
        data['cdi'],
        data['mmi'],
        data['sig']
    ]]
    df = pd.DataFrame(features, columns=['magnitude', 'depth', 'cdi', 'mmi', 'sig'])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df)

    alert_pred = multi_model.predict(scaled)[0]
    safety_pred = binary_model.predict(scaled)[0]

    return jsonify({
        "alert": str(alert_pred),
        "status": "Danger" if safety_pred == 1 else "Safe"
    })

if __name__ == '__main__':
    app.run(debug=True)
