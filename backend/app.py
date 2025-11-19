from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load model files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Convert input to array
    values = np.array([[
        data["attendance"],
        data["study_hours"],
        data["internal_marks"],
        data["assignments_submitted"],
        data["activities_participation"]
    ]])

    # Scale input
    scaled = scaler.transform(values)

    # Predict
    prediction = model.predict(scaled)[0]
    probas = model.predict_proba(scaled)[0]

    confidence = float(max(probas) * 100)
    output = label_encoder.inverse_transform([prediction])[0]

    return jsonify({
        "prediction": output,
        "confidence": round(confidence, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
