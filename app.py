from flask import Flask, render_template, request
import pickle
import pandas as pd

# Load model and PCA
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("pca.pkl", "rb") as f:
    pca = pickle.load(f)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    
    if request.method == "POST":
        # Get form inputs
        gender = request.form["gender"]
        age = int(request.form["age"])
        smoking = int(request.form["smoking"])
        yellow_fingers = int(request.form["yellow_fingers"])
        anxiety = int(request.form["anxiety"])
        peer_pressure = int(request.form["peer_pressure"])
        chronic_disease = int(request.form["chronic_disease"])
        fatigue = int(request.form["fatigue"])
        allergy = int(request.form["allergy"])
        wheezing = int(request.form["wheezing"])
        alcohol = int(request.form["alcohol"])
        coughing = int(request.form["coughing"])
        shortness_breath = int(request.form["shortness_breath"])
        swallowing = int(request.form["swallowing"])
        chest_pain = int(request.form["chest_pain"])

        # Encode gender
        if gender == "M":
            g_f, g_m = 0, 1
        else:
            g_f, g_m = 1, 0

        # Build input
        input_df = [[
            age, smoking, yellow_fingers, anxiety, peer_pressure,
            chronic_disease, fatigue, allergy, wheezing, alcohol,
            coughing, shortness_breath, swallowing, chest_pain,
            g_f, g_m
        ]]

        # Apply PCA
        pdata = pca.transform(input_df)

        # Predict
        pred = model.predict(pdata)[0]
        proba = model.predict_proba(pdata)[0]

        prediction = f"LUNG CANCER: {pred}"
        probability = f"YES: {proba[1]*100:.2f}%, NO: {proba[0]*100:.2f}%"

    return render_template("index.html", prediction=prediction, probability=probability)

if __name__ == "__main__":
    app.run(debug=True)
