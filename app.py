from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age    = int(request.form.get("Age", 25))
        gender = int(request.form.get("Gender", 0))
        fam    = int(request.form.get("Family_history", 0))
        prediction = model.predict_proba([[age, gender, fam]])
        output = float(prediction[0][1])
        if output > 0.5:
            result = f"Treatment recommended. ML probability score: {output:.2f}"
        else:
            result = f"Treatment unlikely needed. ML probability score: {output:.2f}"
        return render_template("index.html", pred=result)
    except Exception as e:
        return render_template("index.html", pred=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
