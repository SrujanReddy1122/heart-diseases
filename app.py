import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
model = joblib.load("KNN_Heart_model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        form = request.form

        # One patient = one row in the DataFrame
        data = pd.DataFrame([{
            "age": float(form["age"]),
            "sex": float(form["sex"]),
            "cp": float(form["cp"]),
            "trestbps": float(form["trestbps"]),
            "chol": float(form["chol"]),
            "fbs": float(form["fbs"]),
            "restecg": float(form["restecg"]),
            "thalach": float(form["thalach"]),
            "exang": float(form["exang"]),
            "oldpeak": float(form["oldpeak"]),
            "slope": float(form["slope"]),
            "ca": float(form["ca"]),
            "thal": float(form["thal"]),
        }])

        # In this model, 0 means higher risk (check with your notebook)
        if model.predict(data)[0] == 0:
            result = "Higher risk of heart disease"
        else:
            result = "Lower risk of heart disease"

    return render_template("index.html", result=result, form=request.form)


if __name__ == "__main__":
    app.run(debug=True)