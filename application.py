import pickle

import numpy as np
from flask import Flask, render_template, request

application = Flask(__name__)
app = application

ridge = pickle.load(open("ridge.pkl", "rb"))
scale = pickle.load(open("scaler.pkl", "rb"))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "POST":
        Temperature = float(request.form.get("Temperature"))
        RH = float(request.form.get("RH"))
        Ws = float(request.form.get("Ws"))
        Rain = float(request.form.get("Rain"))
        FFMC = float(request.form.get("FFMC"))
        DMC = float(request.form.get("DMC"))
        DC = float(request.form.get("DC"))
        ISI = float(request.form.get("ISI"))
        BUI = float(request.form.get("BUI"))
        Classes = float(request.form.get("Classes"))
        Region = float(request.form.get("Region"))

        x = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC, DC, ISI,BUI, Classes, Region]])
        x_scaled = scale.transform(x)
        y_pred = ridge.predict(x_scaled)
        return render_template("hello.html", results=y_pred[0])
    else:
        return render_template("hello.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0")
