import pandas as pd
import joblib
from flask import Flask,request,jsonify

app=Flask(__name__)

model,columns=joblib.load("model.joblib")

@app.route("/predict",methods=["POST"])
def predict():
    order=request.get_json()

    df=pd.DataFrame([order])
    df=pd.get_dummies(df)
    df=df.reindex(columns=columns,fill_value=0)

    time=round(float(model.predict(df)[0]),1)

    return jsonify({"estimated_delivery_time_min":time})

app.run(port=8000)