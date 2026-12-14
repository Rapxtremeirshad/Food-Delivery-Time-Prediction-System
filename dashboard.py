import pandas as pd
import requests
import streamlit as st

st.title("Food Delivery Time Prediction")

distance=st.slider("Distance (km)",0.5,20.0,5.0)
prep=st.slider("Preparation Time (min)",5,30,15)
traffic=st.selectbox("Traffic",["Low","Medium","High"])
weather=st.selectbox("Weather",["Clear","Rainy","Foggy","Snowy","Windy"])
period=st.selectbox("Time of Day",["Morning","Afternoon","Evening","Night"])

if st.button("Predict"):
    order={"Distance_km":distance,"Preparation_Time_min":prep,"Traffic_Level":traffic,"Weather":weather,"Time_of_Day":period}
    try:
        res=requests.post("http://127.0.0.1:8000/predict",json=order,timeout=10)
        res.raise_for_status()
        time=res.json()["estimated_delivery_time_min"]
        st.success("Estimated Delivery Time = "+str(time)+" minutes")
    except requests.RequestException:
        st.error("Prediction failed. Check that the API is running.")

df=pd.read_csv("clean_data.csv")

st.subheader("Distance vs Delivery Time")
st.scatter_chart(df,x="Distance_km",y="Delivery_Time_min")

for col in ["Traffic_Level","Weather","Time_of_Day"]:
    st.subheader("Delivery Time by "+col)
    st.bar_chart(df.groupby(col)["Delivery_Time_min"].mean())

st.subheader("Orders by Time of Day")
st.bar_chart(df["Time_of_Day"].value_counts())