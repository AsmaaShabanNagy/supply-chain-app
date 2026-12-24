import datetime as dt
import joblib
import pandas as pd
import streamlit as st

model = joblib.load("late_delivery_model.pkl")
opt = pd.read_csv("options.csv").dropna()

st.title("Late Delivery Prediction")

mode = st.selectbox("Shipping mode", sorted(opt["shipping_mode"].unique()))
country = st.selectbox("Order country", sorted(opt["order_country"].unique()))
payment = st.selectbox("Payment type", sorted(opt["payment_type"].unique()))
date = st.date_input("Order date", dt.date(2018, 1, 15))
time = st.time_input("Order time", dt.time(14, 30))
quantity = st.number_input("Total quantity", min_value=1, value=2)
sales = st.number_input("Total sales", min_value=0.0, value=200.0)
discount = st.slider("Average discount rate", 0.0, 0.25, 0.10)

if st.button("Predict"):
    place = opt[opt["order_country"] == country].iloc[0]
    row = pd.DataFrame([{
        "shipping_mode": mode, "market": place["market"],
        "order_region": place["order_region"], "order_country": country,
        "payment_type": payment, "month": date.month,
        "day_of_week": date.weekday(), "hour": time.hour,
        "quantity": quantity, "sales": sales, "discount_rate": discount,
    }])
    p = model.predict_proba(row)[0, 1]
    st.metric("Late delivery probability", f"{p:.1%}")
    if p >= 0.5:
        st.error("Likely to be LATE")
    else:
        st.success("Likely NOT late")
