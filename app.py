import streamlit as st
import pandas as pd
from datetime import datetime

from src.recommender import build_recommender, recommend_pizza
from src.predictor import load_sales_model, predict_daily_sales

# PAGE CONFIG
st.set_page_config(
    page_title="Pizza Recommendation & Sales Prediction",
    layout="wide"
)

st.title("Pizza Recommendation & Sales Prediction System")
st.write("Content-Based Recommendation & Daily Sales Forecasting")

# LOAD DATA
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/pizza_sales_preprocessed.csv")

df = load_data()

# BUILD RECOMMENDER
@st.cache_resource
def load_recommender(df):
    return build_recommender(df)

pizza_df, cosine_sim = load_recommender(df)

# LOAD SALES MODEL
@st.cache_resource
def load_model():
    return load_sales_model()

sales_model = load_model()

# SIDEBAR MENU
menu = st.sidebar.radio(
    "Menu",
    ["Pizza Recommendation", "Sales Prediction"]
)

# RECOMMENDATION PAGE
if menu == "Pizza Recommendation":
    st.subheader("🍕 Pizza Recommendation")

    selected_pizza = st.selectbox(
        "Select Your Favorite Pizza",
        sorted(pizza_df['pizza_name'].unique())
    )

    if st.button("Recommend"):
        recommendations = recommend_pizza(
            selected_pizza,
            pizza_df,
            cosine_sim,
            top_n=5
        )

        if recommendations:
            st.success("Recommended Pizzas:")
            for pizza in recommendations:
                st.write(f"• {pizza}")
        else:
            st.warning("Pizza not found.")

# SALES PREDICTION PAGE
elif menu == "Sales Prediction":
    st.subheader("📈 Daily Sales Prediction")

    selected_date = st.date_input(
        "Select Date",
        datetime.today()
    )

    if st.button("Predict Sales"):
        prediction = predict_daily_sales(
            sales_model,
            selected_date
        )

        st.metric(
            label="Predicted Total Pizza Sales",
            value=f"{prediction} pizzas"
        )

        if selected_date.weekday() >= 5:
            st.info("📌 Weekend detected: Higher demand expected.")
        else:
            st.info("📌 Weekday: Normal demand pattern.")

# FOOTER
st.markdown("---")
st.caption("Built with Streamlit | Machine Learning Project 🍕")
