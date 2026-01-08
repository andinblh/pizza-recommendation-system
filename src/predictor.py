import joblib
import pandas as pd

MODEL_PATH = "rf_daily_sales_model.pkl"

def load_sales_model():
    return joblib.load(MODEL_PATH)


def predict_daily_sales(model, date):
    features = pd.DataFrame([{
        "day_of_week": date.weekday(),
        "is_weekend": int(date.weekday() >= 5),
        "month": date.month
    }])

    prediction = model.predict(features)[0]
    return int(round(prediction))