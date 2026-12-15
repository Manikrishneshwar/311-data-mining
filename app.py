"""Baltimore 311 resolution-time dashboard.

Uses gradient boosting on set A, the lowest 2025 test MAE in the project
(10.41 days). Required inputs are the request type and the printed deadline.
Month, weekday, and hour default to the current time and can be changed.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "models" / "dashboard_meta.json").read_text(encoding="utf-8"))

@st.cache_resource
def load_model():
    model = xgb.XGBRegressor()
    model.load_model(ROOT / "models" / "xgb_set_a.json")
    return model


def predict_days(request_type, sla_days, month, weekday, hour):
    row = pd.DataFrame({
        "request_type": pd.Categorical([request_type], categories=META["categories"]["request_type"]),
        "created_month": pd.Categorical([str(month)], categories=META["categories"]["created_month"]),
        "created_dayofweek": pd.Categorical([str(weekday)], categories=META["categories"]["created_dayofweek"]),
        "created_hour": pd.Categorical([str(hour)], categories=META["categories"]["created_hour"]),
        "sla_days": [float(sla_days)],
    })
    log_pred = load_model().predict(row[META["feature_order"]])
    return float(np.expm1(log_pred[0]))


st.set_page_config(page_title="Baltimore 311 resolution time", layout="wide")
st.title("Predicted days until a Baltimore 311 request closes")
st.caption(
    "Gradient boosting on the features that won the 2025 test: printed deadline, "
    "request type, month, weekday, and hour. Trained on 489,223 requests from 2024. "
    "Typical error on 2025 was 10.4 days, so this is an estimate, not a promise."
)

now = datetime.now()
types = sorted(META["type_median_days"])
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("Request")
    default_type = "HCD-Sanitation Property"
    request_type = st.selectbox(
        "Request type",
        types,
        index=types.index(default_type) if default_type in types else 0,
        help="Required. Types with at least 200 training rows keep their own level. Rare types are Other.",
    )
    sla_days = st.number_input(
        "Printed deadline (days)",
        min_value=0.0,
        max_value=120.0,
        value=10.0,
        step=1.0,
        help="Required. The service window the city prints at filing. The model was only trained inside 0 to 120 days.",
    )
    st.subheader("When it is filed")
    st.caption("Optional. These start at the current time. Change them if the request was filed at another time.")
    month = st.selectbox("Month", list(range(1, 13)), index=now.month - 1,
                         format_func=lambda m: META["months"][m - 1])
    weekday = st.selectbox("Weekday", list(range(7)), index=now.weekday(),
                           format_func=lambda d: META["weekdays"][d])
    hour = st.slider("Hour of day", 0, 23, now.hour)

with right:
    days = predict_days(request_type, sla_days, month, weekday, hour)
    median = META["type_median_days"].get(request_type)
    st.subheader("Estimate")
    st.metric("Predicted days open", f"{days:.1f}")
    if median is not None:
        st.metric("2024 median for this type", f"{median:.1f} days")
    st.write(
        f"For a **{request_type}** request with a **{sla_days:.0f}-day** deadline, "
        f"filed on a **{META['weekdays'][weekday]}** in **{META['months'][month - 1]}** "
        f"at {hour:02d}:00, the model expects it to stay open about {days:.1f} days."
    )
    st.info(
        "Request type and the printed deadline are required because they carry almost all of "
        "the model's advantage. Month, weekday, and hour still change the estimate, and they "
        "default to now so a blank calendar is not sent to the model."
    )
