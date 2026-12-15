"""Estimate how long a Baltimore 311 request stays open."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "models" / "dashboard_meta.json").read_text(encoding="utf-8"))
BLANK = "Not specified"
# Names people recognize for each Baltimore City council district.
# Taken from the neighborhoods that actually fall in that district.
AREA_NAMES = {
    "1": "Canton, Fells Point, Highlandtown",
    "2": "Frankford, Hamilton, Cedonia",
    "3": "Lauraville, Hamilton Hills",
    "4": "Loch Raven, Homeland",
    "5": "Mount Washington, Cheswolde",
    "6": "Park Heights",
    "7": "Sandtown-Winchester, Penn North, Mondawmin",
    "8": "Irvington, Allendale, Edmondson Village",
    "9": "Harlem Park, Poppleton, Franklin Square",
    "10": "Brooklyn, Pigtown, Cherry Hill",
    "11": "Downtown, Federal Hill, Mount Vernon",
    "12": "Oliver, Remington, Charles Village",
    "13": "Belair-Edison, McElderry Park",
    "14": "Hampden, Waverly, Roland Park",
}


@st.cache_resource
def load_model(model_mtime):
    model = xgb.XGBRegressor()
    model.load_model(ROOT / "models" / "xgb_set_a.json")
    return model


def predict_days(request_type, sla_days, month, weekday, hour, district):
    """A named area uses that area. A blank area is the average across areas.

    A blank used to be sent through as a missing value. That path was never
    learned, and it landed near the slowest area instead of the average.
    """
    named = district not in (None, BLANK)
    districts = [str(district)] if named else list(META["districts"])
    n = len(districts)
    cats = META["categories"]
    row = pd.DataFrame({
        "request_type": pd.Categorical([request_type] * n, categories=cats["request_type"]),
        "created_month": pd.Categorical([str(month)] * n, categories=cats["created_month"]),
        "created_dayofweek": pd.Categorical([str(weekday)] * n, categories=cats["created_dayofweek"]),
        "created_hour": pd.Categorical([str(hour)] * n, categories=cats["created_hour"]),
        "CouncilDistrict": pd.Categorical(districts, categories=cats["CouncilDistrict"]),
        "sla_days": [float(sla_days)] * n,
    })
    model_mtime = (ROOT / "models" / "xgb_set_a.json").stat().st_mtime
    days = np.expm1(load_model(model_mtime).predict(row[META["feature_order"]]))
    if named:
        return float(days[0])
    shares = META["district_share"].get(request_type, {})
    weights = np.array([float(shares.get(d, 0.0)) for d in districts])
    if weights.sum() <= 0:
        weights = np.ones(n)
    return float(np.dot(weights / weights.sum(), days))


st.set_page_config(page_title="Baltimore 311 wait time", layout="wide")
st.title("How long until this 311 request closes?")

now = datetime.now()
types = META["request_types"]
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("Request")
    default_type = "HCD-Sanitation Property"
    request_type = st.selectbox(
        "Request type",
        types,
        index=types.index(default_type) if default_type in types else 0,
    )
    sla_days = st.number_input(
        "City's promised time (days)",
        min_value=0.0,
        max_value=120.0,
        value=10.0,
        step=1.0,
    )
    st.caption(
        "When a request is opened, the city puts a due date on it. Enter how many days "
        "that due date is after the day the request was filed. For example, 5 means the "
        "city said the work should be finished within 5 days. This is the city's promise, "
        "not the estimate on the right."
    )
    district = st.selectbox(
        "Area of the city",
        [BLANK] + META["districts"],
        index=0,
        format_func=lambda d: AREA_NAMES.get(d, d),
        help="Optional. Type a neighborhood you know, such as Canton or Hampden.",
    )
    st.caption(
        "Optional. Type a neighborhood you know, or leave this blank. "
        "A blank area is the average across the list, with more weight on areas where this kind of request is more common. "
        "These are areas inside Baltimore City. Baltimore County is outside the city and is not on this list."
    )

    st.subheader("When it was filed")
    st.caption("These start at the current time. Change them if the request was filed at another time.")
    month = st.selectbox("Month", list(range(1, 13)), index=now.month - 1,
                         format_func=lambda m: META["months"][m - 1])
    weekday = st.selectbox("Weekday", list(range(7)), index=now.weekday(),
                           format_func=lambda d: META["weekdays"][d])
    hour = st.slider("Hour of day", 0, 23, now.hour)

with right:
    days = predict_days(request_type, sla_days, month, weekday, hour, district)
    place = "" if district == BLANK else f" in {AREA_NAMES[district]},"
    article = "An" if request_type[:1].upper() in "AEFHILMNORSX" else "A"
    st.subheader("Estimate")
    st.metric("Days until it closes", f"{days:.1f}")
    st.write(
        f"{article} {request_type} request, with a {sla_days:.0f}-day city promise,{place} "
        f"filed on a {META['weekdays'][weekday]} in {META['months'][month - 1]} "
        f"at {hour:02d}:00, is estimated to stay open about {days:.1f} days."
    )
