"""Sentinel Dispatch — Streamlit app.

Run:  streamlit run app.py
"""

import os

import folium
import numpy as np
import shap
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

from model import STATIONS, ZONES, nearest_station, train

st.set_page_config(page_title="Sentinel Dispatch", layout="wide")

FEATURE_LABELS = {
    "Priority": "Priority",
    "Weather_Index": "Weather",
    "Incident_Type": "Incident type",
    "Unit_Type": "Unit type",
    "Hour_of_Day": "Hour of day",
}


@st.cache_resource
def load_model():
    return train(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sentinel_dispatch_data.csv"))


def st_shap(plot, height=160):
    components.html(f"<head>{shap.getjs()}</head><body>{plot.html()}</body>", height=height)


def get_groq_key():
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets.toml locally
        key = None
    return key or os.environ.get("GROQ_API_KEY")


tm = load_model()

# --- Sidebar: incident parameters (values match the training data) ---
st.sidebar.header("Incident parameters")
zone = st.sidebar.selectbox("Zone", list(ZONES))
incident = st.sidebar.selectbox("Incident type", tm.categories["Incident_Type"])
unit = st.sidebar.selectbox("Unit type", tm.categories["Unit_Type"])
priority = st.sidebar.select_slider("Priority (1 = most urgent)", options=[3, 2, 1], value=1)
weather = st.sidebar.selectbox("Weather", tm.categories["Weather_Index"])
hour = st.sidebar.slider("Hour of day", 0, 23, 17)

features = {"Incident_Type": incident, "Unit_Type": unit, "Priority": priority, "Weather_Index": weather, "Hour_of_Day": hour}
pred = tm.predict(features)
base, contributions = tm.explain(features)
station, distance_km = nearest_station(ZONES[zone])

st.title("Sentinel Dispatch: turnout prediction with explanations")
st.caption(
    "Turnout time is the interval between a unit being dispatched and the unit starting to move. "
    "The model is trained on a synthetic dataset of 5,000 incidents (see the notebook)."
)

col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("Operational view")
    m = folium.Map(location=[47.6062, -122.3321], zoom_start=11, tiles="OpenStreetMap")
    for s in STATIONS:
        folium.Marker(s["loc"], popup=s["name"], icon=folium.Icon(color="red", icon="fire")).add_to(m)
    folium.Marker(ZONES[zone], popup=f"Incident: {zone}", icon=folium.Icon(color="blue", icon="info-sign")).add_to(m)
    folium.PolyLine([ZONES[zone], station["loc"]], color="#1f77b4", dash_array="6").add_to(m)
    st_folium(m, width="100%", height=450)

with col2:
    st.subheader("Prediction")
    st.metric("Predicted turnout", f"{pred:.0f} s", delta=f"{pred - base:+.0f} s vs. average", delta_color="inverse")
    st.write(f"Nearest station: **{station['name']}**, {distance_km:.1f} km away (straight-line).")
    st.caption(
        f"Model: gradient-boosted trees. Held-out MAE **{tm.mae:.1f} s** "
        f"(a predict-the-average baseline scores {tm.baseline_mae:.1f} s)."
    )

    top = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    st.markdown("**What drove this prediction**")
    for name, value in top:
        st.write(f"- {FEATURE_LABELS[name]}: {value:+.1f} s")

    api_key = get_groq_key()
    if st.button("Generate dispatcher advisory", disabled=not api_key, help=None if api_key else "Set GROQ_API_KEY to enable"):
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_groq import ChatGroq

        drivers = "; ".join(f"{FEATURE_LABELS[n]} {v:+.0f}s" for n, v in top[:3])
        prompt = ChatPromptTemplate.from_template(
            "You are assisting a fire dispatcher. A {priority_label} {incident} call needs a {unit}. "
            "Weather: {weather}. Hour: {hour}:00. Predicted turnout: {pred:.0f}s (average {base:.0f}s). "
            "Main drivers from the model's SHAP explanation: {drivers}. Nearest station: {station}, {dist:.1f} km. "
            "In 3 short bullet points, explain the prediction and suggest one practical action. "
            "Do not invent facts beyond these numbers."
        )
        chain = prompt | ChatGroq(model_name="llama-3.1-8b-instant", groq_api_key=api_key, temperature=0) | StrOutputParser()
        try:
            with st.spinner("Drafting advisory..."):
                st.info(chain.invoke({
                    "priority_label": f"priority-{priority}", "incident": incident, "unit": unit, "weather": weather,
                    "hour": hour, "pred": pred, "base": base, "drivers": drivers,
                    "station": station["name"], "dist": distance_km,
                }))
        except Exception as exc:  # network / quota errors shouldn't break the dashboard
            st.warning(f"Advisory unavailable right now ({type(exc).__name__}). The prediction above is unaffected.")

st.divider()
st.subheader("Decision transparency (SHAP)")
st.write(
    "Red features push the predicted turnout time up from the average; blue features pull it down. "
    "These are exact Shapley values for this prediction, grouped back into the inputs you chose above."
)
names = list(contributions)
plot = shap.force_plot(
    base,
    np.array([contributions[n] for n in names]),
    features=np.array([str(features[n]) for n in names]),
    feature_names=[FEATURE_LABELS[n] for n in names],
    matplotlib=False,
)
st_shap(plot)
