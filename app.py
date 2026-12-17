import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Solar Wind Anomaly Command Center", layout="wide")
st.title("Solar Wind Anomaly Detection & Geoeffectiveness Command Center")
st.caption("NASA OMNIWeb Hourly Data (Jan 2023 – Oct 2026) | 4-Model Physics-Informed Ensemble")

@st.cache_data
def load_data():
    df = pd.read_csv("processed_solar_wind_advanced.csv", parse_dates=["timestamp"], index_col="timestamp")
    cat = pd.read_csv("anomaly_catalogue_advanced.csv", parse_dates=["start_time", "end_time"])
    jac = pd.read_csv("model_jaccard_matrix.csv", index_col=0)
    lag = pd.read_csv("dst_lag_correlation_advanced.csv")
    return df, cat, jac, lag

df, cat, jac, lag = load_data()

# Sidebar controls
st.sidebar.header("Detection Controls")
model_choice = st.sidebar.selectbox(
    "Highlight anomalies detected by:",
    ["Consensus (>=2/4)", "Mahalanobis (Stats)", "Isolation Forest", "LOF", "MLP Autoencoder"],
)
flag_map = {
    "Consensus (>=2/4)": "is_anomaly",
    "Mahalanobis (Stats)": "flag_mahal",
    "Isolation Forest": "flag_iforest",
    "LOF": "flag_lof",
    "MLP Autoencoder": "flag_ae",
}
flag_col = flag_map[model_choice]

date_range = st.sidebar.date_input(
    "Date Window",
    value=(pd.to_datetime("2024-05-01"), pd.to_datetime("2024-05-20")),
    min_value=df.index.min().date(),
    max_value=df.index.max().date(),
)

if len(date_range) == 2:
    sub = df.loc[str(date_range[0]):str(date_range[1])]
else:
    sub = df.iloc[-500:]

# Top KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Cleaned Hourly Points", f"{len(df):,}")
c2.metric("Detected Storm Intervals", f"{len(cat)}")
c3.metric("Intense Storms (Dst ≤ -100 nT)", f"{(cat['min_Dst_plus6h'] <= -100).sum()}")
c4.metric("Strongest Storm Dst", f"{int(cat['min_Dst_plus6h'].min())} nT")

tab1, tab2, tab3 = st.tabs(["Timeline Explorer", "Model Comparison & Lag", "Event Catalogue"])

with tab1:
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        subplot_titles=("Solar Wind Speed Vsw (km/s)", "Magnetic Field B & Bz GSM (nT)", "Proton Density Np (cm⁻³)", "Geomagnetic Dst Index (nT)")
    )
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Vsw"], name="Vsw", line=dict(color="#00d4ff")), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["B"], name="B", line=dict(color="#ffaa00")), row=2, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Bz"], name="Bz (GSM)", line=dict(color="#ff4d6d")), row=2, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Np"], name="Np", line=dict(color="#7ae582")), row=3, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Dst"], name="Dst", line=dict(color="#b388ff")), row=4, col=1)
    fig.add_hline(y=-100, line_dash="dash", line_color="red", row=4, col=1)

    anoms = sub[sub[flag_col] == 1]
    fig.add_trace(
        go.Scatter(x=anoms.index, y=anoms["Vsw"], mode="markers", name=f"Anomaly ({model_choice})",
                   marker=dict(color="red", size=5)),
        row=1, col=1
    )
    fig.update_layout(height=780, template="plotly_dark", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    colA, colB = st.columns(2)
    with colA:
        st.subheader("Pairwise Model Agreement (Jaccard Index)")
        st.dataframe(jac, use_container_width=True)
    with colB:
        st.subheader("0–12 hr Geoeffective Lag Correlation")
        fig_lag = go.Figure()
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Newell_vs_Dst"], mode="lines+markers", name="Newell Coupling vs Dst"))
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Ey_south_vs_Dst"], mode="lines+markers", name="Southward Ey vs Dst"))
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Ensemble_vs_Dst"], mode="lines+markers", name="4-Model Ensemble vs Dst"))
        fig_lag.update_layout(template="plotly_dark", xaxis_title="Lag (Hours)", yaxis_title="Pearson r")
        st.plotly_chart(fig_lag, use_container_width=True)

with tab3:
    st.subheader("Detected Continuous Anomalous Intervals (Sorted by Worst Dst)")
    st.dataframe(cat, use_container_width=True, height=450)