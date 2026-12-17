import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Solar Wind Anomaly Command Center",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark-mode spacing & card polish
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 10px;
            padding: 12px 16px;
        }
        .insight-box {
            background: rgba(0, 212, 255, 0.07);
            border-left: 3px solid #00d4ff;
            padding: 10px 14px;
            border-radius: 4px;
            font-size: 0.92rem;
            margin-top: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    df = pd.read_csv("processed_solar_wind_advanced.csv", parse_dates=["timestamp"], index_col="timestamp")
    cat = pd.read_csv("anomaly_catalogue_advanced.csv", parse_dates=["start_time", "end_time"])
    jac = pd.read_csv("model_jaccard_matrix.csv", index_col=0)
    lag = pd.read_csv("dst_lag_correlation_advanced.csv")
    return df, cat, jac, lag


df, cat, jac, lag = load_data()

# =========================================================
# HEADER & TOP KPIs
# =========================================================
st.title("☀️ Solar Wind Anomaly Command Center")
st.caption("NASA OMNIWeb Hourly Data (Jan 2023 – Oct 2026)  •  Physics-Informed 4-Model Unsupervised Ensemble")

intense_count = int((cat["min_Dst_plus6h"] <= -100).sum())
moderate_count = int(((cat["min_Dst_plus6h"] > -100) & (cat["min_Dst_plus6h"] <= -50)).sum())
worst_storm = cat.sort_values("min_Dst_plus6h").iloc[0]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Hourly Observations", f"{len(df):,}")
k2.metric("Detected Intervals", f"{len(cat)}")
k3.metric("Intense Storms (Dst ≤ -100)", f"{intense_count}")
k4.metric("Moderate Storms (-100 < Dst ≤ -50)", f"{moderate_count}")
k5.metric("Peak Storm Dst", f"{int(worst_storm['min_Dst_plus6h'])} nT", worst_storm["start_time"].strftime("%b %d, %Y"))

st.divider()

# =========================================================
# SIDEBAR CONTROLS
# =========================================================
st.sidebar.header("🎛️ Controls")

model_choice = st.sidebar.selectbox(
    "Anomaly Marker Source",
    [
        "Consensus (≥ 2/4 models)",
        "Mahalanobis Distance (Stats)",
        "Isolation Forest (Tree)",
        "Local Outlier Factor (Density)",
        "MLP Autoencoder (Neural)",
    ],
)
flag_map = {
    "Consensus (≥ 2/4 models)": "is_anomaly",
    "Mahalanobis Distance (Stats)": "flag_mahal",
    "Isolation Forest (Tree)": "flag_iforest",
    "Local Outlier Factor (Density)": "flag_lof",
    "MLP Autoencoder (Neural)": "flag_ae",
}
flag_col = flag_map[model_choice]

st.sidebar.subheader("⚡ Quick-Jump Storm Presets")
presets = {
    "May 2024 G5 Superstorm": ("2024-05-05", "2024-05-18"),
    "Oct 2024 Severe Storm": ("2024-10-05", "2024-10-16"),
    "Jan 2026 High-Speed ICME": ("2026-01-15", "2026-01-25"),
    "Nov 2025 Major Storm": ("2025-11-08", "2025-11-18"),
    "Apr 2023 Classic ICME": ("2023-04-19", "2023-04-28"),
    "Custom Date Window": None,
}
preset_name = st.sidebar.radio("View window", list(presets.keys()), index=0)

if presets[preset_name] is not None:
    s_default, e_default = presets[preset_name]
    start_d, end_d = pd.to_datetime(s_default).date(), pd.to_datetime(e_default).date()
else:
    picked = st.sidebar.date_input(
        "Select start & end dates",
        value=(pd.to_datetime("2024-05-01").date(), pd.to_datetime("2024-05-20").date()),
        min_value=df.index.min().date(),
        max_value=df.index.max().date(),
    )
    start_d, end_d = picked if len(picked) == 2 else (picked[0], picked[0])

sub = df.loc[str(start_d):str(end_d)]
show_bands = st.sidebar.checkbox("Shade consensus storm intervals", value=True)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How to read Dst:**\n"
    "- `Dst > -50 nT`: Quiet / Weak\n"
    "- `-100 < Dst ≤ -50 nT`: Moderate storm\n"
    "- `Dst ≤ -100 nT`: Intense storm"
)

# =========================================================
# MAIN TABS
# =========================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Timeline Explorer",
    "🔎 Storm Inspector",
    "🧠 Models & Lag Analysis",
    "📋 Event Catalogue",
])

# ----------------- TAB 1: TIMELINE -----------------
with tab1:
    st.subheader(f"Solar Wind & Geomagnetic Response ({start_d} → {end_d})")

    fig = make_subplots(
        rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=[0.22, 0.22, 0.18, 0.20, 0.18],
        subplot_titles=(
            "Solar Wind Speed Vsw (km/s)",
            "IMF Magnitude B & North–South Bz GSM (nT)",
            "Proton Density Np (cm⁻³)",
            "Geomagnetic Dst Index (nT)",
            "4-Model Ensemble Severity Score (0–1)",
        ),
    )

    fig.add_trace(go.Scatter(x=sub.index, y=sub["Vsw"], name="Vsw", line=dict(color="#00d4ff", width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["B"], name="B (Total)", line=dict(color="#ffaa00", width=1.6)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Bz"], name="Bz (GSM)", line=dict(color="#ff4d6d", width=1.5)), row=2, col=1)
    fig.add_hline(y=-10, line_dash="dot", line_color="rgba(255,77,109,0.5)", row=2, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Np"], name="Np", line=dict(color="#7ae582", width=1.6)), row=3, col=1)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["Dst"], name="Dst", line=dict(color="#b388ff", width=1.8)), row=4, col=1)
    fig.add_hline(y=-100, line_dash="dash", line_color="#ff4d6d", annotation_text="Intense (-100 nT)", row=4, col=1)
    fig.add_trace(
        go.Scatter(
            x=sub.index, y=sub["ensemble_score"], name="Ensemble Score",
            fill="tozeroy", line=dict(color="#ff9f1c", width=1.4),
        ),
        row=5, col=1,
    )

    # Anomaly markers on Vsw
    anoms = sub[sub[flag_col] == 1]
    fig.add_trace(
        go.Scatter(
            x=anoms.index, y=anoms["Vsw"], mode="markers",
            name=f"Flagged ({model_choice})",
            marker=dict(color="#ff4d6d", size=5.5, symbol="circle"),
        ),
        row=1, col=1,
    )

    # Shaded continuous intervals
    if show_bands:
        in_win = cat[(cat["end_time"] >= pd.Timestamp(start_d)) & (cat["start_time"] <= pd.Timestamp(end_d))]
        for _, r in in_win.iterrows():
            fig.add_vrect(
                x0=max(r["start_time"], pd.Timestamp(start_d)),
                x1=min(r["end_time"], pd.Timestamp(end_d) + pd.Timedelta(hours=23)),
                fillcolor="rgba(255, 77, 109, 0.12)",
                line_width=0,
            )

    fig.update_layout(
        height=900,
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=55, r=25, t=60, b=35),
    )
    st.plotly_chart(fig, use_container_width=True)

# ----------------- TAB 2: STORM INSPECTOR -----------------
with tab2:
    st.subheader("Single-Event Deep Dive (±24 hr Context Window)")
    cat_sorted = cat.sort_values("min_Dst_plus6h").reset_index(drop=True)
    labels = [
        f"{r['start_time'].strftime('%Y-%m-%d %H:%M')}  |  Dst {int(r['min_Dst_plus6h'])} nT  |  {r['probable_type']} ({r['duration_hrs']}h)"
        for _, r in cat_sorted.iterrows()
    ]
    sel_idx = st.selectbox("Choose a detected anomalous interval:", range(len(labels)), format_func=lambda i: labels[i])
    ev = cat_sorted.iloc[sel_idx]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Event Type", ev["probable_type"])
    c2.metric("Duration", f"{int(ev['duration_hrs'])} hrs")
    c3.metric("Model Votes", f"{int(ev['max_votes'])} / 4")
    c4.metric("Peak Vsw / B", f"{ev['max_Vsw']} km/s", f"B: {ev['max_B']} nT")
    c5.metric("Min Bz (GSM)", f"{ev['min_Bz']} nT")
    c6.metric("Min Tp / Tp_exp", f"{ev['min_Tp_ratio']}", "ICME if < 0.5")

    w_start = ev["start_time"] - pd.Timedelta(hours=24)
    w_end = ev["end_time"] + pd.Timedelta(hours=24)
    ev_df = df.loc[w_start:w_end]

    fig_ev = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=("B (orange), Bz GSM (red) & Tp/Tp_exp ratio (right)", "Dst Response (purple) vs Southward Ey (cyan)"),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
    )
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["B"], name="B (nT)", line=dict(color="#ffaa00")), row=1, col=1, secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Bz"], name="Bz GSM (nT)", line=dict(color="#ff4d6d")), row=1, col=1, secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Tp_ratio"], name="Tp / Tp_exp", line=dict(color="#7ae582", dash="dot")), row=1, col=1, secondary_y=True)

    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Dst"], name="Dst (nT)", line=dict(color="#b388ff", width=2)), row=2, col=1, secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Ey_south"], name="Southward Ey (mV/m)", line=dict(color="#00d4ff", width=1.6)), row=2, col=1, secondary_y=True)

    for r_i in (1, 2):
        fig_ev.add_vrect(x0=ev["start_time"], x1=ev["end_time"], fillcolor="rgba(255, 77, 109, 0.16)", line_width=1, line_color="rgba(255,77,109,0.5)", row=r_i, col=1)

    fig_ev.update_layout(height=540, template="plotly_dark", hovermode="x unified")
    st.plotly_chart(fig_ev, use_container_width=True)

    st.markdown(
        f"<div class='insight-box'><b>Automated Physical Interpretation:</b> "
        f"This interval ran from <b>{ev['start_time']}</b> to <b>{ev['end_time']}</b> ({int(ev['duration_hrs'])} hrs). "
        f"With <b>min Bz = {ev['min_Bz']} nT</b>, <b>peak B = {ev['max_B']} nT</b>, and "
        f"<b>min Tp/Tp_exp = {ev['min_Tp_ratio']}</b>, it was classified as <b>{ev['probable_type']}</b> "
        f"and produced a lagged minimum geomagnetic response of <b>Dst = {int(ev['min_Dst_plus6h'])} nT</b> ({ev['severity']}).</div>",
        unsafe_allow_html=True,
    )

# ----------------- TAB 3: MODELS & LAG -----------------
with tab3:
    colA, colB = st.columns(2)
    with colA:
        st.subheader("Pairwise Model Agreement (Jaccard Index)")
        pretty_names = {"flag_mahal": "Mahalanobis", "flag_iforest": "IsoForest", "flag_lof": "LOF", "flag_ae": "Autoencoder"}
        jac_pretty = jac.rename(index=pretty_names, columns=pretty_names)
        fig_hm = px.imshow(
            jac_pretty, text_auto=".3f", color_continuous_scale="Tealgrn", zmin=0, zmax=1, aspect="auto"
        )
        fig_hm.update_layout(height=390, template="plotly_dark", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_hm, use_container_width=True)
        st.markdown(
            "<div class='insight-box'><b>Takeaway:</b> Mahalanobis & Isolation Forest agree strongly on global extremes, "
            "while LOF has lower overlap because it isolates <i>local density anomalies</i>—validating the diversity of a 4-model ensemble.</div>",
            unsafe_allow_html=True,
        )

    with colB:
        st.subheader("0–12 hr Geoeffective Lag Correlation")
        fig_lag = go.Figure()
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Newell_vs_Dst"], mode="lines+markers", name="Newell Coupling vs Dst", line=dict(color="#00d4ff")))
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Ey_south_vs_Dst"], mode="lines+markers", name="Southward Ey vs Dst", line=dict(color="#ff4d6d")))
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Ensemble_vs_Dst"], mode="lines+markers", name="4-Model Ensemble vs Dst", line=dict(color="#7ae582")))
        fig_lag.update_layout(
            height=390, template="plotly_dark",
            xaxis_title="Lag (Hours after Solar Wind Feature Hits)",
            yaxis_title="Pearson Correlation (r)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=20, t=30, b=40),
        )
        st.plotly_chart(fig_lag, use_container_width=True)
        st.markdown(
            "<div class='insight-box'><b>Lead-Time Insight:</b> Direct reconnection drivers (<b>Southward Ey</b> & "
            "<b>Newell Coupling</b>) correlate strongest with Dst at a <b>~2-hour lag</b> (r ≈ -0.60), whereas "
            "broad multivariate disturbances persist for <b>6–7 hours</b>.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Event Classification Breakdown")
    type_counts = cat["probable_type"].value_counts().reset_index()
    type_counts.columns = ["Event Type", "Count"]
    fig_bar = px.bar(type_counts, x="Event Type", y="Count", color="Event Type", text="Count")
    fig_bar.update_layout(height=300, template="plotly_dark", showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

# ----------------- TAB 4: CATALOGUE -----------------
with tab4:
    st.subheader("Filtered Anomalous Interval Catalogue")
    f1, f2, f3 = st.columns([2, 2, 1])
    sev_filter = f1.multiselect("Filter by Severity", sorted(cat["severity"].unique()), default=list(sorted(cat["severity"].unique())))
    type_filter = f2.multiselect("Filter by Event Type", sorted(cat["probable_type"].unique()), default=list(sorted(cat["probable_type"].unique())))

    cat_view = cat[cat["severity"].isin(sev_filter) & cat["probable_type"].isin(type_filter)].copy()
    cat_view = cat_view.sort_values("min_Dst_plus6h")

    csv_bytes = cat_view.to_csv(index=False).encode("utf-8")
    f3.download_button("⬇️ Download CSV", data=csv_bytes, file_name="filtered_solar_wind_events.csv", mime="text/csv")

    display_cols = [
        "start_time", "end_time", "duration_hrs", "max_votes",
        "max_Vsw", "max_Np", "max_B", "min_Bz", "min_Tp_ratio",
        "min_Dst_plus6h", "severity", "probable_type",
    ]
    st.dataframe(
        cat_view[display_cols].rename(columns={
            "start_time": "Start (UTC)",
            "end_time": "End (UTC)",
            "duration_hrs": "Hrs",
            "max_votes": "Votes/4",
            "max_Vsw": "Max Vsw",
            "max_Np": "Max Np",
            "max_B": "Max B",
            "min_Bz": "Min Bz",
            "min_Tp_ratio": "Tp/Tp_exp",
            "min_Dst_plus6h": "Min Dst (+6h)",
            "severity": "Severity",
            "probable_type": "Type",
        }),
        use_container_width=True,
        hide_index=True,
        height=480,
    )