import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# =========================================================
# PAGE CONFIGURATION & DESIGN SYSTEM
# =========================================================
st.set_page_config(
    page_title="Solar Wind Anomaly Detection Framework",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
            padding: 12px 16px;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #9CA3AF;
        }
        .banner-severe {
            background: rgba(244, 63, 94, 0.08);
            border-left: 3px solid #F43F5E;
            padding: 12px 16px;
            border-radius: 4px;
            font-size: 0.92rem;
            line-height: 1.55;
            margin: 0.5rem 0 1rem 0;
        }
        .banner-moderate {
            background: rgba(56, 189, 248, 0.08);
            border-left: 3px solid #38BDF8;
            padding: 12px 16px;
            border-radius: 4px;
            font-size: 0.92rem;
            line-height: 1.55;
            margin: 0.5rem 0 1rem 0;
        }
        .banner-quiet {
            background: rgba(52, 211, 153, 0.08);
            border-left: 3px solid #34D399;
            padding: 12px 16px;
            border-radius: 4px;
            font-size: 0.92rem;
            line-height: 1.55;
            margin: 0.5rem 0 1rem 0;
        }
        .analytical-card {
            background: rgba(255, 255, 255, 0.025);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
            padding: 16px 18px;
            height: 100%;
            font-size: 0.9rem;
            line-height: 1.55;
            margin-bottom: 0.75rem;
        }
        .card-header {
            font-weight: 600;
            font-size: 0.86rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #38BDF8;
            margin-bottom: 8px;
        }
        .section-caption {
            color: #9CA3AF;
            font-size: 0.88rem;
            margin-top: -0.4rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_datasets():
    df = pd.read_csv(
        "processed_solar_wind_advanced.csv",
        parse_dates=["timestamp"],
        index_col="timestamp",
    )
    cat = pd.read_csv(
        "anomaly_catalogue_advanced.csv",
        parse_dates=["start_time", "end_time"],
    )
    jac = pd.read_csv("model_jaccard_matrix.csv", index_col=0)
    lag = pd.read_csv("dst_lag_correlation_advanced.csv")
    return df, cat, jac, lag


df, cat, jac, lag = load_datasets()

# =========================================================
# EXECUTIVE HEADER & GLOBAL TELEMETRY RIBBON
# =========================================================
st.title("Solar Wind Anomaly Detection & Geoeffectiveness Framework")
st.caption(
    "Data Provenance: NASA OMNIWeb Hourly Dataset & WDC Kyoto Dst Index (Jan 2023 – Oct 2026)  |  "
    "Methodology: Physics-Informed 4-Model Unsupervised Ensemble"
)

intense_count = int((cat["min_Dst_plus6h"] <= -100).sum())
moderate_count = int(((cat["min_Dst_plus6h"] > -100) & (cat["min_Dst_plus6h"] <= -50)).sum())
peak_event = cat.sort_values("min_Dst_plus6h").iloc[0]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Hourly Observations", f"{len(df):,}", "Post-QC & interpolation")
k2.metric("Anomalous Intervals", f"{len(cat)}", "Continuous events")
k3.metric("Intense Storms", f"{intense_count}", "Dst <= -100 nT")
k4.metric("Moderate Storms", f"{moderate_count}", "-100 < Dst <= -50 nT")
k5.metric(
    "Peak Disturbance (Dst)",
    f"{int(peak_event['min_Dst_plus6h'])} nT",
    peak_event["start_time"].strftime("%Y-%m-%d"),
)

st.divider()

# =========================================================
# SIDEBAR: SCOPE & DETECTION CONTROLS
# =========================================================
st.sidebar.header("Analysis Parameters")

model_choice = st.sidebar.selectbox(
    "Detection Overlay Source",
    [
        "Ensemble Consensus (>= 2 of 4 Models)",
        "Mahalanobis Distance (Statistical)",
        "Isolation Forest (Tree-Based)",
        "Local Outlier Factor (Density-Based)",
        "MLP Autoencoder (Reconstruction-Based)",
    ],
)
flag_map = {
    "Ensemble Consensus (>= 2 of 4 Models)": "is_anomaly",
    "Mahalanobis Distance (Statistical)": "flag_mahal",
    "Isolation Forest (Tree-Based)": "flag_iforest",
    "Local Outlier Factor (Density-Based)": "flag_lof",
    "MLP Autoencoder (Reconstruction-Based)": "flag_ae",
}
flag_col = flag_map[model_choice]

st.sidebar.subheader("Observation Window")
presets = {
    "May 2024 G5 Superstorm": ("2024-05-05", "2024-05-18"),
    "October 2024 Severe Storm": ("2024-10-05", "2024-10-16"),
    "January 2026 High-Speed ICME": ("2026-01-15", "2026-01-25"),
    "November 2025 Major Storm": ("2025-11-08", "2025-11-18"),
    "April 2023 Classic ICME": ("2023-04-19", "2023-04-28"),
    "Custom Date Range": None,
}
preset_name = st.sidebar.radio("Select Preset or Custom Range", list(presets.keys()), index=0)

if presets[preset_name] is not None:
    s_str, e_str = presets[preset_name]
    start_d, end_d = pd.to_datetime(s_str).date(), pd.to_datetime(e_str).date()
else:
    picked = st.sidebar.date_input(
        "Specify Start and End Dates (UTC)",
        value=(pd.to_datetime("2024-05-01").date(), pd.to_datetime("2024-05-20").date()),
        min_value=df.index.min().date(),
        max_value=df.index.max().date(),
    )
    start_d, end_d = picked if len(picked) == 2 else (picked[0], picked[0])

show_bands = st.sidebar.checkbox("Highlight Continuous Consensus Intervals", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Geomagnetic Reference Scale")
st.sidebar.markdown(
    "- **Quiet / Weak:** `Dst > -50 nT`\n"
    "- **Moderate Storm:** `-100 < Dst <= -50 nT`\n"
    "- **Intense Storm:** `Dst <= -100 nT`\n\n"
    "*Note: All timestamps are in Coordinated Universal Time (UTC).*"
)

sub = df.loc[str(start_d):str(end_d)]
in_win = cat[(cat["end_time"] >= pd.Timestamp(start_d)) & (cat["start_time"] <= pd.Timestamp(end_d))]

# =========================================================
# PRIMARY NAVIGATION TABS
# =========================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Time-Series Telemetry",
    "Event Diagnostics",
    "Model Evaluation & Lead-Time",
    "Anomalous Interval Catalogue",
    "EDA & Appendix",
])

# ---------------------------------------------------------
# TAB 1: TIME-SERIES TELEMETRY
# ---------------------------------------------------------
with tab1:
    st.subheader(f"Solar Wind Telemetry & Magnetospheric Response ({start_d} to {end_d})")

    if sub.empty:
        st.warning("No valid observations exist in the selected date window. Adjust the start or end date.")
    else:
        win_min_dst = int(sub["Dst"].min())
        win_max_v = round(sub["Vsw"].max(), 1)
        win_max_b = round(sub["B"].max(), 1)
        win_min_bz = round(sub["Bz"].min(), 1)
        n_ev = len(in_win)

        if win_min_dst <= -100:
            dominant_type = in_win["probable_type"].mode().iloc[0] if n_ev > 0 else "Major Disturbance"
            st.markdown(
                f"<div class='banner-severe'><b>Window Assessment — Intense Geomagnetic Storming:</b> "
                f"During <b>{start_d} to {end_d}</b>, the ensemble identified <b>{n_ev} continuous anomalous interval(s)</b>. "
                f"Solar wind bulk velocity reached <b>{win_max_v} km/s</b>, interplanetary magnetic field magnitude peaked at "
                f"<b>{win_max_b} nT</b>, and the southward component deflected to <b>Bz = {win_min_bz} nT</b>. "
                f"Earth's ring current experienced an intense depression (<b>min Dst = {win_min_dst} nT</b>), "
                f"primarily associated with a <b>{dominant_type}</b>.</div>",
                unsafe_allow_html=True,
            )
        elif win_min_dst <= -50:
            st.markdown(
                f"<div class='banner-moderate'><b>Window Assessment — Moderate Geomagnetic Disturbance:</b> "
                f"This interval contains <b>{n_ev} detected event(s)</b> with peak velocity <b>{win_max_v} km/s</b>, "
                f"peak field magnitude <b>{win_max_b} nT</b>, and <b>min Dst = {win_min_dst} nT</b>.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='banner-quiet'><b>Window Assessment — Geomagnetically Quiet Period:</b> "
                f"Although <b>{n_ev} minor solar wind anomaly interval(s)</b> were detected, Earth's magnetosphere "
                f"remained undisturbed (<b>min Dst = {win_min_dst} nT</b>, above the -50 nT storm threshold).</div>",
                unsafe_allow_html=True,
            )

        with st.expander("Parameter Definitions & Physical Significance"):
            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown(
                    "**Bulk Flow Velocity ($V_{sw}$, km/s)**  \n"
                    "Propagation speed of solar wind plasma. Ambient slow wind ranges from 300–450 km/s; sustained speeds above 600 km/s indicate coronal-hole High-Speed Streams or fast ICMEs.\n\n"
                    "**Proton Number Density ($N_p$, cm$^{-3}$)**  \n"
                    "Particle concentration per unit volume. Abrupt density pile-ups typically mark interplanetary shock fronts or Stream Interaction Regions (SIRs)."
                )
            with g2:
                st.markdown(
                    "**IMF Magnitude ($B$, nT)**  \n"
                    "Scalar strength of the Interplanetary Magnetic Field embedded in the solar wind. Values exceeding 15 nT signify strong magnetic compression or ejecta.\n\n"
                    "**North–South Component ($B_z$ GSM, nT)**  \n"
                    "Primary driver of magnetospheric energy coupling. Sustained negative (southward) $B_z$ enables magnetic reconnection with Earth's northward geomagnetic field."
                )
            with g3:
                st.markdown(
                    "**Disturbance Storm Time Index (Dst, nT)**  \n"
                    "Hourly measure of equatorial ring-current intensity from WDC Kyoto. Deeper negative excursions reflect stronger geomagnetic storms.\n\n"
                    "**Ensemble Severity Score (0–1)**  \n"
                    "Rank-normalized composite anomaly score averaged across all four unsupervised detectors."
                )

        fig = make_subplots(
            rows=5,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.22, 0.22, 0.18, 0.20, 0.18],
            subplot_titles=(
                "Solar Wind Bulk Velocity Vsw (km/s)",
                "IMF Magnitude B & North-South Component Bz GSM (nT)",
                "Proton Number Density Np (cm^-3)",
                "Geomagnetic Dst Index (nT)",
                "4-Model Ensemble Anomaly Score (0-1)",
            ),
        )

        fig.add_trace(go.Scatter(x=sub.index, y=sub["Vsw"], name="Vsw", line=dict(color="#38BDF8", width=1.8)), row=1, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["B"], name="B (Total)", line=dict(color="#F59E0B", width=1.6)), row=2, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["Bz"], name="Bz (GSM)", line=dict(color="#F43F5E", width=1.5)), row=2, col=1)
        fig.add_hline(y=-10, line_dash="dot", line_color="rgba(244,63,94,0.45)", row=2, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["Np"], name="Np", line=dict(color="#34D399", width=1.6)), row=3, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["Dst"], name="Dst", line=dict(color="#A78BFA", width=1.8)), row=4, col=1)
        fig.add_hline(y=-100, line_dash="dash", line_color="#F43F5E", annotation_text="Intense Storm (-100 nT)", row=4, col=1)
        fig.add_trace(
            go.Scatter(
                x=sub.index,
                y=sub["ensemble_score"],
                name="Ensemble Score",
                fill="tozeroy",
                line=dict(color="#FB923C", width=1.4),
            ),
            row=5,
            col=1,
        )

        anoms = sub[sub[flag_col] == 1]
        fig.add_trace(
            go.Scatter(
                x=anoms.index,
                y=anoms["Vsw"],
                mode="markers",
                name=f"Flagged: {model_choice}",
                marker=dict(color="#F43F5E", size=5.5, symbol="circle"),
            ),
            row=1,
            col=1,
        )

        if show_bands:
            for _, r in in_win.iterrows():
                fig.add_vrect(
                    x0=max(r["start_time"], pd.Timestamp(start_d)),
                    x1=min(r["end_time"], pd.Timestamp(end_d) + pd.Timedelta(hours=23)),
                    fillcolor="rgba(244, 63, 94, 0.12)",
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

# ---------------------------------------------------------
# TAB 2: EVENT DIAGNOSTICS
# ---------------------------------------------------------
with tab2:
    st.subheader("Single-Event Diagnostic Analysis")
    st.markdown(
        "<div class='section-caption'>Inspect individual anomalous intervals with a +/- 24-hour context window, "
        "automated physical classification rationale, and per-model trigger rates.</div>",
        unsafe_allow_html=True,
    )

    cat_sorted = cat.sort_values("min_Dst_plus6h").reset_index(drop=True)
    labels = [
        f"{r['start_time'].strftime('%Y-%m-%d %H:%M UTC')}  |  Min Dst: {int(r['min_Dst_plus6h'])} nT  |  {r['probable_type']} ({int(r['duration_hrs'])} hrs)"
        for _, r in cat_sorted.iterrows()
    ]
    sel_idx = st.selectbox("Select Anomalous Interval (Ranked by Geomagnetic Severity)", range(len(labels)), format_func=lambda i: labels[i])
    ev = cat_sorted.iloc[sel_idx]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Classification", ev["probable_type"])
    c2.metric("Duration", f"{int(ev['duration_hrs'])} hrs")
    c3.metric("Peak Consensus", f"{int(ev['max_votes'])} / 4")
    c4.metric("Peak Vsw / B", f"{ev['max_Vsw']} km/s", f"B: {ev['max_B']} nT")
    c5.metric("Min Bz (GSM)", f"{ev['min_Bz']} nT")
    c6.metric("Min Tp / Tp_exp", f"{ev['min_Tp_ratio']}", "ICME threshold < 0.5")

    classification_basis = {
        "Probable ICME": (
            "Elevated magnetic field strength (B >= 15 nT), strong southward IMF (Bz <= -10 nT), and "
            "abnormally depressed proton temperature (Tp/Tp_exp < 0.6) align with the classic signature of "
            "an expanding Interplanetary Coronal Mass Ejection (magnetic cloud)."
        ),
        "Probable IP Shock": (
            "An abrupt hourly velocity discontinuity (dV/dt >= 70 km/s) coupled with compressed proton "
            "density (Np >= 15 cm^-3) indicates an Interplanetary Shock front propagating ahead of faster ejecta."
        ),
        "Probable HSS": (
            "Sustained high bulk velocity (Vsw >= 600 km/s) paired with rarefied plasma density "
            "(Np < 10 cm^-3) characterizes a High-Speed Solar Wind Stream originating from a coronal hole."
        ),
        "Probable SIR/CIR": (
            "Simultaneous plasma compression (Np >= 15 cm^-3) and magnetic field enhancement (B >= 10 nT) "
            "reflect a Stream Interaction Region formed where fast wind overtakes ambient slow wind."
        ),
    }
    basis_text = classification_basis.get(
        ev["probable_type"],
        "Multi-model consensus flagged statistically significant parameter deviations, though the physical "
        "signatures span multiple heliophysical categories rather than a single canonical structure.",
    )

    if ev["min_Dst_plus6h"] <= -100:
        impact_text = (
            f"<b>Intense Geomagnetic Storm:</b> The ring current depressed to <b>Dst = {int(ev['min_Dst_plus6h'])} nT</b> "
            f"(within +6 hrs of event end). Disturbances of this magnitude are associated with increased low-Earth-orbit "
            f"satellite drag, GNSS scintillation, geomagnetically induced power-grid currents, and mid-latitude aurorae."
        )
    elif ev["min_Dst_plus6h"] <= -50:
        impact_text = (
            f"<b>Moderate Geomagnetic Storm:</b> Produced a measurable magnetospheric response of "
            f"<b>Dst = {int(ev['min_Dst_plus6h'])} nT</b>, consistent with elevated high-latitude auroral currents "
            f"and minor high-frequency radio propagation degradation."
        )
    else:
        impact_text = (
            f"<b>Non-Geoeffective / Weak Response:</b> Despite significant interplanetary anomalies, "
            f"<b>Dst remained at {int(ev['min_Dst_plus6h'])} nT</b>. This typically occurs when IMF orientation "
            f"remains predominantly northward (Bz > 0), limiting magnetospheric reconnection."
        )

    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(
            f"<div class='analytical-card'><div class='card-header'>1. Temporal & Consensus Profile</div>"
            f"Interval spanned <b>{ev['start_time'].strftime('%Y-%m-%d %H:%M UTC')}</b> to "
            f"<b>{ev['end_time'].strftime('%Y-%m-%d %H:%M UTC')}</b> ({int(ev['duration_hrs'])} hrs). "
            f"Peak composite anomaly score reached <b>{ev['peak_ensemble']:.3f}</b> with up to "
            f"<b>{int(ev['max_votes'])} of 4</b> models flagging concurrently.</div>",
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f"<div class='analytical-card'><div class='card-header'>2. Physical Classification Basis</div>"
            f"Assigned Taxonomy: <b>{ev['probable_type']}</b>. {basis_text}</div>",
            unsafe_allow_html=True,
        )
    with b3:
        st.markdown(
            f"<div class='analytical-card'><div class='card-header'>3. Magnetospheric Impact</div>"
            f"{impact_text}</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    w_start = ev["start_time"] - pd.Timedelta(hours=24)
    w_end = ev["end_time"] + pd.Timedelta(hours=24)
    ev_df = df.loc[w_start:w_end]
    ev_core = df.loc[ev["start_time"]:ev["end_time"]]

    fig_ev = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        subplot_titles=(
            "Magnetic & Thermal Drivers: B (Amber), Bz GSM (Crimson) & Lopez Ratio Tp/Tp_exp (Green, Right Axis)",
            "Magnetospheric Coupling: Dst Index (Violet) vs Southward Electric Field Ey (Cyan, Right Axis)",
        ),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
    )
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["B"], name="B (nT)", line=dict(color="#F59E0B")), row=1, col=1, secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Bz"], name="Bz GSM (nT)", line=dict(color="#F43F5E")), row=1, col=1, secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Tp_ratio"], name="Tp / Tp_exp", line=dict(color="#34D399", dash="dot")), row=1, col=1, secondary_y=True)

    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Dst"], name="Dst (nT)", line=dict(color="#A78BFA", width=2.2)), row=2, col=1, secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Ey_south"], name="Southward Ey (mV/m)", line=dict(color="#38BDF8", width=1.6)), row=2, col=1, secondary_y=True)

    for r_i in (1, 2):
        fig_ev.add_vrect(
            x0=ev["start_time"],
            x1=ev["end_time"],
            fillcolor="rgba(244, 63, 94, 0.14)",
            line_width=1,
            line_color="rgba(244, 63, 94, 0.45)",
            row=r_i,
            col=1,
        )

    fig_ev.update_layout(height=540, template="plotly_dark", hovermode="x unified")
    st.plotly_chart(fig_ev, use_container_width=True)

    if len(ev_core) > 0:
        st.markdown("**Per-Model Detection Coverage Within Selected Interval**")
        m_cols = st.columns(4)
        model_meta = [
            ("Mahalanobis Distance", "flag_mahal"),
            ("Isolation Forest", "flag_iforest"),
            ("Local Outlier Factor", "flag_lof"),
            ("MLP Autoencoder", "flag_ae"),
        ]
        for col_widget, (m_label, m_col) in zip(m_cols, model_meta):
            hrs_flagged = int(ev_core[m_col].sum())
            pct_flagged = 100.0 * hrs_flagged / len(ev_core)
            col_widget.metric(m_label, f"{hrs_flagged} / {len(ev_core)} hrs", f"{pct_flagged:.1f}% coverage")

# ---------------------------------------------------------
# TAB 3: MODEL EVALUATION & LEAD-TIME ANALYSIS
# ---------------------------------------------------------
with tab3:
    colA, colB = st.columns(2)
    with colA:
        st.subheader("Pairwise Model Agreement (Jaccard Similarity)")
        pretty_names = {
            "flag_mahal": "Mahalanobis",
            "flag_iforest": "Isolation Forest",
            "flag_lof": "LOF",
            "flag_ae": "MLP Autoencoder",
        }
        jac_pretty = jac.rename(index=pretty_names, columns=pretty_names)
        fig_hm = px.imshow(
            jac_pretty,
            text_auto=".3f",
            color_continuous_scale="Tealgrn",
            zmin=0,
            zmax=1,
            aspect="auto",
        )
        fig_hm.update_layout(height=380, template="plotly_dark", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_hm, use_container_width=True)
        st.markdown(
            "<div class='banner-moderate'><b>Comparative Finding:</b> Pairwise Jaccard indices span <b>0.231 to 0.527</b>. "
            "Mahalanobis Distance and Isolation Forest show the highest concordance (0.527) on global multivariate extremes, "
            "whereas LOF isolates localized density anomalies with lower overlap—demonstrating why an ensemble consensus "
            "reduces single-model blind spots.</div>",
            unsafe_allow_html=True,
        )

    with colB:
        st.subheader("Geoeffective Lead-Time Cross-Correlation (0–12 hr Lag)")
        fig_lag = go.Figure()
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Newell_vs_Dst"], mode="lines+markers", name="Newell Coupling vs Dst", line=dict(color="#38BDF8")))
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Ey_south_vs_Dst"], mode="lines+markers", name="Southward Ey vs Dst", line=dict(color="#F43F5E")))
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Ensemble_vs_Dst"], mode="lines+markers", name="4-Model Ensemble vs Dst", line=dict(color="#34D399")))
        fig_lag.update_layout(
            height=380,
            template="plotly_dark",
            xaxis_title="Lag After Solar Wind Driver Arrival (Hours)",
            yaxis_title="Pearson Correlation Coefficient (r)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=20, t=30, b=40),
        )
        st.plotly_chart(fig_lag, use_container_width=True)
        st.markdown(
            "<div class='banner-moderate'><b>Physical Lead-Time Finding:</b> Direct reconnection proxies "
            "(<b>Southward Ey</b> and <b>Newell Coupling</b>) exhibit peak negative correlation with Dst at a "
            "<b>+2 hour lag</b> (r = -0.60 to -0.61), reflecting ring-current injection dynamics, while the broad "
            "multivariate ensemble sustains correlation out to <b>+6 to +7 hours</b>.</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("Unsupervised Detection Architecture")
    st.markdown(
        "<div class='section-caption'>Because continuous spacecraft telemetry lacks exhaustive ground-truth anomaly labels, "
        "four complementary unsupervised paradigms are combined via rank-percentile normalization and majority voting.</div>",
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            "<div class='analytical-card'><div class='card-header'>Mahalanobis Distance</div>"
            "Computes covariance-adjusted statistical distance from the ambient solar wind centroid. "
            "Ledoit-Wolf shrinkage regularization prevents severe storms from distorting covariance estimation.</div>",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            "<div class='analytical-card'><div class='card-header'>Isolation Forest</div>"
            "Non-parametric tree ensemble that recursively partitions feature space. Extreme storms reside in "
            "sparse regions and require significantly fewer splits to isolate than nominal solar wind hours.</div>",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            "<div class='analytical-card'><div class='card-header'>Local Outlier Factor (LOF)</div>"
            "Evaluates local reachability density relative to the 30 nearest neighbors. Captures localized "
            "structural deviations—such as low-temperature ICME pockets—that global thresholds overlook.</div>",
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            "<div class='analytical-card'><div class='card-header'>MLP Autoencoder</div>"
            "Bottleneck neural network (8-4-8 architecture) trained to reconstruct normal multivariate correlations. "
            "Elevated mean squared reconstruction error flags physically anomalous state combinations.</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    st.subheader("Detected Event Taxonomy Distribution")
    type_counts = cat["probable_type"].value_counts().reset_index()
    type_counts.columns = ["Classification", "Interval Count"]
    fig_bar = px.bar(
        type_counts,
        x="Classification",
        y="Interval Count",
        color="Classification",
        text="Interval Count",
    )
    fig_bar.update_layout(height=320, template="plotly_dark", showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

# ---------------------------------------------------------
# TAB 4: ANOMALOUS INTERVAL CATALOGUE
# ---------------------------------------------------------
with tab4:
    st.subheader("Catalogue of Continuous Anomalous Intervals")
    st.markdown(
        "<div class='section-caption'>Filter intervals by geomagnetic severity, physical classification, "
        "and minimum model consensus. Export the active view directly to CSV.</div>",
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4 = st.columns([2, 2, 1.2, 1])
    sev_filter = f1.multiselect(
        "Geomagnetic Severity",
        sorted(cat["severity"].unique()),
        default=list(sorted(cat["severity"].unique())),
    )
    type_filter = f2.multiselect(
        "Physical Classification",
        sorted(cat["probable_type"].unique()),
        default=list(sorted(cat["probable_type"].unique())),
    )
    min_votes_filter = f3.selectbox("Min Model Votes", [2, 3, 4], index=0)

    cat_view = cat[
        cat["severity"].isin(sev_filter)
        & cat["probable_type"].isin(type_filter)
        & (cat["max_votes"] >= min_votes_filter)
    ].copy().sort_values("min_Dst_plus6h")

    csv_bytes = cat_view.to_csv(index=False).encode("utf-8")
    f4.write("")
    f4.write("")
    f4.download_button(
        "Export Filtered CSV",
        data=csv_bytes,
        file_name="solar_wind_anomalous_intervals.csv",
        mime="text/csv",
    )

    if cat_view.empty:
        st.info("No anomalous intervals match the active filter combination.")
    else:
        display_cols = [
            "start_time", "end_time", "duration_hrs", "max_votes",
            "max_Vsw", "max_Np", "max_B", "min_Bz", "min_Tp_ratio",
            "min_Dst_plus6h", "severity", "probable_type",
        ]
        st.dataframe(
            cat_view[display_cols].rename(columns={
                "start_time": "Start (UTC)",
                "end_time": "End (UTC)",
                "duration_hrs": "Duration (hrs)",
                "max_votes": "Votes (/4)",
                "max_Vsw": "Max Vsw (km/s)",
                "max_Np": "Max Np (cm^-3)",
                "max_B": "Max B (nT)",
                "min_Bz": "Min Bz (nT)",
                "min_Tp_ratio": "Min Tp/Tp_exp",
                "min_Dst_plus6h": "Min Dst +6h (nT)",
                "severity": "Geomagnetic Severity",
                "probable_type": "Classification",
            }),
            use_container_width=True,
            hide_index=True,
            height=480,
        )

# ---------------------------------------------------------
# TAB 5: EDA & APPENDIX (WITH FORMULAE)
# ---------------------------------------------------------
with tab5:
    st.subheader("Exploratory Data Analysis (EDA): Baseline Summary Statistics")
    st.markdown(
        "<div class='section-caption'>Descriptive statistics, parameter distributions, and inter-variable correlations "
        "across all 33,204 cleaned hourly observations (Jan 2023 – Oct 2026).</div>",
        unsafe_allow_html=True,
    )

    eda_cols = ["Vsw", "Np", "Tp", "B", "Bz", "P_dyn", "Dst"]
    eda_labels = {
        "Vsw": "Solar Wind Velocity Vsw (km/s)",
        "Np": "Proton Density Np (cm^-3)",
        "Tp": "Proton Temperature Tp (K)",
        "B": "IMF Magnitude B (nT)",
        "Bz": "North-South IMF Bz GSM (nT)",
        "P_dyn": "Dynamic Flow Pressure P_dyn (nPa)",
        "Dst": "Geomagnetic Dst Index (nT)",
    }

    stats_rows = []
    for col in eda_cols:
        s = df[col]
        stats_rows.append({
            "Parameter": eda_labels[col],
            "Mean": round(s.mean(), 2),
            "Median": round(s.median(), 2),
            "Std Dev": round(s.std(), 2),
            "Min": round(s.min(), 2),
            "5th Pct": round(s.quantile(0.05), 2),
            "95th Pct": round(s.quantile(0.95), 2),
            "Max": round(s.max(), 2),
        })
    st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

    st.write("")
    e1, e2 = st.columns([1.15, 1])
    with e1:
        st.markdown("**Parameter Distribution Explorer**")
        pick_p = st.selectbox(
            "Select parameter:",
            eda_cols,
            format_func=lambda x: eda_labels[x],
            key="eda_param_select",
        )
        series = df[pick_p]
        med_v = series.median()
        tail_v = series.quantile(0.05) if pick_p in ("Bz", "Dst") else series.quantile(0.95)
        tail_lbl = "5th Pct" if pick_p in ("Bz", "Dst") else "95th Pct"

        fig_hist = px.histogram(df, x=pick_p, nbins=70, color_discrete_sequence=["#38BDF8"], opacity=0.85)
        fig_hist.add_vline(x=med_v, line_dash="dash", line_color="#34D399", annotation_text=f"Median: {med_v:.1f}")
        fig_hist.add_vline(x=tail_v, line_dash="dot", line_color="#F43F5E", annotation_text=f"{tail_lbl}: {tail_v:.1f}")
        fig_hist.update_layout(
            height=370,
            template="plotly_dark",
            xaxis_title=eda_labels[pick_p],
            yaxis_title="Hourly Count",
            margin=dict(l=40, r=20, t=30, b=40),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with e2:
        st.markdown("**Multivariate Pearson Correlation Matrix**")
        fig_corr = px.imshow(
            df[eda_cols].corr(),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_corr.update_layout(height=425, template="plotly_dark", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown(
        "<div class='banner-moderate'><b>EDA Conclusion:</b> Most solar wind parameters (B, Np, Tp, P_dyn) are "
        "strongly right-skewed with heavy storm tails, while Dst is strongly left-skewed. Consequently, RobustScaler "
        "(median/IQR scaling) and non-parametric or shrinkage-regularized detectors are required instead of naive Gaussian Z-scores.</div>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Appendix: Mathematical Formulations & Terminology Reference")
    st.markdown(
        "<div class='section-caption'>Formal equations and plain-language definitions for all engineered "
        "heliophysics features, anomaly detection models, and evaluation metrics used in this framework.</div>",
        unsafe_allow_html=True,
    )

    # --- SECTION A: HELIOPHYSICS FORMULAE ---
    st.markdown("#### 1. Derived Heliophysics Features")
    p1, p2 = st.columns(2)

    with p1:
        st.markdown("**Dynamic Flow Pressure ($P_{\\text{dyn}}$)** — *Kinetic push against Earth's magnetopause:*")
        st.latex(r"P_{\text{dyn}} = 1.67 \times 10^{-6} \, N_p \, V_{sw}^2 \quad [\text{nPa}]")
        st.caption("High dynamic pressure compresses Earth's magnetosphere inward, often triggering sudden storm commencements.")

        st.markdown("**Southward Convective Electric Field ($E_y$)** — *Magnetic reconnection driver:*")
        st.latex(r"E_y = -V_{sw} \, B_z \times 10^{-3} \quad [\text{mV/m}], \qquad E_{y,\text{south}} = \max(E_y, 0)")
        st.caption("Only positive when Bz is negative (southward), quantifying direct solar-wind energy injection.")

    with p2:
        st.markdown("**Lopez Expected Proton Temperature ($T_{p,\text{exp}}$) & Ratio** — *ICME magnetic cloud diagnostic:*")
        st.latex(
            r"T_{p,\text{exp}} = \begin{cases} (0.031\,V_{sw} - 5.1)^2 \times 10^3, & V_{sw} < 500\text{ km/s} \\ (0.51\,V_{sw} - 142) \times 10^3, & V_{sw} \ge 500\text{ km/s} \end{cases}"
        )
        st.latex(r"\text{Temperature Ratio} = \frac{T_p}{T_{p,\text{exp}}}")
        st.caption("A ratio below 0.5 indicates abnormally cool plasma—a canonical signature of an expanding ICME.")

        st.markdown("**Newell Coupling Proxy** — *Rate of magnetic flux transfer into the magnetosphere:*")
        st.latex(r"\frac{d\Phi_{MP}}{dt} \propto V_{sw}^{4/3} \, |B_{z,\text{south}}|^{2/3}, \qquad B_{z,\text{south}} = \max(-B_z, 0)")
        st.caption("Standard heliophysics coupling metric capturing nonlinear speed and southward-field interaction.")

    st.markdown("---")

    # --- SECTION B: STATISTICAL & ML FORMULAE ---
    st.markdown("#### 2. Statistical & Machine Learning Detection Formulations")
    ml1, ml2 = st.columns(2)

    with ml1:
        st.markdown("**Mahalanobis Distance (with Ledoit–Wolf Shrinkage)** — *Statistical:*")
        st.latex(r"D_M^2(\mathbf{x}) = (\mathbf{x} - \boldsymbol{\mu})^T \, \hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1} \, (\mathbf{x} - \boldsymbol{\mu})")
        st.caption("Measures covariance-adjusted distance from normal solar wind; shrinkage prevents storms from skewing the covariance matrix.")

        st.markdown("**Isolation Forest Anomaly Score** — *Tree-Based ML:*")
        st.latex(r"s(\mathbf{x}, n) = 2^{-\frac{E[h(\mathbf{x})]}{c(n)}}")
        st.caption("Where E[h(x)] is the average path length to isolate point x across random trees; shorter paths yield higher anomaly scores.")

        st.markdown("**Ensemble Severity Score & Consensus Voting:**")
        st.latex(r"S_{\text{ens}}(t) = \frac{1}{4}\sum_{m=1}^{4} \tilde{s}_m(t), \qquad \text{Anomaly}(t) = \mathbb{I}\!\left(\sum_{m=1}^{4} f_m(t) \ge 2\right)")
        st.caption("Each model's score is rank-normalized to [0, 1]; an hour is flagged only when at least 2 of 4 detectors agree.")

    with ml2:
        st.markdown("**Local Outlier Factor (LOF)** — *Density-Based ML:*")
        st.latex(r"\text{LOF}_k(\mathbf{x}) = \frac{1}{|N_k(\mathbf{x})|} \sum_{\mathbf{o} \in N_k(\mathbf{x})} \frac{\text{lrd}_k(\mathbf{o})}{\text{lrd}_k(\mathbf{x})}")
        st.caption("Compares the local reachability density (lrd) of point x to its k=30 nearest neighbors; values >> 1 indicate local anomalies.")

        st.markdown("**MLP Autoencoder Reconstruction Error** — *Neural Network:*")
        st.latex(r"\text{MSE}(\mathbf{x}) = \frac{1}{d}\sum_{j=1}^{d}\left(x_j - \hat{x}_j\right)^2")
        st.caption("An 8-4-8 bottleneck network learns normal multivariate relationships; storms produce sharp spikes in reconstruction error.")

        st.markdown("**Jaccard Similarity & Lagged Cross-Correlation:**")
        st.latex(r"J(A, B) = \frac{|A \cap B|}{|A \cup B|}, \qquad r(\tau) = \text{Corr}\!\left(X(t),\; \text{Dst}(t + \tau)\right)")
        st.caption("Jaccard quantifies pairwise model overlap; lagged Pearson correlation r(tau) measures geoeffective lead-time from 0 to +12 hours.")

    st.markdown("---")

    # --- SECTION C: SPACE WEATHER TAXONOMY ---
    st.markdown("#### 3. Space Weather Structures & Classification Rules")
    t1, t2, t3, t4 = st.columns(4)
    with t1:
        st.markdown(
            "<div class='analytical-card'><div class='card-header'>ICME / Magnetic Cloud</div>"
            "Massive magnetized plasma eruption from the Sun. Flagged when <b>B >= 15 nT</b>, "
            "<b>Bz <= -10 nT</b>, and <b>Tp/Tp_exp < 0.6</b>. Primary driver of intense (Dst <= -100 nT) storms.</div>",
            unsafe_allow_html=True,
        )
    with t2:
        st.markdown(
            "<div class='analytical-card'><div class='card-header'>Interplanetary Shock</div>"
            "Sudden discontinuity when fast ejecta outruns local wave speeds. Flagged when "
            "<b>dV/dt >= 70 km/s</b> in 1 hour alongside compressed density (<b>Np >= 15 cm^-3</b>).</div>",
            unsafe_allow_html=True,
        )
    with t3:
        st.markdown(
            "<div class='analytical-card'><div class='card-header'>High-Speed Stream (HSS)</div>"
            "Fast, hot, low-density plasma escaping solar coronal holes. Flagged when "
            "<b>Vsw >= 600 km/s</b> with rarefied density (<b>Np < 10 cm^-3</b>).</div>",
            unsafe_allow_html=True,
        )
    with t4:
        st.markdown(
            "<div class='analytical-card'><div class='card-header'>SIR / CIR</div>"
            "Compressed boundary where fast solar wind overtakes slow wind ahead of it. Flagged when "
            "<b>Np >= 15 cm^-3</b> and <b>B >= 10 nT</b> without a depressed ICME temperature ratio.</div>",
            unsafe_allow_html=True,
        )
