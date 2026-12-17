import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# =========================================================
# PAGE CONFIGURATION & HIGH-CONTRAST DESIGN SYSTEM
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
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 8px;
            padding: 12px 16px;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #9CA3AF;
        }
        .banner-severe {
            background: rgba(244, 63, 94, 0.09);
            border-left: 3px solid #F43F5E;
            padding: 12px 16px;
            border-radius: 4px;
            font-size: 0.92rem;
            line-height: 1.55;
            margin: 0.5rem 0 1rem 0;
        }
        .banner-moderate {
            background: rgba(56, 189, 248, 0.09);
            border-left: 3px solid #38BDF8;
            padding: 12px 16px;
            border-radius: 4px;
            font-size: 0.92rem;
            line-height: 1.55;
            margin: 0.5rem 0 1rem 0;
        }
        .banner-quiet {
            background: rgba(52, 211, 153, 0.09);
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
            margin-bottom: 0.8rem;
        }
        .card-header {
            font-weight: 600;
            font-size: 0.84rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #38BDF8;
            margin-bottom: 8px;
        }
        .section-caption {
            color: #9CA3AF;
            font-size: 0.88rem;
            margin-top: -0.35rem;
            margin-bottom: 1rem;
        }
        .ref-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.4);
            color: #7DD3FC;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 500;
            margin-bottom: 0.75rem;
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
# SIDEBAR NAVIGATION
# =========================================================
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Section",
    [
        "1. Executive Overview & EDA",
        "2. Time-Series Telemetry",
        "3. Event Diagnostics",
        "4. Model & Lead-Time Evaluation",
        "5. Anomalous Interval Catalogue",
        "6. Appendix & Terminology Guide",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "**Dataset:** NASA OMNIWeb Hourly + WDC Kyoto Dst  \n"
    "**Coverage:** Jan 2023 – Oct 2026  \n"
    "**Records:** 33,204 cleaned hourly points  \n"
    "**Architecture:** 4-Model Unsupervised Ensemble"
)

# =========================================================
# PAGE 1: EXECUTIVE OVERVIEW & EDA
# =========================================================
if page == "1. Executive Overview & EDA":
    st.title("Solar Wind Anomaly Detection & Geoeffectiveness Framework")
    st.markdown(
        "<div class='section-caption'>Automated computational framework identifying unusual interplanetary "
        "solar wind variations and evaluating their geomagnetic impact on Earth's magnetosphere.</div>",
        unsafe_allow_html=True,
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
    st.subheader("Exploratory Data Analysis (EDA): Baseline Summary Statistics")
    st.markdown(
        "<div class='section-caption'>Summary of the five core solar wind parameters, dynamic flow pressure, "
        "and geomagnetic Dst index after removing NASA sentinel fill values and interpolating gaps <= 6 hours.</div>",
        unsafe_allow_html=True,
    )

    eda_cols = ["Vsw", "Np", "Tp", "B", "Bz", "P_dyn", "Dst"]
    pretty_col_labels = {
        "Vsw": "Solar Wind Speed Vsw (km/s)",
        "Np": "Proton Density Np (cm^-3)",
        "Tp": "Proton Temperature Tp (K)",
        "B": "IMF Magnitude B (nT)",
        "Bz": "North-South IMF Bz GSM (nT)",
        "P_dyn": "Dynamic Flow Pressure (nPa)",
        "Dst": "Geomagnetic Dst Index (nT)",
    }

    stats_rows = []
    for col in eda_cols:
        s = df[col]
        stats_rows.append({
            "Parameter": pretty_col_labels[col],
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
    c_left, c_right = st.columns([1.1, 1])

    with c_left:
        st.subheader("Parameter Distribution Explorer")
        selected_param = st.selectbox(
            "Select parameter to inspect distribution:",
            eda_cols,
            format_func=lambda x: pretty_col_labels[x],
        )
        series = df[selected_param]
        med_val = series.median()
        p95_val = series.quantile(0.95)
        p05_val = series.quantile(0.05)

        fig_hist = px.histogram(
            df,
            x=selected_param,
            nbins=70,
            color_discrete_sequence=["#38BDF8"],
            opacity=0.85,
        )
        fig_hist.add_vline(x=med_val, line_dash="dash", line_color="#34D399", annotation_text=f"Median: {med_val:.1f}")
        tail_val = p05_val if selected_param in ("Bz", "Dst") else p95_val
        tail_lbl = "5th Pct" if selected_param in ("Bz", "Dst") else "95th Pct"
        fig_hist.add_vline(x=tail_val, line_dash="dot", line_color="#F43F5E", annotation_text=f"{tail_lbl}: {tail_val:.1f}")
        fig_hist.update_layout(
            height=380,
            template="plotly_dark",
            xaxis_title=pretty_col_labels[selected_param],
            yaxis_title="Hourly Count",
            margin=dict(l=40, r=20, t=30, b=40),
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        st.markdown(
            "<div class='banner-moderate'><b>Distribution Insight:</b> Solar wind parameters (especially "
            "B, Np, Tp, and P_dyn) are strongly right-skewed with heavy storm tails. This skewness is why "
            "robust scaling and non-parametric / shrinkage-based detectors outperform naive Gaussian thresholds.</div>",
            unsafe_allow_html=True,
        )

    with c_right:
        st.subheader("Multivariate Correlation Matrix")
        corr_df = df[eda_cols].corr()
        fig_corr = px.imshow(
            corr_df,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_corr.update_layout(
            height=435,
            template="plotly_dark",
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        st.markdown(
            "<div class='banner-moderate'><b>Correlation Insight:</b> Proton temperature correlates positively "
            "with velocity (ambient expansion law), while Dst correlates most strongly with magnetic field strength "
            "(negative) and southward Bz (positive correlation with negative Bz).</div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------
# PAGE 2: TIME-SERIES TELEMETRY
# ---------------------------------------------------------
elif page == "2. Time-Series Telemetry":
    st.title("Time-Series Telemetry & Model Overlay")
    st.markdown(
        "<div class='section-caption'>Compare statistical and machine learning anomaly detections side-by-side "
        "across solar wind plasma parameters and Earth's geomagnetic response.</div>",
        unsafe_allow_html=True,
    )

    # Contextual controls in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("Telemetry Controls")

    presets = {
        "May 2024 G5 Superstorm": ("2024-05-05", "2024-05-18"),
        "October 2024 Severe Storm": ("2024-10-05", "2024-10-16"),
        "January 2026 High-Speed ICME": ("2026-01-15", "2026-01-25"),
        "November 2025 Major Storm": ("2025-11-08", "2025-11-18"),
        "April 2023 Classic ICME": ("2023-04-19", "2023-04-28"),
        "Custom Date Range": None,
    }
    preset_name = st.sidebar.radio("Observation Window", list(presets.keys()), index=0)

    if presets[preset_name] is not None:
        s_str, e_str = presets[preset_name]
        start_d, end_d = pd.to_datetime(s_str).date(), pd.to_datetime(e_str).date()
    else:
        picked = st.sidebar.date_input(
            "Start & End Dates (UTC)",
            value=(pd.to_datetime("2024-05-01").date(), pd.to_datetime("2024-05-20").date()),
            min_value=df.index.min().date(),
            max_value=df.index.max().date(),
        )
        start_d, end_d = picked if len(picked) == 2 else (picked[0], picked[0])

    overlay_options = {
        "Ensemble Consensus (>=2/4)": ("is_anomaly", "#F43F5E", "circle", 6),
        "Mahalanobis (Statistical)": ("flag_mahal", "#38BDF8", "diamond-open", 7),
        "Isolation Forest (ML)": ("flag_iforest", "#F59E0B", "x", 6),
        "Local Outlier Factor (ML)": ("flag_lof", "#34D399", "triangle-up", 6),
        "MLP Autoencoder (ML)": ("flag_ae", "#A78BFA", "square-open", 7),
    }
    selected_overlays = st.sidebar.multiselect(
        "Compare Detection Overlays",
        list(overlay_options.keys()),
        default=["Ensemble Consensus (>=2/4)", "Mahalanobis (Statistical)"],
    )
    show_bands = st.sidebar.checkbox("Shade Continuous Consensus Intervals", value=True)

    sub = df.loc[str(start_d):str(end_d)]
    in_win = cat[(cat["end_time"] >= pd.Timestamp(start_d)) & (cat["start_time"] <= pd.Timestamp(end_d))]

    if sub.empty:
        st.warning("No valid observations exist in the selected date window.")
    else:
        win_min_dst = int(sub["Dst"].min())
        win_max_v = round(sub["Vsw"].max(), 1)
        win_max_b = round(sub["B"].max(), 1)
        win_min_bz = round(sub["Bz"].min(), 1)
        n_ev = len(in_win)

        if win_min_dst <= -100:
            dominant_type = in_win["probable_type"].mode().iloc[0] if n_ev > 0 else "Major Disturbance"
            st.markdown(
                f"<div class='banner-severe'><b>Window Assessment ({start_d} to {end_d}) — Intense Storming:</b> "
                f"Detected <b>{n_ev} continuous anomalous interval(s)</b>. Peak speed reached <b>{win_max_v} km/s</b>, "
                f"IMF peaked at <b>{win_max_b} nT</b>, and southward Bz deflected to <b>{win_min_bz} nT</b>, driving an "
                f"intense geomagnetic depression (<b>min Dst = {win_min_dst} nT</b>, predominantly <b>{dominant_type}</b>).</div>",
                unsafe_allow_html=True,
            )
        elif win_min_dst <= -50:
            st.markdown(
                f"<div class='banner-moderate'><b>Window Assessment ({start_d} to {end_d}) — Moderate Disturbance:</b> "
                f"Contains <b>{n_ev} flagged interval(s)</b> with peak Vsw <b>{win_max_v} km/s</b>, peak B <b>{win_max_b} nT</b>, "
                f"and <b>min Dst = {win_min_dst} nT</b>.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='banner-quiet'><b>Window Assessment ({start_d} to {end_d}) — Geomagnetically Quiet:</b> "
                f"Although <b>{n_ev} minor solar wind anomaly interval(s)</b> occurred, Earth's magnetosphere remained "
                f"undisturbed (<b>min Dst = {win_min_dst} nT</b>).</div>",
                unsafe_allow_html=True,
            )

        fig = make_subplots(
            rows=5,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.23, 0.22, 0.18, 0.20, 0.17],
            subplot_titles=(
                "Solar Wind Bulk Velocity Vsw (km/s) with Model Anomaly Overlays",
                "IMF Magnitude B & North-South Component Bz GSM (nT)",
                "Proton Number Density Np (cm^-3)",
                "Geomagnetic Dst Index (nT)",
                "4-Model Ensemble Anomaly Score (0-1)",
            ),
        )

        fig.add_trace(go.Scatter(x=sub.index, y=sub["Vsw"], name="Vsw", line=dict(color="#94A3B8", width=1.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["B"], name="B (Total)", line=dict(color="#F59E0B", width=1.6)), row=2, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["Bz"], name="Bz (GSM)", line=dict(color="#F43F5E", width=1.5)), row=2, col=1)
        fig.add_hline(y=-10, line_dash="dot", line_color="rgba(244,63,94,0.45)", row=2, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["Np"], name="Np", line=dict(color="#34D399", width=1.6)), row=3, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["Dst"], name="Dst", line=dict(color="#A78BFA", width=1.8)), row=4, col=1)
        fig.add_hline(y=-100, line_dash="dash", line_color="#F43F5E", annotation_text="Intense (-100 nT)", row=4, col=1)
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

        for ov_name in selected_overlays:
            col_name, color, sym, sz = overlay_options[ov_name]
            anoms = sub[sub[col_name] == 1]
            fig.add_trace(
                go.Scatter(
                    x=anoms.index,
                    y=anoms["Vsw"],
                    mode="markers",
                    name=ov_name,
                    marker=dict(color=color, size=sz, symbol=sym, line=dict(width=1.2)),
                ),
                row=1,
                col=1,
            )

        if show_bands:
            for _, r in in_win.iterrows():
                fig.add_vrect(
                    x0=max(r["start_time"], pd.Timestamp(start_d)),
                    x1=min(r["end_time"], pd.Timestamp(end_d) + pd.Timedelta(hours=23)),
                    fillcolor="rgba(244, 63, 94, 0.11)",
                    line_width=0,
                )

        fig.update_layout(
            height=900,
            template="plotly_dark",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=55, r=25, t=65, b=35),
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# PAGE 3: EVENT DIAGNOSTICS
# ---------------------------------------------------------
elif page == "3. Event Diagnostics":
    st.title("Single-Event Diagnostic Briefing")
    st.markdown(
        "<div class='section-caption'>Deep-dive physical interpretation, classification rationale, "
        "and per-model detection attribution for any continuous anomalous interval.</div>",
        unsafe_allow_html=True,
    )

    cat_sorted = cat.sort_values("min_Dst_plus6h").reset_index(drop=True)
    labels = [
        f"{r['start_time'].strftime('%Y-%m-%d %H:%M UTC')}  |  Min Dst: {int(r['min_Dst_plus6h'])} nT  |  {r['probable_type']} ({int(r['duration_hrs'])} hrs)"
        for _, r in cat_sorted.iterrows()
    ]
    sel_idx = st.selectbox("Select Anomalous Interval (Ranked by Worst Lagged Dst)", range(len(labels)), format_func=lambda i: labels[i])
    ev = cat_sorted.iloc[sel_idx]

    # Known Solar Cycle 25 reference validation badge
    known_storms = {
        "2024-05-10": "Confirmed Reference Event: May 2024 G5 Superstorm (NOAA SWPC / Richardson & Cane ICME)",
        "2024-10-10": "Confirmed Reference Event: October 2024 G4-G5 Severe Storm (NOAA SWPC / ICME)",
        "2023-04-23": "Confirmed Reference Event: April 2023 G4 Geomagnetic Storm (Richardson & Cane ICME)",
        "2023-11-05": "Confirmed Reference Event: November 2023 G3 Geomagnetic Storm (ICME / Shock)",
        "2023-03-23": "Confirmed Reference Event: March 2023 G4 Geomagnetic Storm (Richardson & Cane ICME)",
        "2024-08-11": "Confirmed Reference Event: August 2024 G4 Geomagnetic Storm (NOAA SWPC ICME)",
        "2024-12-31": "Confirmed Reference Event: New Year 2025 G4 Geomagnetic Storm (NOAA SWPC ICME)",
    }
    ev_date_key = ev["start_time"].strftime("%Y-%m-%d")
    if ev_date_key in known_storms:
        st.markdown(f"<span class='ref-badge'>{known_storms[ev_date_key]}</span>", unsafe_allow_html=True)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Classification", ev["probable_type"])
    c2.metric("Duration", f"{int(ev['duration_hrs'])} hrs")
    c3.metric("Peak Consensus", f"{int(ev['max_votes'])} / 4")
    c4.metric("Peak Vsw / B", f"{ev['max_Vsw']} km/s", f"B: {ev['max_B']} nT")
    c5.metric("Min Bz (GSM)", f"{ev['min_Bz']} nT")
    c6.metric("Min Tp / Tp_exp", f"{ev['min_Tp_ratio']}", "ICME if < 0.5")

    classification_basis = {
        "Probable ICME": (
            "Elevated magnetic field strength (B >= 15 nT), deep southward IMF (Bz <= -10 nT), and "
            "abnormally cool proton temperature (Tp/Tp_exp < 0.6) match the canonical signature of an "
            "expanding Interplanetary Coronal Mass Ejection (magnetic cloud)."
        ),
        "Probable IP Shock": (
            "An abrupt hourly velocity jump (dV/dt >= 70 km/s) paired with compressed proton density "
            "(Np >= 15 cm^-3) indicates an Interplanetary Shock front propagating ahead of fast solar ejecta."
        ),
        "Probable HSS": (
            "Sustained high flow speed (Vsw >= 600 km/s) combined with low-density plasma (Np < 10 cm^-3) "
            "is characteristic of a coronal-hole High-Speed Solar Wind Stream."
        ),
        "Probable SIR/CIR": (
            "Simultaneous density compression (Np >= 15 cm^-3) and magnetic enhancement (B >= 10 nT) "
            "reflect a Stream Interaction Region where fast solar wind overtakes slower ambient wind."
        ),
    }
    basis_text = classification_basis.get(
        ev["probable_type"],
        "Multi-model consensus flagged strong multivariate deviations that span characteristics across "
        "multiple heliophysical categories rather than a single canonical structure.",
    )

    if ev["min_Dst_plus6h"] <= -100:
        impact_text = (
            f"<b>Intense Geomagnetic Storm:</b> Ring-current intensity dropped to <b>Dst = {int(ev['min_Dst_plus6h'])} nT</b> "
            f"(within +6 hrs of interval end). Storms of this class can increase low-Earth-orbit satellite drag, "
            f"degrade GNSS accuracy, induce power-grid currents, and expand auroral visibility toward mid-latitudes."
        )
    elif ev["min_Dst_plus6h"] <= -50:
        impact_text = (
            f"<b>Moderate Geomagnetic Storm:</b> Produced a clear magnetospheric disturbance of "
            f"<b>Dst = {int(ev['min_Dst_plus6h'])} nT</b>, consistent with elevated high-latitude auroral currents "
            f"and minor high-frequency radio propagation disturbances."
        )
    else:
        impact_text = (
            f"<b>Weak / Non-Geoeffective Response:</b> Despite notable interplanetary anomalies, "
            f"<b>Dst remained at {int(ev['min_Dst_plus6h'])} nT</b>. This typically occurs when IMF orientation "
            f"stays predominantly northward (Bz > 0), limiting magnetospheric reconnection."
        )

    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(
            f"<div class='analytical-card'><div class='card-header'>1. Temporal & Consensus Profile</div>"
            f"Spanned <b>{ev['start_time'].strftime('%Y-%m-%d %H:%M UTC')}</b> to "
            f"<b>{ev['end_time'].strftime('%Y-%m-%d %H:%M UTC')}</b> ({int(ev['duration_hrs'])} hrs). "
            f"Peak composite anomaly score reached <b>{ev['peak_ensemble']:.3f}</b> with up to "
            f"<b>{int(ev['max_votes'])} of 4</b> models flagging concurrently.</div>",
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f"<div class='analytical-card'><div class='card-header'>2. Physical Classification Basis</div>"
            f"Assigned Category: <b>{ev['probable_type']}</b>. {basis_text}</div>",
            unsafe_allow_html=True,
        )
    with b3:
        st.markdown(
            f"<div class='analytical-card'><div class='card-header'>3. Magnetospheric Impact</div>"
            f"{impact_text}</div>",
            unsafe_allow_html=True,
        )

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

    fig_ev.update_layout(height=530, template="plotly_dark", hovermode="x unified")
    st.plotly_chart(fig_ev, use_container_width=True)

    if len(ev_core) > 0:
        st.subheader("Per-Model Detection Coverage Within Selected Interval")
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
# PAGE 4: MODEL & LEAD-TIME EVALUATION
# ---------------------------------------------------------
elif page == "4. Model & Lead-Time Evaluation":
    st.title("Model Comparison & Geoeffective Lead-Time Analysis")
    st.markdown(
        "<div class='section-caption'>Quantitative comparison of statistical vs. machine learning anomaly "
        "detectors and cross-correlation analysis of magnetospheric response lag.</div>",
        unsafe_allow_html=True,
    )

    colA, colB = st.columns(2)
    with colA:
        st.subheader("Pairwise Model Agreement (Jaccard Index)")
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
            "<div class='banner-moderate'><b>Comparative Finding:</b> Pairwise Jaccard indices range from "
            "<b>0.231 to 0.527</b>. Mahalanobis Distance and Isolation Forest exhibit the highest concordance (0.527) "
            "on global multivariate extremes, while LOF isolates localized density anomalies with lower overlap—validating "
            "that a multi-paradigm ensemble reduces single-model blind spots.</div>",
            unsafe_allow_html=True,
        )

    with colB:
        st.subheader("0–12 Hour Geoeffective Lag Cross-Correlation")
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
            "<div class='banner-moderate'><b>Lead-Time Finding:</b> Direct reconnection proxies (<b>Southward Ey</b> "
            "and <b>Newell Coupling</b>) reach peak negative correlation with Dst at a <b>+2 hour lag</b> (r = -0.60 to -0.61), "
            "reflecting ring-current buildup time, whereas the broad multivariate ensemble sustains correlation out to "
            "<b>+6 to +7 hours</b>.</div>",
            unsafe_allow_html=True,
        )

    st.divider()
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
# PAGE 5: ANOMALOUS INTERVAL CATALOGUE
# ---------------------------------------------------------
elif page == "5. Anomalous Interval Catalogue":
    st.title("Catalogue of Continuous Anomalous Intervals")
    st.markdown(
        "<div class='section-caption'>Filter all 166 detected continuous intervals by geomagnetic severity, "
        "physical classification, and model consensus level. Export any filtered subset to CSV.</div>",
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
            height=520,
        )

# ---------------------------------------------------------
# PAGE 6: APPENDIX & TERMINOLOGY GUIDE
# ---------------------------------------------------------
elif page == "6. Appendix & Terminology Guide":
    st.title("Appendix: Scientific & Machine Learning Terminology Guide")
    st.markdown(
        "<div class='section-caption'>Plain-language reference explaining every physical parameter, "
        "heliospheric structure, geomagnetic index, and anomaly detection model used in this study.</div>",
        unsafe_allow_html=True,
    )

    a_tab1, a_tab2, a_tab3, a_tab4 = st.tabs([
        "Core Solar Wind Parameters",
        "Derived Physics & Indices",
        "Space Weather Structures",
        "Statistical & ML Methods",
    ])

    with a_tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Solar Wind Bulk Velocity (Vsw, km/s)</div>"
                "The speed at which charged plasma streams outward from the Sun toward Earth. Typical ambient "
                "solar wind travels around 350–450 km/s. Speeds above 600–1,000 km/s signal major solar eruptions "
                "or fast streams from coronal holes.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Proton Number Density (Np, cm^-3)</div>"
                "The number of protons packed into each cubic centimeter of space. Quiet solar wind averages "
                "around 3–7 protons/cm^3. Sudden spikes above 15–40 protons/cm^3 typically mark compressed shock fronts.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Proton Temperature (Tp, Kelvin)</div>"
                "Measures the thermal energy of the solar wind plasma. Normally, faster wind is hotter. "
                "When fast wind is unexpectedly cold, it strongly suggests a magnetically insulated solar eruption (ICME).</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>IMF Magnitude (B, nanoTesla)</div>"
                "The total strength of the Interplanetary Magnetic Field carried outward by the solar wind. "
                "Normal values sit near 4–7 nT; severe magnetic clouds can push B above 20–60 nT.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>North-South Magnetic Field (Bz GSM, nT)</div>"
                "The north-south component of the solar wind's magnetic field measured in Geocentric Solar Magnetospheric "
                "(GSM) coordinates. Earth's magnetic shield points northward; when solar wind Bz turns strongly negative "
                "(southward), the two fields reconnect and funnel massive energy into Earth's upper atmosphere.</div>",
                unsafe_allow_html=True,
            )

    with a_tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Dynamic Flow Pressure (P_dyn, nPa)</div>"
                "Measures the physical push of the solar wind slamming against Earth's magnetosphere "
                "(proportional to density times velocity squared). High pressure compresses Earth's magnetic boundary inward.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Southward Electric Field (Ey, mV/m)</div>"
                "Calculated as -Vsw * Bz when Bz is negative. It quantifies how fast solar wind energy is being "
                "injected into Earth's magnetosphere via magnetic reconnection.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Lopez Temperature Ratio (Tp / Tp_exp)</div>"
                "Compares actual measured proton temperature against the temperature normally expected for that wind speed. "
                "A ratio below 0.5 indicates abnormally cool plasma—a classic diagnostic for ICME magnetic clouds.</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Newell Coupling Function</div>"
                "A widely used heliophysics formula combining wind speed and southward magnetic field strength "
                "(Vsw^(4/3) * |Bz_south|^(2/3)) to estimate the rate of magnetic flux transfer into Earth's magnetosphere.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Disturbance Storm Time Index (Dst, nT)</div>"
                "An hourly index from WDC Kyoto measuring the strength of the equatorial ring current around Earth. "
                "Quiet conditions hover near 0 nT; moderate storms drop between -50 and -100 nT; intense storms drop below -100 nT.</div>",
                unsafe_allow_html=True,
            )

    with a_tab3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>ICME (Interplanetary Coronal Mass Ejection)</div>"
                "A massive cloud of magnetized plasma blasted off the Sun. At Earth, ICMEs appear as high magnetic "
                "field strength (B), strong rotating or southward Bz, and abnormally cool plasma (low Tp/Tp_exp). "
                "They drive the most severe geomagnetic storms.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Interplanetary Shock (IP Shock)</div>"
                "A sudden, sharp jump in solar wind speed, density, temperature, and magnetic field occurring when "
                "a fast disturbance plows through slower ambient wind ahead of it faster than local wave speeds.</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>HSS (High-Speed Solar Wind Stream)</div>"
                "Long-lasting streams of fast (>600 km/s), hot, low-density plasma escaping from open magnetic "
                "regions on the Sun called coronal holes. They often produce recurring moderate storms every 27 days.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>SIR / CIR (Stream Interaction Region)</div>"
                "A compressed boundary region created when a High-Speed Stream catches up with slower solar wind ahead "
                "of it, piling up proton density and magnetic field strength right before the fast wind arrives.</div>",
                unsafe_allow_html=True,
            )

    with a_tab4:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Why Unsupervised Learning?</div>"
                "Continuous historical spacecraft telemetry does not come with exhaustive hour-by-hour ground-truth "
                "anomaly labels. Unsupervised methods learn normal solar wind structure directly from the data and "
                "flag observations that deviate significantly from typical behavior.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Mahalanobis Distance (Statistical)</div>"
                "Measures how far an observation sits from the center of normal data while accounting for correlations "
                "between variables. Ledoit-Wolf covariance shrinkage prevents extreme storms from skewing the baseline.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Isolation Forest (Tree-Based ML)</div>"
                "Builds random decision trees that partition the feature space. Rare storm hours sit isolated from "
                "normal data clusters and therefore require far fewer splits to separate.</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Local Outlier Factor (Density-Based ML)</div>"
                "Compares how densely packed a data point's neighborhood is relative to its 30 nearest neighbors. "
                "It excels at catching localized structural anomalies that global distance thresholds miss.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>MLP Autoencoder (Neural Network)</div>"
                "A bottleneck neural network (8-4-8 neurons) trained to compress and reconstruct normal solar wind "
                "states. When a storm breaks normal physical correlations, the reconstruction error spikes sharply.</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='analytical-card'><div class='card-header'>Jaccard Similarity & Ensemble Consensus</div>"
                "Jaccard Index measures the overlap between two models' flagged hours (intersection divided by union). "
                "Consensus voting requires at least 2 of 4 models to agree before marking an hour anomalous, cutting false alarms.</div>",
                unsafe_allow_html=True,
            )
