import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# =========================================================
# PAGE CONFIG & MODERN DARK THEME CSS
# =========================================================
st.set_page_config(
    page_title="Solar Wind Anomaly Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        /* Base canvas */
        .stApp {
            background-color: #090D16;
            color: #E2E8F0;
            font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
        }
        [data-testid="stSidebar"] { display: none; }
        .block-container {
            max-width: 1400px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        /* Hero Header */
        .hero-wrap {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.08) 0%, rgba(15, 23, 42, 0.4) 60%, rgba(167, 139, 250, 0.06) 100%);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
            padding: 24px 28px;
            margin-bottom: 1.5rem;
        }
        .hero-kicker {
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #38BDF8;
            margin-bottom: 6px;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            margin: 0 0 6px 0;
        }
        .hero-sub {
            font-size: 0.94rem;
            color: #94A3B8;
            margin: 0;
        }

        /* KPI Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 14px;
            margin-bottom: 1.6rem;
        }
        .kpi-card {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 12px;
            padding: 16px 18px;
        }
        .kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 6px;
        }
        .kpi-val {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .kpi-note {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 4px;
        }
        .kpi-accent { color: #F43F5E; }

        /* Modern Pill Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: #111827;
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.12);
            margin-bottom: 1.4rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 38px;
            border-radius: 8px;
            padding: 0 18px;
            color: #94A3B8;
            font-weight: 500;
            font-size: 0.9rem;
            border: none;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            box-shadow: 0 1px 2px rgba(0,0,0,0.35);
        }
        .stTabs [data-baseweb="tab-highlight"] { display: none; }

        /* Verdict & Info Banners */
        .verdict {
            border-radius: 10px;
            padding: 14px 18px;
            font-size: 0.92rem;
            line-height: 1.55;
            margin: 0.6rem 0 1.2rem 0;
        }
        .v-severe {
            background: rgba(244, 63, 94, 0.08);
            border: 1px solid rgba(244, 63, 94, 0.28);
            border-left: 4px solid #F43F5E;
        }
        .v-moderate {
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-left: 4px solid #38BDF8;
        }
        .v-quiet {
            background: rgba(16, 185, 129, 0.08);
            border: 1px solid rgba(16, 185, 129, 0.25);
            border-left: 4px solid #10B981;
        }

        /* Clean Info Cards */
        .info-card {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 12px;
            padding: 18px 20px;
            height: 100%;
            font-size: 0.9rem;
            line-height: 1.6;
            color: #CBD5E1;
            margin-bottom: 12px;
        }
        .info-card-title {
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #38BDF8;
            margin-bottom: 8px;
        }
        .pill-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #7DD3FC;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 500;
            margin-bottom: 0.9rem;
        }
        .sec-title {
            font-size: 1.15rem;
            font-weight: 600;
            color: #F8FAFC;
            margin: 0.4rem 0 0.25rem 0;
        }
        .sec-desc {
            font-size: 0.88rem;
            color: #94A3B8;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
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


df, cat, jac, lag = load_data()


def style_plotly(fig, height=420):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.65)",
        font=dict(color="#CBD5E1", size=12),
        hovermode="x unified",
        margin=dict(l=48, r=20, t=48, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.08)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.08)", zeroline=False)
    return fig


# =========================================================
# HERO HEADER & KPI RIBBON
# =========================================================
intense_count = int((cat["min_Dst_plus6h"] <= -100).sum())
moderate_count = int(((cat["min_Dst_plus6h"] > -100) & (cat["min_Dst_plus6h"] <= -50)).sum())
peak_ev = cat.sort_values("min_Dst_plus6h").iloc[0]

st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-kicker">Space Weather Analytics  •  NASA OMNIWeb & WDC Kyoto (2023 – 2026)</div>
        <div class="hero-title">Solar Wind Anomaly Monitor</div>
        <div class="hero-sub">
            Automated detection of unusual solar wind events using four complementary statistical and machine learning models,
            cross-checked against Earth's geomagnetic storm response.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Hourly Records</div>
            <div class="kpi-val">{len(df):,}</div>
            <div class="kpi-note">Cleaned (Jan 2023 – Oct 2026)</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Detected Events</div>
            <div class="kpi-val">{len(cat)}</div>
            <div class="kpi-note">Continuous anomaly intervals</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Intense Storms</div>
            <div class="kpi-val kpi-accent">{intense_count}</div>
            <div class="kpi-note">Dst at or below -100 nT</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Moderate Storms</div>
            <div class="kpi-val">{moderate_count}</div>
            <div class="kpi-note">Dst between -50 and -100 nT</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Strongest Storm</div>
            <div class="kpi-val kpi-accent">{int(peak_ev['min_Dst_plus6h'])} nT</div>
            <div class="kpi-note">{peak_ev['start_time'].strftime('%b %d, %Y')}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# CLEAN 5-TAB NAVIGATION
# =========================================================
tab_time, tab_inspect, tab_models, tab_data, tab_glossary = st.tabs([
    "Timeline",
    "Storm Inspector",
    "Models & Lead-Time",
    "Catalogue & Data Summary",
    "Glossary",
])

# ---------------------------------------------------------
# TAB 1: TIMELINE
# ---------------------------------------------------------
with tab_time:
    presets = {
        "May 2024 G5 Superstorm": ("2024-05-05", "2024-05-18"),
        "Oct 2024 Severe Storm": ("2024-10-05", "2024-10-16"),
        "Jan 2026 High-Speed ICME": ("2026-01-15", "2026-01-25"),
        "Nov 2025 Major Storm": ("2025-11-08", "2025-11-18"),
        "Apr 2023 Classic ICME": ("2023-04-19", "2023-04-28"),
        "Custom Date Window": None,
    }
    overlay_map = {
        "Ensemble Consensus (>= 2/4)": ("is_anomaly", "#F43F5E", "circle", 6),
        "Mahalanobis (Statistical)": ("flag_mahal", "#38BDF8", "diamond-open", 7),
        "Isolation Forest (ML)": ("flag_iforest", "#F59E0B", "x", 6),
        "Local Outlier Factor (ML)": ("flag_lof", "#10B981", "triangle-up", 6),
        "Autoencoder (Neural Net)": ("flag_ae", "#A78BFA", "square-open", 7),
    }

    # Clean inline control bar
    c_p, c_d, c_m, c_b = st.columns([1.4, 1.4, 2.0, 0.8])
    preset_sel = c_p.selectbox("Storm Preset", list(presets.keys()), index=0)

    if presets[preset_sel] is not None:
        s_str, e_str = presets[preset_sel]
        start_d, end_d = pd.to_datetime(s_str).date(), pd.to_datetime(e_str).date()
        c_d.date_input("Date Window (UTC)", value=(start_d, end_d), disabled=True)
    else:
        picked = c_d.date_input(
            "Date Window (UTC)",
            value=(pd.to_datetime("2024-05-01").date(), pd.to_datetime("2024-05-20").date()),
            min_value=df.index.min().date(),
            max_value=df.index.max().date(),
        )
        start_d, end_d = picked if len(picked) == 2 else (picked[0], picked[0])

    selected_overlays = c_m.multiselect(
        "Compare Model Flags",
        list(overlay_map.keys()),
        default=["Ensemble Consensus (>= 2/4)", "Mahalanobis (Statistical)"],
    )
    c_b.write("")
    c_b.write("")
    show_bands = c_b.checkbox("Shade Events", value=True)

    sub = df.loc[str(start_d):str(end_d)]
    in_win = cat[(cat["end_time"] >= pd.Timestamp(start_d)) & (cat["start_time"] <= pd.Timestamp(end_d))]

    if sub.empty:
        st.warning("No observations found in this date range.")
    else:
        w_dst = int(sub["Dst"].min())
        w_v = round(sub["Vsw"].max(), 1)
        w_b = round(sub["B"].max(), 1)
        w_bz = round(sub["Bz"].min(), 1)
        n_ev = len(in_win)

        if w_dst <= -100:
            dom = in_win["probable_type"].mode().iloc[0] if n_ev > 0 else "Major Storm"
            st.markdown(
                f"<div class='verdict v-severe'><b>Window Summary — Intense Storm Activity:</b> "
                f"Between <b>{start_d}</b> and <b>{end_d}</b>, the system flagged <b>{n_ev} event(s)</b>. "
                f"Solar wind speed peaked at <b>{w_v} km/s</b> with magnetic field strength reaching <b>{w_b} nT</b> "
                f"and turning sharply southward (<b>Bz = {w_bz} nT</b>). Earth's magnetic field dropped to "
                f"<b>Dst = {w_dst} nT</b>, primarily matching a <b>{dom}</b>.</div>",
                unsafe_allow_html=True,
            )
        elif w_dst <= -50:
            st.markdown(
                f"<div class='verdict v-moderate'><b>Window Summary — Moderate Storm Activity:</b> "
                f"Detected <b>{n_ev} event(s)</b> with peak speed <b>{w_v} km/s</b>, peak magnetic field "
                f"<b>{w_b} nT</b>, and a moderate geomagnetic dip to <b>Dst = {w_dst} nT</b>.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='verdict v-quiet'><b>Window Summary — Quiet Conditions:</b> "
                f"Although <b>{n_ev} minor solar wind shift(s)</b> were flagged, Earth's magnetic field "
                f"stayed calm (<b>min Dst = {w_dst} nT</b>, above the -50 nT storm line).</div>",
                unsafe_allow_html=True,
            )

        fig = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.28, 0.26, 0.22, 0.24],
            subplot_titles=(
                "Solar Wind Speed Vsw (km/s) & Flagged Anomalies",
                "Magnetic Field Strength B & Southward Component Bz (nT)",
                "Proton Density Np (protons / cm^3)",
                "Earth Geomagnetic Response — Dst Index (nT)",
            ),
        )

        fig.add_trace(go.Scatter(x=sub.index, y=sub["Vsw"], name="Speed (Vsw)", line=dict(color="#64748B", width=1.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["B"], name="Total Field (B)", line=dict(color="#F59E0B", width=1.6)), row=2, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["Bz"], name="North-South (Bz)", line=dict(color="#F43F5E", width=1.5)), row=2, col=1)
        fig.add_hline(y=-10, line_dash="dot", line_color="rgba(244,63,94,0.4)", row=2, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["Np"], name="Density (Np)", line=dict(color="#10B981", width=1.6)), row=3, col=1)
        fig.add_trace(go.Scatter(x=sub.index, y=sub["Dst"], name="Dst Index", line=dict(color="#A78BFA", width=1.9)), row=4, col=1)
        fig.add_hline(y=-100, line_dash="dash", line_color="#F43F5E", annotation_text="Intense Storm (-100 nT)", row=4, col=1)

        for ov in selected_overlays:
            col_name, color, sym, sz = overlay_map[ov]
            anoms = sub[sub[col_name] == 1]
            fig.add_trace(
                go.Scatter(
                    x=anoms.index,
                    y=anoms["Vsw"],
                    mode="markers",
                    name=ov,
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
                    fillcolor="rgba(244, 63, 94, 0.10)",
                    line_width=0,
                )

        style_plotly(fig, height=780)
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: STORM INSPECTOR
# ---------------------------------------------------------
with tab_inspect:
    st.markdown("<div class='sec-title'>Single-Event Deep Dive</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sec-desc'>Inspect any detected storm with a 24-hour buffer before and after, "
        "plain-language physical reasoning, and per-model detection rates.</div>",
        unsafe_allow_html=True,
    )

    cat_sorted = cat.sort_values("min_Dst_plus6h").reset_index(drop=True)
    labels = [
        f"{r['start_time'].strftime('%Y-%m-%d %H:%M UTC')}  —  Dst {int(r['min_Dst_plus6h'])} nT  |  {r['probable_type']} ({int(r['duration_hrs'])} hrs)"
        for _, r in cat_sorted.iterrows()
    ]
    sel_idx = st.selectbox("Choose a detected event (sorted by storm intensity):", range(len(labels)), format_func=lambda i: labels[i])
    ev = cat_sorted.iloc[sel_idx]

    known_storms = {
        "2024-05-10": "Verified Historical Event: May 2024 G5 Superstorm (NOAA / Richardson & Cane ICME)",
        "2024-10-10": "Verified Historical Event: October 2024 G4–G5 Storm (NOAA ICME)",
        "2023-04-23": "Verified Historical Event: April 2023 G4 Storm (Richardson & Cane ICME)",
        "2023-11-05": "Verified Historical Event: November 2023 G3 Storm (Shock / ICME)",
        "2023-03-23": "Verified Historical Event: March 2023 G4 Storm (Richardson & Cane ICME)",
        "2024-08-11": "Verified Historical Event: August 2024 G4 Storm (NOAA ICME)",
        "2024-12-31": "Verified Historical Event: New Year 2025 G4 Storm (NOAA ICME)",
    }
    d_key = ev["start_time"].strftime("%Y-%m-%d")
    if d_key in known_storms:
        st.markdown(f"<span class='pill-badge'>{known_storms[d_key]}</span>", unsafe_allow_html=True)

    # Compact event metrics
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Event Type", ev["probable_type"])
    m2.metric("Duration", f"{int(ev['duration_hrs'])} hrs")
    m3.metric("Model Agreement", f"{int(ev['max_votes'])} / 4")
    m4.metric("Peak Speed", f"{ev['max_Vsw']} km/s")
    m5.metric("Peak B / Min Bz", f"{ev['max_B']} nT", f"Bz: {ev['min_Bz']} nT")
    m6.metric("Temp Ratio", f"{ev['min_Tp_ratio']}", "ICME if < 0.5")

    st.write("")
    reasons = {
        "Probable ICME": "Strong magnetic field (B >= 15 nT), deep southward Bz (<= -10 nT), and unusually cool plasma (Temp Ratio < 0.6) are the textbook signs of a Coronal Mass Ejection cloud.",
        "Probable IP Shock": "A sharp jump in wind speed (>= 70 km/s in one hour) paired with compressed proton density (>= 15 /cm^3) points to a shock wave slamming into slower wind ahead of it.",
        "Probable HSS": "Fast, sustained wind (>= 600 km/s) with thin, low-density plasma (< 10 /cm^3) matches a High-Speed Stream flowing out of a solar coronal hole.",
        "Probable SIR/CIR": "Piled-up density (>= 15 /cm^3) and magnetic field (>= 10 nT) indicate fast wind compressing slower wind ahead of it.",
    }
    why_text = reasons.get(
        ev["probable_type"],
        "Multiple models agreed this window was strongly abnormal, with mixed traits across standard solar wind event categories.",
    )

    if ev["min_Dst_plus6h"] <= -100:
        impact = f"<b>Intense Storm:</b> Earth's magnetic field dropped to <b>Dst = {int(ev['min_Dst_plus6h'])} nT</b>. Storms at this level can increase satellite drag, disrupt GPS signals, stress power grids, and bring auroras to much lower latitudes."
    elif ev["min_Dst_plus6h"] <= -50:
        impact = f"<b>Moderate Storm:</b> Caused a clear dip to <b>Dst = {int(ev['min_Dst_plus6h'])} nT</b>, typical of high-latitude auroras and minor radio interference."
    else:
        impact = f"<b>Minimal Earth Impact:</b> Even though the solar wind was unusual, <b>Dst stayed at {int(ev['min_Dst_plus6h'])} nT</b>—usually because Bz did not stay southward long enough."

    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(
            f"<div class='info-card'><div class='info-card-title'>1. What Happened</div>"
            f"Ran from <b>{ev['start_time'].strftime('%b %d, %Y %H:%M UTC')}</b> to "
            f"<b>{ev['end_time'].strftime('%b %d, %Y %H:%M UTC')}</b> ({int(ev['duration_hrs'])} hrs). "
            f"Reached a peak anomaly score of <b>{ev['peak_ensemble']:.3f}</b> with <b>{int(ev['max_votes'])}/4</b> models flagging it.</div>",
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f"<div class='info-card'><div class='info-card-title'>2. Why This Classification</div>"
            f"Classified as <b>{ev['probable_type']}</b>. {why_text}</div>",
            unsafe_allow_html=True,
        )
    with b3:
        st.markdown(
            f"<div class='info-card'><div class='info-card-title'>3. Earth Impact</div>"
            f"{impact}</div>",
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
        vertical_spacing=0.10,
        subplot_titles=(
            "Solar Wind Drivers: Field B (Amber), Bz (Red) & Temperature Ratio (Green, Right Axis)",
            "Earth Response: Dst Index (Purple) vs Southward Electric Field Ey (Blue, Right Axis)",
        ),
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
    )
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["B"], name="Total B (nT)", line=dict(color="#F59E0B")), row=1, col=1, secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Bz"], name="Bz (nT)", line=dict(color="#F43F5E")), row=1, col=1, secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Tp_ratio"], name="Temp Ratio", line=dict(color="#10B981", dash="dot")), row=1, col=1, secondary_y=True)

    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Dst"], name="Dst (nT)", line=dict(color="#A78BFA", width=2.2)), row=2, col=1, secondary_y=False)
    fig_ev.add_trace(go.Scatter(x=ev_df.index, y=ev_df["Ey_south"], name="Southward Ey (mV/m)", line=dict(color="#38BDF8", width=1.6)), row=2, col=1, secondary_y=True)

    for r_i in (1, 2):
        fig_ev.add_vrect(
            x0=ev["start_time"],
            x1=ev["end_time"],
            fillcolor="rgba(244, 63, 94, 0.13)",
            line_width=1,
            line_color="rgba(244, 63, 94, 0.45)",
            row=r_i,
            col=1,
        )

    style_plotly(fig_ev, height=520)
    st.plotly_chart(fig_ev, use_container_width=True)

    if len(ev_core) > 0:
        st.markdown("<div class='sec-title'>How Each Model Responded During This Event</div>", unsafe_allow_html=True)
        mc = st.columns(4)
        for widget, (lbl, col_k) in zip(
            mc,
            [
                ("Mahalanobis (Stats)", "flag_mahal"),
                ("Isolation Forest (ML)", "flag_iforest"),
                ("Local Outlier Factor (ML)", "flag_lof"),
                ("Autoencoder (Neural)", "flag_ae"),
            ],
        ):
            hrs = int(ev_core[col_k].sum())
            pct = 100.0 * hrs / len(ev_core)
            widget.metric(lbl, f"{hrs} / {len(ev_core)} hrs", f"{pct:.0f}% of interval")

# ---------------------------------------------------------
# TAB 3: MODELS & LEAD-TIME
# ---------------------------------------------------------
with tab_models:
    colA, colB = st.columns(2)
    with colA:
        st.markdown("<div class='sec-title'>Model Agreement (Jaccard Overlap)</div>", unsafe_allow_html=True)
        st.markdown("<div class='sec-desc'>How often any two models flag the exact same hours (0 = no overlap, 1 = identical).</div>", unsafe_allow_html=True)
        pretty = {"flag_mahal": "Mahalanobis", "flag_iforest": "IsoForest", "flag_lof": "LOF", "flag_ae": "Autoencoder"}
        jac_p = jac.rename(index=pretty, columns=pretty)
        fig_hm = px.imshow(jac_p, text_auto=".3f", color_continuous_scale="Tealgrn", zmin=0, zmax=1, aspect="auto")
        style_plotly(fig_hm, height=370)
        fig_hm.update_layout(hovermode="closest")
        st.plotly_chart(fig_hm, use_container_width=True)
        st.markdown(
            "<div class='verdict v-moderate'><b>Key Takeaway:</b> Mahalanobis and Isolation Forest agree most strongly "
            "(<b>0.527</b>) on big global storms, while LOF has lower overlap (<b>0.23–0.31</b>) because it catches "
            "localized anomalies. Combining all four reduces single-model blind spots.</div>",
            unsafe_allow_html=True,
        )

    with colB:
        st.markdown("<div class='sec-title'>Storm Warning Lead-Time (0–12 hr Lag)</div>", unsafe_allow_html=True)
        st.markdown("<div class='sec-desc'>Correlation between solar wind drivers and Earth's Dst index hours later.</div>", unsafe_allow_html=True)
        fig_lag = go.Figure()
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Newell_vs_Dst"], mode="lines+markers", name="Newell Coupling", line=dict(color="#38BDF8", width=2)))
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Ey_south_vs_Dst"], mode="lines+markers", name="Southward Ey", line=dict(color="#F43F5E", width=2)))
        fig_lag.add_trace(go.Scatter(x=lag["lag_hours"], y=lag["Ensemble_vs_Dst"], mode="lines+markers", name="4-Model Ensemble", line=dict(color="#10B981", width=2)))
        style_plotly(fig_lag, height=370)
        fig_lag.update_layout(xaxis_title="Hours After Solar Wind Arrival", yaxis_title="Correlation with Dst (r)")
        st.plotly_chart(fig_lag, use_container_width=True)
        st.markdown(
            "<div class='verdict v-moderate'><b>Key Takeaway:</b> Direct magnetic drivers (<b>Southward Ey</b> & "
            "<b>Newell Coupling</b>) correlate strongest with Dst at a <b>+2 hour lag</b> (r = -0.60 to -0.61), "
            "meaning Earth's storm peak typically hits ~2 hours after the solar wind driver arrives.</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("<div class='sec-title'>Detected Event Types Breakdown</div>", unsafe_allow_html=True)
    tc = cat["probable_type"].value_counts().reset_index()
    tc.columns = ["Event Type", "Count"]
    fig_bar = px.bar(tc, x="Event Type", y="Count", color="Event Type", text="Count", color_discrete_sequence=["#38BDF8", "#F43F5E", "#10B981", "#F59E0B", "#A78BFA"])
    style_plotly(fig_bar, height=300)
    fig_bar.update_layout(showlegend=False, hovermode="closest")
    st.plotly_chart(fig_bar, use_container_width=True)

# ---------------------------------------------------------
# TAB 4: CATALOGUE & DATA SUMMARY (EDA)
# ---------------------------------------------------------
with tab_data:
    st.markdown("<div class='sec-title'>Detected Event Catalogue</div>", unsafe_allow_html=True)
    st.markdown("<div class='sec-desc'>Filter all 166 continuous storm intervals and export the active table to CSV.</div>", unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns([2, 2, 1.2, 1])
    sev_f = f1.multiselect("Storm Severity", sorted(cat["severity"].unique()), default=list(sorted(cat["severity"].unique())))
    type_f = f2.multiselect("Event Type", sorted(cat["probable_type"].unique()), default=list(sorted(cat["probable_type"].unique())))
    vote_f = f3.selectbox("Minimum Model Votes", [2, 3, 4], index=0)

    cat_view = cat[
        cat["severity"].isin(sev_f)
        & cat["probable_type"].isin(type_f)
        & (cat["max_votes"] >= vote_f)
    ].copy().sort_values("min_Dst_plus6h")

    f4.write("")
    f4.write("")
    f4.download_button(
        "Download CSV",
        data=cat_view.to_csv(index=False).encode("utf-8"),
        file_name="solar_wind_anomalies.csv",
        mime="text/csv",
    )

    disp_cols = [
        "start_time", "end_time", "duration_hrs", "max_votes",
        "max_Vsw", "max_Np", "max_B", "min_Bz", "min_Tp_ratio",
        "min_Dst_plus6h", "severity", "probable_type",
    ]
    st.dataframe(
        cat_view[disp_cols].rename(columns={
            "start_time": "Start (UTC)",
            "end_time": "End (UTC)",
            "duration_hrs": "Hours",
            "max_votes": "Votes /4",
            "max_Vsw": "Peak Vsw",
            "max_Np": "Peak Np",
            "max_B": "Peak B",
            "min_Bz": "Min Bz",
            "min_Tp_ratio": "Temp Ratio",
            "min_Dst_plus6h": "Min Dst (+6h)",
            "severity": "Severity",
            "probable_type": "Type",
        }),
        use_container_width=True,
        hide_index=True,
        height=400,
    )

    st.divider()
    st.markdown("<div class='sec-title'>Dataset Summary & Exploratory Data Analysis (EDA)</div>", unsafe_allow_html=True)
    st.markdown("<div class='sec-desc'>Baseline statistics, value distributions, and correlations across the 33,204 cleaned hourly observations.</div>", unsafe_allow_html=True)

    eda_cols = ["Vsw", "Np", "Tp", "B", "Bz", "P_dyn", "Dst"]
    eda_labels = {
        "Vsw": "Wind Speed Vsw (km/s)",
        "Np": "Proton Density Np (/cm^3)",
        "Tp": "Proton Temp Tp (K)",
        "B": "Total Field B (nT)",
        "Bz": "North-South Bz (nT)",
        "P_dyn": "Flow Pressure (nPa)",
        "Dst": "Dst Index (nT)",
    }

    summary_rows = []
    for c in eda_cols:
        s = df[c]
        summary_rows.append({
            "Parameter": eda_labels[c],
            "Mean": round(s.mean(), 2),
            "Median": round(s.median(), 2),
            "Std Dev": round(s.std(), 2),
            "Min": round(s.min(), 2),
            "95th Pct": round(s.quantile(0.95), 2),
            "Max": round(s.max(), 2),
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.write("")
    e1, e2 = st.columns([1.15, 1])
    with e1:
        pick_p = st.selectbox("Inspect Parameter Distribution:", eda_cols, format_func=lambda x: eda_labels[x])
        fig_h = px.histogram(df, x=pick_p, nbins=65, color_discrete_sequence=["#38BDF8"], opacity=0.85)
        med = df[pick_p].median()
        fig_h.add_vline(x=med, line_dash="dash", line_color="#10B981", annotation_text=f"Median: {med:.1f}")
        style_plotly(fig_h, height=340)
        fig_h.update_layout(xaxis_title=eda_labels[pick_p], yaxis_title="Hours", hovermode="closest")
        st.plotly_chart(fig_h, use_container_width=True)

    with e2:
        st.write("")
        st.write("")
        fig_c = px.imshow(df[eda_cols].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        style_plotly(fig_c, height=375)
        fig_c.update_layout(title="Parameter Correlation Matrix", hovermode="closest")
        st.plotly_chart(fig_c, use_container_width=True)

# ---------------------------------------------------------
# TAB 5: GLOSSARY (SIMPLE TERMS)
# ---------------------------------------------------------
with tab_glossary:
    st.markdown("<div class='sec-title'>Plain-English Terminology Guide</div>", unsafe_allow_html=True)
    st.markdown("<div class='sec-desc'>Quick reference explaining every solar wind measurement, storm type, and detection model without heavy jargon.</div>", unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        st.markdown(
            "<div class='info-card'><div class='info-card-title'>Solar Wind Measurements</div>"
            "<b>Wind Speed (Vsw):</b> How fast plasma leaves the Sun. Normal is 350–450 km/s; storms push past 600–1,000 km/s.<br><br>"
            "<b>Proton Density (Np):</b> How tightly packed the particles are. Sudden spikes usually mean a shock front.<br><br>"
            "<b>Proton Temperature (Tp):</b> Heat of the plasma. Normally fast wind is hot; unexpectedly cool fast wind signals a solar eruption cloud (ICME).<br><br>"
            "<b>Total Magnetic Field (B):</b> Overall magnetic strength carried by the wind. Above 15 nT is strongly elevated.<br><br>"
            "<b>North-South Field (Bz):</b> The main storm switch. When Bz turns strongly negative (southward), it connects with Earth's magnetic shield and triggers storms.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='info-card'><div class='info-card-title'>Space Weather Events</div>"
            "<b>ICME (Coronal Mass Ejection):</b> A huge magnetized plasma cloud blasted from the Sun. Causes the strongest geomagnetic storms.<br><br>"
            "<b>Interplanetary Shock (IP Shock):</b> A sudden jump in speed and density when fast plasma slams into slower wind ahead of it.<br><br>"
            "<b>High-Speed Stream (HSS):</b> Long-lasting fast, low-density wind escaping from coronal holes on the Sun.<br><br>"
            "<b>SIR / CIR:</b> A compressed pile-up region formed where a fast stream catches up to slow wind.</div>",
            unsafe_allow_html=True,
        )

    with g2:
        st.markdown(
            "<div class='info-card'><div class='info-card-title'>Earth Impact & Derived Metrics</div>"
            "<b>Dst Index:</b> Measures how disturbed Earth's magnetic field is. Near 0 is quiet; below -50 nT is a moderate storm; below -100 nT is an intense storm.<br><br>"
            "<b>Southward Electric Field (Ey):</b> Measures how fast solar wind energy is entering Earth's magnetosphere when Bz is negative.<br><br>"
            "<b>Newell Coupling:</b> A standard physics formula combining wind speed and southward Bz to estimate energy transfer into Earth's magnetic field.<br><br>"
            "<b>Temperature Ratio (Tp / Tp_exp):</b> Compares actual temperature to what's expected for that wind speed. Below 0.5 strongly indicates an ICME.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='info-card'><div class='info-card-title'>How the 4 Models Work (Unsupervised)</div>"
            "<i>Because spacecraft data has no pre-labeled anomaly column, all four models learn normal behavior automatically:</i><br><br>"
            "<b>Mahalanobis (Stats):</b> Measures how far an hour sits from normal while accounting for how variables move together.<br><br>"
            "<b>Isolation Forest (ML):</b> Splits data with random trees; rare storms stand apart and get isolated quickly.<br><br>"
            "<b>Local Outlier Factor (ML):</b> Compares each hour to its 30 closest neighbors to catch subtle local anomalies.<br><br>"
            "<b>Autoencoder (Neural Net):</b> Learns to reconstruct normal solar wind; when a storm breaks normal patterns, reconstruction error spikes.</div>",
            unsafe_allow_html=True,
        )
