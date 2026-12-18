import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2
from sklearn.preprocessing import RobustScaler
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor

# =========================================================
# STAGE 1: LOAD, CLEAN & PHYSICS FEATURE ENGINEERING
# =========================================================
FILE_PATH = "omni2_DGjaKsJgvF.lst.txt"
cols = ["year", "doy", "hour", "B", "Bz", "Tp", "Np", "Vsw", "P_dyn", "Ey", "Dst"]

df = pd.read_csv(FILE_PATH, sep=r"\s+", header=None, names=cols)
df["timestamp"] = (
    pd.to_datetime(df["year"].astype(str), format="%Y")
    + pd.to_timedelta(df["doy"] - 1, unit="D")
    + pd.to_timedelta(df["hour"], unit="h")
)
df = df.set_index("timestamp").drop(columns=["year", "doy", "hour"])

# Replace NASA OMNIWeb sentinel fill values with NaN
df.loc[df["B"] > 900, "B"] = np.nan
df.loc[df["Bz"].abs() > 900, "Bz"] = np.nan
df.loc[df["Tp"] > 9e6, "Tp"] = np.nan
df.loc[df["Np"] > 900, "Np"] = np.nan
df.loc[df["Vsw"] > 9000, "Vsw"] = np.nan
df.loc[df["P_dyn"] > 90, "P_dyn"] = np.nan
df.loc[df["Ey"].abs() > 900, "Ey"] = np.nan
df.loc[df["Dst"].abs() > 9000, "Dst"] = np.nan

# Interpolate short gaps (<= 6 hrs) and drop remaining missing rows
data = df.interpolate(method="time", limit=6).dropna().copy()
print(f"[1/4] Loaded {len(df):,} rows -> Cleaned {len(data):,} rows.")

# --- Heliophysics Derived Features ---
v = data["Vsw"]
# Lopez empirical expected proton temperature (K)
tp_exp = np.where(
    v < 500,
    ((0.031 * v - 5.1) ** 2) * 1e3,
    (0.51 * v - 142.0) * 1e3,
)
data["Tp_expected"] = np.clip(tp_exp, 1e3, None)
data["Tp_ratio"] = np.clip(data["Tp"] / data["Tp_expected"], 0, 20)

# Southward IMF Electric Field & Newell Coupling Proxy (southward-only)
data["Ey_south"] = np.clip(data["Ey"], 0, None)
bz_south = np.clip(-data["Bz"], 0, None)
data["Newell_proxy"] = (v ** (4 / 3)) * (bz_south ** (2 / 3))

# Shock / Sheath Gradients (1-hr jump) & 6-hr rolling volatility
data["dV_dt"] = data["Vsw"].diff().fillna(0)
data["dB_dt"] = data["B"].diff().fillna(0)
data["B_vol6h"] = data["B"].rolling(6, min_periods=1).std().fillna(0)

# =========================================================
# STAGE 2: 4-MODEL ADVANCED ANOMALY ENSEMBLE
# =========================================================
feature_cols = ["Vsw", "Np", "Tp", "B", "Bz", "P_dyn", "Ey_south", "Newell_proxy", "dV_dt", "dB_dt", "B_vol6h"]
X = data[feature_cols].values
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

def rank_norm(arr):
    """Normalize any continuous score to [0, 1] via percentile rank."""
    return pd.Series(arr).rank(pct=True).values

CONTAM = 0.04  # top 4% anomalous per model

# 1. Robust Multivariate Mahalanobis Distance (Ledoit-Wolf Shrinkage)
lw = LedoitWolf().fit(X_scaled)
diff = X_scaled - lw.location_
mahal_sq = np.einsum("ij,jk,ik->i", diff, lw.precision_, diff)
data["score_mahal"] = rank_norm(mahal_sq)
thresh_mahal = np.quantile(mahal_sq, 1 - CONTAM)
data["flag_mahal"] = (mahal_sq >= thresh_mahal).astype(int)

# 2. Isolation Forest (Tree-based global outliers)
iso = IsolationForest(n_estimators=250, contamination=CONTAM, random_state=42, n_jobs=-1)
iso_pred = iso.fit_predict(X_scaled)
iso_raw = -iso.decision_function(X_scaled)
data["score_iforest"] = rank_norm(iso_raw)
data["flag_iforest"] = (iso_pred == -1).astype(int)

# 3. Local Outlier Factor (Density-based local outliers)
lof = LocalOutlierFactor(n_neighbors=30, contamination=CONTAM, n_jobs=-1)
lof_pred = lof.fit_predict(X_scaled)
lof_raw = -lof.negative_outlier_factor_
data["score_lof"] = rank_norm(lof_raw)
data["flag_lof"] = (lof_pred == -1).astype(int)

# 4. Neural Autoencoder (MLP Bottleneck Reconstruction Error)
ae = MLPRegressor(
    hidden_layer_sizes=(8, 4, 8),
    activation="relu",
    max_iter=60,
    random_state=42,
    early_stopping=True,
)
ae.fit(X_scaled, X_scaled)
X_recon = ae.predict(X_scaled)
mse = np.mean((X_scaled - X_recon) ** 2, axis=1)
data["score_ae"] = rank_norm(mse)
thresh_ae = np.quantile(mse, 1 - CONTAM)
data["flag_ae"] = (mse >= thresh_ae).astype(int)

# --- Ensemble Consensus & Severity Index ---
data["ensemble_score"] = (
    data["score_mahal"] + data["score_iforest"] + data["score_lof"] + data["score_ae"]
) / 4.0
data["consensus_votes"] = (
    data["flag_mahal"] + data["flag_iforest"] + data["flag_lof"] + data["flag_ae"]
)
data["is_anomaly"] = (data["consensus_votes"] >= 2).astype(int)

print("[2/4] Model Flag Counts:")
for m in ["flag_mahal", "flag_iforest", "flag_lof", "flag_ae", "is_anomaly"]:
    print(f"   {m:15s}: {data[m].sum():,} hrs ({100*data[m].mean():.2f}%)")

# =========================================================
# STAGE 3: INTERVAL EXTRACTION & AUTO-CLASSIFICATION
# =========================================================
anom_idx = data.index[data["is_anomaly"] == 1]
intervals = []
if len(anom_idx) > 0:
    s = p = anom_idx[0]
    for ts in anom_idx[1:]:
        if (ts - p) <= pd.Timedelta(hours=3):
            p = ts
        else:
            if (p - s) >= pd.Timedelta(hours=1):
                intervals.append((s, p))
            s = p = ts
    if (p - s) >= pd.Timedelta(hours=1):
        intervals.append((s, p))

def classify_event(sub):
    max_v = sub["Vsw"].max()
    min_bz = sub["Bz"].min()
    max_b = sub["B"].max()
    max_np = sub["Np"].max()
    max_dv = sub["dV_dt"].max()
    min_tp_r = sub["Tp_ratio"].min()

    if max_b >= 15 and min_bz <= -10 and min_tp_r < 0.6:
        return "Probable ICME"
    elif max_dv >= 70 and max_np >= 15:
        return "Probable IP Shock"
    elif max_v >= 600 and max_np < 10:
        return "Probable HSS"
    elif max_np >= 15 and max_b >= 10:
        return "Probable SIR/CIR"
    return "Mixed / Unclassified"

rows = []
for idx, (s, e) in enumerate(intervals, 1):
    sub = data.loc[s:e]
    win_end = e + pd.Timedelta(hours=6)
    min_dst_lagged = data.loc[s:win_end, "Dst"].min()
    rows.append({
        "event_id": idx,
        "start_time": s,
        "end_time": e,
        "duration_hrs": int((e - s).total_seconds() // 3600) + 1,
        "peak_ensemble": round(sub["ensemble_score"].max(), 3),
        "max_votes": int(sub["consensus_votes"].max()),
        "max_Vsw": round(sub["Vsw"].max(), 1),
        "max_Np": round(sub["Np"].max(), 1),
        "max_B": round(sub["B"].max(), 1),
        "min_Bz": round(sub["Bz"].min(), 1),
        "min_Tp_ratio": round(sub["Tp_ratio"].min(), 2),
        "min_Dst": int(sub["Dst"].min()),
        "min_Dst_plus6h": int(min_dst_lagged),
        "severity": (
            "Intense (Dst<=-100)" if min_dst_lagged <= -100
            else "Moderate (Dst<=-50)" if min_dst_lagged <= -50
            else "Weak/Quiet"
        ),
        "probable_type": classify_event(sub),
    })

catalogue = pd.DataFrame(rows).sort_values("min_Dst_plus6h")
print(f"[3/4] Extracted {len(catalogue)} continuous anomalous intervals.")
print("\nTop 10 Most Geoeffective Storms:")
print(catalogue.head(10)[
    ["start_time", "duration_hrs", "max_votes", "max_B", "min_Bz", "max_Vsw", "min_Dst_plus6h", "probable_type"]
].to_string(index=False))

# =========================================================
# STAGE 4: MODEL AGREEMENT (JACCARD) & DST LAG SWEEP
# =========================================================
models = ["flag_mahal", "flag_iforest", "flag_lof", "flag_ae"]
jaccard = pd.DataFrame(index=models, columns=models, dtype=float)
for m1 in models:
    for m2 in models:
        inter = ((data[m1] == 1) & (data[m2] == 1)).sum()
        union = ((data[m1] == 1) | (data[m2] == 1)).sum()
        jaccard.loc[m1, m2] = round(inter / union, 3) if union else 0.0

lags = list(range(0, 13))
lag_df = pd.DataFrame({
    "lag_hours": lags,
    "Newell_vs_Dst": [data["Newell_proxy"].corr(data["Dst"].shift(-k)) for k in lags],
    "Ensemble_vs_Dst": [data["ensemble_score"].corr(data["Dst"].shift(-k)) for k in lags],
    "Ey_south_vs_Dst": [data["Ey_south"].corr(data["Dst"].shift(-k)) for k in lags],
})

# Save all deliverables
data.to_csv("processed_solar_wind_advanced.csv")
catalogue.to_csv("anomaly_catalogue_advanced.csv", index=False)
jaccard.to_csv("model_jaccard_matrix.csv")
lag_df.to_csv("dst_lag_correlation_advanced.csv", index=False)

# Save Lag Plot
plt.figure(figsize=(8.5, 4.5))
plt.plot(lags, lag_df["Newell_vs_Dst"], marker="o", label="Newell Coupling vs Dst")
plt.plot(lags, lag_df["Ey_south_vs_Dst"], marker="^", label="Southward Ey vs Dst")
plt.plot(lags, lag_df["Ensemble_vs_Dst"], marker="s", label="4-Model Ensemble vs Dst")
plt.axhline(0, color="gray", linestyle="--", lw=0.8)
plt.xlabel("Lag (Hours after Solar Wind Feature Hits)")
plt.ylabel("Pearson Correlation with Dst")
plt.title("Geoeffective Lead-Time Analysis (0–12 hr Lag)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("dst_lag_analysis.png", dpi=200)
print("\n[4/4] Saved CSVs and dst_lag_analysis.png. You're ready for the dashboard & report!")import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2
from sklearn.preprocessing import RobustScaler
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor

# =========================================================
# STAGE 1: LOAD, CLEAN & PHYSICS FEATURE ENGINEERING
# =========================================================
FILE_PATH = "omni2_DGjaKsJgvF.lst.txt"
cols = ["year", "doy", "hour", "B", "Bz", "Tp", "Np", "Vsw", "P_dyn", "Ey", "Dst"]

df = pd.read_csv(FILE_PATH, sep=r"\s+", header=None, names=cols)
df["timestamp"] = (
    pd.to_datetime(df["year"].astype(str), format="%Y")
    + pd.to_timedelta(df["doy"] - 1, unit="D")
    + pd.to_timedelta(df["hour"], unit="h")
)
df = df.set_index("timestamp").drop(columns=["year", "doy", "hour"])

# Replace NASA OMNIWeb sentinel fill values with NaN
df.loc[df["B"] > 900, "B"] = np.nan
df.loc[df["Bz"].abs() > 900, "Bz"] = np.nan
df.loc[df["Tp"] > 9e6, "Tp"] = np.nan
df.loc[df["Np"] > 900, "Np"] = np.nan
df.loc[df["Vsw"] > 9000, "Vsw"] = np.nan
df.loc[df["P_dyn"] > 90, "P_dyn"] = np.nan
df.loc[df["Ey"].abs() > 900, "Ey"] = np.nan
df.loc[df["Dst"].abs() > 9000, "Dst"] = np.nan

# Interpolate short gaps (<= 6 hrs) and drop remaining missing rows
data = df.interpolate(method="time", limit=6).dropna().copy()
print(f"[1/4] Loaded {len(df):,} rows -> Cleaned {len(data):,} rows.")

# --- Heliophysics Derived Features ---
v = data["Vsw"]
# Lopez empirical expected proton temperature (K)
tp_exp = np.where(
    v < 500,
    ((0.031 * v - 5.1) ** 2) * 1e3,
    (0.51 * v - 142.0) * 1e3,
)
data["Tp_expected"] = np.clip(tp_exp, 1e3, None)
data["Tp_ratio"] = np.clip(data["Tp"] / data["Tp_expected"], 0, 20)

# Southward IMF Electric Field & Newell Coupling Proxy (southward-only)
data["Ey_south"] = np.clip(data["Ey"], 0, None)
bz_south = np.clip(-data["Bz"], 0, None)
data["Newell_proxy"] = (v ** (4 / 3)) * (bz_south ** (2 / 3))

# Shock / Sheath Gradients (1-hr jump) & 6-hr rolling volatility
data["dV_dt"] = data["Vsw"].diff().fillna(0)
data["dB_dt"] = data["B"].diff().fillna(0)
data["B_vol6h"] = data["B"].rolling(6, min_periods=1).std().fillna(0)

# =========================================================
# STAGE 2: 4-MODEL ADVANCED ANOMALY ENSEMBLE
# =========================================================
feature_cols = ["Vsw", "Np", "Tp", "B", "Bz", "P_dyn", "Ey_south", "Newell_proxy", "dV_dt", "dB_dt", "B_vol6h"]
X = data[feature_cols].values
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

def rank_norm(arr):
    """Normalize any continuous score to [0, 1] via percentile rank."""
    return pd.Series(arr).rank(pct=True).values

CONTAM = 0.04  # top 4% anomalous per model

# 1. Robust Multivariate Mahalanobis Distance (Ledoit-Wolf Shrinkage)
lw = LedoitWolf().fit(X_scaled)
diff = X_scaled - lw.location_
mahal_sq = np.einsum("ij,jk,ik->i", diff, lw.precision_, diff)
data["score_mahal"] = rank_norm(mahal_sq)
thresh_mahal = np.quantile(mahal_sq, 1 - CONTAM)
data["flag_mahal"] = (mahal_sq >= thresh_mahal).astype(int)

# 2. Isolation Forest (Tree-based global outliers)
iso = IsolationForest(n_estimators=250, contamination=CONTAM, random_state=42, n_jobs=-1)
iso_pred = iso.fit_predict(X_scaled)
iso_raw = -iso.decision_function(X_scaled)
data["score_iforest"] = rank_norm(iso_raw)
data["flag_iforest"] = (iso_pred == -1).astype(int)

# 3. Local Outlier Factor (Density-based local outliers)
lof = LocalOutlierFactor(n_neighbors=30, contamination=CONTAM, n_jobs=-1)
lof_pred = lof.fit_predict(X_scaled)
lof_raw = -lof.negative_outlier_factor_
data["score_lof"] = rank_norm(lof_raw)
data["flag_lof"] = (lof_pred == -1).astype(int)

# 4. Neural Autoencoder (MLP Bottleneck Reconstruction Error)
ae = MLPRegressor(
    hidden_layer_sizes=(8, 4, 8),
    activation="relu",
    max_iter=60,
    random_state=42,
    early_stopping=True,
)
ae.fit(X_scaled, X_scaled)
X_recon = ae.predict(X_scaled)
mse = np.mean((X_scaled - X_recon) ** 2, axis=1)
data["score_ae"] = rank_norm(mse)
thresh_ae = np.quantile(mse, 1 - CONTAM)
data["flag_ae"] = (mse >= thresh_ae).astype(int)

# --- Ensemble Consensus & Severity Index ---
data["ensemble_score"] = (
    data["score_mahal"] + data["score_iforest"] + data["score_lof"] + data["score_ae"]
) / 4.0
data["consensus_votes"] = (
    data["flag_mahal"] + data["flag_iforest"] + data["flag_lof"] + data["flag_ae"]
)
data["is_anomaly"] = (data["consensus_votes"] >= 2).astype(int)

print("[2/4] Model Flag Counts:")
for m in ["flag_mahal", "flag_iforest", "flag_lof", "flag_ae", "is_anomaly"]:
    print(f"   {m:15s}: {data[m].sum():,} hrs ({100*data[m].mean():.2f}%)")

# =========================================================
# STAGE 3: INTERVAL EXTRACTION & AUTO-CLASSIFICATION
# =========================================================
anom_idx = data.index[data["is_anomaly"] == 1]
intervals = []
if len(anom_idx) > 0:
    s = p = anom_idx[0]
    for ts in anom_idx[1:]:
        if (ts - p) <= pd.Timedelta(hours=3):
            p = ts
        else:
            if (p - s) >= pd.Timedelta(hours=1):
                intervals.append((s, p))
            s = p = ts
    if (p - s) >= pd.Timedelta(hours=1):
        intervals.append((s, p))

def classify_event(sub):
    max_v = sub["Vsw"].max()
    min_bz = sub["Bz"].min()
    max_b = sub["B"].max()
    max_np = sub["Np"].max()
    max_dv = sub["dV_dt"].max()
    min_tp_r = sub["Tp_ratio"].min()

    if max_b >= 15 and min_bz <= -10 and min_tp_r < 0.6:
        return "Probable ICME"
    elif max_dv >= 70 and max_np >= 15:
        return "Probable IP Shock"
    elif max_v >= 600 and max_np < 10:
        return "Probable HSS"
    elif max_np >= 15 and max_b >= 10:
        return "Probable SIR/CIR"
    return "Mixed / Unclassified"

rows = []
for idx, (s, e) in enumerate(intervals, 1):
    sub = data.loc[s:e]
    win_end = e + pd.Timedelta(hours=6)
    min_dst_lagged = data.loc[s:win_end, "Dst"].min()
    rows.append({
        "event_id": idx,
        "start_time": s,
        "end_time": e,
        "duration_hrs": int((e - s).total_seconds() // 3600) + 1,
        "peak_ensemble": round(sub["ensemble_score"].max(), 3),
        "max_votes": int(sub["consensus_votes"].max()),
        "max_Vsw": round(sub["Vsw"].max(), 1),
        "max_Np": round(sub["Np"].max(), 1),
        "max_B": round(sub["B"].max(), 1),
        "min_Bz": round(sub["Bz"].min(), 1),
        "min_Tp_ratio": round(sub["Tp_ratio"].min(), 2),
        "min_Dst": int(sub["Dst"].min()),
        "min_Dst_plus6h": int(min_dst_lagged),
        "severity": (
            "Intense (Dst<=-100)" if min_dst_lagged <= -100
            else "Moderate (Dst<=-50)" if min_dst_lagged <= -50
            else "Weak/Quiet"
        ),
        "probable_type": classify_event(sub),
    })

catalogue = pd.DataFrame(rows).sort_values("min_Dst_plus6h")
print(f"[3/4] Extracted {len(catalogue)} continuous anomalous intervals.")
print("\nTop 10 Most Geoeffective Storms:")
print(catalogue.head(10)[
    ["start_time", "duration_hrs", "max_votes", "max_B", "min_Bz", "max_Vsw", "min_Dst_plus6h", "probable_type"]
].to_string(index=False))

# =========================================================
# STAGE 4: MODEL AGREEMENT (JACCARD) & DST LAG SWEEP
# =========================================================
models = ["flag_mahal", "flag_iforest", "flag_lof", "flag_ae"]
jaccard = pd.DataFrame(index=models, columns=models, dtype=float)
for m1 in models:
    for m2 in models:
        inter = ((data[m1] == 1) & (data[m2] == 1)).sum()
        union = ((data[m1] == 1) | (data[m2] == 1)).sum()
        jaccard.loc[m1, m2] = round(inter / union, 3) if union else 0.0

lags = list(range(0, 13))
lag_df = pd.DataFrame({
    "lag_hours": lags,
    "Newell_vs_Dst": [data["Newell_proxy"].corr(data["Dst"].shift(-k)) for k in lags],
    "Ensemble_vs_Dst": [data["ensemble_score"].corr(data["Dst"].shift(-k)) for k in lags],
    "Ey_south_vs_Dst": [data["Ey_south"].corr(data["Dst"].shift(-k)) for k in lags],
})

# Save all deliverables
data.to_csv("processed_solar_wind_advanced.csv")
catalogue.to_csv("anomaly_catalogue_advanced.csv", index=False)
jaccard.to_csv("model_jaccard_matrix.csv")
lag_df.to_csv("dst_lag_correlation_advanced.csv", index=False)

# Save Lag Plot
plt.figure(figsize=(8.5, 4.5))
plt.plot(lags, lag_df["Newell_vs_Dst"], marker="o", label="Newell Coupling vs Dst")
plt.plot(lags, lag_df["Ey_south_vs_Dst"], marker="^", label="Southward Ey vs Dst")
plt.plot(lags, lag_df["Ensemble_vs_Dst"], marker="s", label="4-Model Ensemble vs Dst")
plt.axhline(0, color="gray", linestyle="--", lw=0.8)
plt.xlabel("Lag (Hours after Solar Wind Feature Hits)")
plt.ylabel("Pearson Correlation with Dst")
plt.title("Geoeffective Lead-Time Analysis (0–12 hr Lag)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("dst_lag_analysis.png", dpi=200)
print("\n[4/4] Saved CSVs and dst_lag_analysis.png. You're ready for the dashboard & report!")
