# Detection of Unusual Variations in Solar Wind Conditions Using Statistical and Machine Learning Techniques

**Helios IITR — Science Vertical (Club Open Project)**

**Author:** Chaitanya Andhare (`24115048`, `EE2`)

**Live Interactive App:** [solar-wind-anomaly.streamlit.app](https://solar-wind-anomaly.streamlit.app)

---

## Overview

This repository presents an automated, physics-informed statistical and unsupervised machine learning framework to detect unusual solar wind variations and evaluate their geomagnetic storm impact on Earth. Using hourly spacecraft observations from **NASA OMNIWeb Plus (Low-Resolution OMNI 2)** and geomagnetic **Dst** records from **WDC Kyoto** across **January 1, 2023 – October 31, 2026** (peak Solar Cycle 25), the pipeline processes **33,204 cleaned hourly records** and compares four distinct anomaly detectors on an equal contamination footing ($\nu = 4.0\%$, or 1,329 flagged hours per detector).

Fusing rank-normalized model scores with majority consensus voting ($\ge 2$ of 4 detectors) flags **1,356 anomalous hours (4.08%)** grouped into **166 continuous anomalous intervals**, capturing major Solar Cycle 25 disturbances including the **May 10–13, 2024 G5 superstorm** ($\min \text{Dst} = -406\text{ nT}$) and the **October 10–11, 2024 severe storm** ($\min \text{Dst} = -333\text{ nT}$) with unanimous $4/4$ consensus. A $0\text{–}12\text{ hour}$ cross-correlation lag analysis further shows that southward electric field ($E_{y,\text{south}}$, $r \approx -0.61$) and Newell coupling ($r \approx -0.60$) peak in negative correlation with $\text{Dst}$ around a **$+2\text{ hour}$ lag**.

---

## Submission Package (Within 10-File Limit)

1. `Solar_Wind_Anomaly_Report.pdf` — Final compiled LaTeX report (`XeLaTeX`) covering data cleaning, EDA, physics-informed feature engineering, 4-model ensemble methodology, results, storm case studies, lead-time analysis, and conclusions.


2. `README.md` — Project overview, architecture, methodology summary, deliverables guide, and local/cloud usage instructions.
3. `pipeline_advanced.py` — End-to-end Python pipeline for OMNIWeb/Dst quality control, heliophysics feature engineering, 4-model training/scoring, consensus interval extraction, physical rule classification, and lag correlation analysis.


4. `app.py` — Interactive Streamlit and Plotly web dashboard (`solar-wind-anomaly.streamlit.app`) across five tabs (*Time-Series Telemetry*, *Event Diagnostics*, *Model Evaluation & Lead-Time*, *Anomalous Interval Catalogue*, and *EDA & Appendix*).


5. `processed_solar_wind_advanced.csv` — Cleaned and feature-engineered hourly dataset (33,204 observations from Jan 2023 – Oct 2026).


6. `anomaly_catalogue_advanced.csv` — Catalogue of all 166 continuous anomalous intervals with duration, consensus votes, peak/minimum physical parameters, $\text{Dst}_{+6\text{h}}$ minima, and physical classifications.


7. `model_jaccard_matrix.csv` — Pairwise Jaccard similarity matrix comparing Mahalanobis Distance, Isolation Forest, LOF, and MLP Autoencoder.


8. `dst_lag_correlation_advanced.csv` — Lagged Pearson correlation results across $\tau \in \{0, 1, \dots, 12\}\text{ hours}$ against $\text{Dst}(t + \tau)$.


9. `requirements.txt` — Python dependencies required to run the pipeline and Streamlit dashboard locally.

*(9 core files total—leaving room within the 10-file submission cap without needing extra loose files.)*

---

## Data & Physics-Informed Feature Engineering

* **Sources:** Hourly NASA/GSFC SPDF OMNIWeb Plus (OMNI 2) solar wind parameters shifted to Earth's bow shock nose plus WDC Kyoto hourly equatorial $\text{Dst}$ (`Jan 1, 2023 – Oct 31, 2026`).


* **Quality Control:** Sentinel fill values (`999.9`, `9999.0`, `9999999.0`, `99.99`) replaced with `NaN`, followed by time-based linear interpolation across gaps $\le 6\text{ hours}$ and removal of longer gaps (`33,600` raw rows $\rightarrow$ `33,204` clean hours, `98.8%` retention).


* **Engineered Heliophysics Features:**
* Dynamic flow pressure $P_{\text{dyn}}$


* Southward convective electric field $E_{y,\text{south}} = \max(E_y, 0)$


* Lopez (1987) expected proton temperature $T_{p,\text{exp}}$ and temperature ratio $R_T = T_p / T_{p,\text{exp}}$ (low $R_T$ flags cool magnetic clouds inside ICMEs)


* Newell et al. (2007) magnetospheric coupling proxy $\propto V_{sw}^{4/3} \vert{}B_{z,\text{south}}\vert{}^{2/3}$


* Short-term shock/sheath indicators ($\Delta V_{sw}$, $\Delta B$, and 6-hour rolling $\text{std}(B)$)




* **Scaling:** Standardized via `RobustScaler` (median and IQR) to prevent heavy storm tails from distorting variance.



---

## Four-Model Unsupervised Ensemble & Classification

Each detector is evaluated at a **4.0% contamination rate** (`1,329` hours per model), rank-normalized to $[0, 1]$, and fused via majority vote ($\ge 2/4$ models), yielding `1,356` consensus hours (`4.08%`) merged across gaps $\le 3\text{ hours}$ into `166` continuous intervals:

| Detector | Paradigm | Key Highlights |
| --- | --- | --- |
| **Mahalanobis Distance** | Statistical (`Ledoit–Wolf` shrinkage) | Covariance-regularized global multivariate distance; high agreement with Isolation Forest (`0.527`) and MLP Autoencoder (`0.456`). |
| **Isolation Forest** | Tree-based ML (`250` trees) | Isolates sparse extreme observations via random splits; strong global storm concordance. |
| **Local Outlier Factor (LOF)** | Density-based ML (`k = 30`) | Captures localized density deviations missed by global extremes (Jaccard `0.231–0.309` with other models). |
| **MLP Autoencoder** | Reconstruction deep learning | Bottleneck network (`11-8-4-8-11`) flagging physical coupling violations via elevated reconstruction MSE. |

Detected intervals are tagged against physical criteria for **Probable ICME**, **Probable IP Shock**, **Probable HSS**, and **Probable SIR/CIR**, and cross-checked against NOAA SWPC archives and the Richardson & Cane ICME Catalogue.

---

## Key Results

* **Top Geoeffective Storms:**
* **May 10–13, 2024 (G5 Superstorm):** $4/4$ consensus, $63\text{ hrs}$, peak $B = 68.9\text{ nT}$, peak $V_{sw} = 1006.0\text{ km/s}$, $\min B_z = -35.3\text{ nT}$, $\min R_T = 0.04$, $\min \text{Dst}_{+6\text{h}} = -406\text{ nT}$ (*Probable ICME*).


* **October 10–11, 2024:** $4/4$ consensus, $25\text{ hrs}$, $\min B_z = -42.2\text{ nT}$, peak $V_{sw} = 753.0\text{ km/s}$, $\min \text{Dst}_{+6\text{h}} = -333\text{ nT}$ (*Probable ICME*).


* **January 19–21, 2026:** $4/4$ consensus, $40\text{ hrs}$, highest speed in dataset ($V_{sw} = 1121.0\text{ km/s}$), $\min \text{Dst}_{+6\text{h}} = -236\text{ nT}$ (*Probable ICME*).


* **November 5–6, 2023:** $4/4$ consensus, $19\text{ hrs}$, elevated $R_T = 0.77$ with density compression accurately classified as *Probable IP Shock* ($\min \text{Dst}_{+6\text{h}} = -163\text{ nT}$).




* **Geoeffective Lead Time:** Cross-correlation across $0\text{–}12\text{ hours}$ shows $E_{y,\text{south}}$ ($r \approx -0.61$) and Newell coupling ($r \approx -0.60$) reach peak negative correlation with $\text{Dst}$ at a **$+2\text{ hour}$ lag**, while the 4-model ensemble sustains correlation over a broader $+6\text{ to }+7\text{ hour}$ window.



---

## Running Locally & Live App

* **Live Dashboard:** [solar-wind-anomaly.streamlit.app](https://solar-wind-anomaly.streamlit.app)


* **Run Pipeline & Dashboard Locally:**
```bash
pip install -r requirements.txt
python pipeline_advanced.py
streamlit run app.py

```



---

## References & Data Sources

* NASA/GSFC Space Physics Data Facility — [OMNIWeb Plus (Low-Resolution OMNI 2)](https://omniweb.gsfc.nasa.gov/form/dx1.html)


* World Data Center for Geomagnetism, Kyoto — [Dst Index](https://wdc.kugi.kyoto-u.ac.jp/)


* Richardson, I. G., & Cane, H. V. — Near-Earth Interplanetary Coronal Mass Ejections Catalogue


* NOAA Space Weather Prediction Center (SWPC) — Geomagnetic Storm Archives


* Lopez, R. E. (1987), *J. Geophys. Res.*, 92(A10), 11189–11194


* Newell, P. T., Sotirelis, T., Liou, K., Meng, C.-I., & Rich, F. J. (2007), *J. Geophys. Res.*, 112(A1), A01206

* Zenodo DOI: 10.5281/zenodo.25392935 (for linking purposes only, original work )
