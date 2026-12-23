# Monthly Streamflow Forecasting at Dongola (Lake Nasser / High Aswan Dam)

**Course:** PhD 822 Hydroinformatics — Alexandria University (Fall 2026)  
**Instructor:** Prof. Dr. Hisham Eldardiry  
**Author:** Eng. Eman M. Abu-zeid  

This project develops and benchmarks **10 models** — 5 Classical Machine Learning models, 4 PyTorch Deep Learning architectures, and 1 seasonal baseline — to forecast **monthly Nile River discharge into Lake Nasser / High Aswan Dam (HAD)** at **Dongola (GRDC Station `1662100`)** over **1940–1984**.

---

## 1. Study Area & Data Sources

| Dataset | Role | Location | Period | License & Access |
|---|---|---|---|---|
| **GRDC Station `1662100`** (Dongola, Nile River, SD) | Target (`Q`, m³/s, monthly) | `19.18°N, 30.48°E` (212 m ASL) | 1912–1984 (0 missing) | Research use only — **not redistributed** here. Request directly from the [GRDC Data Portal](https://portal.grdc.bafg.de/). |
| **Open-Meteo ERA5 — Ethiopian Highlands (Blue Nile)** | Meteorological predictors | `11.60°N, 37.30°E` | 1940–1984 (daily → monthly) | CC BY 4.0 — included in `data/` |
| **Open-Meteo ERA5 — Upper Atbara / Tekeze** | Meteorological predictors | `13.80°N, 37.50°E` | 1940–1984 (daily → monthly) | CC BY 4.0 — included in `data/` |

### Reproducible Open-Meteo ERA5 API Calls (no API key required)
- **Ethiopian Highlands (Blue Nile):**  
  `https://archive-api.open-meteo.com/v1/archive?latitude=11.60&longitude=37.30&start_date=1940-01-01&end_date=1984-12-31&daily=precipitation_sum,temperature_2m_mean,et0_fao_evapotranspiration&timezone=UTC&format=csv`
- **Upper Atbara / Tekeze:**  
  `https://archive-api.open-meteo.com/v1/archive?latitude=13.80&longitude=37.50&start_date=1940-01-01&end_date=1984-12-31&daily=precipitation_sum,temperature_2m_mean,et0_fao_evapotranspiration&timezone=UTC&format=csv`

> **Note:** Raw GRDC files (`1662100_Q_Month.txt` and `data_local_only/*.csv`) are excluded via `.gitignore` to comply with GRDC/WMO redistribution restrictions.

---

## 2. Modeling Setup & Features

- **Merged Record:** 540 monthly steps (`1940-01-01` to `1984-12-01`), 0 missing values.
- **Leak-Free Features (15 total, `n = 537` rows after lags):**  
  `Q_lag1..3`, `eth_precip_lag0..2`, `atb_precip_lag0..2`, `eth_et0_lag1`, `atb_et0_lag1`, `eth_temp_lag1`, `atb_temp_lag1`, `month_sin`, `month_cos`.
- **Chronological Split:**  
  - Training: `1940-04-01` to `1974-12-01` (`n = 417` months)  
  - Testing: `1975-01-01` to `1984-12-01` (`n = 120` months)
- **Preprocessing:** `StandardScaler` fit on training data only; predictions clipped at `0.0 m³/s`.

---

## 3. Model Comparison (Test Period: 1975–1984, `n = 120`)

Ranked by **Kling–Gupta Efficiency (KGE)**. Full 8-metric outputs for all 10 models are saved in `outputs/all_10_models_comparison.csv`.

| Rank | Model | Family | Test KGE | Key Notes |
|---:|---|---|---:|---|
| 1 | **SVR (RBF)** | Classical ML | **0.865** | Best overall KGE |
| 2 | **ANN (MLP)** | Deep Learning | **0.827** | Best DL KGE (`r=0.927`, `α=1.073`, `β=1.138`, `R²/NSE=0.816`, `RMSE=857.7 m³/s`, `MAE=513.2 m³/s`) |
| 3 | **KNN (k=7)** | Classical ML | **0.813** | Strong non-parametric baseline |
| 4 | **Gradient Boosting** | Classical ML | **0.793** | Tree ensemble |
| 5 | **Random Forest** | Classical ML | **0.767** | Bagged tree ensemble |
| 6 | **GNN (3-node GCN)** | Deep Learning | **0.764** | Best DL `R²/NSE=0.818` & lowest DL `RMSE=853.1 m³/s` (`r=0.928`, `α=0.891`, `β=1.197`, `MAE=632.4 m³/s`) |
| 7 | **Ridge Regression** | Classical ML | **0.740** | Regularized linear model |
| 8 | **LSTM** | Deep Learning | **0.727** | Strong correlation (`r=0.931`, `α=1.186`, `β=1.188`, `R²/NSE=0.764`, `RMSE=971.8 m³/s`, `MAE=574.5 m³/s`) |
| 9 | **Transformer** | Deep Learning | **0.660** | Small-sample overfitting (`r=0.918`, `α=1.229`, `β=1.238`, `R²/NSE=0.683`, `RMSE=1125.8 m³/s`, `MAE=648.8 m³/s`) |
| 10 | **Monthly Climatology** | Baseline | **0.650** | Train-only seasonal mean |

### Key Scientific Takeaways
- Every ML and DL model outperforms the train-only Monthly Climatology baseline (`KGE = 0.650`).
- With a small monthly sample (`n = 417`), **increasing neural network complexity** increases overfitting and non-stationarity bias (`β`: `1.138 → 1.188 → 1.238`), lowering KGE (`ANN 0.827 → LSTM 0.727 → Transformer 0.660`), even though hydrograph timing remains strong (`r = 0.918–0.931`).
- Encoding the **river network topology** (`ETH → Dongola ← ATB`) in a 3-node GCN achieved the best DL `R²/NSE` (`0.818`) and lowest DL `RMSE` (`853.1 m³/s`), with mild smoothing (`α = 0.891`) during low flows due to equal `1/3` row-normalized message averaging.
- All models underpredict the extreme **1975 flood peak (~11,400 m³/s)**, while tracking the **1982–1984 drought** decline far better than the flat seasonal baseline.

---

## 4. Figures

### KGE Ranking — All 10 Models
[figures/kge_ranking_all_10_models.png]

### Observed vs. Top ML & DL Models (1975–1984)
[figures/ml_vs_dl_test_period.png]

---

## 5. Repository Structure

```text
ml-streamflow/
├── dongola_streamflow_ml_dl.ipynb   # Full reproducible Colab notebook (ML + DL)
├── data/                            # Open-Meteo ERA5 CSVs (CC BY 4.0)
├── outputs/                         # Comparison metric tables (CSV)
├── figures/                         # Generated plots (PNG)
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Excludes restricted GRDC files & secrets
├── LICENSE                          # MIT License
└── README.md                        # Project documentation
