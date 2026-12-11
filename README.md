# Adaptive Univariate Forecasting Under Structural Breaks

**STAT 568 / AdımODTÜ Research Project**  
**Author:** İdil Bükre Tuzkaya  
**Supervisor:** Prof. Dr. Ayşen Akkaya  
**Institution:** Department of Statistics, Middle East Technical University (METU)

> **Looking for the full story of what we tried, what worked, what didn't, and what comes next?**  
> See **[`RESEARCH_LOG.md`](RESEARCH_LOG.md)** for a complete breakdown of every modeling path explored and the concrete roadmap forward.  
> **Submitted A0 Poster:** [`poster/stat568_adimodtu_poster_final.pdf`](poster/stat568_adimodtu_poster_final.pdf) (high-res preview: [`poster/stat568_adimodtu_poster_final_hires.png`](poster/stat568_adimodtu_poster_final_hires.png))

---

## Overview

Structural breaks make pre-break observations misleading, yet discarding historical data increases estimation variance. This project evaluates how much estimation history univariate forecasting models should retain after a structural break across forecast horizons $h \in \{1, 4, 8\}$:

- **Models:** ARIMA, ETS, and Theta (Monte Carlo simulation & empirical study), plus Prophet, equal-weight Combination, and a Naive Random Walk benchmark (empirical study).
- **Estimation Windows:** Never-updated full sample (`full`), recursive/expanding (`recursive`), and rolling windows of `26`, `52`, and `104` observations; plus regime-partitioned and post-break weighted strategies (`Current_Regime`, `PostBreak_AveW`, `Regime_Equal`, `Regime_Recency`, `Regime_InvVar`) on stationary WTI log returns.
- **Diagnostics & Evaluation:** Bai–Perron and CUSUM break tests; ADF, PP, KPSS, and Zivot–Andrews unit-root tests; rolling-origin RMSE/MAE on both transformed and original scales; Diebold–Mariano (DM) tests against the naive random walk and recursive baseline.

---

## Key Results Summary

### 1. Monte Carlo Simulation (`data_sim/`, `poster/sim/`)
AR(1) DGP ($n = 200$, break at $t = 100$, training $1\text{–}140$, 500 replications per setting; 3 models × 4 break types [mean, variance, trend, persistence] × 3 sizes × 3 horizons = 108 core cells, plus timing and trend-slope sweep grids):

- **Always update the model:** The frozen `full` sample never beats `recursive` at $h = 1$ (0/69 settings across the main + sweep grids; up to 3× higher RMSE).
- **Recursive is the safe default:** Best or within 1% of the best rolling window in **94 / 108** core cells.
- **Rolling 52 pays off narrowly:** Only at long horizons ($h = 8$) after a steep trend-slope break (slope change $\ge 0.1$), where it improves RMSE by up to ~15% across ARIMA, ETS, and Theta.
- **Avoid very short windows:** `rolling_26` is the worst updated window in **201 / 207** scenarios due to high estimation variance.

### 2. Real-Data Empirical Benchmarks (`real_data*`)

| Series (Scale) | $h$ | Best Model × Strategy | Best RMSE | Naive RW RMSE | Gap vs. Naive | DM $p$ vs. Naive |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **US COVID-19** (Box–Cox, $\lambda = 0.198$) | 1 | ETS · `rolling_26` | 1.940 | 2.123 | −8.6% | 0.160 |
| **US COVID-19** (Box–Cox, $\lambda = 0.198$) | 4 | Combo · `rolling_52` | 4.749 | 5.319 | −10.7% | 0.545 |
| **US COVID-19** (Box–Cox, $\lambda = 0.198$) | 8 | Combo · `rolling_52` | 6.550 | 8.555 | −23.4% | 0.205 |
| **WTI Crude Oil** (log price) | 1 | ETS · `rolling_52` | 0.0414 | 0.0415 | −0.2% | 0.750 |
| **WTI Crude Oil** (log price) | 4 | ETS · `rolling_52` | 0.0782 | 0.0784 | −0.3% | 0.512 |
| **WTI Crude Oil** (log price) | 8 | ETS · `rolling_52` | 0.1095 | 0.1104 | −0.7% | 0.309 |
| **WTI Regime-Combo** (log returns → log price) | 1 | Theta · `Regime_InvVar` | 0.0416 | 0.0415 | +0.2% | 0.735 |
| **WTI Regime-Combo** (log returns → log price) | 4 | Theta · `Regime_InvVar` | 0.0785 | 0.0784 | +0.1% | 0.963 |
| **WTI Regime-Combo** (log returns → log price) | 8 | Theta · `Regime_InvVar` | 0.1099 | 0.1104 | −0.4% | 0.855 |

- **Headline empirical finding:** Across both real datasets, all three horizons, and both level and regime-combination pipelines, **no model × window significantly beats the naive random walk** (all DM $p \in [0.16, 0.96]$).
- **Data hygiene mattered more than window tuning:** Truncating 33 artificial zero-reporting weeks from the COVID-19 tail ($n = 200 \to 167$) and moving WTI Prophet from log levels to stationary log returns produced far larger gains than changing rolling window length.

---

## Repository Structure

```text
.
├── README.md                     # Project overview, key results, and reproduction guide
├── RESEARCH_LOG.md               # Chronological log of every path explored, why it worked/didn't, and next steps
├── data_sim/                     # AR(1) Monte Carlo simulations (ARIMA, ETS, Theta × 4 breaks × size & timing)
├── real_data/                    # COVID-19 break detection & stationarity diagnostics (.Rmd, .typ, .pdf)
├── real_data_covid_forecast/     # COVID-19 multi-horizon rolling-origin forecasting pipeline & outputs
├── real_data_wti_oil/            # WTI crude oil breaks, stationarity & log-level forecasting pipeline
├── real_data_wti_regime_combo/   # WTI stationary log-return regime-fitting & combination pipeline
├── figures/                      # Unified real-data figures, 25-model overlays & poster panels
├── poster/                       # Submitted A0 METU/AdımODTÜ poster (.typ, .pdf, PNG), logos & sim figure scripts
├── stat568_figures.R             # Generates unified figures (figures/fig1..fig6)
├── stat568_overlays.R            # Generates multi-model / multi-window overlays (figures/overlays/)
├── chapter5_real_data_report.pdf # Merged Chapter 5 empirical report (Typst source + PDF)
├── stat568_finalreport.pdf       # Course final report (June draft; Chapter 5 integration pending)
├── stat568_interim_report.pdf    # Course interim report
└── time_Series_Adımodtü_proposal.pdf # Original AdımODTÜ project proposal
```

*(Note: Legacy root scripts from the initial October commit—such as `arima_meanshift_breaksize.R` and `arima_varshift_breaktime.R`—are preserved for commit-history continuity; the complete organized simulation suite lives under `data_sim/` and `poster/sim/`.)*

---

## Reproducing Figures & Poster

1. **Real-data summary figures & overlays** (from the repository root in R):
   ```r
   source("stat568_figures.R")
   source("stat568_overlays.R")
   ```
2. **Simulation summary & poster figures:**
   Run scripts in `poster/sim/` (`00_collect_sim.R`, `01_trend_slope_sweep.R`, `02_sim_figures.R`, `03_fill_missing_cell.R`) and `poster/make_poster_minimal_figs.R` / `poster/make_poster_realdata_figs.R`.
3. **Compile the A0 poster** using [Typst](https://typst.app/):
   ```bash
   typst compile --root . poster/stat568_adimodtu_poster_final.typ poster/stat568_adimodtu_poster_final.pdf
   ```
4. **Re-run real-data pipelines:**
   Knit the `.Rmd` notebooks inside `real_data/`, `real_data_covid_forecast/`, `real_data_wti_oil/`, and `real_data_wti_regime_combo/` (requires `forecast`, `strucchange`, `tseries`, `urca`, `prophet`, `ggplot2`, `dplyr`, `tidyr`, `scales`).

---

## Data Sources
- **US COVID-19 weekly cases:** Our World in Data (`real_data/data/covid.csv`; weekly Monday-start aggregation, Mar 2020 – May 2023, $n = 167$ full active weeks).
- **WTI crude oil weekly spot price:** FRED series `WCOILWTICO` (`real_data_wti_oil/data/wti_weekly_fred.csv`; weekly averages of daily prices, Jan 2018 – Dec 2024, $n = 365$).
