# Adaptive Univariate Forecasting Under Structural Breaks

**STAT 568 / AdımODTÜ Research Project**  
**Author:** İdil Bükre Tuzkaya  
**Supervisor:** Prof. Dr. Ayşen Akkaya  
**Institution:** Department of Statistics, Middle East Technical University (METU)

---

## Overview

Structural breaks make historical observations misleading, yet discarding old data increases estimation variance. This project evaluates how much estimation history univariate forecasting models should retain after a structural break across forecast horizons $h \in \{1, 4, 8\}$:

- **Models:** ARIMA, ETS, Theta (simulation & real data), plus Prophet, equal-weight Combination, and Naive Random Walk benchmark (real data).
- **Estimation Windows:** Never-updated full sample, recursive (expanding), and rolling windows of 26, 52, and 104 observations.
- **Diagnostics:** Bai–Perron & CUSUM structural break tests; ADF, PP, KPSS, and Zivot–Andrews unit-root tests; rolling-origin RMSE/MAE and Diebold–Mariano tests against the naive benchmark.

### Key Findings
1. **Always update the model after a break:** A frozen full-sample model is up to 3× worse at $h = 1$ in simulation and drifts away on real data.
2. **Recursive by default:** Across the 108-cell AR(1) Monte Carlo grid (mean, variance, trend, and persistence breaks), recursive is best or within 1% of the best rolling window in 94/108 cells. Rolling 52 helps only at longer horizons ($h = 8$) after steep trend shifts (slope change $\ge 0.1$). Rolling 26 is too noisy.
3. **Empirical reality check:** On US weekly COVID-19 cases (Mar 2020 – May 2023, $n = 167$) and WTI crude oil weekly spot prices (2018 – 2024, $n = 365$), no model × window significantly beats the naive random walk (Diebold–Mariano $p = 0.16$–$0.96$).

---

## Repository Structure

```text
.
├── data_sim/                     # AR(1) Monte Carlo simulation code & outputs (ARIMA, ETS, Theta)
├── real_data/                    # COVID-19 break detection & stationarity diagnostics (.Rmd, .typ, .pdf)
├── real_data_covid_forecast/     # COVID-19 multi-horizon rolling-origin forecasting pipeline & outputs
├── real_data_wti_oil/            # WTI crude oil breaks, stationarity & forecasting pipeline & outputs
├── real_data_wti_regime_combo/   # WTI regime-specific fitting & forecast combination pipeline
├── figures/                      # Publication figures, forecast overlays & poster real-data panels
├── poster/                       # Final A0 METU / AdımODTÜ poster (.typ, .pdf, PNG), scripts & sim figures
├── stat568_figures.R             # Generates unified real-data figures
├── stat568_overlays.R            # Generates multi-model / multi-window forecast overlay figures
├── chapter5_real_data_report.pdf # Merged real-data chapter (Typst source + PDF)
└── stat568_finalreport.pdf       # Course final report (plus interim report & proposal)
```

---

## Reproducing the Poster

From the repository root, compile the A0 portrait poster with [Typst](https://typst.app/):

```bash
typst compile --root . poster/stat568_adimodtu_poster_final.typ poster/stat568_adimodtu_poster_final.pdf
```

## Data Sources
- **US COVID-19 weekly cases:** Our World in Data (`real_data/data/covid.csv`)
- **WTI crude oil weekly spot price:** FRED, series `WCOILWTICO` (`real_data_wti_oil/data/wti_weekly_fred.csv`)
