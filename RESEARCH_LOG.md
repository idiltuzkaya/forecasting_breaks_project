# Research Log: Paths Explored, Lessons Learned & Next Steps

This document records the full progression of the **STAT 568 / AdımODTÜ** project (*Adaptive Univariate Forecasting Under Structural Breaks*), detailing **every methodological path we tried**, **why each approach worked or failed**, and **what to build next**.

---

## 1. Where We Stand Today

| Phase | Folder / Artifact | Status |
| :--- | :--- | :--- |
| **1. Proposal & Literature Review** | `time_Series_Adımodtü_proposal.pdf`, `stat568_interim_report.pdf` | Completed |
| **2. AR(1) Monte Carlo Simulation** | `data_sim/`, `poster/sim/` | Completed (108 core cells + timing & trend-slope sweeps) |
| **3. COVID-19 Breaks & Stationarity** | `real_data/` | Completed (zero-tail artifact identified & fixed) |
| **4. COVID-19 Multi-Horizon Forecasting** | `real_data_covid_forecast/` | Completed (5 models × 5 windows + Naive × $h = 1, 4, 8$) |
| **5. WTI Oil Stationarity & Forecasting** | `real_data_wti_oil/` | Completed (5 models × 5 windows + Naive × $h = 1, 4, 8$) |
| **6. WTI Fit-Inside-Regimes & Combination** | `real_data_wti_regime_combo/` | Completed (7 strategies × 5 models on stationary log returns) |
| **7. Unified Figures, Chapter 5 & A0 Poster** | `figures/`, `chapter5_real_data_report.pdf`, `poster/stat568_adimodtu_poster_final.pdf` | Completed & Poster Submitted |
| **8. Final Thesis Integration & 3rd Series (GDP)** | `stat568_finalreport.pdf` (June draft) | **Next priority** (see Section 3) |

---

## 2. Every Path We Explored — What Worked & What Didn't

### Path 1: Controlled AR(1) Monte Carlo Simulation (`data_sim/`, `poster/sim/`)
- **What we tried:** Simulated AR(1) series ($n = 200$, break at $t = 100$, train $1\text{–}140$, 500 replications) with four clean break types (**mean shift**, **variance shift**, **trend shift**, **persistence shift**) across 3 break magnitudes and multiple break timings, comparing **ARIMA**, **ETS**, and **Theta** under 5 windows (`full`, `recursive`, `rolling_26`, `rolling_52`, `rolling_104`) at $h \in \{1, 4, 8\}$. Later added a fine **trend-slope sweep** (`0.02` to `0.20` in `poster/sim/01_trend_slope_sweep.R`) to pinpoint the exact threshold where rolling windows overtake recursive.
- **What worked:**
  - Produced crystal-clear, reproducible baseline rules:
    1. Never-updated `full` fails universally at $h = 1$ (0/69 wins; up to 3× higher RMSE).
    2. `recursive` is best or within 1% of the best rolling window in **94 / 108** core cells.
    3. `rolling_52` genuinely beats `recursive` only at **$h = 8$ after steep trend breaks** (slope change $\ge 0.1$, up to ~15% lower RMSE across all three models).
    4. `rolling_26` is almost always the worst updated window (**201 / 207** scenarios) because variance overwhelms bias reduction.
- **What didn't work / limitations discovered:**
  - One ARIMA cell (`arima_varshift_large_recursive_h8`) was missing from the original saved `.rds` batch and had to be re-run with the original seed (`poster/sim/03_fill_missing_cell.R`).
  - The follow-up trend-slope sweep hit runtime limits for ARIMA (12 reps) and ETS (40 reps) vs. Theta (200 reps), making Monte Carlo SE bars wider on ARIMA/ETS.
  - **Core gap vs. reality:** Clean single-break AR(1) processes do not look like real weekly epidemic or commodity series (which have multiple overlapping regimes, heavy volatility clustering, and near-unit-root behavior). Consequently, the sharp simulation separation did not translate into statistically significant real-data wins.

---

### Path 2: COVID-19 Data Cleaning & Stationarity Testing (`real_data/`)
- **What we tried:** Aggregated daily US COVID-19 cases (Our World in Data) into weekly totals (Mar 2020 – Dec 2023, $n = 200$), tested variance stabilization (Guerrero Box–Cox), ran Bai–Perron & CUSUM break tests, and tested unit roots (ADF, PP, KPSS, Zivot–Andrews) to decide whether to difference or detrend before modeling.
- **What didn't work at first (major data-hygiene catch):**
  - The raw OWID CSV had **225 trailing `NA` days** after May 14, 2023 when US federal reporting ended. Coercing `NA` to `0` created **33 artificial zero weeks** at the end of the series ($n = 200$).
  - That artificial zero plateau fooled the stationarity tests into calling the series `I(1)` ("stochastic, difference once") and distorted Box–Cox $\lambda$ and break dates!
- **What worked:**
  - Truncating the sample to the **active reporting period** (Mar 2020 – May 14, 2023, **$n = 167$ full Monday-start weeks**, training $1\text{–}104$) and estimating Box–Cox **strictly on the training set** ($\lambda = 0.198$, no look-ahead) eliminated the reporting artifact.
- **Residual nuance:**
  - Even on the clean $n = 167$ active series, unit-root evidence is **mixed, not unanimous**: ADF and PP reject a unit root, whereas KPSS-trend rejects trend-stationarity ($p = 0.01$) and Zivot–Andrews does not reject ($-4.51$ vs. $-5.08$ critical value). Moreover, `auto.arima` selects $d$ internally while ETS and Theta are inherently non-stationary state-space models.

---

### Path 3: COVID-19 Multi-Horizon Rolling-Origin Forecasting (`real_data_covid_forecast/`)
- **What we tried:** Added **Prophet** and an equal-weight 4-model **Combination (`Combo`)** alongside ARIMA, ETS, Theta, and a **Naive Random Walk** benchmark across all 5 windows and $h \in \{1, 4, 8\}$ on the Box–Cox scale (with back-transformation to weekly cases).
- **What worked:**
  - Strict no-look-ahead rolling-origin evaluation on aligned target indices ($n_{\text{eval}} = 63, 60, 56$) with horizon-adjusted Diebold–Mariano tests.
  - At $h = 4$ and $h = 8$, `Combo (rolling_52)` achieved the lowest point RMSE (`4.749` and `6.550` vs. Naive `5.319` and `8.555`, i.e., −10.7% and −23.4%).
- **What didn't work & why:**
  - **No statistically significant beat over Naive:** Even the −23.4% point reduction at $h = 8$ has DM $p = 0.205$ ($p = 0.160$ at $h = 1$, $p = 0.545$ at $h = 4$) due to small effective sample size ($56\text{–}63$ overlapping weekly origins) and high epidemic volatility.
  - **Prophet broke at $h = 1$ (and hurt `Combo`):** Prophet's piecewise-linear trend extrapolated sharply at wave peaks, giving $h = 1$ RMSE of `10.37–10.68`—nearly **5× worse** than ARIMA/ETS/Theta (`2.12–2.21`). Because `Combo` used equal weights, Prophet dragged `Combo` down to `3.17–3.39` at $h = 1$.
  - **`Combo`'s $h = 4, 8$ win was bias cancellation, not synergy:** Prophet systematically *over-forecast* while ETS *under-forecast* (`13.85` at $h = 8$); averaging opposite-signed errors cancelled variance, though `Combo` still over-forecast on average (mean error `actual − pred` $= -2.20$ at $h = 4$, $-3.29$ at $h = 8$).
  - **`full` window lost by construction:** Because `full` was implemented as a single fixed-origin forecast from $t = 104$ projected up to 63 weeks ahead, `ETS full` extended the Feb 2022 Omicron plunge to `223–237` on the Box–Cox scale. That measures forecast horizon decay as much as break sensitivity.
  - **Simulation rules did not cleanly transfer:** Rule 1 (`recursive` best at $h = 1$) held for **0 / 5** models, and ARIMA—the model closest to our AR(1) simulation—went against Rule 2 by preferring `recursive` (`5.60`, `8.38`) over `rolling_52` (`6.33`, `11.06`) at $h = 4, 8$.

---

### Path 4: WTI Crude Oil Breaks, Stationarity & Log-Level Forecasting (`real_data_wti_oil/`)
- **What we tried:** Replicated the entire diagnostics + forecasting pipeline on **WTI weekly spot prices** (FRED `WCOILWTICO`, Jan 2018 – Dec 2024, $n = 365$, train $1\text{–}209$, test $156/153/149$ origins), modeling in **log prices** (positivity + return interpretation; note that weekly FRED averaging masks the April 20, 2020 negative daily price, so the weekly minimum is \$3.32).
- **What worked:**
  - Clean unit-root diagnosis: log prices are $I(1)$ across ADF, KPSS, and Zivot–Andrews (with PP as the sole dissenting test, $p = 0.012$), while **weekly log returns** are clearly stationary with no mean/variance breaks (one trend break in returns at 2020-04-24, sup-$F$ $p = 0.00024$).
  - `ETS rolling_52` ranked #1 on log RMSE across all three horizons (`0.0414`, `0.0782`, `0.1095`).
- **What didn't work & why:**
  - **Random walk dominance (classic oil-market result):** `ETS rolling_52` beat Naive RW (`0.0415`, `0.0784`, `0.1104`) by only **−0.2%, −0.3%, and −0.7%** (DM $p = 0.750, 0.512, 0.309$). On USD RMSE at $h = 1$, `Theta rolling_104` (\$3.65) even edged out `ETS rolling_52` (\$3.68). This directly mirrors Alquist, Kilian & Vigfusson (2013): weekly crude oil spot prices are close to a martingale.
  - **Prophet on $I(1)$ log levels failed badly:** Prophet `recursive` had log RMSE `0.153 / 0.178 / 0.212` (nearly 4× worse than Naive at $h = 1$), and `Prophet full` hit `1.02–1.05`, because piecewise-linear trends are fundamentally misspecified for a random-walk commodity price.
  - **Bai–Perron on $I(1)$ levels is descriptive only:** As Nunes, Kuan & Newbold (1995) showed, OLS break tests on unit-root levels find spurious breaks; level break dates should be treated as descriptive historical markers (COVID crash, 2022 war spike), not formal structural tests.

---

### Path 5: Fitting Inside Each Break & Regime Combination on WTI (`real_data_wti_regime_combo/`)
- **What we tried:** Asked two sharper follow-up questions: *(1) What if we achieve stationarity first (weekly log returns) before modeling?* and *(2) What if we detect breaks recursively with zero look-ahead (quarterly checkpoints), fit separate models inside each disjoint historical regime, and combine their forecasts?* Tested 7 strategies (`Recursive_Full`, `Rolling_52`, `Current_Regime`, `PostBreak_AveW` [adapted from Pesaran & Pick 2011], `Regime_Equal`, `Regime_Recency`, `Regime_InvVar`) across ARIMA, ETS, Theta, Prophet, and `Super_Combo`, then reconstructed log prices and USD prices.
- **What worked:**
  - **Massive Prophet rescue came mainly from stationarity (log returns):** Switching Prophet from $I(1)$ log levels (`0.1533` at $h = 1$) to stationary log returns (`0.0419` with `Recursive_Full`) eliminated ~73% of its error immediately.
  - **Internal consistency verified:** `ARIMA Recursive_Full` on returns gave `0.111010` at $h = 8$, matching `ARIMA recursive` on log levels (`0.111010`) to 6 decimal places.
  - **Inverse-variance regime weighting stabilized noisy return models:** `Regime_InvVar` lowered `Theta` RMSE at $h = 8$ by −12.8% relative to `Theta Recursive_Full` (`0.1099` vs `0.1260`, where Theta's drift accumulated on returns) and trimmed `Prophet` by −0.6% / −3.9% / −9.7% relative to `Recursive_Full` (non-significant, DM $p = 0.38\text{–}0.68$).
- **What didn't work & why:**
  - **Still did not beat the Naive Random Walk:** Naive RW ranked #1 at $h = 1$ (`0.0415`) and $h = 4$ (`0.0784`); `Theta Regime_InvVar` edged ahead only at $h = 8$ by −0.4% (`0.1099` vs `0.1104`, DM $p = 0.855$).
  - **Why `Regime_InvVar` converged to the Naive floor:** Weights were computed from each historical regime's *return variance* rather than out-of-sample forecast accuracy. Calm historical regimes (e.g., 2018 Regime 1: 27.8% weight) dominated the average and shrank predicted log returns toward zero—which is mathematically equivalent to the no-change random walk!
  - **Two implementation caveats to fix if extended:**
    1. Historical regimes were defined using trend breaks in log prices rather than mean/variance breaks directly in log returns.
    2. Only ARIMA and ETS refiltered historical-regime parameters through data up to the current origin; historical-regime Theta and Prophet reused their cached regime forecasts (`reg_obj$fc`).

---

### Path 6: Reporting, Statistical Rigor & Visualization (`figures/`, `chapter5_real_data_report.pdf`, `poster/`)
- **What we learned from critical self-review:**
  - Early real-data drafts treated tiny non-significant RMSE gaps (0.2–10%, DM $p > 0.15$) as "sweeps" and "confirmations" and relied on dense 26-row leaderboards.
  - Replacing overclaiming language with explicit **DM tests against the Naive RW**, switching from 26-row tables to **best-vs-naive dot/bar plots** and **25-model forecast overlays** (`stat568_figures.R`, `stat568_overlays.R`), and presenting the null empirical result plainly turned a weak spot into the strongest, most defensible story on the submitted AdımODTÜ poster.

---

## 3. Where to Move On From Here (Prioritized Roadmap)

### Priority 1 — Finish & Polish the STAT 568 Final Report (`stat568_finalreport.pdf`)
1. **Integrate Chapter 5:** Port `chapter5_real_data_report.typ` into the LaTeX thesis (`stat568_finalreport.tex`), replacing the existing Chapter 5 placeholder while keeping each chapter in its own `.tex` file.
2. **Embed Unified Figures & MC Standard Errors:** Insert the vector PDFs from `figures/` (`fig1`–`fig6` and key `overlays/`) and add Monte Carlo standard errors (`rmse_se` from `poster/sim/sim_summary.csv`) to the simulation tables. Fix the `biblatex`/`biber` build so all references compile cleanly.
3. **Small Code & Methodological Hygiene Fixes:**
   - Fix the off-by-one indexing in `detrend_with_breaks()` (`real_data/03_covid_breaks_stationarity.Rmd`: change `t >= b` / `t - b + 1` to `t > b` / `pmax(t - b, 0)`).
   - Add a **fixed-parameter, updated-data** `full` variant (`Arima(y[1:origin], model = fit0)` and `ets(y[1:origin], model = fit0)`) alongside fixed-origin `full` so we separate *parameter staleness* from *multi-step horizon drift*.
   - Document (or enable `biasadj = TRUE` for) back-transformation from Box–Cox / log scales, noting that `InvBoxCox()` and `exp()` currently evaluate **median** forecasts on the original scale.
   - Save every quoted sensitivity number (e.g., 3-model Combo excluding Prophet, $n = 167$ sensitivity tests) to CSV so no report number is hand-typed.

### Priority 2 — Add the 3rd Planned Empirical Series (US Quarterly GDP Growth)
- Promised in the original proposal (`time_Series_Adımodtü_proposal.pdf`) and still missing.
- **Why it matters scientifically:** COVID-19 and WTI are high-noise weekly series close to random walks. US quarterly real GDP growth (FRED `GDPC1`, log-differenced) is lower-frequency, exhibits clear persistence/volatility breaks (Great Moderation, 2008 GFC, 2020 COVID shock), and provides a much fairer bridge between our AR(1) simulation and real macroeconomic forecasting.

### Priority 3 — Smarter Forecast Combinations & Fixed Regime-Combo Pipeline
1. **Robust Model Combinations:** Replace the fragile equal-weight 4-model mean with **median**, **trimmed mean**, and **inverse-MSE / rolling-loss-weighted** combinations so a single misfiring model (like Prophet at $h = 1$) cannot contaminate the ensemble.
2. **Upgrade & Generalize Regime Combination:**
   - Detect regimes via **mean/variance breaks on stationary returns/differences** (not level breaks on $I(1)$ prices).
   - Refilter *all* regime models to the current origin, and compare variance-based weights (`Regime_InvVar`) against **recent out-of-sample loss weights** and full **Pesaran & Pick (2011) `AveW`** (averaging across all candidate window starts, not only break-dated starts).
   - Run the upgraded regime-combination pipeline on **COVID-19** and **US GDP** as well as WTI.

### Priority 4 — Formal Multiple-Comparison Inference & Online Window Selection
1. **Control for Multiple Testing (26+ candidates on one test set):** Add **Model Confidence Sets (Hansen, Lunde & Nason 2011)** and **Holm–Bonferroni** $p$-value adjustments alongside pairwise DM tests.
2. **Conditional Predictive Ability:** Add **Giacomini–White (2006)** tests, which remain valid under rolling estimation windows and nested model comparisons (unlike standard Diebold–Mariano asymptotics).
3. **Data-Driven Adaptive Window Selection:** Move beyond fixed `{26, 52, 104}` grids to online window selection—e.g., **Pesaran & Timmermann (2007)** optimal post-break window estimation, **exponentially weighted forgetting factors**, or **cross-validated rolling window choice**—and test whether adaptive selection can outperform both static `recursive` and fixed `rolling_52`.
