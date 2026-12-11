#set document(
  title: "WTI Crude Oil Weekly Prices (2018–2024): Breaks, Stationarity & Multi-Horizon Forecasting",
  author: "STAT 568 — Empirical Forecasting Report",
)

#set page(
  paper: "a4",
  margin: (top: 14mm, bottom: 14mm, left: 14mm, right: 14mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.1pt, fill: rgb("#5a6778"))
      STAT 568 — Empirical Series 2: Weekly WTI Crude Oil Spot Price (2018–2024)
      #h(1fr)
      Breaks, Stationarity & 5-Model Forecast Report
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    ]
  },
  footer: context [
    #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    #v(-4pt)
    #set text(size: 8.1pt, fill: rgb("#5a6778"))
    Source: FRED (`WCOILWTICO`) · Notebook: `real_data_wti_oil/wti_breaks_stationarity_forecasting.Rmd`
    #h(1fr)
    Page #counter(page).display("1 / 1", both: true)
  ],
)

#set text(font: ("Helvetica Neue", "Arial"), size: 9.0pt, fill: rgb("#1a202c"))
#set par(justify: true, leading: 0.56em)
#set list(spacing: 0.38em)

#let navy    = rgb("#1E2D40")
#let crimson = rgb("#b32425")
#let teal    = rgb("#0f766e")
#let slate   = rgb("#4a5568")
#let tint    = rgb("#f1f5f9")

#show heading.where(level: 1): it => block(above: 10pt, below: 5pt, sticky: true)[
  #set text(size: 11.2pt, weight: "bold", fill: navy)
  #it.body
  #v(-5pt)
  #line(length: 100%, stroke: 1.05pt + navy)
]

#show figure.caption: it => block(above: 3pt, width: 97%)[
  #set text(size: 8.2pt, fill: slate)
  #it
]

#let callout(title, accent, bg, body) = block(
  width: 100%,
  breakable: false,
  fill: bg,
  stroke: (left: 3pt + accent, rest: 0.5pt + rgb("#e2e8f0")),
  inset: (x: 9pt, y: 6.5pt),
  radius: (right: 3pt),
  above: 5pt,
  below: 7pt,
)[
  #text(weight: "bold", fill: accent, size: 9.2pt)[#title]
  #v(2pt)
  #body
]

// ---------------------------------------------------------------------------
// PAGE 1: Banner + Executive Summary + Section 1 (Time Plot First)
// ---------------------------------------------------------------------------
#block(
  width: 100%,
  fill: navy,
  inset: (x: 13pt, y: 10pt),
  radius: 4pt,
  below: 8pt,
)[
  #text(fill: rgb("#cbd5e1"), size: 8.1pt, tracking: 0.6pt, weight: "bold")[
    STAT 568 · EMPIRICAL FORECASTING REPORT · SERIES 2 (WTI CRUDE OIL)
  ]
  #v(2pt)
  #text(fill: white, size: 12.1pt, weight: "bold", hyphenate: false)[
    WTI Crude Oil Weekly Prices: Breaks, Stationarity & Multi-Horizon Forecasts ($h = 1, 4, 8$)
  ]
  #v(2pt)
  #text(fill: rgb("#e2e8f0"), size: 8.5pt)[
    FRED `WCOILWTICO` · Jan 5, 2018 – Dec 27, 2024 ($n = 365$ weeks, 0 NAs) · Train: 2018–2021 ($t = 1..209$) · Test: 2022–2024 (156 weeks)
  ]
]

#callout(
  "Executive Summary & Horizon Results",
  navy,
  tint,
  [
    - *Main result — no model significantly beats the naive random walk:* Consistent with the oil-price forecasting literature (Alquist, Kilian & Vigfusson 2013), the lowest-RMSE specification improves on Naive by less than 1% at every horizon (`DM p = 0.750, 0.512, 0.309`).
    - *Structure & stationarity:* Weekly WTI shows large shifts (COVID-19 drop to *\$3.32/bbl* on `2020-04-24`; Russia–Ukraine surge to *\$120.43/bbl* on `2022-06-10`). Raw prices already had no significant variance break ($p = 0.081$), so natural `log(price)` is applied for positivity and percentage log-return interpretability rather than because of a detected variance break. On `log(price)`, ADF, KPSS, and Zivot–Andrews indicate an `I(1)` unit root (with Phillips–Perron dissenting at $p = 0.012$); first-differenced log-returns are stationary (`ADF = −17.95`).
    - *Rank 1 on log RMSE at every horizon — `ETS (rolling_52)`:* `ETS (rolling_52)` has the lowest log RMSE at $h = 1, 4, 8$ (note at $h = 1$, `Theta rolling_104` has a slightly lower USD RMSE: `\$3.65` vs. `\$3.68`):
      - *$h = 1$ ($n = 156$):* Log RMSE `0.0414` vs. Naive `0.0415` (−0.2%, DM $p = 0.750$; USD RMSE `\$3.68`, MAE `\$2.72`, MAPE `3.20%`).
      - *$h = 4$ ($n = 153$):* Log RMSE `0.0782` vs. Naive `0.0784` (−0.3%, DM $p = 0.512$; USD RMSE `\$6.91`, MAE `\$5.39`, MAPE `6.32%`).
      - *$h = 8$ ($n = 149$):* Log RMSE `0.1095` vs. Naive `0.1104` (−0.8%, DM $p = 0.309$; USD RMSE `\$9.66`, MAE `\$7.55`, MAPE `8.94%`).
    - *Note on `full` and `exp()`:* The `full` window is one fixed-origin fit at $t = 209$ projected up to 156 weeks ahead (so it loses by construction), and `exp()` back-transformation evaluates *median* USD forecasts.
  ]
)

= 1. Exploratory Time Plot (First Look)

Plotting weekly WTI spot prices first confirms completely clean data (0 `NA`s, 0 zero/negative values across all 365 weeks) and exposes two historic shocks bracketing the train/test split (`2021-12-31`, $t = 209$).

#figure(
  image("output/0_time_plot_raw.png", width: 96%),
  caption: [Weekly WTI Cushing spot price (FRED `WCOILWTICO`, 2018–2024; $n = 365$ weeks). Blue dashed line separates the 4-year training period (`2018–2021`, containing the April 2020 crash) from the 3-year evaluation window (`2022–2024`, spanning the Russia–Ukraine spike and 2023–2024 OPEC+ range).]
)

*Visual findings from the raw time plot:*
- *Pre-COVID regime (2018–Feb 2020):* Moderately volatile range between \$45 and \$75/bbl (overall sample median = \$69.66/bbl).
- *COVID-19 oil collapse (Mar–Apr 2020):* Triggered by pandemic lockdowns and the March 2020 Saudi–Russia price war, weekly WTI drops to *\$3.32/bbl* on `2020-04-24` before rebounding across 2021. *(Footnote: FRED `WCOILWTICO` reports weekly averages of daily spot prices, which masks the single negative daily closing price of −\$37.63/bbl on 20 April 2020.)*
- *Evaluation window (2022–2024, 156 weeks):* Immediately opens with the *Russia–Ukraine invasion surge* peaking at *\$120.43/bbl* (`2022-06-10`), followed by a sharp descent in H2 2022 and an OPEC+-managed \$68–\$92/bbl corridor through 2023–2024—providing a rigorous out-of-sample test of structural-break resilience.

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 2: Breaks, Log Transformation & Unit-Root Diagnostics
// ---------------------------------------------------------------------------
= 2. Structural Break Types, Log Transformation & Unit-Root Tests

Bai–Perron (BIC, 15% trimming), Andrews sup-$F$, and OLS-CUSUM tests are run on raw USD/bbl prices and on `log(price)`. Because OLS break tests on an `I(1)` level series tend to over-detect breaks (Nunes, Kuan & Newbold 1995), level break dates are reported as descriptive regime markers while the formal stationarity tests are evaluated on `diff(log(price))`. Raw prices show no significant variance break ($p = 0.081$), so `log(price)` is used for positivity (`exp()` back-transformation) and percentage return interpretability (Guerrero's Box–Cox selects $lambda = 1.307$ due to the single \$3.32 April 2020 downward outlier).

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.3pt)
  #table(
    columns: (1.25fr, 0.72fr, 0.65fr, 0.75fr, 0.80fr, 0.42fr, 2.75fr),
    inset: 4.2pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (left, left, right, right, right, center, left),
    ..([Series], [Spec], [sup-$F$], [sup-$F$ $p$], [CUSUM $p$], [$hat(m)$], [Break Dates]).map(
      h => text(fill: white, weight: "bold", size: 8.1pt)[#h]
    ),
    [Raw USD/bbl], [Mean], [446.56], [$<0.001$], [$<0.001$], [4], [2020-01-03, 2021-01-15, 2022-01-28, 2023-02-10],
    [Raw USD/bbl], [Trend], [371.13], [$<0.001$], [$<0.001$], [3], [2020-03-06, 2022-02-25, 2023-07-07],
    [Raw USD/bbl], [Variance], [7.56], [0.081], [0.267], [0], [—],
    [`log(price)`], [Mean], [260.90], [$<0.001$], [$<0.001$], [4], [2020-01-17, 2021-01-29, 2022-02-11, 2023-02-24],
    [`log(price)`], [Trend], [306.95], [$<0.001$], [$<0.001$], [3], [2020-03-06, 2021-03-19, 2022-07-29],
    [`log(price)`], [Variance], [3.07], [*0.542*], [*0.467*], [0], [— *(variance fully stabilized)*],
    [`diff(log)`], [Mean / Var], [5.95 / 4.59], [0.165 / 0.296], [0.149 / 0.263], [0 / 0], [— *(1 trend break at 2020-04-24 crash; CUSUM $p = 0.153$)*],
  )
]

#figure(
  image("output/1_log_wti_breaks.png", width: 96%),
  caption: [Log-transformed weekly WTI price (`log(USD/bbl)`) with Bai–Perron trend breaks (`2020-03-06`, `2021-03-19`, `2022-07-29`; red dashed) and train/test split (`2021-12-31`; blue solid).]
)

*Unit-root & stationarity test battery (Steps 3–5):*
#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.3pt)
  #table(
    columns: (1.15fr, 1.15fr, 1.15fr, 0.68fr, 0.85fr, 0.85fr, 1.10fr, 0.95fr),
    inset: 4.3pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (left, right, right, right, right, right, right, left),
    ..([Series], [ADF (trend)\ cv = −3.42], [ADF (drift)\ cv = −2.87], [PP $p$], [KPSS\ (level) $p$], [KPSS\ (trend) $p$], [ZA stat\ cv = −5.08], [ZA Break\ Date]).map(
      h => text(fill: white, weight: "bold", size: 8.0pt)[#h]
    ),
    [`raw_level`], [−2.314 (NR)], [−2.014 (NR)], [0.580], [0.010], [0.010], [−3.544 (NR)], [2021-01-01],
    [`log_level`], [−2.908 (NR)], [−2.562 (NR)], [0.012], [0.010], [0.010], [−4.213 (NR)], [2020-11-06],
    [`log_diff1`], [*−17.926 (R)*], [*−17.952 (R)*], [*0.010*], [*0.100*], [*0.100*], [*−10.834 (R)*], [2020-04-24],
  )
]

- *Stationarity verdict = Stochastic (`I(1)`):* On `log_level`, ADF drift, ADF trend, KPSS level/trend, and Zivot–Andrews all indicate a unit root (`forecast::ndiffs()` returns $d = 1$), with Phillips–Perron ($p = 0.012$) as the sole dissenting test (1/3 level votes). First differencing (`diff(log(price))`, weekly log-returns) achieves stationarity across all tests (3/3 votes, 0 mean/variance breaks; 1 trend break at the `2020-04-24` crash, CUSUM $p = 0.153$).
- *Forecasting setup:* All five models (*ARIMA*, *ETS*, *Theta*, *Prophet*, 4-model *Combo*) plus *Naive (RW)* are fitted on `log(price)` across all five window strategies (`full`, `recursive`, `rolling_26`, `rolling_52`, `rolling_104`) and back-transformed via `exp()` to USD/bbl. (`auto.arima` differences internally as an `I(1)` model so all models predict log-price levels directly on a shared scale.)

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 3: Horizon h = 1 Week Ahead
// ---------------------------------------------------------------------------
= 3. Horizon $h = 1$ Week Ahead ($n = 156$ Evaluation Weeks: 2022–2024)

#figure(
  image("output/plot_h1_forecasts.png", width: 97%),
  caption: [WTI horizon $h = 1$ actual vs. best-window forecast from each model family on `log(USD/bbl)`. `ETS (rolling_52)` (red solid) tracks both the 2022 Ukraine spike and the 2023–2024 corridor tightly (`RMSE = 0.0414`, `MAPE = 3.20%`).]
)

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.0pt)
  #table(
    columns: (0.42fr, 0.78fr, 0.92fr, 0.70fr, 0.68fr, 0.62fr, 0.68fr, 0.75fr, 0.72fr, 0.65fr, 0.65fr, 0.72fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row == 1 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, left, right, right, right, right, right, right, right, right, right),
    ..([Rk], [Model], [Window], [RMSE\ (log)], [MAE\ (log)], [MASE\ (log)], [Bias\ (log)], [RMSE\ (USD)], [MAE\ (USD)], [MAPE\ (%)], [sMAPE\ (%)], [DM $p$\ vs best]).map(
      h => text(fill: white, weight: "bold", size: 7.6pt)[#h]
    ),
    [*1*], [*ETS*], [*rolling_52*], [*0.0414*], [*0.0320*], [*0.605*], [*−0.0009*], [*\$3.68*], [*\$2.72*], [*3.20*], [*3.20*], [*—*],
    [2], [Naive], [benchmark], [0.0415], [0.0321], [0.608], [−0.0005], [\$3.68], [\$2.74], [3.22], [3.21], [0.750],
    [3], [Theta], [rolling_104], [0.0416], [0.0325], [0.616], [−0.0009], [\$3.65], [\$2.76], [3.26], [3.25], [0.905],
    [4], [Theta], [rolling_52], [0.0416], [0.0321], [0.607], [−0.0012], [\$3.70], [\$2.73], [3.22], [3.21], [0.520],
    [6], [ARIMA], [rolling_104], [0.0420], [0.0330], [0.625], [−0.0020], [\$3.68], [\$2.80], [3.31], [3.30], [0.633],
    [7], [ARIMA], [rolling_52], [0.0424], [0.0326], [0.618], [−0.0008], [\$3.77], [\$2.78], [3.28], [3.26], [0.200],
    [10], [Combo], [rolling_26], [0.0428], [0.0334], [0.632], [−0.0014], [\$3.80], [\$2.83], [3.35], [3.34], [0.151],
    [11], [ETS], [recursive], [0.0430], [0.0341], [0.645], [−0.0005], [\$3.78], [\$2.89], [3.41], [3.41], [0.210],
    [12], [Theta], [recursive], [0.0431], [0.0342], [0.647], [−0.0016], [\$3.79], [\$2.90], [3.42], [3.42], [0.175],
    [14], [ARIMA], [recursive], [0.0439], [0.0345], [0.652], [−0.0005], [\$3.87], [\$2.92], [3.45], [3.44], [0.080],
    [17], [Prophet], [rolling_26], [0.0538], [0.0421], [0.798], [+0.0004], [\$4.72], [\$3.58], [4.22], [4.21], [$<0.001$],
    [18], [Combo], [recursive], [0.0577], [0.0449], [0.849], [−0.0108], [\$5.06], [\$3.84], [4.56], [4.48], [$<0.001$],
    [19], [Prophet], [rolling_52], [0.0661], [0.0549], [1.039], [+0.0011], [\$5.83], [\$4.69], [5.50], [5.49], [$<0.001$],
    [21], [Prophet], [recursive], [0.1533], [0.1154], [2.184], [−0.0407], [\$14.30], [\$10.31], [12.38], [11.49], [$<0.001$],
    [22], [ARIMA], [full], [0.1578], [0.1147], [2.171], [+0.0825], [\$13.94], [\$9.65], [10.45], [11.41], [$<0.001$],
    [26], [Prophet], [full], [1.0219], [0.8646], [16.367], [−0.8487], [\$168.80], [\$132.82], [173.66], [76.79], [$<0.001$],
  )
]

*Findings at $h = 1$:*
- *Rank 1 on log RMSE:* *`ETS (rolling_52)`* has the lowest log RMSE (`0.0414`, `MAE = 0.0320`, `MAPE = 3.20%`), virtually identical to Naive (`0.0415`, DM $p = 0.750$). On USD RMSE, `Theta (rolling_104)` is slightly lower (`$3.65` vs. `$3.68`).
- *Window differences:* Rolling windows give lower RMSE than `recursive` for all 5 models at $h = 1$, though the differences for `ETS` (−3.7%, DM $p = 0.210$), `Theta` (−3.5%, $p = 0.242$), and `ARIMA` (−3.4%, $p = 0.374$) are not significant; only `Prophet` (−56.9%, $p < 10^(-9)$) and 4-model `Combo` (−24.9%, $p < 10^(-4)$) show significant gains over recursive because retaining the April 2020 crash distorts Prophet's trend.
- *Prophet & fixed-origin `full`:* On `I(1)` log-prices, Prophet lags (`0.0538–0.1533`, DM $p < 0.001$ vs. best), pulling 4-model `Combo` to rank 10 (`0.0428`; a 4-model median gives `0.0415`, `combo_sensitivity.csv`). Fixed-origin `full` projects up to 156 weeks ahead and is the worst window within each model.

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 4: Horizon h = 4 Weeks Ahead
// ---------------------------------------------------------------------------
= 4. Horizon $h = 4$ Weeks Ahead ($n = 153$ Evaluation Weeks)

#figure(
  image("output/plot_h4_forecasts.png", width: 97%),
  caption: [WTI horizon $h = 4$ actual vs. best-window forecast from each model family on `log(USD/bbl)`. `ETS (rolling_52)` (red solid) stays tightly anchored to price levels (`$6.91/bbl` RMSE), while `Prophet` (purple dashed) overshoots peaks and troughs.]
)

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.0pt)
  #table(
    columns: (0.42fr, 0.78fr, 0.92fr, 0.70fr, 0.68fr, 0.62fr, 0.68fr, 0.75fr, 0.72fr, 0.65fr, 0.65fr, 0.72fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row == 1 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, left, right, right, right, right, right, right, right, right, right),
    ..([Rk], [Model], [Window], [RMSE\ (log)], [MAE\ (log)], [MASE\ (log)], [Bias\ (log)], [RMSE\ (USD)], [MAE\ (USD)], [MAPE\ (%)], [sMAPE\ (%)], [DM $p$\ vs best]).map(
      h => text(fill: white, weight: "bold", size: 7.6pt)[#h]
    ),
    [*1*], [*ETS*], [*rolling_52*], [*0.0782*], [*0.0630*], [*1.192*], [*−0.0044*], [*\$6.91*], [*\$5.39*], [*6.32*], [*6.29*], [*—*],
    [2], [Naive], [benchmark], [0.0784], [0.0631], [1.195], [−0.0036], [\$6.93], [\$5.41], [6.33], [6.31], [0.512],
    [3], [Theta], [rolling_104], [0.0796], [0.0641], [1.214], [−0.0086], [\$7.04], [\$5.50], [6.47], [6.41], [0.555],
    [4], [ARIMA], [recursive], [0.0796], [0.0655], [1.240], [−0.0037], [\$7.05], [\$5.61], [6.57], [6.54], [0.515],
    [5], [ETS], [recursive], [0.0799], [0.0650], [1.230], [−0.0037], [\$7.05], [\$5.56], [6.51], [6.49], [0.362],
    [6], [Theta], [rolling_52], [0.0802], [0.0644], [1.219], [−0.0057], [\$7.14], [\$5.55], [6.49], [6.43], [0.361],
    [8], [ARIMA], [rolling_52], [0.0809], [0.0655], [1.240], [−0.0032], [\$7.08], [\$5.59], [6.57], [6.55], [0.444],
    [10], [Combo], [rolling_52], [0.0817], [0.0679], [1.286], [−0.0035], [\$7.25], [\$5.82], [6.83], [6.79], [0.245],
    [11], [ETS], [rolling_26], [0.0830], [0.0666], [1.260], [−0.0069], [\$7.59], [\$5.78], [6.72], [6.65], [0.237],
    [16], [Combo], [recursive], [0.0894], [0.0733], [1.389], [−0.0160], [\$7.93], [\$6.33], [7.46], [7.33], [0.120],
    [17], [ARIMA], [rolling_26], [0.0943], [0.0773], [1.462], [−0.0073], [\$8.47], [\$6.64], [7.78], [7.71], [0.002],
    [18], [Prophet], [rolling_26], [0.1047], [0.0852], [1.613], [−0.0020], [\$9.31], [\$7.30], [8.58], [8.51], [0.007],
    [19], [Prophet], [rolling_52], [0.1118], [0.0931], [1.762], [−0.0005], [\$10.02], [\$8.01], [9.38], [9.29], [0.004],
    [24], [Prophet], [recursive], [0.1784], [0.1348], [2.551], [−0.0497], [\$16.86], [\$12.17], [14.67], [13.40], [0.009],
    [26], [Prophet], [full], [1.0319], [0.8805], [16.667], [−0.8643], [\$170.45], [\$135.34], [176.95], [78.19], [$<0.001$],
  )
]

*Findings at $h = 4$:*
- *Rank 1 on log RMSE:* *`ETS (rolling_52)`* achieves `0.0782` (`$6.91/bbl`, MAPE `6.32%`), virtually identical to Naive (`0.0784`, `$6.93/bbl`, DM $p = 0.512$).
- *Tight cluster among classical models:* `ETS (rolling_52)`, `Naive`, `Theta (rolling_104)` (`0.0796`), and `ARIMA (recursive)` (`0.0796`) all sit within approx. 1.8% of each other (DM $p > 0.36$). Note that a 4-model median (`recursive`) also matches `0.0782` (`combo_sensitivity.csv`).
- *Short rolling-26 hurts ARIMA; Prophet trails:* `ARIMA (rolling_26)` is +18.5% worse than `ARIMA (recursive)` (DM $p = 0.010$; $p = 0.002$ vs. best), and all Prophet windows on log-prices remain significantly worse than `ETS (rolling_52)` (DM $p <= 0.029$).

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 5: Horizon h = 8 Weeks Ahead
// ---------------------------------------------------------------------------
= 5. Horizon $h = 8$ Weeks Ahead ($n = 149$ Evaluation Weeks)

#figure(
  image("output/plot_h8_forecasts.png", width: 97%),
  caption: [WTI horizon $h = 8$ actual vs. best-window forecast from each model family on `log(USD/bbl)`. Two months ahead, `ETS (rolling_52)` (red solid) remains the most stable (`$9.66/bbl` RMSE), whereas `Prophet` (purple dashed) swings sharply after mid-2022.]
)

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.0pt)
  #table(
    columns: (0.42fr, 0.78fr, 0.92fr, 0.70fr, 0.68fr, 0.62fr, 0.68fr, 0.75fr, 0.72fr, 0.65fr, 0.65fr, 0.72fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row == 1 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, left, right, right, right, right, right, right, right, right, right),
    ..([Rk], [Model], [Window], [RMSE\ (log)], [MAE\ (log)], [MASE\ (log)], [Bias\ (log)], [RMSE\ (USD)], [MAE\ (USD)], [MAPE\ (%)], [sMAPE\ (%)], [DM $p$\ vs best]).map(
      h => text(fill: white, weight: "bold", size: 7.6pt)[#h]
    ),
    [*1*], [*ETS*], [*rolling_52*], [*0.1095*], [*0.0884*], [*1.673*], [*−0.0115*], [*\$9.66*], [*\$7.55*], [*8.94*], [*8.82*], [*—*],
    [2], [Naive], [benchmark], [0.1104], [0.0895], [1.694], [−0.0105], [\$9.74], [\$7.65], [9.04], [8.93], [0.309],
    [3], [ARIMA], [recursive], [0.1110], [0.0903], [1.710], [−0.0109], [\$9.80], [\$7.72], [9.13], [9.01], [0.136],
    [4], [ETS], [recursive], [0.1121], [0.0891], [1.687], [−0.0106], [\$9.88], [\$7.61], [8.99], [8.89], [0.327],
    [5], [Theta], [recursive], [0.1138], [0.0904], [1.712], [−0.0166], [\$10.04], [\$7.74], [9.17], [9.02], [0.142],
    [7], [Theta], [rolling_52], [0.1160], [0.0940], [1.780], [−0.0146], [\$10.37], [\$8.09], [9.58], [9.38], [0.321],
    [8], [ARIMA], [rolling_52], [0.1164], [0.0959], [1.816], [−0.0092], [\$9.93], [\$8.07], [9.64], [9.57], [0.432],
    [9], [Combo], [rolling_52], [0.1178], [0.0954], [1.806], [−0.0105], [\$10.42], [\$8.16], [9.66], [9.52], [0.135],
    [11], [ETS], [rolling_26], [0.1215], [0.0949], [1.797], [−0.0155], [\$11.40], [\$8.29], [9.72], [9.47], [0.242],
    [12], [Combo], [recursive], [0.1224], [0.1005], [1.903], [−0.0258], [\$10.89], [\$8.67], [10.32], [10.03], [0.251],
    [17], [ARIMA], [rolling_26], [0.1350], [0.1086], [2.056], [−0.0166], [\$12.58], [\$9.49], [11.12], [10.83], [0.013],
    [18], [ARIMA], [full], [0.1584], [0.1137], [2.152], [+0.0800], [\$14.03], [\$9.57], [10.35], [11.31], [0.291],
    [19], [Prophet], [rolling_104], [0.1597], [0.1245], [2.357], [−0.0191], [\$15.01], [\$10.97], [13.06], [12.39], [0.112],
    [21], [Prophet], [rolling_52], [0.1694], [0.1373], [2.600], [−0.0066], [\$15.44], [\$12.03], [14.00], [13.67], [0.002],
    [24], [Prophet], [recursive], [0.2125], [0.1616], [3.059], [−0.0651], [\$20.45], [\$14.82], [17.99], [16.03], [0.099],
    [26], [Prophet], [full], [1.0456], [0.9038], [17.109], [−0.8876], [\$172.72], [\$138.94], [181.67], [80.26], [$<0.001$],
  )
]

*Findings at $h = 8$:*
- *Rank 1 on log RMSE:* *`ETS (rolling_52)`* achieves `0.1095` (`$9.66/bbl`, MAPE `8.94%`), 0.8% below Naive (`0.1104`, `$9.74/bbl`, DM $p = 0.309$) and 2.3% below `ETS (recursive)` (`0.1121`, DM $p = 0.327$).
- *Window differences at $h = 8$:* `ARIMA` and `Theta` both prefer `recursive` over `rolling_52` (`+4.8%` and `+1.9%`). `rolling_26` is worse than recursive for `ARIMA` (`+21.6%`, DM $p = 0.017$), `ETS` (`+8.3%`), and `Theta` (`+4.7%`).
- *Prophet on `I(1)` oil:* Because oil prices do not follow deterministic multi-month trends, Prophet ranks 19th–26th (`0.160–1.046`; `rolling_52` vs. best DM $p = 0.002$), pulling 4-model equal-weight `Combo` to rank 9 (`0.1178`; 3-model Combo gives `0.1112`, `combo_sensitivity.csv`).

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 6: Cross-Horizon Comparison, Error Diagnostics & Synthesis vs. COVID
// ---------------------------------------------------------------------------
= 6. Cross-Horizon Diagnostics, Simulation Rule Check & Contrast with COVID-19

#figure(
  image("output/plot_rmse_model_window_horizons.png", width: 83%),
  caption: [Out-of-sample WTI Log-Price RMSE across all 5 models and 4 dynamic windows ($h = 1, 4, 8$). Dashed red lines mark the Naive random-walk floor (`0.0415`, `0.0784`, `0.1104`). Static `full` (`0.158–1.046`) is omitted for clarity.]
)

#figure(
  image("output/plot_errors_best_by_horizon.png", width: 74%),
  caption: [USD/barrel forecast error trajectories (`Actual − Predicted`) for `ETS (rolling_52)` at $h = 1, 4, 8$. Largest positive spikes occur during the Feb–Jun 2022 Russia–Ukraine surge (`+$15` at $h=1$, `+$32` at $h=8$), followed by negative over-predictions during the H2 2022 reversal (`−$26` at $h=8$), then modest balanced errors across 2023–2024.]
)

#block(breakable: false, above: 3pt, below: 4pt)[
  #set text(size: 8.1pt)
  #table(
    columns: (0.65fr, 1.45fr, 0.72fr, 0.70fr, 0.68fr, 0.72fr, 0.80fr, 0.78fr, 0.68fr, 0.68fr),
    inset: 3.5pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (center, left, right, right, right, right, right, right, right, right),
    ..([Horizon], [Selected Winner], [RMSE\ (log)], [MAE\ (log)], [MASE\ (log)], [Bias\ (log)], [RMSE\ (USD)], [MAE\ (USD)], [MAPE\ (%)], [sMAPE\ (%)]).map(
      h => text(fill: white, weight: "bold", size: 7.8pt)[#h]
    ),
    [*$h = 1$*], [*ETS (rolling_52)*], [0.0414], [0.0320], [0.605], [−0.0009], [\$3.68], [\$2.72], [3.20], [3.20],
    [*$h = 4$*], [*ETS (rolling_52)*], [0.0782], [0.0630], [1.192], [−0.0044], [\$6.91], [\$5.39], [6.32], [6.29],
    [*$h = 8$*], [*ETS (rolling_52)*], [0.1095], [0.0884], [1.673], [−0.0115], [\$9.66], [\$7.55], [8.94], [8.82],
  )
]

#callout(
  "Chapter 4 Simulation Rule Check & Contrast with COVID-19 (Honest Assessment)",
  teal,
  tint,
  [
    - *Rule 1 (recursive best at $h = 1$) — Not confirmed:* Recursive is best at $h = 1$ for *0 of 5 models* (dropping the April 2020 crash helps every model's point RMSE, though significantly only for `Prophet` and `Combo`).
    - *Rule 2 (rolling-52 beats recursive at $h >= 4$) — Not confirmed:* `rolling_52` is best only for `ETS` (by 2.1–2.3%, not significant, DM $p >= 0.21$). `ARIMA` recursive beats `rolling_52` at both $h = 4$ (`+1.6%`) and $h = 8$ (`+4.8%`), and `Theta` recursive beats `rolling_52` at $h = 8$ (`+1.9%`).
    - *Rule 3 (full uncompetitive; rolling-26 weak beyond $h = 1$):* Fixed-origin `full` loses by construction (up to 156 steps ahead). `rolling_26` is worse than recursive at $h = 8$ for `ARIMA` (`+21.6%`, DM $p = 0.017$), `ETS` (`+8.3%`), and `Theta` (`+4.7%`).
    - *Contrast with COVID-19:* In neither dataset does any model significantly beat the naive random walk (WTI DM $p = 0.309–0.750$; COVID DM $p = 0.160–0.545$). On `I(1)` WTI log-prices, Prophet's linear-trend extrapolation degrades equal-weight Combo, motivating the stationary-return regime pipeline in `real_data_wti_regime_combo/`.
  ]
)
