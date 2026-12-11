#set document(
  title: "US Weekly COVID-19 (Clean Active Window): Multi-Horizon Model Selection & Error Report (with Prophet)",
  author: "STAT 568 — Empirical Forecasting Report",
)

#set page(
  paper: "a4",
  margin: (top: 14mm, bottom: 14mm, left: 14mm, right: 14mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.1pt, fill: rgb("#5a6778"))
      STAT 568 — Clean US COVID-19 Multi-Horizon Forecasting ($h = 1, 4, 8$)
      #h(1fr)
      5-Model Suite (incl. Prophet) · Error Report
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    ]
  },
  footer: context [
    #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    #v(-4pt)
    #set text(size: 8.1pt, fill: rgb("#5a6778"))
    Notebook: `real_data_covid_forecast/covid_horizon_forecasting.Rmd` · Box–Cox $lambda = 0.198$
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
// PAGE 1: Banner, Executive Summary, Clean Data & Transformation
// ---------------------------------------------------------------------------
#block(
  width: 100%,
  fill: navy,
  inset: (x: 13pt, y: 10pt),
  radius: 4pt,
  below: 8pt,
)[
  #text(fill: rgb("#cbd5e1"), size: 8.1pt, tracking: 0.6pt, weight: "bold")[
    STAT 568 · EMPIRICAL FORECASTING REPORT · CLEAN US COVID-19 SERIES (5 MODELS + NAIVE)
  ]
  #v(2pt)
  #text(fill: white, size: 12.6pt, weight: "bold", hyphenate: false)[
    Multi-Horizon Model Evaluation, Error Analysis & Best Model Selection ($h = 1, 4, 8$)
  ]
  #v(2pt)
  #text(fill: rgb("#e2e8f0"), size: 8.5pt)[
    Active Reporting Window: Mar 2, 2020 – May 8, 2023 ($n = 167$ weeks, zero tail removed) · Train: $t = 1..104$ · Test: 63 weeks
  ]
]

#callout(
  "Headline Finding & Lowest-RMSE Pairs by Horizon (Primary Criterion: Out-of-Sample Box–Cox RMSE)",
  navy,
  tint,
  [
    - *Main result — no model significantly beats the naive random walk:* Across all three horizons ($n = 56–63$ test weeks), the lowest-RMSE model × window improves on Naive by 8.6% to 23.4% in point RMSE, but none of these differences is statistically significant (Diebold–Mariano $p = 0.160, 0.545, 0.205$).
    - *$h = 1$ week ($n = 63$):* *`ETS (rolling_26)`* has the lowest Box–Cox RMSE (`1.940` vs. Naive `2.123`, −8.6%, DM $p = 0.160$; MAE `1.429`, MASE `0.515`, sMAPE `11.5%`). Standalone Prophet has high 1-step error (`9.20–10.68`, DM $p < 0.001$ vs. Naive), pulling the 4-model equal-weight Combo (`2.942`) worse than its other three members (a 3-model Combo without Prophet gives `1.945`, DM $p = 0.107$; `combo_sensitivity.csv`).
    - *$h = 4$ weeks ($n = 60$):* *`Combo (rolling_52)`* has the lowest Box–Cox RMSE (`4.749` vs. Naive `5.319`, −10.7%, DM $p = 0.545$; MAE `3.997`, sMAPE `31.1%`). Its lower RMSE relative to single models reflects bias cancellation between over-forecasting Prophet and under-forecasting ETS.
    - *$h = 8$ weeks ($n = 56$):* *`Combo (rolling_52)`* has the lowest Box–Cox RMSE (`6.550` vs. Naive `8.555`, −23.4%, DM $p = 0.205$; MAE `5.308`, sMAPE `40.7%`; 3-model Combo gives `7.374`, DM $p = 0.225$; 4-model median gives `6.772`, DM $p = 0.135$).
  ]
)

= 1. Clean Active Sample, Transformation & Evaluation Design

Truncating the OWID US daily series at `2023-05-14` removes all 225 post-cutoff `NA` days (33 artificial zero weeks), yielding *$n = 167$ full Monday-start weeks* (`2020-03-02` to `2023-05-08`; 0 `NA`s, 0 zero weeks, min = 391, median = *406,095*, max = 5,650,933 cases/week). To prevent look-ahead leakage, Guerrero's Box–Cox parameter is estimated strictly on the 2-year training set (`1:104`, ending `2022-02-21`): *$lambda = 0.1983$* (full active-window estimate `0.1941`). Stationarity evidence on the Box–Cox scale is mixed: the three level voters pass (ADF drift $= -4.402$, PP $p = 0.040$, KPSS level $p = 0.100$) and ADF trend rejects ($-4.438$), but KPSS trend rejects ($p = 0.010$) and Zivot–Andrews does not reject ($-4.507$ vs. $-5.08$). In forecasting, `auto.arima()` selects $d$ automatically, while ETS and Theta model non-stationary levels natively. Back-transformed case counts via `InvBoxCox()` evaluate *median* (not mean) forecasts. Note that the `full` window is one fixed-origin fit at $t = 104$ evaluated up to 63 steps ahead, so it loses by construction rather than solely because of breaks.

#figure(
  image("output/1_clean_transformed_series.png", width: 95%),
  caption: [Clean Box–Cox transformed weekly US COVID-19 cases ($lambda = 0.198$, 3/3 stationary). Red dashed lines mark Bai–Perron trend breaks (`2020-11-30`, `2021-06-28`, `2022-02-07`, `2022-08-01`); blue solid line marks the train/test split (`2022-02-21`, $t = 104$).]
)

#block(breakable: false, above: 4pt, below: 4pt)[
  #set text(size: 8.4pt)
  #table(
    columns: (1.5fr, 5.5fr),
    inset: 4.3pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (left, left),
    ..([Design Element], [Specification]).map(h => text(fill: white, weight: "bold", size: 8.3pt)[#h]),
    [Models (5 + Bench)], [*ARIMA* (`auto.arima`, exact MLE), *ETS* (`ets`), *Theta* (`thetaf`), *Prophet* (`prophet 1.1.7`, piecewise-linear changepoint trend; seasonalities disabled for uniform non-seasonal weekly comparison across all windows), *Combo* (equal-weight mean of ARIMA + ETS + Theta + Prophet), and *Naive* random-walk benchmark.],
    [Windows (5)], [*`full`* (fixed static fit on `1:104`), *`recursive`* (`1:t`), *`rolling_26`* (6 mo), *`rolling_52`* (1 yr), and *`rolling_104`* (2 yr).],
    [Horizons & Split], [$h in {1, 4, 8}$ weeks ahead; initial `train_end = 104` (`2022-02-21`); evaluation yields $n = 63$ ($h=1$), $n = 60$ ($h=4$), and $n = 56$ ($h=8$) test forecasts covering post-Omicron waves through `2023-05-08`.],
    [Metrics], [*Box–Cox scale:* RMSE, MAE, MASE (in-sample naive scale $= 2.773$), ME (bias), and two-sided Diebold–Mariano (DM) tests (`power = 2`). *Original weekly-case scale* (`InvBoxCox`): RMSE, MAE, MAPE (%), sMAPE (%).],
  )
]

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 2: Horizon h = 1 Week Ahead
// ---------------------------------------------------------------------------
= 2. Horizon $h = 1$ Week Ahead ($n = 63$ Evaluation Weeks)

#figure(
  image("output/plot_h1_forecasts.png", width: 97%),
  caption: [Horizon $h = 1$ actual vs. best-window forecast from each model family on the Box–Cox scale (`2022-02-28` to `2023-05-08`). Prophet (purple dashed) tracks the smooth trend without 1-week level anchoring, whereas `ETS (rolling_26)` (red solid) tracks turns closely.]
)

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.0pt)
  #table(
    columns: (0.42fr, 0.78fr, 0.92fr, 0.68fr, 0.65fr, 0.62fr, 0.65fr, 0.85fr, 0.82fr, 0.65fr, 0.65fr, 0.72fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row == 1 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, left, right, right, right, right, right, right, right, right, right),
    ..([Rk], [Model], [Window], [RMSE\ (BC)], [MAE\ (BC)], [MASE\ (BC)], [Bias\ (BC)], [RMSE\ (cases)], [MAE\ (cases)], [MAPE\ (%)], [sMAPE\ (%)], [DM $p$\ vs best]).map(
      h => text(fill: white, weight: "bold", size: 7.6pt)[#h]
    ),
    [*1*], [*ETS*], [*rolling_26*], [*1.940*], [*1.429*], [*0.515*], [*−0.120*], [*64,960*], [*43,965*], [*12.0*], [*11.5*], [*—*],
    [2], [Theta], [rolling_52], [2.123], [1.658], [0.598], [−0.244], [65,725], [49,333], [13.9], [13.3], [0.181],
    [3], [Naive], [benchmark], [2.123], [1.669], [0.602], [−0.287], [66,018], [49,812], [14.1], [13.4], [0.160],
    [5], [ETS], [rolling_104], [2.129], [1.599], [0.577], [+0.088], [65,076], [46,271], [13.4], [13.0], [0.140],
    [7], [ARIMA], [rolling_104], [2.142], [1.520], [0.548], [−0.574], [63,237], [44,166], [13.6], [12.3], [0.298],
    [8], [ARIMA], [recursive], [2.158], [1.584], [0.571], [−0.258], [64,922], [45,788], [13.6], [12.9], [0.194],
    [10], [ETS], [recursive], [2.211], [1.656], [0.597], [+0.134], [68,263], [48,577], [13.8], [13.5], [0.061],
    [14], [Combo], [rolling_104], [2.942], [2.341], [0.844], [−1.898], [78,796], [65,075], [22.4], [18.9], [$<0.001$],
    [15], [Combo], [rolling_52], [3.174], [2.289], [0.825], [−1.310], [89,251], [64,791], [21.7], [18.4], [0.005],
    [16], [Combo], [recursive], [3.232], [2.628], [0.948], [−2.279], [86,894], [72,682], [25.6], [21.2], [$<0.001$],
    [18], [Prophet], [rolling_104], [9.204], [7.051], [2.543], [−6.803], [338,321], [239,527], [94.5], [50.8], [$<0.001$],
    [19], [Prophet], [rolling_52], [10.373], [6.951], [2.507], [−4.500], [482,376], [278,052], [101.8], [46.9], [$<0.001$],
    [21], [Prophet], [recursive], [10.683], [8.743], [3.153], [−8.641], [392,992], [306,242], [121.6], [61.8], [$<0.001$],
    [24], [Prophet], [full], [27.973], [25.773], [9.294], [−25.773], [1,708,326], [1,582,940], [726.9], [130.9], [$<0.001$],
    [26], [ETS], [full], [223.109], [194.984], [70.316], [+194.984], [457,407], [389,376], [96.5], [190.9], [$<0.001$],
  )
]

*Findings at $h = 1$:*
- *Lowest RMSE:* *`ETS (rolling_26)`* achieves the lowest Box–Cox RMSE (`1.940`, `MAE = 1.429`, `MASE = 0.515`, `sMAPE = 11.5%`), 8.6% below Naive (`2.123`), though the difference is not statistically significant (DM $p = 0.160$; vs. `ETS recursive`, −12.3%, DM $p = 0.061$).
- *Why Prophet raises equal-weight Combo RMSE at $h = 1$:* Prophet fits a piecewise-linear curve with no short-memory error propagation, so its 1-step RMSE is 4–5 times larger (`9.20–10.68`, DM $p < 0.001$ vs. Naive). Including it in an equal-weight average pulls Combo to `2.942` (worse than Naive, DM $p = 0.0014$). By contrast, a 3-model mean without Prophet achieves `1.945` (DM $p = 0.107$ vs. Naive) and a 4-model median achieves `2.039` (DM $p = 0.460$; `combo_sensitivity.csv`).
- *Fixed-origin `full` window:* Because `full` fits once at $t = 104$ and projects up to 63 weeks ahead without updating, it is the worst window within every model (`12.45–223.11`, all DM $p < 10^(-6)$ vs. best at $h = 1$).

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 3: Horizon h = 4 Weeks Ahead
// ---------------------------------------------------------------------------
= 3. Horizon $h = 4$ Weeks Ahead ($n = 60$ Evaluation Weeks)

#figure(
  image("output/plot_h4_forecasts.png", width: 97%),
  caption: [Horizon $h = 4$ actual vs. best-window forecast from each model family on the Box–Cox scale. `ETS` (blue dashed) plunges in spring 2022 while `Prophet` (purple dashed) stays high; averaging all four models in `Combo (rolling_52)` (red solid) yields the lowest RMSE.]
)

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.0pt)
  #table(
    columns: (0.42fr, 0.78fr, 0.92fr, 0.68fr, 0.65fr, 0.62fr, 0.65fr, 0.85fr, 0.82fr, 0.65fr, 0.65fr, 0.72fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row == 1 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, left, right, right, right, right, right, right, right, right, right),
    ..([Rk], [Model], [Window], [RMSE\ (BC)], [MAE\ (BC)], [MASE\ (BC)], [Bias\ (BC)], [RMSE\ (cases)], [MAE\ (cases)], [MAPE\ (%)], [sMAPE\ (%)], [DM $p$\ vs best]).map(
      h => text(fill: white, weight: "bold", size: 7.6pt)[#h]
    ),
    [*1*], [*Combo*], [*rolling_52*], [*4.749*], [*3.997*], [*1.441*], [*−2.196*], [*152,111*], [*125,440*], [*38.8*], [*31.1*], [*—*],
    [2], [Combo], [rolling_104], [4.888], [4.140], [1.493], [−2.891], [146,466], [124,867], [42.4], [32.5], [0.829],
    [3], [Combo], [recursive], [4.942], [4.085], [1.473], [−2.898], [154,016], [126,435], [42.0], [31.8], [0.727],
    [4], [Theta], [rolling_52], [5.187], [4.338], [1.564], [−0.735], [164,444], [131,924], [37.7], [33.8], [0.586],
    [5], [Theta], [rolling_104], [5.307], [4.435], [1.599], [−0.950], [169,619], [135,025], [38.9], [34.6], [0.530],
    [6], [Naive], [benchmark], [5.319], [4.443], [1.602], [−0.872], [169,260], [134,632], [38.7], [34.7], [0.545],
    [8], [ARIMA], [recursive], [5.600], [4.517], [1.629], [−1.919], [177,895], [140,562], [45.6], [34.9], [0.087],
    [9], [Combo], [rolling_26], [5.726], [5.001], [1.803], [−0.700], [192,040], [156,600], [44.1], [38.7], [0.071],
    [10], [ETS], [rolling_104], [6.028], [5.006], [1.805], [+0.467], [188,294], [144,545], [41.5], [40.0], [0.045],
    [16], [ETS], [recursive], [6.570], [5.667], [2.044], [+0.665], [221,467], [166,391], [47.3], [45.4], [0.004],
    [17], [ARIMA], [rolling_26], [6.753], [5.641], [2.034], [−2.559], [256,410], [192,747], [55.8], [42.5], [0.015],
    [18], [Prophet], [rolling_104], [9.625], [7.563], [2.728], [−7.310], [356,219], [259,718], [103.2], [54.3], [0.059],
    [19], [Prophet], [rolling_52], [10.633], [7.483], [2.698], [−4.791], [523,620], [302,792], [109.6], [51.0], [0.199],
    [20], [Prophet], [recursive], [11.202], [9.300], [3.354], [−9.203], [416,921], [331,567], [132.2], [65.2], [0.013],
    [22], [Prophet], [rolling_26], [13.374], [10.835], [3.907], [+0.168], [560,402], [383,055], [117.6], [74.1], [0.021],
    [26], [ETS], [full], [228.615], [204.451], [73.730], [+204.451], [468,228], [404,304], [99.4], [198.0], [0.001],
  )
]

*Findings at $h = 4$:*
- *Lowest RMSE:* *`Combo (rolling_52)`* has the lowest Box–Cox RMSE (`4.749`, `MAE = 3.997`, `sMAPE = 31.1%`), 10.7% below Naive (`5.319`), but not statistically significant (DM $p = 0.545$). A 3-model Combo without Prophet (`rolling_26`) achieves `4.519` (DM $p = 0.389$ vs. Naive; `combo_sensitivity.csv`).
- *Bias cancellation in Combo:* At $h = 4$, Prophet over-forecasts (mean error `−4.8` to `−9.2`) while ETS under-forecasts (`+0.09` to `+0.67`), so averaging them cancels opposite errors; however, Combo still over-forecasts on average (`Bias = −2.20`).
- *Window differences:* `rolling_52` is directionally lower than `recursive` for 4 of 5 models (`Prophet` −5.1%, `Combo` −3.9%, `Theta` −2.8%, `ETS` −2.6%), all non-significant (DM $p = 0.36–0.78$), while `ARIMA` worsens with `rolling_52` (`+13.0%`). `Theta full` has DM $p = 0.055$ vs. winner.

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 4: Horizon h = 8 Weeks Ahead
// ---------------------------------------------------------------------------
= 4. Horizon $h = 8$ Weeks Ahead ($n = 56$ Evaluation Weeks)

#figure(
  image("output/plot_h8_forecasts.png", width: 97%),
  caption: [Horizon $h = 8$ actual vs. best-window forecast from each model family on the Box–Cox scale. `Prophet (rolling_52)` (purple dashed) stabilizes late-2022/2023 predictions, helping 4-model `Combo (rolling_52)` (red solid) reach an RMSE of just `6.55`.]
)

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.0pt)
  #table(
    columns: (0.42fr, 0.78fr, 0.92fr, 0.68fr, 0.65fr, 0.62fr, 0.65fr, 0.85fr, 0.82fr, 0.65fr, 0.65fr, 0.72fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row == 1 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, left, right, right, right, right, right, right, right, right, right),
    ..([Rk], [Model], [Window], [RMSE\ (BC)], [MAE\ (BC)], [MASE\ (BC)], [Bias\ (BC)], [RMSE\ (cases)], [MAE\ (cases)], [MAPE\ (%)], [sMAPE\ (%)], [DM $p$\ vs best]).map(
      h => text(fill: white, weight: "bold", size: 7.6pt)[#h]
    ),
    [*1*], [*Combo*], [*rolling_52*], [*6.550*], [*5.308*], [*1.914*], [*−3.286*], [*213,704*], [*166,281*], [*57.4*], [*40.7*], [*—*],
    [2], [Combo], [recursive], [6.972], [5.752], [2.074], [−3.447], [236,088], [186,278], [62.6], [43.4], [0.159],
    [3], [Combo], [rolling_104], [7.280], [6.062], [2.186], [−3.919], [222,619], [184,777], [69.6], [46.1], [0.206],
    [4], [Theta], [rolling_52], [7.997], [6.895], [2.486], [−1.082], [252,233], [207,864], [64.3], [52.4], [0.260],
    [5], [ARIMA], [recursive], [8.381], [6.796], [2.451], [−3.919], [325,952], [235,875], [77.0], [49.8], [0.163],
    [6], [Combo], [rolling_26], [8.408], [7.285], [2.627], [−0.788], [266,457], [218,580], [71.7], [55.3], [$<0.001$],
    [9], [Naive], [benchmark], [8.555], [7.358], [2.653], [−1.291], [271,054], [224,304], [69.4], [55.4], [0.205],
    [10], [Prophet], [rolling_52], [9.490], [7.429], [2.679], [−4.986], [538,510], [315,239], [88.4], [52.7], [0.445],
    [11], [Prophet], [rolling_104], [9.504], [8.011], [2.889], [−7.851], [353,020], [281,336], [102.4], [58.0], [0.057],
    [12], [Theta], [rolling_26], [9.608], [8.463], [3.052], [−0.062], [319,562], [264,668], [75.8], [62.8], [0.124],
    [14], [ARIMA], [rolling_26], [10.949], [9.614], [3.467], [−4.504], [536,254], [384,436], [106.4], [68.5], [0.019],
    [15], [ARIMA], [rolling_52], [11.062], [9.173], [3.308], [−7.197], [453,437], [350,470], [119.5], [64.1], [0.019],
    [16], [Prophet], [recursive], [11.214], [9.843], [3.550], [−9.774], [423,078], [362,993], [133.3], [69.0], [0.015],
    [18], [ETS], [rolling_104], [13.031], [9.257], [3.338], [+1.259], [339,598], [254,646], [71.3], [62.7], [0.295],
    [20], [ETS], [recursive], [14.392], [11.324], [4.084], [+1.752], [538,729], [357,520], [90.8], [78.1], [0.093],
    [22], [Prophet], [rolling_26], [16.572], [14.537], [5.242], [+1.209], [653,327], [477,448], [141.8], [98.3], [0.001],
    [26], [ETS], [full], [236.535], [217.269], [78.352], [+217.269], [481,846], [419,457], [100.0], [200.0], [0.013],
  )
]

*Findings at $h = 8$:*
- *Lowest RMSE:* *`Combo (rolling_52)`* has the lowest Box–Cox RMSE (`6.550`, `MAE = 5.308`, `sMAPE = 40.7%`), 23.4% below Naive (`8.555`), though again not statistically significant on $n = 56$ test weeks (DM $p = 0.205$). The 3-model Combo gives `7.374` (DM $p = 0.225$) and the 4-model median gives `6.772` (DM $p = 0.135$; `combo_sensitivity.csv`).
- *Bias cancellation vs. single models:* `Prophet (rolling_52)` (`9.490`) over-forecasts (`Bias = −4.99`) while `ETS` under-forecasts (`Bias = +0.12` to `+1.75`); averaging them reduces RMSE relative to both, though Combo still carries negative bias (`−3.29`). Note that `Theta full` (`12.770`, rank 17 of 26, DM $p = 0.213$ vs. winner) finishes ahead of all ETS windows.
- *Window differences:* For Prophet, `rolling_52` is 15.4% below `recursive` (`9.490` vs. `11.214`), but the difference is not significant (DM $p = 0.561$). `rolling_26` is the worst dynamic window for *4 of 5 models* (`Prophet +47.8%`, `Combo +20.6%`, `Theta +12.4%`, `ETS +2.4%`), whereas for `ARIMA`, `rolling_52` (`11.062`) is slightly worse than `rolling_26` (`10.949`).

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 5: Cross-Horizon Comparison, Error Diagnostics & Simulation Rule Check
// ---------------------------------------------------------------------------
= 5. Cross-Horizon Summary, Error Diagnostics & Simulation Rule Check

#figure(
  image("output/plot_rmse_model_window_horizons.png", width: 84%),
  caption: [Out-of-sample Box–Cox RMSE across all 5 models and 4 dynamic windows ($h = 1, 4, 8$). Dashed red lines show the Naive random-walk floor. Static `full` (RMSE $12.5–236.5$) is omitted to preserve scale clarity.]
)

#figure(
  image("output/plot_errors_best_by_horizon.png", width: 75%),
  caption: [Forecast error trajectories (`Actual − Predicted`, Box–Cox scale) for the selected winner at each horizon. Errors remain small and centered at $h = 1$ (Bias $= -0.12$), while multi-step errors cluster around wave turning points.]
)

#block(breakable: false, above: 3pt, below: 4pt)[
  #set text(size: 8.1pt)
  #table(
    columns: (0.65fr, 1.50fr, 0.68fr, 0.68fr, 0.68fr, 0.68fr, 0.88fr, 0.84fr, 0.68fr, 0.68fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (center, left, right, right, right, right, right, right, right, right),
    ..([Horizon], [Selected Winner], [RMSE\ (BC)], [MAE\ (BC)], [MASE\ (BC)], [Bias\ (BC)], [RMSE\ (cases)], [MAE\ (cases)], [MAPE\ (%)], [sMAPE\ (%)]).map(
      h => text(fill: white, weight: "bold", size: 7.8pt)[#h]
    ),
    [*$h = 1$*], [*ETS (rolling_26)*], [1.940], [1.429], [0.515], [−0.120], [64,960], [43,965], [12.0], [11.5],
    [*$h = 4$*], [*Combo (rolling_52)*], [4.749], [3.997], [1.441], [−2.196], [152,111], [125,440], [38.8], [31.1],
    [*$h = 8$*], [*Combo (rolling_52)*], [6.550], [5.308], [1.914], [−3.286], [213,704], [166,281], [57.4], [40.7],
  )
]

#callout(
  "Check Against Chapter 4 Simulation Rules (Honest Empirical Assessment)",
  teal,
  tint,
  [
    - *Rule 1 (recursive best at $h = 1$) — Not confirmed:* Recursive is best at $h = 1$ for *0 of 5 models* (`ETS` prefers `rolling_26`, `Theta` prefers `rolling_52`, and `ARIMA`, `Prophet`, `Combo` prefer `rolling_104`).
    - *Rule 2 (rolling-52 beats recursive at $h >= 4$) — Mixed and not significant:* Directionally consistent for 4 of 5 models (`Prophet`, `Theta`, `Combo`, `ETS`), but none of the rolling-52 gains is statistically significant (DM $p = 0.105–0.780$). Moreover, `ARIMA`—the model closest to the AR(1) simulation—moves in the opposite direction (`+13.0%` at $h = 4$, `+32.0%` at $h = 8$).
    - *Rule 3 (full-sample uncompetitive; rolling-26 weak beyond $h = 1$) — Partial:* `full` is the worst window *within each model*, but loses largely by construction (one fixed-origin fit projected up to 63 weeks ahead; `Theta full` ranks 17th of 26 at $h = 8$, DM $p = 0.213$). `rolling_26` is the worst dynamic window for *4 of 5 models* at $h = 8$ (for `ARIMA`, `rolling_52` `11.062` is slightly worse than `rolling_26` `10.949`).
    - *Overall verdict:* Real COVID data neither confirms nor refutes the simulation rules because window differences are mostly small and not significant, and no model significantly beats the naive random walk (DM $p = 0.160–0.545$).
  ]
)
