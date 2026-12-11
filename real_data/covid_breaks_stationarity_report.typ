#set document(
  title: "US Weekly COVID-19 Cases: Time Plot, Structural Breaks & Stationarity Findings",
  author: "STAT 568 — Empirical Analysis Note",
)

#set page(
  paper: "a4",
  margin: (top: 15mm, bottom: 15mm, left: 15mm, right: 15mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.2pt, fill: rgb("#5a6778"))
      STAT 568 — Empirical Series 3: US Weekly COVID-19 Cases
      #h(1fr)
      Structural Breaks & Stationarity Diagnostics
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    ]
  },
  footer: context [
    #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    #v(-4pt)
    #set text(size: 8.2pt, fill: rgb("#5a6778"))
    Source: Our World in Data (OWID) · Notebook: `real_data/03_covid_breaks_stationarity.Rmd`
    #h(1fr)
    Page #counter(page).display("1 / 1", both: true)
  ],
)

#set text(font: ("Helvetica Neue", "Arial"), size: 9.2pt, fill: rgb("#1a202c"))
#set par(justify: true, leading: 0.58em)
#set list(spacing: 0.45em)
#set enum(spacing: 0.45em)

#let navy = rgb("#1E2D40")
#let crimson = rgb("#b32425")
#let slate = rgb("#4a5568")
#let tint = rgb("#f1f5f9")
#let alertbg = rgb("#fef2f2")

#show heading.where(level: 1): it => block(above: 11pt, below: 6pt, sticky: true)[
  #set text(size: 11.5pt, weight: "bold", fill: navy)
  #it.body
  #v(-5pt)
  #line(length: 100%, stroke: 1.1pt + navy)
]

#show figure.caption: it => block(above: 4pt, width: 96%)[
  #set text(size: 8.4pt, fill: slate)
  #it
]

#let callout(title, accent, bg, body) = block(
  width: 100%,
  breakable: false,
  fill: bg,
  stroke: (left: 3pt + accent, rest: 0.5pt + rgb("#e2e8f0")),
  inset: (x: 10pt, y: 7pt),
  radius: (right: 3pt),
  above: 6pt,
  below: 8pt,
)[
  #text(weight: "bold", fill: accent, size: 9.4pt)[#title]
  #v(2pt)
  #body
]

// ---------------------------------------------------------------------------
// PAGE 1: Title banner + Executive Summary + Section 1 (Time Plot First)
// ---------------------------------------------------------------------------
#block(
  width: 100%,
  fill: navy,
  inset: (x: 13pt, y: 10pt),
  radius: 4pt,
  below: 8pt,
)[
  #text(fill: rgb("#cbd5e1"), size: 8.2pt, tracking: 0.6pt, weight: "bold")[
    STAT 568 · REAL-DATA DIAGNOSTIC REPORT · SERIES 3 (COVID-19)
  ]
  #v(2pt)
  #text(fill: white, size: 13.6pt, weight: "bold", hyphenate: false)[
    US Weekly COVID-19 Cases: Time Plot, Structural Breaks & Stationarity Findings
  ]
  #v(2pt)
  #text(fill: rgb("#e2e8f0"), size: 8.6pt)[
    Sample: Mar 2, 2020 – Dec 25, 2023 ($n = 200$ full weeks) · Sensitivity Check: Active Reporting Window ($n = 167$ weeks)
  ]
]

#callout(
  "Executive Summary",
  navy,
  tint,
  [
    - *Time plot first* exposes five distinct epidemic waves—dominated by the *Omicron BA.1 surge* peaking at *5.65M weekly cases* (2022-01-10)—followed by a *reporting cutoff after May 14, 2023* (US federal Public Health Emergency ended May 11, 2023), where 225 missing daily values (`NA`) were coerced to zero, creating *33 consecutive zero weeks*.
    - *Full 200-week run (`2020-03` to `2023-12`):* Raw counts exhibit significant *mean, trend, and variance breaks* ($p < 0.05$). Guerrero's Box–Cox selects $lambda = 0.288$; unit-root tests then classify the series as *stochastic* (ADF/PP/ZA all fail to reject; KPSS rejects at $p = 0.01$), leading to *first differencing (`diff1`)*, which achieves stationarity across all tests.
    - *Active-window sensitivity check (`2020-03` to `2023-05`, $n = 167$ active weeks; saved in `7_active_window_sensitivity.csv`):* Removing the 33 artificial zero weeks changes the stationarity picture. On the active window, Box–Cox $lambda = 0.194$ (MLE $lambda = 0.200$); the three level-stationarity voters pass (ADF drift $= -4.396$, PP $p = 0.039$, KPSS level $p = 0.100$), though evidence remains mixed because KPSS-trend rejects ($p = 0.010$) and Zivot–Andrews does not reject ($-4.500$ vs. $-5.08$).
  ]
)

= 1. Exploratory Time Plot (First Look)

Before running any automated break or unit-root test, plotting the raw weekly counts exposes both the epidemic dynamics and a decisive data-quality artifact that governs every downstream test.

#figure(
  image("output/covid_stationarity/0_time_plot.png", width: 96%),
  caption: [Weekly new US COVID-19 cases (Mar 2, 2020 – Dec 25, 2023; $n = 200$ full Monday-start weeks). Shaded red region marks the 33 zero weeks after US reporting halted in mid-May 2023.]
)

*Key visual findings from the time plot:*
- *Severe scale heteroskedasticity (non-constant variance):* Early-2020 and late-2022/2023 waves oscillate between 0.1M and 0.5M cases/week, whereas Winter 2020–21 peaks at *1.67M* (2021-01-04), Delta at *1.14M* (2021-08-30), and Omicron BA.1 surges to *5.65M* (2022-01-10)—over $18 times$ the series median (311,907 cases/week; mean = 517,184; SD = 751,056).
- *Multiple regime shifts in level and slope:* Sharp regime transitions align with variant takeovers and behavioral/vaccine shifts (Winter 2020–21 surge & decline, Delta summer 2021, Omicron spike & collapse, BA.5 summer 2022 plateau, gradual decline into spring 2023).
- *Reporting cutoff artifact (May 2023):* Between `2020-03-01` and `2023-05-14` there are *zero `NA`s* (last active week: 93,260 cases on 2023-05-14). Starting `2023-05-15`, OWID records zeros for 6 days and then *225 consecutive `NA`s* through `2023-12-31`. Replacing `NA` with `0` injects a flat 33-week zero tail at the end of the sample.

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 2: Steps 1 & 2 — Structural Break Types & Variance Transformation
// ---------------------------------------------------------------------------
= 2. Steps 1–2: Structural Break Types & Variance Transformation

Following the script pipeline, Bai–Perron (BIC-selected breakpoints, 15% trimming), Andrews sup-$F$, and OLS-CUSUM tests are first run on raw counts across three specifications: mean (`y ~ 1`), trend (`y ~ t`), and variance (`e^2 ~ 1` on squared residuals from the broken-trend regression). Because a variance break is detected on raw counts ($p = 0.043$), Guerrero's Box–Cox transformation is applied to `cases + 1` ($lambda = 0.288$) prior to unit-root testing.

#block(breakable: false, above: 6pt, below: 8pt)[
  #set text(size: 8.6pt)
  #table(
    columns: (1.45fr, 0.75fr, 0.65fr, 0.85fr, 0.85fr, 0.4fr, 2.55fr),
    inset: 4.8pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (left, left, right, right, right, center, left),
    ..([Stage], [Spec], [sup-$F$], [sup-$F$ $p$], [CUSUM $p$], [$hat(m)$], [Break Dates]).map(
      h => text(fill: white, weight: "bold", size: 8.4pt)[#h]
    ),
    [Raw counts], [Mean], [29.98], [$1.7 times 10^(-6)$], [$1.5 times 10^(-5)$], [3], [2021-07-19, 2022-02-14, 2023-02-20],
    [Raw counts], [Trend], [91.31], [$< 0.001$], [0.019], [3], [2020-11-02, 2021-07-05, 2022-01-31],
    [Raw counts], [Variance], [8.92], [0.043], [0.028], [2], [2021-07-12, 2022-02-07],
    [Box–Cox ($lambda = 0.288$)], [Mean], [404.81], [$< 0.001$], [$< 0.001$], [5], [2020-09-28, 2021-07-19, 2022-02-14, 2022-09-19, *2023-05-08*],
    [Box–Cox ($lambda = 0.288$)], [Trend], [325.24], [$< 0.001$], [$< 0.001$], [5], [2020-11-23, 2021-06-28, 2022-02-07, 2022-09-05, *2023-05-08*],
    [Box–Cox ($lambda = 0.288$)], [Variance], [19.83], [$2.4 times 10^(-4)$], [$2.6 times 10^(-4)$], [2], [2021-07-26, 2022-02-21],
  )
]

#figure(
  image("output/covid_stationarity/2_transformed.png", width: 98%),
  caption: [Box–Cox transformed weekly cases ($lambda = 0.288$ on `cases + 1`) with Bai–Perron trend break dates (red dashed lines). Note the sharp vertical cliff on 2023-05-08 caused by the post-May reporting cutoff.]
)

#callout(
  "Why did the variance break test strengthen after Box–Cox?",
  navy,
  tint,
  [
    On the raw count scale, the 5.65M Omicron spike dwarfs everything else, making the May 2023 drop from 93k to 0 look minor. Once Box–Cox compresses the upper tail ($lambda = 0.288$), active weeks span `[16, 304]` (and stay above `90` after March 2020)—turning the sudden drop from approx. 90 to *exact 0* on `2023-05-15` into a sharp structural cliff (`sup-F = 404.81`) and creating a *zero-variance flat tail* for the final 33 weeks. Note also that OLS-based Bai–Perron and sup-$F$ tests on a unit-root (`I(1)`) series can produce spurious breaks (Nunes, Kuan & Newbold 1995), so level break dates on the `n = 200` series should be read as descriptive.
  ]
)

*Interpretation of genuine epidemiological breaks:* Excluding the May 2023 reporting artifact, the remaining break dates map closely onto major US pandemic transitions—late Nov 2020 (Winter surge onset), late Jun/Jul 2021 (Delta wave onset), early Feb 2022 (Omicron peak collapse), and Sep 2022 (post-BA.5 transition toward endemic decline).

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 3: Steps 3–6 — Unit-Root Tests, Decision & Final Series
// ---------------------------------------------------------------------------
= 3. Steps 3–6: Unit-Root Tests, Stationarity Decision & Final Series

On the 200-week Box–Cox series (`level`), *0 of 3* stationarity voters support stationarity, and the Zivot–Andrews test (allowing one endogenous break in both level and trend) also fails to reject the unit root at 5%. Following the decision table, the series is classified as *stochastic* and *first-differenced (`diff1`)*—matching `forecast::ndiffs()` ($d = 1$). After one difference, every test agrees the series is stationary.

#block(breakable: false, above: 6pt, below: 8pt)[
  #set text(size: 8.6pt)
  #table(
    columns: (1.35fr, 1.15fr, 1.15fr, 0.65fr, 0.85fr, 0.85fr, 1.1fr, 0.95fr),
    inset: 4.8pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (left, right, right, right, right, right, right, left),
    ..([Series], [ADF (trend)\ cv = −3.43], [ADF (drift)\ cv = −2.88], [PP $p$], [KPSS\ (level) $p$], [KPSS\ (trend) $p$], [ZA stat\ cv = −5.08], [ZA Break\ Date]).map(
      h => text(fill: white, weight: "bold", size: 8.2pt)[#h]
    ),
    [`level` (Box–Cox)], [−3.010 (NR)], [−1.989 (NR)], [0.361], [0.010], [0.010], [−4.683 (NR)], [2021-11-22],
    [`diff1` (Final)], [*−6.229 (R)*], [*−6.143 (R)*], [*0.010*], [*0.100*], [*0.100*], [*−6.819 (R)*], [2022-01-10],
  )
  #v(2pt)
  #text(size: 8pt, fill: slate)[Note: R = rejects $H_0$ (unit root) at $alpha = 0.05$; NR = fails to reject. KPSS $H_0$ is stationarity ($p = 0.100$ indicates $p >= 0.10$, stationarity not rejected).]
]

#figure(
  image("output/covid_stationarity/6_final_series.png", width: 98%),
  caption: [Final first-differenced series (`diff1`, $n = 199$). All trend and variance breaks vanish; only one mean break remains at 2022-01-10 (Omicron peak), alongside the artificial −90 cliff spike in May 2023.]
)

*Post-differencing structural break diagnostics (Step 6):*
#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.6pt)
  #table(
    columns: (1.1fr, 0.8fr, 0.9fr, 0.9fr, 0.6fr, 1.2fr, 2.1fr),
    inset: 4.5pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (left, right, right, right, center, left, left),
    ..([Spec (`diff1`)], [sup-$F$], [sup-$F$ $p$], [CUSUM $p$], [$hat(m)$], [Break Date], [95% CI]).map(
      h => text(fill: white, weight: "bold", size: 8.3pt)[#h]
    ),
    [Mean], [12.93], [0.0068], [0.0045], [1], [2022-01-10], [`[2021-02-15, 2022-10-03]`],
    [Trend], [10.01], [0.0960], [0.6270], [0], [—], [—],
    [Variance], [1.79], [0.8430], [0.8430], [0], [—], [—],
  )
]

- *Trend & variance breaks resolved:* Both trend ($p = 0.096$) and variance ($p = 0.843$) tests are comfortably non-significant after first differencing.
- *Single remaining mean break:* Located exactly at the Omicron peak (*2022-01-10*), separating the net positive-growth phase before Omicron from the net downward drift after Omicron.
- *Visual red flag in `diff1`:* Notice the extreme single-week negative spike near *−90* in mid-May 2023 followed by 32 exact zeros—a direct footprint of the reporting cutoff that motivates the sensitivity check below.

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 4: Section 4 — Critical Sensitivity Check & Recommendations
// ---------------------------------------------------------------------------
= 4. Critical Sensitivity Check: Active Reporting Window ($n = 167$)

Because the initial time plot exposed 33 imputed zero weeks after US reporting halted (`2023-05-15` to `2023-12-25`), we re-ran the identical test battery on the *active reporting window* (`2020-03-02` to `2023-05-08`, $n = 167$ full weeks, zero `NA`s, minimum = 391 cases/week). The contrast completely changes the stationarity conclusion:

#block(breakable: false, above: 6pt, below: 10pt)[
  #set text(size: 8.7pt)
  #table(
    columns: (2.0fr, 2.25fr, 2.25fr),
    inset: 5.5pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (left, left, left),
    ..([Diagnostic Item], [Full Window (`2020-03` – `2023-12`, $n = 200$)], [Active Window (`2020-03` – `2023-05`, $n = 167$)]).map(
      h => text(fill: white, weight: "bold", size: 8.5pt)[#h]
    ),
    [Zero weeks / `NA`s coerced], [33 consecutive zeros at end (225 daily `NA`s)], [0 zeros, 0 `NA`s (min = 391 cases/week)],
    [Raw breaks ($p < 0.05$)], [Mean (3), Trend (3), Variance (2)], [Mean (2), Trend (3); Variance borderline ($p = 0.079$)],
    [Box–Cox $lambda$ (Guerrero / MLE)], [0.288 (pulled up by 33 zeros)], [*0.194* (Guerrero) / *0.200* (log-lik MLE)],
    [ADF (drift) on Box–Cox level], [−1.989 (fail to reject; cv = −2.88)], [*−4.396 (rejects unit root)*],
    [ADF (trend) on Box–Cox level], [−3.010 (fail to reject; cv = −3.43)], [*−4.432 (rejects unit root)*],
    [Phillips–Perron $p$ / KPSS (level) $p$], [PP = 0.361 / KPSS = 0.010], [*PP = 0.039 / KPSS = 0.100*],
    [Stationarity verdict (level)], [*Stochastic* → forces `diff1`], [*Mixed / level-stationary* (3/3 level votes; KPSS-trend $p=0.01$, ZA NR)],
    [Spurious May 2023 break?], [Yes (`2023-05-08`, sup-$F = 404.8$)], [Eliminated; breaks align purely with COVID waves],
  )
]

*Why does truncating at May 2023 change the unit-root verdict?*
Epidemiologically, COVID-19 waves do not wander like a random walk—each wave rises and reverts. When 33 fake zeros are appended to the end of the sample, the series drops permanently to zero and stays stuck there, mimicking a non-stationary permanent shift (`I(1)` behavior). Once those 33 unrecorded weeks are excluded (`7_active_window_sensitivity.csv`), the three level-stationarity voters (ADF drift, PP, KPSS level) pass, though trend-stationarity evidence remains mixed (KPSS-trend rejects at $p = 0.01$ and Zivot–Andrews fails to reject at $-4.50$ vs. $-5.08$). In forecasting, `auto.arima()` selects $d$ automatically, while ETS and Theta handle non-stationary levels natively.

#callout(
  "Recommendations for the COVID Forecasting Notebook",
  crimson,
  alertbg,
  [
    1. *Truncate the US COVID sample at `2023-05-14` ($n = 167$ full weeks) in `real_data_covid_forecast/covid_horizon_forecasting.Rmd`.* Evaluating forecasting models over 33 weeks of imputed zeros after CDC reporting ended would corrupt RMSE/MAE and Diebold–Mariano tests.
    2. *Treat the active window as the main analysis* and report the 33-week zero tail as a brief data-cleaning note.
    3. *Estimate Box–Cox $lambda$ on the training set only* (`1:104`, yielding $lambda = 0.198$ in the forecasting notebook) to prevent look-ahead leakage.
    4. *Two diagnostic script details:* `tseries::pp.test()` includes a linear trend by default (`yt ~ 1 + tt + yt1`), whereas `ADF(drift)` and `KPSS(level)` test level stationarity; and `detrend_with_breaks()` in `03_covid_breaks_stationarity.Rmd` has been updated to `t > b` and `pmax(t - b, 0)` to align with `strucchange::breakpoints()`'s segment boundary convention.
  ]
)
