#set document(
  title: "WTI Crude Oil (Stationary Returns): Within-Break Regime Fitting & Regime-Combination Report",
  author: "STAT 568 — Empirical Forecasting Report",
)

#set page(
  paper: "a4",
  margin: (top: 14mm, bottom: 14mm, left: 14mm, right: 14mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.1pt, fill: rgb("#5a6778"))
      STAT 568 — WTI Crude Oil: Within-Break Regime Fitting & Combination (Stationary Returns)
      #h(1fr)
      Horizon Winners & Error Report
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    ]
  },
  footer: context [
    #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    #v(-4pt)
    #set text(size: 8.1pt, fill: rgb("#5a6778"))
    Notebook: `real_data_wti_regime_combo/wti_regime_combo_pipeline.Rmd` · Input: Stationary `diff(log(WTI))`
    #h(1fr)
    Page #counter(page).display("1 / 1", both: true)
  ],
)

#set text(font: ("Helvetica Neue", "Arial"), size: 9.0pt, fill: rgb("#1a202c"))
#set par(justify: true, leading: 0.56em)
#set list(spacing: 0.36em)

#let navy    = rgb("#1E2D40")
#let crimson = rgb("#b32425")
#let teal    = rgb("#0f766e")
#let slate   = rgb("#4a5568")
#let tint    = rgb("#f1f5f9")

#show heading.where(level: 1): it => block(above: 9pt, below: 5pt, sticky: true)[
  #set text(size: 11.1pt, weight: "bold", fill: navy)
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
  inset: (x: 9pt, y: 6pt),
  radius: (right: 3pt),
  above: 5pt,
  below: 7pt,
)[
  #text(weight: "bold", fill: accent, size: 9.1pt)[#title]
  #v(2pt)
  #body
]

// ---------------------------------------------------------------------------
// PAGE 1: Banner, Executive Summary & Disjoint Regime Characterization
// ---------------------------------------------------------------------------
#block(
  width: 100%,
  fill: navy,
  inset: (x: 13pt, y: 10pt),
  radius: 4pt,
  below: 8pt,
)[
  #text(fill: rgb("#cbd5e1"), size: 8.0pt, tracking: 0.6pt, weight: "bold")[
    STAT 568 · STANDALONE REGIME-COMBINATION PIPELINE · WTI CRUDE OIL (STATIONARY LOG-RETURNS)
  ]
  #v(2pt)
  #text(fill: white, size: 12.2pt, weight: "bold", hyphenate: false)[
    Fitting Models Inside Each Structural Break Regime & Combining Them ($h = 1, 4, 8$)
  ]
  #v(2pt)
  #text(fill: rgb("#e2e8f0"), size: 8.4pt)[
    Strictly stationary input `diff(log(WTI))` (`ADF = −17.95`) · Leak-free recursive Bai–Perron breaks (`h_min = 26` wks) · Test: 2022–2024 ($n = 156$)
  ]
]

#callout(
  "Executive Summary — Within-Break Stationary Return Modeling & Combination",
  navy,
  tint,
  [
    - *Main result — no regime-combination strategy significantly beats the naive random walk:* Across all 35 model × strategy pairs, Naive ranks 1st at $h = 1$ (`0.0415`) and $h = 4$ (`0.0784`), and `Theta [Regime_InvVar]` edges past Naive only at $h = 8$ (`0.1099` vs. `0.1104`, −0.4%, DM $p = 0.855$).
    - *Why `Regime_InvVar` matches the RW:* Weighting disjoint regimes by $w_r prop 1 / hat(sigma)_r^2$ assigns the April 2020 crash regime (`R3`, SD $= 49.5\%$/wk) only `0.1%` weight while placing large weight on calm regimes (`R1: 27.8%`, `R6: 26.5%`). Because weights reflect in-sample return variance rather than forecast accuracy, `Regime_InvVar` acts as shrinkage toward zero return (the random walk).
    - *Separating Prophet's gain:* Moving Prophet from `I(1)` log-levels (`0.1533 / 0.1784 / 0.2125`) to stationary weekly log-returns with `Recursive_Full` accounts for most of the gain (`0.0419 / 0.0824 / 0.1239`: −72.7%, −53.8%, −41.7%). Adding `Regime_InvVar` on top of stationary `Recursive_Full` adds a further non-significant −0.6%, −3.9%, and −9.7% (`0.0416 / 0.0792 / 0.1119`; DM $p = 0.675, 0.490, 0.377$).
  ]
)

= 1. Architecture & Within-Regime Stationary Characterization

Before any model is estimated, weekly WTI prices (`2018–2024`, $n = 365$) are transformed into strictly stationary weekly log-returns $r_t = Delta log(P_t)$ (`ADF = −17.95`, `PP p = 0.01`, `KPSS p = 0.10`). At every forecast origin $t in {209, dots, 364}$, Bai–Perron detects breaks *recursively on `1:t`* (refreshed quarterly, minimum regime length 26 weeks). Note that break dates are detected on `log(price)` levels (as descriptive regime partitions) rather than on return mean/variance. Each base model (*ARIMA*, *ETS*, *Theta*, *Prophet*) is fitted *inside every disjoint regime* $D_1, dots, D_R$ on $r_(D_r)$: historical ARIMA/ETS parameters are refiltered through recent returns up to $t$, whereas historical-regime Theta and Prophet forecasts are kept at their fixed within-regime forecast `reg_obj$fc`. Strategies include *`Regime_Equal`*, *`Regime_Recency`* ($w_r prop 0.5^(R-r)$), *`Regime_InvVar`* ($w_r prop 1 / hat(sigma)_r^2$), *`Current_Regime`*, and *`PostBreak_AveW`* (post-break window averaging, adapted from Pesaran & Pick 2011). Predicted returns are cumulated from $y_t$: $hat(y)_(t+h|t) = y_t + sum_(k=1)^h hat(r)_(t+k|t)$, with `exp()` evaluating median USD forecasts.

#figure(
  image("output/0_disjoint_regimes.png", width: 80%),
  caption: [Disjoint Bai–Perron regimes ($h_min = 26$ weeks) on `log(WTI)`. Notice how Regime `R3` (`2019-11-15` to `2020-05-08`) cleanly isolates the COVID-19 oil collapse into a single separate segment.]
)

#block(breakable: false, above: 3pt, below: 2pt)[
  #set text(size: 7.9pt)
  #table(
    columns: (0.45fr, 2.05fr, 0.52fr, 0.72fr, 0.85fr, 0.80fr, 0.78fr, 0.65fr, 0.58fr, 0.78fr),
    inset: 3.1pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row == 3 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, right, right, right, right, right, right, right, center),
    ..([Reg], [Date Span], [Weeks], [Mean\ (USD)], [Mean Ret\ (%/wk)], [SD Ret\ (%/wk)], [Inv-Var\ Wt (%)], [ADF\ (ret)], [KPSS\ $p$], [In-Regime\ ARIMA]).map(
      h => text(fill: white, weight: "bold", size: 7.7pt)[#h]
    ),
    [R1], [2018-01-05 – 2018-11-02], [44], [\$67.27], [+0.136], [3.17], [27.8%], [−4.63], [0.10], [(0,0,0)],
    [R2], [2018-11-09 – 2019-11-08], [53], [\$56.02], [−0.260], [3.93], [18.1%], [−4.79], [0.10], [(0,0,1)],
    [*R3*], [*2019-11-15 – 2020-05-08*], [*26*], [*\$43.61*], [*−3.393*], [*49.53*], [*0.1%*], [−1.44], [0.10], [(0,0,1)],
    [R4], [2020-05-15 – 2022-07-01], [112], [\$67.58], [+1.387], [4.83], [12.0%], [−4.96], [0.10], [(0,0,0)],
    [R5], [2022-07-08 – 2023-07-21], [55], [\$80.87], [−0.697], [4.25], [15.5%], [−6.11], [0.10], [(0,0,0)],
    [R6], [2023-07-28 – 2024-12-27], [75], [\$77.99], [−0.093], [3.25], [26.5%], [−5.91], [0.10], [(0,0,0)],
  )
]

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 2: Horizon h = 1 Week Ahead
// ---------------------------------------------------------------------------
= 2. Horizon $h = 1$ Week Ahead ($n = 156$ Evaluation Weeks)

#figure(
  image("output/plot_h1_regime_forecasts.png", width: 97%),
  caption: [Reconstructed USD/barrel forecasts at $h = 1$ from stationary log-return models. All top models—including `Prophet [Regime_InvVar]` (`0.0416`)—track actual WTI closely with MAPE approx. `3.22%`.]
)

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.0pt)
  #table(
    columns: (0.40fr, 0.90fr, 1.15fr, 0.68fr, 0.68fr, 0.66fr, 0.72fr, 0.70fr, 0.62fr, 0.64fr, 0.72fr, 0.72fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row <= 2 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, left, right, right, right, right, right, right, right, right, right),
    ..([Rk], [Model], [Strategy], [RMSE\ (ret)], [RMSE\ (log)], [MAE\ (log)], [RMSE\ (USD)], [MAE\ (USD)], [MAPE\ (%)], [sMAPE\ (%)], [DM $p$\ vs Rec], [DM $p$\ vs RW]).map(
      h => text(fill: white, weight: "bold", size: 7.5pt)[#h]
    ),
    [*1*], [*Naive*], [*Naive_RW*], [*0.0415*], [*0.0415*], [*0.0321*], [*\$3.68*], [*\$2.74*], [*3.22*], [*3.21*], [—], [—],
    [*2*], [*Theta*], [*Regime_InvVar*], [*0.0416*], [*0.0416*], [*0.0321*], [*\$3.70*], [*\$2.74*], [*3.22*], [*3.21*], [0.381], [0.735],
    [3], [Super_Combo], [Recursive_Full], [0.0416], [0.0416], [0.0321], [\$3.70], [\$2.74], [3.23], [3.21], [—], [0.830],
    [4], [ETS], [Recursive_Full], [0.0416], [0.0416], [0.0321], [\$3.70], [\$2.74], [3.22], [3.21], [—], [0.399],
    [5], [Prophet], [Regime_InvVar], [0.0416], [0.0416], [0.0324], [\$3.70], [\$2.75], [3.24], [3.23], [0.675], [0.311],
    [6], [Super_Combo], [PostBreak_AveW], [0.0418], [0.0418], [0.0321], [\$3.73], [\$2.74], [3.23], [3.21], [0.584], [0.561],
    [7], [Super_Combo], [Regime_InvVar], [0.0418], [0.0418], [0.0321], [\$3.72], [\$2.74], [3.22], [3.21], [0.718], [0.403],
    [10], [ARIMA], [Regime_Equal], [0.0419], [0.0419], [0.0323], [\$3.72], [\$2.75], [3.24], [3.23], [0.158], [0.137],
    [14], [ARIMA], [Regime_InvVar], [0.0421], [0.0421], [0.0320], [\$3.77], [\$2.73], [3.22], [3.20], [0.320], [0.221],
    [16], [ARIMA], [PostBreak_AveW], [0.0422], [0.0422], [0.0330], [\$3.74], [\$2.80], [3.31], [3.30], [*0.016*], [0.442],
    [25], [ETS], [Rolling_52], [0.0425], [0.0425], [0.0331], [\$3.81], [\$2.82], [3.33], [3.31], [0.214], [0.088],
    [35], [Theta], [Current_Regime], [0.0436], [0.0436], [0.0342], [\$3.86], [\$2.90], [3.43], [3.42], [0.119], [0.048],
  )
]

*Findings at $h = 1$:*
- *Best specification:* `Naive_RW` (`0.0415`) ranks 1st; `Theta [Regime_InvVar]` (`0.0416`, DM $p = 0.735$), `Super_Combo [Recursive_Full]` (`0.0416`), `ETS [Recursive_Full]` (`0.0416`), and `Prophet [Regime_InvVar]` (`0.0416`) are statistically indistinguishable from Naive.
- *Returns vs. levels for Prophet:* Switching Prophet to stationary returns (`Recursive_Full` = `0.0419`) accounts for almost the entire reduction from non-stationary `Prophet (recursive)` (`0.1533`); `Regime_InvVar` trims a further 0.6% (`0.0416`, DM $p = 0.675$).
- *Single-regime variance:* `Current_Regime` (`0.0428–0.0436`) and `Rolling_52` on returns (`0.0425–0.0433`) underperform pooled strategies because short return windows have higher mean-return estimation variance.

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 3: Horizon h = 4 Weeks Ahead
// ---------------------------------------------------------------------------
= 3. Horizon $h = 4$ Weeks Ahead ($n = 153$ Evaluation Weeks)

#figure(
  image("output/plot_h4_regime_forecasts.png", width: 97%),
  caption: [Reconstructed USD/barrel forecasts at $h = 4$. `Regime_InvVar` sweeps ranks 2, 3, 4, and 6 (`Theta 0.0785`, `Prophet 0.0792`, `Super_Combo 0.0793`, `ARIMA 0.0794`), staying tightly aligned with Naive (`0.0784`).]
)

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.0pt)
  #table(
    columns: (0.40fr, 0.90fr, 1.15fr, 0.68fr, 0.68fr, 0.66fr, 0.72fr, 0.70fr, 0.62fr, 0.64fr, 0.72fr, 0.72fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row <= 2 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, left, right, right, right, right, right, right, right, right, right),
    ..([Rk], [Model], [Strategy], [RMSE\ (ret)], [RMSE\ (log)], [MAE\ (log)], [RMSE\ (USD)], [MAE\ (USD)], [MAPE\ (%)], [sMAPE\ (%)], [DM $p$\ vs Rec], [DM $p$\ vs RW]).map(
      h => text(fill: white, weight: "bold", size: 7.5pt)[#h]
    ),
    [*1*], [*Naive*], [*Naive_RW*], [*0.0415*], [*0.0784*], [*0.0631*], [*\$6.93*], [*\$5.40*], [*6.33*], [*6.31*], [—], [—],
    [*2*], [*Theta*], [*Regime_InvVar*], [*0.0416*], [*0.0785*], [*0.0635*], [*\$6.95*], [*\$5.44*], [*6.37*], [*6.35*], [0.289], [0.963],
    [3], [Prophet], [Regime_InvVar], [0.0415], [0.0792], [0.0640], [\$6.97], [\$5.46], [6.39], [6.40], [0.490], [0.528],
    [4], [Super_Combo], [Regime_InvVar], [0.0417], [0.0793], [0.0640], [\$7.04], [\$5.49], [6.44], [6.39], [0.707], [0.615],
    [5], [ETS], [Recursive_Full], [0.0416], [0.0793], [0.0638], [\$7.04], [\$5.48], [6.43], [6.37], [—], [0.363],
    [6], [ARIMA], [Regime_InvVar], [0.0418], [0.0794], [0.0640], [\$7.07], [\$5.50], [6.47], [6.39], [0.945], [0.586],
    [7], [ARIMA], [Recursive_Full], [0.0427], [0.0796], [0.0655], [\$7.05], [\$5.61], [6.57], [6.54], [—], [0.588],
    [8], [ARIMA], [Regime_Equal], [0.0418], [0.0797], [0.0644], [\$7.08], [\$5.54], [6.52], [6.43], [0.974], [0.463],
    [10], [Super_Combo], [Recursive_Full], [0.0419], [0.0800], [0.0643], [\$7.16], [\$5.56], [6.52], [6.43], [—], [0.532],
    [11], [Super_Combo], [Regime_Equal], [0.0417], [0.0801], [0.0650], [\$7.03], [\$5.52], [6.44], [6.49], [0.975], [0.423],
    [22], [Theta], [Recursive_Full], [0.0422], [0.0833], [0.0680], [\$7.41], [\$5.88], [6.91], [6.80], [—], [0.342],
    [35], [Prophet], [Rolling_52], [0.0426], [0.0929], [0.0764], [\$8.49], [\$6.56], [7.80], [7.63], [0.056], [0.025],
  )
]

*Findings at $h = 4$:*
- *Best specification:* `Naive_RW` (`0.0784`) ranks 1st; `Theta [Regime_InvVar]` (`0.0785`, DM $p = 0.963$), `Prophet [Regime_InvVar]` (`0.0792`, DM $p = 0.528$), and `Super_Combo [Regime_InvVar]` (`0.0793`, DM $p = 0.615$) sit just above Naive.
- *Decomposing Prophet's improvement:* Stationary returns (`Recursive_Full` = `0.0824`) cut non-stationary `Prophet (recursive)` (`0.1784`) by −53.8%; `Regime_InvVar` adds a further non-significant −3.9% (`0.0792`, DM $p = 0.490$).
- *Why `Regime_InvVar` outperforms `Regime_Equal` and `Current_Regime`:* `Regime_Equal` gives equal weight to crash regime `R3` (mean `−3.39%/wk`), while `Current_Regime` (`0.0897–0.0906`) accumulates drift from short post-break return means.

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 4: Horizon h = 8 Weeks Ahead
// ---------------------------------------------------------------------------
= 4. Horizon $h = 8$ Weeks Ahead ($n = 149$ Evaluation Weeks)

#figure(
  image("output/plot_h8_regime_forecasts.png", width: 97%),
  caption: [Reconstructed USD/barrel forecasts at $h = 8$. *`Theta [Regime_InvVar]`* (red solid) beats Naive outright (`Log RMSE = 0.1099`, `USD RMSE = $9.69/bbl`), while `Prophet [Regime_InvVar]` (`0.1119`) places rank 4 overall.]
)

#block(breakable: false, above: 4pt, below: 6pt)[
  #set text(size: 8.0pt)
  #table(
    columns: (0.40fr, 0.90fr, 1.15fr, 0.68fr, 0.68fr, 0.66fr, 0.72fr, 0.70fr, 0.62fr, 0.64fr, 0.72fr, 0.72fr),
    inset: 3.6pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if row == 1 { rgb("#fef2f2") } else if calc.odd(row) { white } else { tint },
    align: (center, left, left, right, right, right, right, right, right, right, right, right),
    ..([Rk], [Model], [Strategy], [RMSE\ (ret)], [RMSE\ (log)], [MAE\ (log)], [RMSE\ (USD)], [MAE\ (USD)], [MAPE\ (%)], [sMAPE\ (%)], [DM $p$\ vs Rec], [DM $p$\ vs RW]).map(
      h => text(fill: white, weight: "bold", size: 7.5pt)[#h]
    ),
    [*1*], [*Theta*], [*Regime_InvVar*], [*0.0419*], [*0.1099*], [*0.0900*], [*\$9.69*], [*\$7.70*], [*9.10*], [*8.98*], [0.246], [0.855],
    [2], [Naive], [Naive_RW], [0.0419], [0.1104], [0.0895], [\$9.74], [\$7.65], [9.04], [8.93], [—], [—],
    [3], [ARIMA], [Recursive_Full], [0.0419], [0.1110], [0.0903], [\$9.80], [\$7.72], [9.13], [9.01], [—], [0.616],
    [4], [Prophet], [Regime_InvVar], [0.0420], [0.1119], [0.0908], [\$9.81], [\$7.72], [9.09], [9.07], [0.377], [0.654],
    [5], [Super_Combo], [Regime_InvVar], [0.0420], [0.1127], [0.0923], [\$10.00], [\$7.93], [9.39], [9.22], [0.452], [0.430],
    [6], [ETS], [Recursive_Full], [0.0420], [0.1132], [0.0915], [\$10.06], [\$7.87], [9.34], [9.13], [—], [0.315],
    [7], [ARIMA], [Regime_InvVar], [0.0420], [0.1132], [0.0921], [\$10.08], [\$7.96], [9.48], [9.20], [0.579], [0.542],
    [9], [Super_Combo], [Regime_Equal], [0.0420], [0.1139], [0.0947], [\$9.88], [\$7.98], [9.35], [9.45], [0.801], [0.505],
    [12], [Super_Combo], [Recursive_Full], [0.0422], [0.1167], [0.0939], [\$10.53], [\$8.16], [9.70], [9.37], [—], [0.352],
    [22], [Prophet], [Recursive_Full], [0.0423], [0.1239], [0.1021], [\$11.09], [\$8.84], [10.42], [10.17], [—], [0.391],
    [26], [Theta], [Recursive_Full], [0.0422], [0.1260], [0.1027], [\$11.30], [\$8.90], [10.46], [10.17], [—], [0.273],
    [35], [Theta], [Rolling_52], [0.0427], [0.1477], [0.1200], [\$13.68], [\$10.35], [12.31], [11.96], [0.086], [0.029],
    [36], [Prophet], [Rolling_52], [0.0427], [0.1534], [0.1229], [\$14.43], [\$10.65], [12.70], [12.23], [0.059], [0.022],
  )
]

*Findings at $h = 8$:*
- *Marginal edge over Naive (not significant):* *`Theta [Regime_InvVar]`* ranks 1st (`0.1099`, `$9.69/bbl`) — 0.4% below `Naive_RW` (`0.1104`, `$9.74/bbl`, DM $p = 0.855$). Its −12.8% gain over `Theta [Recursive_Full]` (`0.1260`, DM $p = 0.246$) occurs largely because `Theta [Recursive_Full]` accumulates drift on returns and is itself worse than Naive.
- *Prophet & Super_Combo at $h = 8$:* Stationary `Prophet [Recursive_Full]` (`0.1239`) is −41.7% below non-stationary `Prophet (recursive)` (`0.2125`); `Regime_InvVar` adds a further non-significant −9.7% (`0.1119`, DM $p = 0.377$, rank 4). `Super_Combo [Regime_InvVar]` (`0.1127`) is −3.4% vs. `Recursive_Full` (DM $p = 0.452$).
- *Short return windows accumulate drift:* Multiplying noisy short-window return means over 8 weeks hurts `Current_Regime` (`0.142`) and `Rolling_52` (`0.148–0.153`, DM $p <= 0.029$ vs. Naive).

#pagebreak()

// ---------------------------------------------------------------------------
// PAGE 5: Cross-Strategy Plot, Error Trajectories & Pipeline Comparison
// ---------------------------------------------------------------------------
= 5. Cross-Strategy Diagnostics & Comparison: Log-Level vs. Stationary Regime-Combo

#figure(
  image("output/plot_rmse_regime_strategies.png", width: 77%),
  caption: [Reconstructed Log-Price RMSE across all 7 strategies and 5 models (all fitted strictly on stationary `diff(log(WTI))`). `Regime_InvVar` (leftmost group) pulls `Theta`, `Prophet`, and `Super_Combo` close to the Naive floor (red dashed; only `Theta` at $h = 8$ is slightly below Naive).]
)

#figure(
  image("output/plot_errors_regime_winners.png", width: 64%),
  caption: [USD/barrel forecast error trajectories (`Actual − Predicted`) for the top strategy at each horizon. Errors remain unbiased across 2023–2024 after the unpredictable Feb–Jun 2022 geopolitical spike.]
)

#block(breakable: false, above: 2pt, below: 3pt)[
  #set text(size: 7.8pt)
  #table(
    columns: (1.45fr, 0.72fr, 0.98fr, 0.98fr, 0.98fr, 1.05fr),
    inset: 3.1pt,
    stroke: (x: none, y: 0.4pt + rgb("#cbd5e1")),
    fill: (_, row) => if row == 0 { navy } else if calc.odd(row) { white } else { tint },
    align: (left, center, right, right, right, right),
    ..([Model Family], [Horizon], [Log-Level\ Recursive], [Stationary\ `Recursive_Full`], [Stationary\ `Regime_InvVar`], [InvVar vs. Stat.\ Rec (DM $p$)]).map(
      h => text(fill: white, weight: "bold", size: 7.5pt)[#h]
    ),
    [*Prophet*], [$h = 1$], [0.1533], [0.0419 (−72.7%)], [0.0416], [−0.6% (0.675)],
    [*Prophet*], [$h = 4$], [0.1784], [0.0824 (−53.8%)], [0.0792], [−3.9% (0.490)],
    [*Prophet*], [$h = 8$], [0.2125], [0.1239 (−41.7%)], [0.1119], [−9.7% (0.377)],
    [*Theta*], [$h = 8$], [0.1138], [0.1260 (+10.7%)], [0.1099], [−12.8% (0.246)],
    [*Super_Combo*], [$h = 8$], [0.1224], [0.1167 (−4.7%)], [0.1127], [−3.4% (0.452)],
    [*ETS*], [$h = 8$], [0.1121], [0.1132 (+1.0%)], [0.1256], [+11.0% (0.068)],
  )
]

#callout(
  "Key Methodological Conclusions for STAT 568 Chapter 5",
  teal,
  tint,
  [
    1. *Stationarity drives most of Prophet's gain:* Switching WTI from `I(1)` `log(price)` to stationary `diff(log(price))` accounts for the bulk of Prophet's error drop (`−72.7% / −53.8% / −41.7%` under `Recursive_Full`), while `Regime_InvVar` adds a smaller, non-significant −0.6% to −9.7% (`DM p = 0.38–0.68`).
    2. *`Regime_InvVar` functions as variance-weighted shrinkage toward zero return:* Downweighting the April 2020 crash (`0.1%`) and pooling calm regimes pulls multi-step return forecasts toward 0, avoiding the drift accumulation seen in `Current_Regime` and `Rolling_52` returns.
    3. *Comparison against the Random Walk:* `ETS (rolling_52)` on `log(price)` (`0.0414 / 0.0782 / 0.1095`, DM $p = 0.750 / 0.512 / 0.309$) and `Theta [Regime_InvVar]` on stationary returns (`0.0416 / 0.0785 / 0.1099`, DM $p = 0.735 / 0.963 / 0.855$) both match the Random Walk (`0.0415 / 0.0784 / 0.1104`); `Theta [Regime_InvVar]` improves on RW only at $h = 8$, by 0.4% ($p = 0.855$).
  ]
)
