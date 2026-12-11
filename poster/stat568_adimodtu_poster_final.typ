// STAT 568 & AdımODTÜ poster v3, A0 portrait (841 x 1189 mm). Styled version.
// Reading order: header -> 1 idea -> 2 SIMULATION (blue band) -> 3 REAL DATA (orange band) -> conclusion (navy band)
// Compile from the stat568 folder:
//   /Applications/RStudio.app/Contents/Resources/app/quarto/bin/tools/aarch64/typst compile --root . poster/stat568_adimodtu_poster_final.typ poster/stat568_adimodtu_poster_final.pdf
// AdımODTÜ logo: save as poster/adimodtu_logo.png and set  #let adim_logo = image("/poster/adimodtu_logo.png", height: 26mm)

#set document(title: "Adaptive Univariate Forecasting Under Structural Breaks", author: "İdil Bükre Tuzkaya")

#let ink    = rgb("#1a1d21")
#let ink2   = rgb("#5a626b")
#let navy   = rgb("#14253a")      // primary: deep navy
#let blue   = rgb("#2b6a99")      // simulation accent: steel blue
#let orange = rgb("#d0202f")      // real-data accent: METU red
#let accent = rgb("#e63946")      // hero / header accent: red
#let rule   = rgb("#e1e4e8")
#let tint   = rgb("#f4f6f8")
#let simbg  = rgb("#e8eef4")
#let realbg = rgb("#f8ecec")
#let herobg = rgb("#14253a")
#let heroink = white
#let herosub = rgb("#c9d4e0")
#let headsub = rgb("#c9d4e0")
#let headrule = rgb("#4a5d75")
#let cardline = rgb("#d9dee4")
#let herodot = rgb("#e63946")
#let herodotink = white
#let gap = 14mm
#let mx = 28mm

#set page(width: 841mm, height: 1189mm, fill: rgb("#f4f6f8"), margin: 0mm)
#set text(font: ("Helvetica Neue", "Inter", "Arial"), size: 19pt, fill: ink, lang: "en")
#set par(leading: 0.55em, justify: false)
#set list(spacing: 0.7em, indent: 0pt, body-indent: 6pt, marker: text(fill: blue)[•])
#set block(spacing: 0mm)

// full-width colour band
#let band(fill: white, top: 13mm, bottom: 13mm, body) = block(width: 100%, fill: fill,
  inset: (x: mx, top: top, bottom: bottom), body)

// section header: huge number, title, lede; accent colour per part
#let section(num, title, lede, col: navy, tag: none) = block(width: 100%, below: 4mm)[
  #grid(columns: (auto, 1fr, auto), column-gutter: 6mm, align: (left + horizon, left + horizon, right + horizon),
    text(fill: col, weight: "bold", size: 64pt, tracking: -2pt, top-edge: "cap-height", bottom-edge: "baseline")[#num],
    [
      #text(fill: navy, weight: "bold", size: 36pt, tracking: -0.5pt)[#title] \
      #v(-1.5mm)
      #text(fill: ink2, size: 19pt)[#lede]
    ],
    if tag != none { box(fill: col, radius: 20mm, inset: (x: 9mm, y: 4mm),
      text(fill: white, weight: "bold", size: 17pt, tracking: 1.5pt)[#upper(tag)]) },
  )
]

#let label(t, col: blue) = text(fill: col, weight: "bold", size: 17pt, tracking: 1.4pt)[#upper(t)]
#let chip(t, col) = box(fill: col, radius: 2mm, inset: (x: 5mm, y: 2.8mm),
  text(fill: white, weight: "bold", size: 18pt, tracking: 1.2pt)[#upper(t)])

// white card that holds a figure
#let card(body, accent: none, h: auto) = block(width: 100%, height: h, fill: white, radius: 4mm, clip: true,
  stroke: 1pt + cardline, inset: 0mm)[
  #if accent != none { block(width: 100%, height: 2.2mm, fill: accent) }
  #block(width: 100%, height: if h == auto { auto } else { 1fr }, inset: (x: 6mm, top: 5mm, bottom: 5mm), body)
]

#let fig(lbl, path, h, cap, col: blue) = card(accent: col)[
  #label(lbl, col: col)
  #v(2.5mm)
  #align(center, if h == auto { image(path, width: 100%) } else { image(path, height: h) })
  #v(2.5mm)
  #text(size: 15pt, fill: ink2)[#cap]
]

#let stat(big, small, col: navy) = card(accent: col)[
  #text(fill: col, weight: "bold", size: 40pt, tracking: -1pt)[#big] \
  #v(0.5mm)
  #text(size: 16.5pt, fill: ink)[#small]
]

#let adim_logo = box(fill: white, radius: 3mm, inset: (x: 7mm, y: 4mm), image("/poster/logos/adimodtu_logo_crop.png", height: 44mm))
#let adim_logo_old = box(width: 80mm, height: 26mm, radius: 3mm, fill: white,
  align(center + horizon, text(fill: ink2, size: 15pt)[AdımODTÜ logo]))

// ===========================================================================
// HEADER (navy band)
// ===========================================================================
#band(fill: navy, top: 16mm, bottom: 7mm)[
  #grid(columns: (126mm, 1fr, 126mm), align: (left + horizon, center + horizon, right + horizon),
    box(fill: white, radius: 3mm, inset: (x: 5mm, y: 5mm), image("/poster/logos/metu_logo_crop.png", width: 112mm)),
    [
      #text(fill: white, weight: "bold", size: 54pt, tracking: -1pt, hyphenate: false)[Adaptive Univariate Forecasting Under Structural Breaks]
      #v(3mm)
      #text(fill: accent, size: 25pt)[After the world changes, how much history should a forecasting model use?]
      #v(5mm)
      #text(fill: headsub, size: 21pt)[Team: #text(fill: white)[*İdil Bükre Tuzkaya*]]
      #h(5mm) #text(fill: headrule)[|] #h(5mm)
      #text(fill: headsub, size: 21pt)[Supervisor: #text(fill: white)[*Prof. Dr. Ayşen Akkaya*]]
      #h(5mm) #text(fill: headrule)[|] #h(5mm)
      #text(fill: headsub, size: 21pt)[Department of Statistics, METU]
    ],
    adim_logo,
  )
]
#block(width: 100%, height: 3mm, fill: accent)

// ===========================================================================
// HERO: the three answers, big
// ===========================================================================
#band(fill: herobg, top: 9mm, bottom: 9mm)[
  #grid(columns: (1fr, 1fr, 1fr), column-gutter: 12mm,
    ..(
      ("1", "Update the model", [A model fitted once and never updated is up to *3× worse* at $h = 1$.]),
      ("2", "Recursive by default", [Best or within 1% in *94 of 108* simulated cells. Rolling 52 wins only after steep trend breaks.]),
      ("3", "The random walk still wins", [On COVID-19 and WTI oil *no model* beats the naive forecast significantly.]),
    ).map(((n, head, txt)) => grid(columns: (auto, 1fr), column-gutter: 6mm, align: (top, top),
      box(width: 22mm, height: 22mm, radius: 50%, fill: herodot, align(center + horizon, text(fill: herodotink, weight: "bold", size: 34pt)[#n])),
      [
        #text(fill: heroink, weight: "bold", size: 33pt, tracking: -0.6pt)[#head] \
        #v(1mm)
        #text(fill: herosub, size: 19.5pt)[#txt]
      ],
    ))
  )
]


// ===========================================================================
// 1  THE IDEA (white band)
// ===========================================================================
#band(fill: white, top: 6mm, bottom: 5mm)[
  #grid(columns: (1.85fr, 1fr), column-gutter: 12mm,
    [#text(fill: orange, weight: "bold", size: 28pt, tracking: -0.5pt)[Abstract] \
     #v(1mm) #text(size: 17.5pt, fill: ink, hyphenate: false)[Structural breaks make past data misleading, yet discarding it leaves a model little to learn from. We ask how much history a univariate forecasting model should use after a break. ARIMA, ETS and Theta are compared under five estimation windows (a never-updated full sample, a recursive expanding window, and rolling windows of 26, 52 and 104 observations) at horizons of 1, 4 and 8 steps. A Monte Carlo study of an AR(1) process with mean, variance, trend and persistence breaks shows that a never-updated model is up to three times worse one step ahead, while the recursive window is best or within 1% of the best in 94 of 108 settings. A 52-observation window helps only at long horizons after steep trend breaks. On US weekly COVID-19 cases and WTI crude oil prices, no model and window significantly beats the naive random walk.]],
    block(fill: tint, radius: 3mm, inset: (x: 7mm, y: 5mm), width: 100%)[#text(fill: navy, weight: "bold", size: 28pt, tracking: -0.5pt)[Motivation] \
     #v(1mm) #text(size: 17.5pt, fill: ink, hyphenate: false)[Real series such as epidemics and oil prices switch regimes suddenly. After a break, a forecaster must choose between keeping old data (more information, but outdated) and dropping it (relevant, but scarce). Textbooks give little practical guidance on this window choice, so we test it systematically: first in a controlled simulation, then on two real series.]],
  )
]

#band(fill: rgb("#f4f6f8"), top: 8mm, bottom: 9mm)[
  #section("01", "Materials & Methods", "Which estimation window, at which horizon, for which break? Five windows × models × horizons, scored by rolling-origin RMSE and MAE.", col: navy)
  #grid(columns: (0.95fr, 1fr, 1.1fr), column-gutter: 10mm, align: (top, top, top),
    card(accent: navy, h: 124mm)[
      #label("Design", col: navy)
      #v(3mm)
      #set text(size: 19.5pt)
      #grid(columns: (46mm, 1fr), row-gutter: 6.5mm, column-gutter: 4mm,
        chip("Windows", navy),   align(horizon)[Full sample (fit once), recursive (all data so far), rolling 26 / 52 / 104],
        chip("Horizons", navy),  align(horizon)[$h = 1, 4, 8$ steps ahead],
        chip("Breaks", navy),    align(horizon)[Mean, variance, trend, persistence; dated by Bai–Perron, CUSUM],
        chip("Tests", navy),     align(horizon)[ADF, PP, KPSS, Zivot–Andrews; Diebold–Mariano vs. naive],
        chip("Metric", navy),    align(horizon)[Rolling-origin RMSE and MAE],
      )
    ],
    card(accent: navy, h: 124mm)[
      #label("The models in one line", col: navy)
      #v(3mm)
      #set text(size: 19.5pt)
      #let m(name, col, txt) = grid(columns: (34mm, 1fr), column-gutter: 4mm,
        box(fill: col, radius: 2mm, inset: (x: 3mm, y: 2.2mm), width: 100%, align(center, text(fill: white, weight: "bold", size: 15pt)[#name])),
        align(horizon, txt))
      #stack(spacing: 9mm,
        m("ARIMA",   rgb("#257de0"), [Predicts from the series' own past values and past errors.]),
        m("ETS",     rgb("#f47230"), [Exponential smoothing: recent observations get more weight.]),
        m("Theta",   rgb("#00b894"), [Smoothed level plus a damped straight-line trend.]),
        m("Prophet", rgb("#ee7fac"), [Trend that can bend at changepoints, plus seasonality.]),
        m("Combo",   rgb("#6a4ce2"), [Simple average of the four forecasts above.]),
        m("Naive",   rgb("#7d8693"), [Next value = last value. The benchmark to beat.]),
      )
    ],
    card(accent: navy, h: 124mm)[
      #align(horizon, align(center, image("/poster/fig_window_horizon_diagram.png", height: 108mm)))
    ],
  )
]

// ===========================================================================
// 2  SIMULATION (blue band)
// ===========================================================================
#band(fill: simbg, top: 8mm, bottom: 8mm)[
  #section("02", "Discussion & Results I: Simulation", "AR(1), n = 200, break at t = 100, train 1–140 · 3 models × 4 break types × 3 sizes × 3 horizons", col: blue, tag: "Controlled experiment")
  #grid(columns: (1.05fr, 1fr), column-gutter: gap,
  [
    #card(accent: blue)[
      #label("Where does a rolling window beat recursive?")
      #v(2mm)
      #align(center, image("/poster/figS1_winner_map.png", height: 200mm))
    ]
  ],
    [
      #grid(columns: (1fr, 1fr, 1fr), column-gutter: 6mm,
        stat([94/108], [cells where recursive is best or within 1% of the best rolling window], col: navy),
        stat([0/69], [cells where the never-updated full sample beats recursive at $h = 1$], col: orange),
        stat([201/207], [cells where rolling 26 is the worst updated window], col: blue),
      )
      #v(7mm)
      #card(accent: blue)[
        #label("Trend breaks: does the slope size matter?")
        #v(2mm)
        #image("/poster/figS2_trend_sweep.png", width: 100%)
      ]
    ],
  )
  #v(8mm)
  #block(width: 100%, fill: blue, radius: 4mm, inset: (x: 10mm, y: 5mm))[
    #set text(fill: white, size: 22pt)
    *Takeaway:* keep updating the model and keep all the data. A 52-week window pays off only at $h = 8$ after a steep trend change, for all three models.
  ]
]

// ===========================================================================
// 3  REAL DATA (orange band)
// ===========================================================================
#band(fill: realbg, top: 8mm, bottom: 8mm)[
  #section("03", "Discussion & Results II: Real Data", "Do the simulation rules survive two real series with real breaks? US COVID-19 cases and WTI crude oil.", col: orange, tag: "Empirical test")
  #block(width: 100%, fill: navy, radius: 4mm, inset: (x: 10mm, y: 5mm))[
    #grid(columns: (1fr, auto), align: (left + horizon, right + horizon),
      text(fill: white, weight: "bold", size: 27pt)[No model × window significantly beats the naive random walk, on either series or at any horizon.],
      box(fill: orange, radius: 20mm, inset: (x: 8mm, y: 3.5mm), text(fill: white, weight: "bold", size: 20pt)[Diebold–Mariano test: p = 0.16–0.96]),
    )
  ]
  #v(6mm)
  #grid(columns: (1fr, 1fr, 1fr), column-gutter: gap,
    fig("COVID-19 cases", "/figures/poster_real/covid_series.png", auto,
        [US weekly cases, Mar 2020 – May 2023 ($n = 167$, train 104), log scale. Orange: Bai–Perron breaks. Grey: test period.], col: orange),
    fig("WTI crude oil", "/figures/poster_real/wti_series.png", auto,
        [Weekly spot price, 2018–2024 ($n = 365$, train 209), modelled in logs. Orange: Bai–Perron breaks. Grey: test period.], col: orange),
    fig("Best model vs. naive", "/figures/poster_real/real_best_vs_naive.png", auto,
        [Gains are large for COVID-19 and tiny for oil, but *none is significant* (all DM $p > 0.15$). Rolling 52 is in the best model at 5 of 6 horizons.], col: orange),
  )
  #v(8mm)
  #grid(columns: (1fr, 1fr, 1fr), column-gutter: gap,
    fig("WTI oil · by window, h = 8", "/figures/poster_real/wti_h8_by_window.png", auto,
        [Full sample drifts away by construction; every updated window stays close to the actual series and to the naive.], col: orange),
    fig("WTI oil · by horizon, h = 1, 4, 8", "/figures/poster_real/wti_all_horizons.png", auto,
        [All 25 forecasts (grey) fan out as $h$ grows. The best path (ETS, rolling 52, blue) behaves like a lagged naive.], col: orange),
    fig("COVID-19 · by model, h = 8", "/figures/poster_real/covid_h8_by_model.png", auto,
        [Window choice moves each model only a little; Prophet over-forecasts and ETS under-forecasts, so the combination wins.], col: orange),
  )
]

// ===========================================================================
// CONCLUSION · FUTURE WORK · REFERENCES (navy band, fills the rest of the page)
// ===========================================================================
#block(width: 100%, height: 1fr, fill: navy, inset: (x: mx, top: 8mm, bottom: 7mm))[
  #set block(spacing: 0.9em)
  #set text(fill: white)
  #set list(marker: text(fill: orange)[•])
  #grid(columns: (1.1fr, 0.85fr, 1fr), column-gutter: gap,
    [
      #text(weight: "bold", size: 32pt)[Conclusion]
      #v(4mm)
      #set text(size: 17.5pt)
      - *Always update the model after a break.* A frozen full-sample model is the costliest choice at $h = 1$.
      - *Window rule:* recursive is the safe default. Rolling 52 helps only at long horizons after a steep trend change (up to 15% lower RMSE at $h = 8$). Avoid windows as short as 26.
      - *Reality check:* on noisy real series the gains are small and no model beats the random walk significantly. Clean data mattered more than window tuning.
    ],
    [
      #text(fill: orange, weight: "bold", size: 32pt)[Future work]
      #v(4mm)
      #set text(size: 17.5pt)
      - Add the third planned series, US quarterly GDP growth.
      - Compare median, trimmed and inverse-MSE combinations.
      - Data-driven window selection, Giacomini–White tests and Model Confidence Sets.
    ],
    [
      #text(weight: "bold", size: 22pt)[References]
      #v(2mm)
      #set text(size: 11.5pt, fill: headsub)
      #set par(leading: 0.42em)
      #set list(spacing: 0.4em, marker: [])
      - Alquist, Kilian & Vigfusson (2013). Forecasting the price of oil. _Handbook of Economic Forecasting_ 2A, 427–507.
      - Assimakopoulos & Nikolopoulos (2000). The theta model. _Int. J. Forecasting_ 16(4), 521–530.
      - Bai & Perron (2003). Computation and analysis of multiple structural change models. _J. Appl. Econometrics_ 18(1), 1–22.
      - Diebold & Mariano (1995). Comparing predictive accuracy. _J. Bus. Econ. Stat._ 13(3), 253–263.
      - Hyndman & Athanasopoulos (2021). _Forecasting: Principles and Practice_, 3rd ed. OTexts.
      - Pesaran & Timmermann (2007). Selection of estimation window in the presence of breaks. _J. Econometrics_ 137(1), 134–161.
      - Rossi (2013). Advances in forecasting under instability. _Handbook of Economic Forecasting_ 2B, 1203–1324.
      - Taylor & Letham (2018). Forecasting at scale. _The American Statistician_ 72(1), 37–45.
      - Timmermann (2006). Forecast combinations. _Handbook of Economic Forecasting_ 1, 135–196.
      - Data: Our World in Data (COVID-19); FRED, series WCOILWTICO.
      #v(3mm)
      #text(size: 13.5pt, fill: white)[*Acknowledgements.* Thanks to Prof. Dr. Ayşen Akkaya, the Department of Statistics at METU and the AdımODTÜ programme. Code: github.com/idiltuzkaya/forecasting_breaks_project]
    ],
  )
]
