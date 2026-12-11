# =============================================================================
# STAT568 - figures for the real-data chapter (COVID + WTI)
#
# One style for every figure: theme_stat568() + the palette below.
# Run from your stat568 folder (the one that holds real_data_covid_forecast/,
# real_data_wti_oil/, real_data_wti_regime_combo/ and real_data/).
# It only READS the CSVs your notebooks already wrote, and saves each figure
# as PNG (slides) and PDF (LaTeX) into figures/.
#
#   setwd("~/Desktop/semestr/3-2/stat568")
#   source("stat568_figures.R")
#
# Figures
#   fig1_covid_reporting_artifact   why the COVID sample stops in May 2023
#   fig2_covid_series / fig2_wti_series      data, breaks, train/test split
#   fig3_covid_vs_naive / fig3_wti_vs_naive  best window per model vs the naive RW
#   fig4_covid_windows / fig4_wti_windows    rolling windows vs recursive
#   fig5_covid_paths / fig5_wti_paths        best forecast vs actual vs naive
#   fig6_wti_regime                          regime-combination strategies vs naive
# =============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(scales)
  library(forecast)     # BoxCox, BoxCox.lambda, dm.test
  library(strucchange)  # breakpoints
})

OUT <- "figures"
dir.create(OUT, showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 1. Style: palette + theme + save helper (used by every figure)
# -----------------------------------------------------------------------------
INK      <- "#191919"   # titles, actual series
INK_2    <- "#666666"   # subtitles, axis text, annotations
GRID     <- "#e6e6e6"   # hairline grid
SURFACE  <- "#ffffff"
NEUTRAL  <- "#9c9c9c"   # naive benchmark, de-emphasised marks
SHADE    <- "#f3f3f3"   # test-period band

# Categorical slots, fixed order (colour-blind checked as a set of 3)
BLUE   <- "#257de0"     # slot 1: the thing the figure is about
ORANGE <- "#f47230"     # slot 2
AQUA   <- "#00b894"     # slot 3

MODEL_ORDER  <- c("ARIMA", "ETS", "Theta", "Prophet", "Combo")
WINDOW_COLS  <- c(rolling_26 = ORANGE, rolling_52 = BLUE, rolling_104 = AQUA)
# setNames(): "recursive" cannot be a name inside c() (it is an argument of c)
WINDOW_LABS  <- setNames(c("Rolling 26", "Rolling 52", "Rolling 104", "Recursive", "Full"),
                         c("rolling_26", "rolling_52", "rolling_104", "recursive", "full"))
H_LABS       <- c(`1` = "h = 1 week", `4` = "h = 4 weeks", `8` = "h = 8 weeks")

theme_stat568 <- function(base = 10) {
  theme_minimal(base_size = base) %+replace%
    theme(
      text               = element_text(colour = INK),
      plot.title         = element_text(face = "bold", size = base + 2, hjust = 0,
                                        margin = margin(b = 4)),
      plot.subtitle      = element_text(colour = INK_2, size = base, hjust = 0,
                                        margin = margin(b = 10)),
      plot.caption       = element_text(colour = INK_2, size = base - 2, hjust = 0,
                                        margin = margin(t = 10)),
      plot.title.position   = "plot",
      plot.caption.position = "plot",
      axis.text          = element_text(colour = INK_2, size = base - 1),
      axis.title         = element_text(colour = INK_2, size = base - 1),
      axis.ticks         = element_blank(),
      panel.grid.major   = element_line(colour = GRID, linewidth = 0.3),
      panel.grid.minor   = element_blank(),
      strip.text         = element_text(face = "bold", colour = INK, size = base,
                                        hjust = 0, margin = margin(b = 6)),
      legend.position    = "top",
      legend.justification = "left",
      legend.title       = element_blank(),
      legend.text        = element_text(colour = INK_2, size = base - 1),
      legend.margin      = margin(0, 0, 0, 0),
      legend.box.spacing = unit(4, "pt"),
      panel.spacing      = unit(16, "pt"),
      plot.background    = element_rect(fill = SURFACE, colour = NA),
      plot.margin        = margin(12, 16, 10, 12)
    )
}

# wrap long captions so they never run off the figure
wrap <- function(x, width = 115) paste(strwrap(x, width), collapse = "\n")

save_fig <- function(p, name, w = 7, h = 4.2) {
  if (!is.null(p$labels$caption)) p$labels$caption <- wrap(p$labels$caption)
  ggsave(file.path(OUT, paste0(name, ".png")), p, width = w, height = h,
         dpi = 300, bg = SURFACE)
  pdf_dev <- "pdf"
  ggsave(file.path(OUT, paste0(name, ".pdf")), p, width = w, height = h,
         device = pdf_dev, bg = SURFACE)
  message("saved ", name)
  invisible(p)
}

# Open/filled point = DM test not significant / significant (secondary encoding,
# so significance never depends on colour alone)
SIG_FILL_LAB <- c(`TRUE` = "DM p < 0.05", `FALSE` = "DM p >= 0.05")

# -----------------------------------------------------------------------------
# 2. Helpers
# -----------------------------------------------------------------------------
safe_dm <- function(e1, e2, h) {
  ok <- !is.na(e1) & !is.na(e2)
  if (sum(ok) < 10 || all(abs(e1[ok] - e2[ok]) < 1e-12)) return(NA_real_)
  tryCatch(dm.test(e1[ok], e2[ok], h = h, power = 2)$p.value,
           error = function(e) NA_real_)
}

# RMSE of every (h, model, window) relative to the naive, plus DM p vs naive.
# fc: forecasts_all.csv; act/pred: column names of the modelling scale.
vs_naive <- function(fc, act, pred, group = "window") {
  fc$err <- fc[[act]] - fc[[pred]]
  fc$grp <- fc[[group]]
  naive  <- fc %>% filter(model == "Naive") %>% select(h, target_idx, e_naive = err)
  fc %>%
    filter(model != "Naive") %>%
    inner_join(naive, by = c("h", "target_idx")) %>%
    group_by(h, model, grp) %>%
    arrange(target_idx, .by_group = TRUE) %>%
    summarise(rmse       = sqrt(mean(err^2, na.rm = TRUE)),
              rmse_naive = sqrt(mean(e_naive^2, na.rm = TRUE)),
              dm_p       = safe_dm(err, e_naive, first(h)),
              .groups = "drop") %>%
    mutate(ratio = rmse / rmse_naive)
}

h_facet <- function(...) facet_wrap(~ h, labeller = as_labeller(H_LABS), ...)

# -----------------------------------------------------------------------------
# 3. Data
# -----------------------------------------------------------------------------
# COVID weekly cases, same aggregation as your notebooks (Monday weeks, full weeks)
covid_weekly <- function(end_date) {
  raw <- read.csv(file.path("real_data", "data", "covid.csv"), stringsAsFactors = FALSE)
  d <- data.frame(date = as.Date(raw[[1]]), cases = as.numeric(raw[[2]]))
  d <- d[d$date >= as.Date("2020-03-01") & d$date <= end_date, ]
  d$missing <- is.na(d$cases)
  d$cases[d$missing] <- 0
  wk <- as.Date(cut(d$date, "week"))
  w  <- d %>% mutate(week = wk) %>% group_by(week) %>%
    summarise(cases = sum(cases), n_days = n(), n_missing = sum(missing), .groups = "drop") %>%
    filter(n_days == 7)
  w
}

covid_fc  <- read.csv(file.path("real_data_covid_forecast", "output", "forecasts_all.csv"))
covid_met <- read.csv(file.path("real_data_covid_forecast", "output", "metrics_by_horizon.csv"))
wti_fc    <- read.csv(file.path("real_data_wti_oil", "output", "forecasts_all.csv"))
wti_met   <- read.csv(file.path("real_data_wti_oil", "output", "metrics_by_horizon.csv"))
reg_met   <- read.csv(file.path("real_data_wti_regime_combo", "output", "metrics_by_horizon.csv"))
for (nm in c("covid_fc", "wti_fc")) {
  x <- get(nm); x$target_date <- as.Date(x$target_date); assign(nm, x)
}

COVID_TRAIN_END <- 104L
WTI_TRAIN_END   <- 209L

# =============================================================================
# FIGURE 1 - COVID reporting artifact (why the sample ends in May 2023)
# =============================================================================
cw_all <- covid_weekly(as.Date("2023-12-31"))
art_start <- min(cw_all$week[cw_all$n_missing > 0])

p1 <- ggplot(cw_all, aes(week, cases / 1e6)) +
  annotate("rect", xmin = art_start - 3.5, xmax = max(cw_all$week) + 3.5,
           ymin = -Inf, ymax = Inf, fill = SHADE) +
  geom_line(colour = BLUE, linewidth = 0.6) +
  annotate("text", x = art_start - 14, y = max(cw_all$cases) / 1e6 * 0.92,
           hjust = 1, vjust = 1, size = 3.1, colour = INK_2, lineheight = 1.05,
           label = sprintf("No data after %s:\nmissing days read as 0\n(%d weeks)",
                           format(art_start - 1, "%d %b %Y"),
                           sum(cw_all$week >= art_start))) +
  scale_x_date(date_breaks = "6 months", date_labels = "%b\n%Y",
               expand = expansion(mult = c(0.01, 0.01))) +
  scale_y_continuous(labels = label_number(suffix = "M", accuracy = 0.5),
                     expand = expansion(mult = c(0, 0.05))) +
  labs(title = "US weekly COVID-19 cases, March 2020 to December 2023",
       subtitle = "The flat tail is missing data, not zero cases, so the forecasting sample stops before it",
       x = NULL, y = "Weekly new cases",
       caption = "Source: Our World in Data. Weeks start on Monday; only full 7-day weeks are kept.") +
  theme_stat568()
save_fig(p1, "fig1_covid_reporting_artifact", h = 3.8)

# =============================================================================
# FIGURE 2 - Series, break dates and train/test split (one function, both data)
# =============================================================================
plot_series <- function(df, train_end, breaks, title, subtitle, ylab, ylog = FALSE,
                        ylabels = waiver(), caption = NULL) {
  split_date <- df$date[train_end]
  # Training / Test labels sit at the bottom so they never touch the series peak
  y_lab <- if (ylog) min(df$y) / 1.4 else min(df$y) * 0.9
  p <- ggplot(df, aes(date, y)) +
    annotate("rect", xmin = split_date, xmax = max(df$date),
             ymin = if (ylog) min(df$y) / 1.5 else -Inf, ymax = Inf, fill = SHADE) +
    geom_vline(xintercept = breaks, colour = ORANGE, linewidth = 0.4) +
    geom_line(colour = BLUE, linewidth = 0.6) +
    annotate("text", x = split_date - 10, y = y_lab, label = "Training", hjust = 1,
             vjust = 0, size = 3.1, colour = INK_2) +
    annotate("text", x = split_date + 10, y = y_lab, label = "Test", hjust = 0,
             vjust = 0, size = 3.1, colour = INK_2) +
    scale_x_date(date_breaks = "1 year", date_labels = "%Y",
                 expand = expansion(mult = c(0.01, 0.01))) +
    labs(title = title, subtitle = subtitle, x = NULL, y = ylab, caption = caption) +
    theme_stat568() +
    theme(panel.grid.major.x = element_blank())
  if (ylog) p + scale_y_log10(labels = ylabels) else p + scale_y_continuous(labels = ylabels)
}

# COVID: active window, break dates from Bai-Perron on the Box-Cox series
cw <- covid_weekly(as.Date("2023-05-14"))
lam <- BoxCox.lambda(cw$cases[1:COVID_TRAIN_END] + 1, method = "guerrero")
ybc <- as.numeric(BoxCox(cw$cases + 1, lam))
bp  <- breakpoints(y ~ t, data = data.frame(y = ybc, t = seq_along(ybc)), h = 0.15)
covid_breaks <- cw$week[na.omit(bp$breakpoints)]

p2c <- plot_series(
  data.frame(date = cw$week, y = cw$cases), COVID_TRAIN_END, covid_breaks,
  title    = "US weekly COVID-19 cases, March 2020 to May 2023",
  subtitle = "Orange lines: Bai-Perron trend breaks on the Box-Cox series. Shaded: test period",
  ylab     = "Weekly new cases (log scale)", ylog = TRUE,
  ylabels  = label_number(scale_cut = cut_short_scale()),
  caption  = sprintf("n = %d weeks; training = first %d weeks; Box-Cox lambda = %.2f estimated on training data.",
                     nrow(cw), COVID_TRAIN_END, lam))
save_fig(p2c, "fig2_covid_series", h = 3.8)

# WTI: break dates from your notebook output (trend breaks on log price)
wti_raw <- read.csv(file.path("real_data_wti_oil", "data", "wti_weekly_fred.csv"))
wti <- data.frame(date = as.Date(wti_raw[[1]]), y = as.numeric(wti_raw[[2]])) %>%
  filter(date >= as.Date("2018-01-01"), date <= as.Date("2024-12-31"), !is.na(y))
brk <- read.csv(file.path("real_data_wti_oil", "output", "2_breaks_log.csv"), stringsAsFactors = FALSE)
wti_breaks <- as.Date(strsplit(brk$break_dates[brk$spec == "trend"], ", ")[[1]])

p2w <- plot_series(
  wti, WTI_TRAIN_END, wti_breaks,
  title    = "WTI crude oil spot price, weekly, 2018 to 2024",
  subtitle = "Orange lines: Bai-Perron trend breaks on log price (descriptive; log price is I(1)). Shaded: test period",
  ylab     = "USD per barrel", ylabels = label_dollar(accuracy = 1),
  caption  = sprintf("Source: FRED, WCOILWTICO (weekly averages of daily prices). n = %d weeks; training = first %d weeks.",
                     nrow(wti), WTI_TRAIN_END))
save_fig(p2w, "fig2_wti_series", h = 3.8)

# =============================================================================
# FIGURE 3 - Headline: best window per model vs the naive random walk
#   x = RMSE / naive RMSE (log scale, 1 = naive). Filled = DM p < 0.05.
# =============================================================================
plot_vs_naive <- function(vn, title, subtitle, caption) {
  best <- vn %>%
    filter(grp != "full") %>%
    group_by(h, model) %>% slice_min(rmse, n = 1, with_ties = FALSE) %>% ungroup() %>%
    mutate(model = factor(model, levels = rev(MODEL_ORDER)),
           sig   = !is.na(dm_p) & dm_p < 0.05,
           win_lab = WINDOW_LABS[grp])
  ggplot(best, aes(ratio, model)) +
    geom_vline(xintercept = 1, colour = INK, linewidth = 0.4) +
    geom_segment(aes(x = 1, xend = ratio, yend = model), colour = GRID, linewidth = 0.8) +
    geom_point(aes(fill = sig), shape = 21, size = 3, stroke = 0.9, colour = BLUE) +
    geom_text(aes(label = win_lab), nudge_y = 0.34, hjust = 0.1, size = 2.6, colour = INK_2) +
    scale_fill_manual(values = c(`TRUE` = BLUE, `FALSE` = SURFACE),
                      labels = SIG_FILL_LAB, breaks = c("TRUE", "FALSE"), drop = FALSE) +
    scale_x_log10(breaks = c(0.5, 1, 2, 4), labels = function(x) paste0(x, "x"),
                  expand = expansion(mult = c(0.08, 0.2))) +
    coord_cartesian(clip = "off") +
    h_facet(ncol = 3) +
    labs(title = title, subtitle = subtitle, x = "RMSE relative to the naive random walk (log scale)",
         y = NULL, caption = caption) +
    theme_stat568() +
    theme(panel.grid.major.y = element_blank())
}

covid_vn <- vs_naive(covid_fc, "actual_bc", "pred_bc")
p3c <- plot_vs_naive(
  covid_vn,
  title    = "COVID-19: no model is significantly better than the naive forecast",
  subtitle = "Best window for each model. Left of the line = lower RMSE than the naive random walk",
  caption  = "RMSE on the Box-Cox scale. Filled point: Diebold-Mariano test against the naive, p < 0.05. Label: best window. The full window is excluded.")
save_fig(p3c, "fig3_covid_vs_naive", h = 4)

wti_vn <- vs_naive(wti_fc, "actual_log", "pred_log")
p3w <- plot_vs_naive(
  wti_vn,
  title    = "WTI oil: the naive forecast is as good as any model",
  subtitle = "Best window for each model. Left of the line = lower RMSE than the naive random walk",
  caption  = "RMSE on log price. Filled point: Diebold-Mariano test against the naive, p < 0.05. Label: best window. The full window is excluded.")
save_fig(p3w, "fig3_wti_vs_naive", h = 4)

# =============================================================================
# FIGURE 4 - Window choice: % change in RMSE vs recursive, same model
#   (checks the simulation rules; 0 = recursive). Filled = DM p < 0.05.
# =============================================================================
plot_windows <- function(met, rmse_col, title, subtitle, caption) {
  rec <- met %>% filter(window == "recursive") %>% select(h, model, rmse_rec = all_of(rmse_col))
  df <- met %>%
    filter(window %in% names(WINDOW_COLS), model %in% MODEL_ORDER) %>%
    inner_join(rec, by = c("h", "model")) %>%
    mutate(pct    = 100 * (.data[[rmse_col]] - rmse_rec) / rmse_rec,
           sig    = !is.na(DM_vs_rec_p) & DM_vs_rec_p < 0.05,
           window = factor(window, levels = names(WINDOW_COLS)),
           y      = match(model, rev(MODEL_ORDER)) +
                    c(rolling_26 = 0.22, rolling_52 = 0, rolling_104 = -0.22)[as.character(window)])
  ggplot(df, aes(pct, y)) +
    geom_vline(xintercept = 0, colour = INK, linewidth = 0.4) +
    geom_point(aes(colour = window, fill = interaction(window, sig)), shape = 21,
               size = 2.4, stroke = 0.9) +
    scale_colour_manual(values = WINDOW_COLS, labels = WINDOW_LABS[names(WINDOW_COLS)]) +
    scale_fill_manual(values = c(setNames(WINDOW_COLS, paste0(names(WINDOW_COLS), ".TRUE")),
                                 setNames(rep(SURFACE, 3), paste0(names(WINDOW_COLS), ".FALSE"))),
                      guide = "none") +
    scale_y_continuous(breaks = seq_along(MODEL_ORDER), labels = rev(MODEL_ORDER)) +
    scale_x_continuous(labels = function(x) paste0(ifelse(x > 0, "+", ""), x, "%")) +
    h_facet(ncol = 3) +
    labs(title = title, subtitle = subtitle, x = "Change in RMSE vs recursive window (same model)",
         y = NULL, caption = caption) +
    theme_stat568() +
    theme(panel.grid.major.y = element_blank())
}

p4c <- plot_windows(
  covid_met, "RMSE_bc",
  title    = "COVID-19: window choice changes RMSE by a few percent, rarely significantly",
  subtitle = "Left of the line = rolling window beats recursive for that model",
  caption  = "RMSE on the Box-Cox scale. Filled point: Diebold-Mariano test against recursive, p < 0.05; open point: not significant. Full window excluded (one fixed-origin forecast).")
save_fig(p4c, "fig4_covid_windows", h = 4.2)

p4w <- plot_windows(
  wti_met, "RMSE_log",
  title    = "WTI oil: short windows mainly help Prophet and the combination",
  subtitle = "Left of the line = rolling window beats recursive for that model",
  caption  = "RMSE on log price. Filled point: Diebold-Mariano test against recursive, p < 0.05; open point: not significant. Full window excluded (one fixed-origin forecast).")
save_fig(p4w, "fig4_wti_windows", h = 4.2)

# =============================================================================
# FIGURE 5 - Best model x window vs actual vs naive, original scale, per h
# =============================================================================
plot_paths <- function(fc, met, rmse_col, act, pred, scale_y, ylab, title, caption) {
  best <- met %>% filter(model != "Naive", window != "full") %>%
    group_by(h) %>% slice_min(.data[[rmse_col]], n = 1, with_ties = FALSE) %>% ungroup()
  lab_best <- "Best model and window"
  df <- bind_rows(
    fc %>% semi_join(best, by = c("h", "model", "window")) %>%
      transmute(h, date = target_date, value = .data[[pred]], series = lab_best,
                tag = paste0(model, ", ", WINDOW_LABS[window])),
    fc %>% filter(model == "Naive") %>%
      transmute(h, date = target_date, value = .data[[pred]], series = "Naive random walk", tag = NA),
    fc %>% filter(model == "Naive") %>%
      transmute(h, date = target_date, value = .data[[act]], series = "Actual", tag = NA)
  ) %>% mutate(series = factor(series, levels = c("Actual", lab_best, "Naive random walk")))
  tags <- df %>% filter(!is.na(tag)) %>% distinct(h, tag)
  strip <- setNames(paste0(H_LABS[as.character(tags$h)], "   |   best: ", tags$tag),
                    tags$h)
  # draw order: naive underneath, then actual, then the best model on top
  df <- df %>% arrange(match(series, c("Naive random walk", "Actual", lab_best)))
  ggplot(df, aes(date, value, colour = series, linewidth = series, group = series)) +
    geom_line(data = filter(df, series == "Naive random walk")) +
    geom_line(data = filter(df, series == "Actual")) +
    geom_line(data = filter(df, series == lab_best)) +
    scale_colour_manual(values = c("Actual" = INK, setNames(BLUE, lab_best),
                                   "Naive random walk" = NEUTRAL),
                        breaks = c("Actual", lab_best, "Naive random walk")) +
    scale_linewidth_manual(values = setNames(c(0.55, 0.55, 0.45),
                                             c("Actual", lab_best, "Naive random walk")),
                           guide = "none") +
    scale_y_continuous(labels = scale_y) +
    scale_x_date(breaks = breaks_pretty(n = 6), date_labels = "%b %Y") +
    facet_wrap(~ h, ncol = 1, labeller = as_labeller(strip)) +
    labs(title = title, x = NULL, y = ylab, caption = caption,
         subtitle = "Test period only. Each panel shows the forecast made h weeks before the date") +
    theme_stat568() +
    theme(panel.grid.major.x = element_blank())
}

p5c <- plot_paths(
  covid_fc, covid_met, "RMSE_bc", "actual_cases", "pred_cases",
  scale_y = label_number(scale_cut = cut_short_scale()), ylab = "Weekly new cases",
  title   = "COVID-19 forecasts against actual cases",
  caption = "Forecasts made on the Box-Cox scale and transformed back to counts (median forecast). Best = lowest Box-Cox RMSE, full window excluded.")
save_fig(p5c, "fig5_covid_paths", h = 6.2)

p5w <- plot_paths(
  wti_fc, wti_met, "RMSE_log", "actual_usd", "pred_usd",
  scale_y = label_dollar(accuracy = 1), ylab = "USD per barrel",
  title   = "WTI oil forecasts against the actual price",
  caption = "Forecasts made on log price and transformed back with exp() (median forecast). Best = lowest log RMSE, full window excluded.")
save_fig(p5w, "fig5_wti_paths", h = 6.2)

# =============================================================================
# FIGURE 6 - WTI regime combination: every strategy vs the naive
#   grey = each model; blue = best model for that strategy (filled if DM p < 0.05)
# =============================================================================
STRAT_ORDER <- c(Recursive_Full = "Recursive (all data)", Rolling_52 = "Rolling 52",
                 Current_Regime = "Current regime only", PostBreak_AveW = "Post-break windows, averaged",
                 Regime_Equal = "Regimes, equal weights", Regime_Recency = "Regimes, recency weights",
                 Regime_InvVar = "Regimes, inverse-variance weights")

reg <- reg_met %>%
  filter(model != "Naive") %>%
  left_join(reg_met %>% filter(model == "Naive") %>% select(h, naive = RMSE_log), by = "h") %>%
  mutate(model    = ifelse(model == "Super_Combo", "Combo", model),
         pct      = 100 * (RMSE_log - naive) / naive,
         strategy = factor(STRAT_ORDER[strategy], levels = rev(STRAT_ORDER)))
reg_best <- reg %>% group_by(h, strategy) %>% slice_min(RMSE_log, n = 1, with_ties = FALSE) %>%
  ungroup() %>% mutate(sig = !is.na(DM_vs_naive_p) & DM_vs_naive_p < 0.05)

p6 <- ggplot(reg, aes(pct, strategy)) +
  geom_vline(xintercept = 0, colour = INK, linewidth = 0.4) +
  geom_point(colour = NEUTRAL, size = 1.6, alpha = 0.7) +
  geom_point(data = reg_best, aes(fill = sig), shape = 21, colour = BLUE, size = 3, stroke = 0.9) +
  geom_text(data = reg_best, aes(label = model), nudge_y = 0.36, hjust = 0.1, size = 2.6,
            colour = INK_2) +
  scale_fill_manual(values = c(`TRUE` = BLUE, `FALSE` = SURFACE),
                    labels = c(`TRUE` = "Best model, DM p < 0.05 vs naive",
                               `FALSE` = "Best model, DM p >= 0.05 vs naive"),
                    breaks = c("TRUE", "FALSE"), drop = FALSE) +
  scale_x_continuous(breaks = breaks_extended(n = 4),
                     labels = function(x) paste0(ifelse(x > 0, "+", ""), x, "%"),
                     expand = expansion(mult = c(0.06, 0.12))) +
  h_facet(ncol = 3, scales = "free_x") +
  labs(title = "WTI oil: fitting inside break regimes does not beat the naive forecast",
       subtitle = "Each grey dot is one model; the blue dot is the best model for that strategy",
       x = "Change in log-price RMSE vs the naive random walk", y = NULL,
       caption = "All models fitted on weekly log returns; breaks re-estimated every 13 weeks using data up to the forecast origin only. Each panel has its own x scale.") +
  theme_stat568() +
  theme(panel.grid.major.y = element_blank())
save_fig(p6, "fig6_wti_regime", w = 8, h = 4.4)

message("All figures written to ", normalizePath(OUT))
