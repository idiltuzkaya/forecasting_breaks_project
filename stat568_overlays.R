# =============================================================================
# STAT568 - forecast overlays: every forecast drawn on top of the actual series
#
# Unified style matching stat568_figures.R and the METU / AdımODTÜ poster
# (crisp Helvetica Neue typography, navy facet strips, colorblind-safe accents).
# Run from your stat568 folder:
#
#   setwd("~/Desktop/semestr/3-2/stat568")
#   source("stat568_overlays.R")
#
# For each dataset (COVID, WTI) and each horizon (h = 1, 4, 8) it saves three figures:
#   <data>_h<h>_by_model   one panel per model, the 5 windows on top of each other
#   <data>_h<h>_by_window  one panel per window (full, recursive, rolling 26/52/104),
#                          the 5 models on top of each other
#   <data>_h<h>_all        all 25 model x window forecasts together, best one highlighted
# plus <data>_all_horizons: the "all together" view for h = 1, 4, 8 stacked in one figure.
#
# Each line is the h-step-ahead forecast plotted at the date it forecasts
# (origin + h), so every line can be read directly against the actual series.
# Output: figures/overlays/*.png (300 dpi) and *.pdf
# =============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(scales)
})

OUT <- file.path("figures", "overlays")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 1. Style (exact minimal palette matching stat568_figures.R & A0 poster)
# -----------------------------------------------------------------------------
INK      <- "#191919"   # actual series, titles
NAVY     <- "#191919"   # clean minimal charcoal strip headers
INK_2    <- "#666666"   # subtitles, axis text
GRID     <- "#E8ECF1"
STRIP_BG <- "#F6F8FA"
SURFACE  <- "#FFFFFF"
NEUTRAL  <- "#9C9C9C"   # naive / full sample / background cloud

BLUE    <- "#257de0"    # Rolling 52 / ARIMA / Best highlight
ORANGE  <- "#f47230"    # Rolling 26 / ETS
AQUA    <- "#00b894"    # Rolling 104 / Theta
CRIMSON <- "#ee7fac"    # Prophet
VIOLET  <- "#6a4ce2"    # Recursive / Combo

MODEL_ORDER <- c("ARIMA", "ETS", "Theta", "Prophet", "Combo")
MODEL_COLS  <- setNames(c(BLUE, ORANGE, AQUA, CRIMSON, VIOLET), MODEL_ORDER)

WIN_ORDER <- c("full", "recursive", "rolling_26", "rolling_52", "rolling_104")
WIN_LABS  <- setNames(c("Full sample", "Recursive", "Rolling 26", "Rolling 52", "Rolling 104"),
                      WIN_ORDER)
WIN_COLS  <- setNames(c(NEUTRAL, VIOLET, ORANGE, BLUE, AQUA), WIN_LABS)
WIN_LTY   <- setNames(c("22", "solid", "solid", "solid", "solid"), WIN_LABS)

H_LABS <- c(`1` = "h = 1 week ahead", `4` = "h = 4 weeks ahead", `8` = "h = 8 weeks ahead")

theme_stat568 <- function(base = 10.5) {
  theme_minimal(base_size = base) %+replace%
    theme(
      text                 = element_text(colour = INK),
      plot.title           = element_text(face = "bold", size = base + 2, colour = NAVY,
                                          hjust = 0, margin = margin(b = 3)),
      plot.subtitle        = element_text(colour = INK_2, size = base - 0.5, hjust = 0,
                                          margin = margin(b = 9)),
      plot.caption         = element_text(colour = INK_2, size = base - 2, hjust = 0,
                                          margin = margin(t = 8)),
      plot.title.position   = "plot",
      plot.caption.position = "plot",
      axis.text            = element_text(colour = INK_2, size = base - 1),
      axis.title           = element_text(colour = INK_2, size = base - 1),
      axis.ticks           = element_blank(),
      panel.grid.major     = element_line(colour = GRID, linewidth = 0.32),
      panel.grid.minor     = element_blank(),
      strip.background     = element_rect(fill = STRIP_BG, colour = NA),
      strip.text           = element_text(face = "bold", colour = NAVY, size = base - 0.5,
                                          hjust = 0, margin = margin(4, 6, 4, 6)),
      legend.position      = "top",
      legend.justification = "left",
      legend.title         = element_blank(),
      legend.text          = element_text(colour = INK, size = base - 1),
      legend.margin        = margin(0, 0, 2, 0),
      legend.box.spacing   = unit(4, "pt"),
      legend.key.width     = unit(18, "pt"),
      panel.spacing        = unit(14, "pt"),
      plot.background      = element_rect(fill = SURFACE, colour = NA),
      plot.margin          = margin(10, 14, 10, 10)
    )
}

wrap <- function(x, width = 115) paste(strwrap(x, width), collapse = "\n")

save_fig <- function(p, name, w = 8, h = 5) {
  if (!is.null(p$labels$caption)) p$labels$caption <- wrap(p$labels$caption, round(w * 15))
  ggsave(file.path(OUT, paste0(name, ".png")), p, width = w, height = h,
         dpi = 300, bg = SURFACE)
  # Use standard pdf device on macOS without XQuartz (avoids cairo_pdf X11 error)
  ggsave(file.path(OUT, paste0(name, ".pdf")), p, width = w, height = h,
         device = "pdf", bg = SURFACE)
  message("saved ", name)
  invisible(p)
}

# -----------------------------------------------------------------------------
# 2. Data: one tidy table per dataset
#    act/pred      = columns on the original scale (what is plotted)
#    act_m/pred_m  = columns on the modelling scale (used to rank by RMSE)
# -----------------------------------------------------------------------------
load_fc <- function(path, act, pred, act_m, pred_m) {
  read.csv(path) %>%
    mutate(date   = as.Date(target_date),
           actual = .data[[act]],
           pred   = .data[[pred]],
           err_m  = .data[[act_m]] - .data[[pred_m]])
}

covid <- load_fc("real_data_covid_forecast/output/forecasts_all.csv",
                 "actual_cases", "pred_cases", "actual_bc", "pred_bc")
wti   <- load_fc("real_data_wti_oil/output/forecasts_all.csv",
                 "actual_usd", "pred_usd", "actual_log", "pred_log")

DATASETS <- list(
  covid = list(
    fc = covid, name = "US weekly COVID-19 cases", ylab = "Weekly cases (log scale)",
    y_scale = scale_y_log10(labels = label_number(scale_cut = cut_short_scale())),
    floor   = 1, lim_mult = c(0.5, 2),
    note    = "Forecasts made on the Box-Cox scale and transformed back to cases (median). Ranked by Box-Cox RMSE."),
  wti = list(
    fc = wti, name = "WTI crude oil, weekly spot price", ylab = "USD per barrel",
    y_scale = scale_y_continuous(labels = label_dollar(accuracy = 1)),
    floor   = -Inf, lim_mult = c(0.8, 1.2),
    note    = "Forecasts made on log price and transformed back with exp() (median). Ranked by log RMSE.")
)

y_limits <- function(ds) range(ds$fc$actual, na.rm = TRUE) * ds$lim_mult

prep <- function(ds, hh) {
  ds$fc %>%
    filter(h == hh) %>%
    mutate(pred  = pmax(pred, ds$floor),
           model = ifelse(model == "Naive", "Naive", model),
           win   = WIN_LABS[window])
}

actual_line <- function(d) {
  a <- d %>% distinct(date, actual)
  list(geom_line(data = a, aes(date, actual), colour = INK, linewidth = 0.9,
                 inherit.aes = FALSE),
       geom_point(data = a, aes(date, actual), colour = INK, size = 0.65,
                  inherit.aes = FALSE))
}

naive_line <- function(d) {
  geom_line(data = d %>% filter(model == "Naive") %>% select(date, pred), aes(date, pred),
            colour = "#6B7280", linewidth = 0.55, linetype = "11", inherit.aes = FALSE)
}

rmse_tab <- function(d) {
  d %>% filter(model != "Naive") %>%
    group_by(model, window, win) %>%
    summarise(rmse = sqrt(mean(err_m^2, na.rm = TRUE)), .groups = "drop") %>%
    arrange(rmse)
}

# -----------------------------------------------------------------------------
# 3. Figure A - one panel per model, the windows overlaid
# -----------------------------------------------------------------------------
plot_by_model <- function(ds, hh) {
  d <- prep(ds, hh)
  m <- d %>% filter(model %in% MODEL_ORDER) %>%
    mutate(model = factor(model, MODEL_ORDER), win = factor(win, WIN_LABS))
  best <- rmse_tab(d) %>% group_by(model) %>% slice_min(rmse, n = 1, with_ties = FALSE) %>%
    ungroup() %>% mutate(model = factor(model, MODEL_ORDER),
                         lab = paste0("best: ", win), x = min(d$date))

  ggplot(m, aes(date, pred, colour = win, linetype = win, group = win)) +
    naive_line(d) +
    geom_line(linewidth = 0.55, alpha = 0.92) +
    actual_line(d) +
    geom_text(data = best, aes(x = x, y = Inf, label = lab), inherit.aes = FALSE,
              hjust = 0, vjust = 1.4, size = 3.0, colour = NAVY, fontface = "italic") +
    facet_wrap(~ model, ncol = 2) +
    scale_colour_manual(values = WIN_COLS, drop = FALSE) +
    scale_linetype_manual(values = WIN_LTY, drop = FALSE) +
    ds$y_scale +
    scale_x_date(date_labels = "%b %y", breaks = breaks_pretty(4)) +
    coord_cartesian(ylim = y_limits(ds)) +
    guides(colour = guide_legend(nrow = 1), linetype = guide_legend(nrow = 1)) +
    labs(title    = sprintf("%s: each model under the five windows", ds$name),
         subtitle = sprintf("%s. Black = actual, dotted grey = naive random walk.", H_LABS[as.character(hh)]),
         x = NULL, y = ds$ylab,
         caption = paste(ds$note, "Lines leaving the panel are cut at the edge.")) +
    theme_stat568()
}

# -----------------------------------------------------------------------------
# 4. Figure B - one panel per window, the models overlaid
# -----------------------------------------------------------------------------
plot_by_window <- function(ds, hh) {
  d <- prep(ds, hh)
  w <- d %>% filter(model %in% MODEL_ORDER) %>%
    mutate(model = factor(model, MODEL_ORDER), win = factor(win, WIN_LABS))
  best <- rmse_tab(d) %>% group_by(win) %>% slice_min(rmse, n = 1, with_ties = FALSE) %>%
    ungroup() %>% mutate(win = factor(win, WIN_LABS), lab = paste0("best: ", model), x = min(d$date))

  ggplot(w, aes(date, pred, colour = model, group = model)) +
    naive_line(d) +
    geom_line(linewidth = 0.55, alpha = 0.92) +
    actual_line(d) +
    geom_text(data = best, aes(x = x, y = Inf, label = lab), inherit.aes = FALSE,
              hjust = 0, vjust = 1.4, size = 3.0, colour = NAVY, fontface = "italic") +
    facet_wrap(~ win, ncol = 2) +
    scale_colour_manual(values = MODEL_COLS) +
    ds$y_scale +
    scale_x_date(date_labels = "%b %y", breaks = breaks_pretty(4)) +
    coord_cartesian(ylim = y_limits(ds)) +
    guides(colour = guide_legend(nrow = 1)) +
    labs(title    = sprintf("%s: each window with the five models", ds$name),
         subtitle = sprintf("%s. Black = actual, dotted grey = naive random walk.", H_LABS[as.character(hh)]),
         x = NULL, y = ds$ylab,
         caption = paste(ds$note, "Lines leaving the panel are cut at the edge.")) +
    theme_stat568()
}

# -----------------------------------------------------------------------------
# 5. Figure C - all 25 forecasts together, the best one highlighted
# -----------------------------------------------------------------------------
all_layers <- function(d) {
  rt    <- rmse_tab(d)
  top   <- rt[1, ]
  bestd <- d %>% filter(model == top$model, window == top$window)
  cloud <- d %>% filter(model %in% MODEL_ORDER) %>% mutate(id = paste(model, window))
  list(top = top, bestd = bestd, cloud = cloud)
}

plot_all <- function(ds, hh) {
  d <- prep(ds, hh)
  L <- all_layers(d)
  ggplot() +
    geom_line(data = L$cloud, aes(date, pred, group = id),
              colour = NEUTRAL, linewidth = 0.32, alpha = 0.48) +
    naive_line(d) +
    actual_line(d) +
    geom_line(data = L$bestd, aes(date, pred), colour = BLUE, linewidth = 1.05) +
    ds$y_scale +
    scale_x_date(date_labels = "%b %Y", breaks = breaks_pretty(5)) +
    coord_cartesian(ylim = y_limits(ds)) +
    labs(title    = sprintf("%s: all 25 forecasts overlaid", ds$name),
         subtitle = sprintf("%s. Grey = all 25 model x window forecasts, black = actual, blue = best (%s, %s), dotted = naive.",
                            H_LABS[as.character(hh)], L$top$model, L$top$win),
         x = NULL, y = ds$ylab,
         caption = paste(ds$note, "Lines leaving the panel are cut at the edge.")) +
    theme_stat568()
}

# All horizons stacked: same view, one row per h, best model named in the strip
plot_all_h <- function(ds) {
  parts <- lapply(c(1, 4, 8), function(hh) {
    d <- prep(ds, hh)
    L <- all_layers(d)
    strip <- sprintf("%s  |  best: %s, %s", H_LABS[as.character(hh)], L$top$model, L$top$win)
    list(cloud = mutate(L$cloud, panel = strip),
         best  = mutate(L$bestd, panel = strip),
         naive = mutate(filter(d, model == "Naive"), panel = strip),
         act   = mutate(distinct(d, date, actual), panel = strip))
  })
  pick <- function(k) bind_rows(lapply(parts, `[[`, k)) %>%
    mutate(panel = factor(panel, unique(panel)))
  cloud <- pick("cloud"); best <- pick("best"); naive <- pick("naive"); act <- pick("act")

  ggplot() +
    geom_line(data = cloud, aes(date, pred, group = id),
              colour = NEUTRAL, linewidth = 0.32, alpha = 0.48) +
    geom_line(data = naive, aes(date, pred), colour = "#6B7280", linewidth = 0.55, linetype = "11") +
    geom_line(data = act, aes(date, actual), colour = INK, linewidth = 0.9) +
    geom_line(data = best, aes(date, pred), colour = BLUE, linewidth = 1.05) +
    facet_wrap(~ panel, ncol = 1) +
    ds$y_scale +
    scale_x_date(date_labels = "%b %Y", breaks = breaks_pretty(5)) +
    coord_cartesian(ylim = y_limits(ds)) +
    labs(title    = sprintf("%s: all 25 forecasts by horizon", ds$name),
         subtitle = "Grey = all 25 model x window forecasts, black = actual, blue = best, dotted = naive.",
         x = NULL, y = ds$ylab,
         caption = paste(ds$note, "Lines leaving the panel are cut at the edge.")) +
    theme_stat568()
}

# -----------------------------------------------------------------------------
# 6. Run
# -----------------------------------------------------------------------------
for (key in names(DATASETS)) {
  ds <- DATASETS[[key]]
  for (hh in c(1, 4, 8)) {
    save_fig(plot_by_model(ds, hh),  sprintf("%s_h%d_by_model",  key, hh), w = 8, h = 8)
    save_fig(plot_by_window(ds, hh), sprintf("%s_h%d_by_window", key, hh), w = 8, h = 8)
    save_fig(plot_all(ds, hh),       sprintf("%s_h%d_all",       key, hh), w = 8, h = 4.6)
  }
  save_fig(plot_all_h(ds), sprintf("%s_all_horizons", key), w = 8, h = 8.5)
}
