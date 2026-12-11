# poster/make_sim_figure.R
# Generates a publication-grade Monte Carlo simulation summary figure matching
# stat568_figures.R styling (Okabe-Ito muted palette, clean typography, 300 dpi).
# Numbers taken verbatim from stat568_finalreport.pdf Tables 4.2, 4.4, 4.6, 4.8,
# 4.11, 4.13, 4.15, 4.17, 4.19, 4.21, 4.23, 4.25 (Large break at T_b = 100,
# 500 replications, n = 200).

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(scales)
})

dir.create("poster", showWarnings = FALSE, recursive = TRUE)

# Exact large-break (T_b = 100, 500 reps, n = 200) mean RMSEs from Final Report
sim_tbl <- tibble::tribble(
  ~model,  ~break_type,   ~horizon, ~full,  ~recursive, ~rolling_26, ~rolling_52, ~rolling_104,
  # ARIMA (Tables 4.2, 4.4, 4.6, 4.8)
  "ARIMA", "Mean shift",        "h = 1",  1.273, 1.021, 1.098, 1.055, 1.026,
  "ARIMA", "Mean shift",        "h = 8",  1.223, 1.207, 1.298, 1.246, 1.211,
  "ARIMA", "Variance shift",    "h = 1",  1.882, 1.515, 1.638, 1.572, 1.527,
  "ARIMA", "Variance shift",    "h = 8",  1.753, 1.759, 1.901, 1.831, 1.764,
  "ARIMA", "Trend shift",       "h = 1", 17.251, 1.104, 1.179, 1.123, 1.128,
  "ARIMA", "Trend shift",       "h = 8", 15.784, 1.768, 2.001, 1.602, 1.983,
  "ARIMA", "Persistence shift", "h = 1",  1.680, 1.029, 1.084, 1.055, 1.032,
  "ARIMA", "Persistence shift", "h = 8",  1.572, 1.547, 1.785, 1.736, 1.604,
  # ETS (Tables 4.11, 4.13, 4.15, 4.17)
  "ETS",   "Mean shift",        "h = 1",  1.398, 1.089, 1.133, 1.114, 1.095,
  "ETS",   "Mean shift",        "h = 8",  1.409, 1.467, 1.447, 1.419, 1.413,
  "ETS",   "Variance shift",    "h = 1",  2.008, 1.641, 1.695, 1.670, 1.649,
  "ETS",   "Variance shift",    "h = 8",  2.020, 2.096, 2.143, 2.101, 2.095,
  "ETS",   "Trend shift",       "h = 1",  2.162, 1.098, 1.151, 1.124, 1.106,
  "ETS",   "Trend shift",       "h = 8",  2.154, 1.518, 1.578, 1.508, 1.599,
  "ETS",   "Persistence shift", "h = 1",  1.838, 1.071, 1.104, 1.079, 1.073,
  "ETS",   "Persistence shift", "h = 8",  1.870, 1.894, 1.967, 1.935, 1.915,
  # Theta (Tables 4.19, 4.21, 4.23, 4.25)
  "Theta", "Mean shift",        "h = 1",  1.399, 1.090, 1.135, 1.111, 1.095,
  "Theta", "Mean shift",        "h = 8",  1.421, 1.481, 1.508, 1.454, 1.420,
  "Theta", "Variance shift",    "h = 1",  2.011, 1.642, 1.707, 1.673, 1.651,
  "Theta", "Variance shift",    "h = 8",  2.025, 2.101, 2.239, 2.133, 2.105,
  "Theta", "Trend shift",       "h = 1",  2.154, 1.086, 1.132, 1.105, 1.090,
  "Theta", "Trend shift",       "h = 8",  2.034, 1.477, 1.542, 1.474, 1.525,
  "Theta", "Persistence shift", "h = 1",  1.840, 1.072, 1.107, 1.081, 1.074,
  "Theta", "Persistence shift", "h = 8",  1.875, 1.899, 2.061, 1.971, 1.925
)

write.csv(sim_tbl, "poster/sim_large_break_summary.csv", row.names = FALSE)

plot_df <- sim_tbl %>%
  pivot_longer(cols = c(rolling_26, rolling_52, rolling_104),
               names_to = "window", values_to = "rmse") %>%
  mutate(
    pct_vs_rec = (rmse / recursive - 1) * 100,
    window = factor(window,
                    levels = c("rolling_26", "rolling_52", "rolling_104"),
                    labels = c("Rolling 26", "Rolling 52", "Rolling 104")),
    break_type = factor(break_type,
                        levels = rev(c("Mean shift", "Variance shift",
                                       "Trend shift", "Persistence shift"))),
    model = factor(model, levels = c("ARIMA", "ETS", "Theta")),
    horizon = factor(horizon, levels = c("h = 1", "h = 8"),
                     labels = c("h = 1 step ahead", "h = 8 steps ahead")),
    y_num = as.numeric(break_type) +
      case_when(window == "Rolling 26"  ~  0.22,
                window == "Rolling 52"  ~  0.00,
                window == "Rolling 104" ~ -0.22),
    beats = pct_vs_rec < 0
  )

WIN_COL <- c("Rolling 26" = "#D55E00", "Rolling 52" = "#0072B2", "Rolling 104" = "#009E73")

p <- ggplot(plot_df, aes(x = pct_vs_rec, y = y_num, color = window)) +
  geom_vline(xintercept = 0, color = "#333333", linewidth = 0.6) +
  geom_segment(aes(x = 0, xend = pct_vs_rec, y = y_num, yend = y_num),
               linewidth = 0.45, alpha = 0.5) +
  geom_point(aes(fill = ifelse(beats, as.character(window), "white")),
             shape = 21, size = 3.1, stroke = 1.0) +
  scale_color_manual(values = WIN_COL, name = NULL) +
  scale_fill_manual(values = c(WIN_COL, "white" = "white"), guide = "none") +
  scale_y_continuous(
    breaks = 1:4,
    labels = levels(plot_df$break_type),
    expand = expansion(mult = c(0.14, 0.14))
  ) +
  scale_x_continuous(
    labels = function(x) sprintf("%+g%%", x),
    breaks = seq(-10, 15, by = 5),
    limits = c(-12, 17.5)
  ) +
  facet_grid(model ~ horizon) +
  labs(
    title = "Simulation: recursive dominates at h = 1; Rolling 52 beats recursive under trend breaks at h = 8",
    subtitle = "Large break at T_b = 100 (500 AR(1) reps, n = 200). Filled dot = lower RMSE than recursive (< 0%);\nfull-sample omitted (ARIMA trend full-sample reaches 15.8–17.3 vs. 1.1–1.8 for recursive).",
    x = "Change in mean RMSE vs. recursive window (same model)",
    y = NULL
  ) +
  theme_minimal(base_size = 11.5) +
  theme(
    plot.title.position = "plot",
    plot.title = element_text(face = "bold", size = 11.8, color = "#191919", margin = margin(b = 3)),
    plot.subtitle = element_text(size = 9.3, color = "#555555", margin = margin(b = 7)),
    strip.text = element_text(face = "bold", size = 10.5, color = "#1E2D40"),
    strip.background = element_rect(fill = "#f1f5f9", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_line(color = "#eeeeee", linewidth = 0.4),
    panel.grid.major.x = element_line(color = "#eaeaea", linewidth = 0.35),
    axis.text = element_text(color = "#333333", size = 9.5),
    axis.title.x = element_text(color = "#333333", size = 10, margin = margin(t = 6)),
    legend.position = "top",
    legend.justification = "left",
    legend.text = element_text(size = 10, color = "#222222"),
    plot.background = element_rect(fill = "white", color = NA),
    panel.spacing = unit(10, "pt"),
    plot.margin = margin(8, 10, 8, 8)
  )

ggsave("poster/fig_sim_windows.png", p, width = 8.4, height = 5.4, dpi = 300, bg = "white")
ggsave("poster/fig_sim_windows.pdf", p, width = 8.4, height = 5.4, device = "pdf", bg = "white")
cat("Saved poster/fig_sim_windows.png and .pdf\n")
