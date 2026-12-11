# poster/make_poster_minimal_figs.R
# Creates two clean, minimal white-background figures matching the A0 poster palette:
#   Blue (#257de0) for models/windows, Grey (#9c9c9c) for naive/full-sample,
#   Orange (#f47230) for structural breaks.
#   1) poster/fig_window_horizon_diagram.{png,pdf}
#   2) poster/fig_sim_minimal.{png,pdf}

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(scales)
})

dir.create("poster", showWarnings = FALSE, recursive = TRUE)

INK     <- "#191919"
INK_2   <- "#5A6270"
GRID    <- "#E8ECF1"
BLUE    <- "#257de0"
BLUE_LT <- "#DCEBFF"
ORANGE  <- "#f47230"
GREY    <- "#9c9c9c"
GREY_LT <- "#E5E7EB"
AQUA    <- "#00b894"

# =============================================================================
# 1. Window & Horizon Conceptual Timeline Diagram
# =============================================================================
set.seed(7)
t_seq <- 1:192
t_break <- 96
t_init  <- 134
t_orig  <- 152

# Clean illustrative series with a visible structural break at t = 96
y_vals <- numeric(length(t_seq))
for (i in seq_along(t_seq)) {
  prev <- if (i == 1) 0 else y_vals[i - 1]
  if (i < t_break) {
    y_vals[i] <- 0.5 * prev + rnorm(1, 0, 0.35)
  } else {
    y_vals[i] <- 0.5 * prev + 0.042 * (i - t_break) + 0.6 + rnorm(1, 0, 0.35)
  }
}
# Scale y into top band y in [6.3, 8.5]
y_scaled <- 6.35 + (y_vals - min(y_vals)) / (max(y_vals) - min(y_vals)) * 2.05
series_df <- tibble(t = t_seq, y = y_scaled)

# Estimation window bars (at forecast origin t = 152)
win_df <- tibble(
  label = c("Full-sample\n(fixed at T0)", "Recursive\n(expanding)",
            "Rolling 104", "Rolling 52", "Rolling 26"),
  y_pos = c(5.0, 4.0, 3.0, 2.0, 1.0),
  xmin  = c(1, 1, t_orig - 104 + 1, t_orig - 52 + 1, t_orig - 26 + 1),
  xmax  = c(t_init, t_orig, t_orig, t_orig, t_orig),
  fill  = c(GREY, "#1B4F9C", "#5B9EEB", BLUE, "#7CB5F2"),
  note  = c("Frozen initial fit (1..T0)", "All history (1..t)", "Last 104 obs", "Last 52 obs (post-break)", "Last 26")
)

# Horizon arrows ahead of origin t
hor_df <- tibble(
  h     = c(1, 4, 8),
  x_end = t_orig + c(5, 14, 24),
  y_pos = c(4.15, 3.0, 1.85),
  lab   = c("h = 1", "h = 4", "h = 8")
)

p_diag <- ggplot() +
  # Shaded post-break region in top series panel
  annotate("rect", xmin = t_break, xmax = 192, ymin = 6.0, ymax = 8.95,
           fill = "#FFF5EE", alpha = 0.75) +
  # Structural break vertical orange line spanning entire diagram
  geom_vline(xintercept = t_break, colour = ORANGE, linewidth = 1.05, linetype = "dashed") +
  # Forecast origin vertical line
  geom_vline(xintercept = t_orig, colour = INK, linewidth = 0.85) +
  # Series path (actual up to origin, dashed future)
  geom_line(data = filter(series_df, t <= t_orig), aes(t, y), colour = INK, linewidth = 0.9) +
  geom_line(data = filter(series_df, t >= t_orig), aes(t, y), colour = GREY, linewidth = 0.8, linetype = "22") +
  geom_point(data = filter(series_df, t == t_orig), aes(t, y), colour = BLUE, size = 3.2) +
  # Top labels
  annotate("text", x = 48, y = 8.75, label = "Pre-break regime", colour = INK_2, size = 3.6, fontface = "bold") +
  annotate("text", x = 124, y = 8.75, label = "Post-break regime", colour = ORANGE, size = 3.6, fontface = "bold") +
  annotate("text", x = t_break + 2, y = 5.65, label = "Structural break", colour = ORANGE,
           hjust = 0, size = 3.5, fontface = "bold") +
  annotate("label", x = t_orig, y = 9.15, label = "Origin t", colour = INK, fill = "white",
           label.size = 0, hjust = 0.5, size = 3.6, fontface = "bold") +
  # Divider between series and windows
  geom_hline(yintercept = 5.95, colour = GRID, linewidth = 0.7) +
  # Window bars
  geom_rect(data = win_df,
            aes(xmin = xmin, xmax = xmax, ymin = y_pos - 0.30, ymax = y_pos + 0.30, fill = I(fill)),
            alpha = 0.94, colour = NA) +
  geom_text(data = win_df, aes(x = -4, y = y_pos, label = label),
            hjust = 1, size = 3.5, colour = INK, lineheight = 0.92, fontface = "bold") +
  geom_text(data = win_df, aes(x = xmin + 2.5, y = y_pos, label = note),
            hjust = 0, size = 3.1, colour = "white", fontface = "bold") +
  # Horizon panel to the right of origin t
  annotate("rect", xmin = t_orig + 1.2, xmax = 192, ymin = 0.62, ymax = 5.42,
           fill = "#F4F8FE", colour = "#CFE0F7", linewidth = 0.55) +
  annotate("text", x = (t_orig + 1.2 + 192) / 2, y = 5.05, label = "Forecast horizons",
           colour = BLUE, size = 3.4, fontface = "bold") +
  geom_segment(data = hor_df,
               aes(x = t_orig + 2.2, xend = x_end, y = y_pos, yend = y_pos),
               colour = BLUE, linewidth = 1.05,
               arrow = arrow(length = unit(0.18, "cm"), type = "closed")) +
  geom_text(data = hor_df, aes(x = x_end + 1.8, y = y_pos, label = lab),
            hjust = 0, colour = BLUE, size = 3.4, fontface = "bold") +
  annotate("text", x = (t_orig + 1.2 + 192) / 2, y = 1.05, label = "steps ahead from t",
           colour = INK_2, size = 3.0) +
  scale_x_continuous(limits = c(-44, 195), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.45, 9.50), expand = c(0, 0)) +
  labs(
    title = "Estimation windows and forecast horizons on one timeline",
    subtitle = "Shorter rolling windows discard pre-break observations faster; longer windows keep estimation variance low."
  ) +
  theme_void(base_size = 11) +
  theme(
    plot.title    = element_text(face = "bold", size = 13, colour = INK, hjust = 0, margin = margin(b = 2)),
    plot.subtitle = element_text(size = 10, colour = INK_2, hjust = 0, margin = margin(b = 6)),
    plot.background = element_rect(fill = "white", colour = NA),
    plot.margin   = margin(6, 6, 4, 6)
  )

ggsave("poster/fig_window_horizon_diagram.png", p_diag, width = 9.0, height = 4.2, dpi = 300, bg = "white")
ggsave("poster/fig_window_horizon_diagram.pdf", p_diag, width = 9.0, height = 4.2, device = "pdf", bg = "white")
message("saved poster/fig_window_horizon_diagram")

# =============================================================================
# 2. Minimal Simulation Results Figure (matching #257de0 Blue, #f47230 Orange, #9c9c9c Grey)
# =============================================================================
sim_tbl <- read.csv("poster/sim_large_break_summary.csv")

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

WIN_COL <- c("Rolling 26" = ORANGE, "Rolling 52" = BLUE, "Rolling 104" = AQUA)

p_sim <- ggplot(plot_df, aes(x = pct_vs_rec, y = y_num, colour = window)) +
  geom_vline(xintercept = 0, colour = INK, linewidth = 0.65) +
  geom_segment(aes(x = 0, xend = pct_vs_rec, y = y_num, yend = y_num),
               linewidth = 0.5, alpha = 0.55) +
  geom_point(aes(fill = ifelse(beats, as.character(window), "white")),
             shape = 21, size = 3.3, stroke = 1.05) +
  scale_colour_manual(values = WIN_COL, name = NULL) +
  scale_fill_manual(values = c(WIN_COL, "white" = "white"), guide = "none") +
  scale_y_continuous(
    breaks = 1:4,
    labels = levels(plot_df$break_type),
    expand = expansion(mult = c(0.15, 0.15))
  ) +
  scale_x_continuous(
    labels = function(x) sprintf("%+g%%", x),
    breaks = seq(-10, 15, by = 5),
    limits = c(-12, 17.5)
  ) +
  facet_grid(model ~ horizon) +
  labs(
    title = "Simulation: recursive wins at h = 1; Rolling 52 beats recursive under trend breaks at h = 8",
    subtitle = "Large break (500 AR(1) reps, n = 200). Filled dot = beats recursive (< 0%); full-sample omitted (up to 15.6x worse on ARIMA trend).",
    x = "Change in mean RMSE vs. recursive window (same model)",
    y = NULL
  ) +
  theme_minimal(base_size = 11.5) +
  theme(
    plot.title.position = "plot",
    plot.title    = element_text(face = "bold", size = 12.2, colour = INK, margin = margin(b = 3)),
    plot.subtitle = element_text(size = 9.5, colour = INK_2, margin = margin(b = 7)),
    strip.text    = element_text(face = "bold", size = 10.5, colour = INK),
    strip.background = element_rect(fill = "#F4F6F9", colour = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_line(colour = "#F0F2F5", linewidth = 0.4),
    panel.grid.major.x = element_line(colour = GRID, linewidth = 0.35),
    axis.text     = element_text(colour = INK_2, size = 9.8),
    axis.title.x  = element_text(colour = INK_2, size = 10.2, margin = margin(t = 5)),
    legend.position = "top",
    legend.justification = "left",
    legend.text   = element_text(size = 10.2, colour = INK),
    plot.background = element_rect(fill = "white", colour = NA),
    panel.spacing = unit(10, "pt"),
    plot.margin   = margin(6, 10, 6, 6)
  )

ggsave("poster/fig_sim_minimal.png", p_sim, width = 8.6, height = 5.0, dpi = 300, bg = "white")
ggsave("poster/fig_sim_minimal.pdf", p_sim, width = 8.6, height = 5.0, device = "pdf", bg = "white")
message("saved poster/fig_sim_minimal")
