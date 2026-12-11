# =============================================================================
# Simulation figures for the poster (same style as stat568_figures.R)
#   figS1_winner_map   where does a rolling window beat recursive?
#                      every model x break type x size x horizon in one grid
#   figS2_trend_sweep  trend-break re-run: rolling vs recursive as the slope grows
# Inputs: sim_summary.csv (00_collect_sim.R), sim_trend_sweep_reps.csv (01_...)
# =============================================================================
suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(tidyr); library(scales) })

INK <- "#191919"; INK_2 <- "#666666"; GRID <- "#e6e6e6"; SURFACE <- "#ffffff"; NEUTRAL <- "#9c9c9c"
BLUE <- "#257de0"; ORANGE <- "#f47230"; AQUA <- "#00b894"
MODEL_COLS <- c(ARIMA = BLUE, ETS = ORANGE, Theta = AQUA)

theme_stat568 <- function(base = 10) {
  theme_minimal(base_size = base) %+replace%
    theme(text = element_text(colour = INK),
          plot.title = element_text(face = "bold", size = base + 2, hjust = 0, margin = margin(b = 4)),
          plot.subtitle = element_text(colour = INK_2, size = base, hjust = 0, margin = margin(b = 10)),
          plot.caption = element_text(colour = INK_2, size = base - 2, hjust = 0, margin = margin(t = 10)),
          plot.title.position = "plot", plot.caption.position = "plot",
          axis.text = element_text(colour = INK_2, size = base - 1),
          axis.title = element_text(colour = INK_2, size = base - 1),
          axis.ticks = element_blank(),
          panel.grid.major = element_line(colour = GRID, linewidth = 0.3), panel.grid.minor = element_blank(),
          strip.text = element_text(face = "bold", colour = INK, size = base, hjust = 0, margin = margin(b = 6)),
          legend.position = "top", legend.justification = "left", legend.title = element_blank(),
          legend.text = element_text(colour = INK_2, size = base - 1),
          panel.spacing = unit(10, "pt"),
          plot.background = element_rect(fill = SURFACE, colour = NA),
          plot.margin = margin(12, 16, 10, 12))
}
save_fig <- function(p, name, w, h) {
  ggsave(paste0(name, ".png"), p, width = w, height = h, dpi = 300, bg = SURFACE)
  ggsave(paste0(name, ".pdf"), p, width = w, height = h, device = if (capabilities("cairo")) cairo_pdf else "pdf", bg = SURFACE)
  message("saved ", name)
}

ROLL <- c("rolling_26", "rolling_52", "rolling_104")
BREAKS <- c("Mean", "Variance", "Trend", "Persistence")

s <- read.csv("sim_summary.csv")
sweep_ok <- file.exists("sim_trend_sweep_reps.csv")

# trend rows: use the consistent re-run (slope 0.05 / 0.10 / 0.20 = small / medium / large)
if (sweep_ok) {
  sw <- read.csv("sim_trend_sweep_reps.csv")
  reps_txt <- sw %>% group_by(model) %>% summarise(n = n_distinct(rep)) %>%
    mutate(t = paste(model, n)) %>% pull(t) %>% paste(collapse = ", ")
  sw_sum <- sw %>% group_by(model, delta, strategy, h) %>%
    summarise(rmse = mean(rmse, na.rm = TRUE), .groups = "drop")
  trend_rows <- sw_sum %>% filter(delta %in% c(0.05, 0.10, 0.20)) %>%
    mutate(break_type = "Trend", level = c(`0.05` = "small", `0.1` = "medium", `0.2` = "large")[as.character(delta)])
} else {
  warning("sim_trend_sweep_reps.csv not found: trend rows use the original (inconsistent) ARIMA/ETS/Theta size runs")
  trend_rows <- s %>% filter(dimension == "size", break_type == "Trend")
}

grid_df <- s %>% filter(dimension == "size", break_type != "Trend") %>%
  select(model, break_type, level, strategy, h, rmse) %>%
  bind_rows(select(trend_rows, model, break_type, level, strategy, h, rmse))

win <- grid_df %>% group_by(model, break_type, level, h) %>%
  summarise(rec = if (any(strategy == "recursive")) rmse[strategy == "recursive"] else NA_real_,
            best_roll = min(rmse[strategy %in% ROLL]),
            which_roll = sub("rolling_", "", strategy[strategy %in% ROLL][which.min(rmse[strategy %in% ROLL])]),
            full_ratio = rmse[strategy == "full"] / rec, .groups = "drop") %>%
  mutate(delta = round(100 * (best_roll / rec - 1), 1),
         lab = case_when(is.na(delta) ~ "no data",
                         delta < 0    ~ sprintf("%.1f%%\nroll %s", delta, which_roll),
                         delta == 0   ~ "0.0%",
                         TRUE         ~ sprintf("+%.1f%%", delta)),
         level = factor(level, c("small", "medium", "large"), c("Small break", "Medium break", "Large break")),
         break_type = factor(paste(break_type, "shift"), paste(BREAKS, "shift")),
         model = factor(model, rev(c("ARIMA", "ETS", "Theta"))),
         hlab = factor(paste0("h=", h), c("h=1", "h=4", "h=8")))
write.csv(win, "sim_winner_map.csv", row.names = FALSE)

p1 <- ggplot(win, aes(hlab, model, fill = pmax(pmin(delta, 6), -10))) +
  geom_tile(colour = SURFACE, linewidth = 1.2) +
  geom_tile(data = function(d) filter(d, is.na(delta)), fill = NA, colour = NEUTRAL,
            linetype = "22", linewidth = 0.4, width = 0.9, height = 0.88) +
  geom_text(aes(label = lab, colour = !is.na(delta) & delta < -3), size = 2.5, lineheight = 0.9) +
  facet_grid(break_type ~ level, switch = "y") +
  scale_fill_gradientn(colours = c("#1b5fae", BLUE, "#cfe2f8", "#f4f4f4", "#d9d9d9", "#a6a6a6"),
                       values = rescale(c(-10, -5, -0.5, 0, 2, 6)), limits = c(-10, 6),
                       breaks = c(-10, -5, 0, 5), labels = c("-10%", "-5%", "0", "+5%"), na.value = "#ffffff",
                       name = NULL, guide = guide_colourbar(barwidth = unit(110, "pt"), barheight = unit(6, "pt"))) +
  scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = INK), guide = "none") +
  scale_x_discrete(position = "top") +
  labs(title = "Recursive is hard to beat: blue cells are the only places a rolling window wins",
       subtitle = "Best rolling window (26/52/104) vs. recursive, mean RMSE. Grey = recursive better, blue = rolling better.",
       x = NULL, y = NULL,
       caption = paste0("AR(1), n = 200, break at t = 100, 500 replications. Trend rows: re-run with slope change 0.05 / 0.10 / 0.20\n(replications: ",
                         if (sweep_ok) reps_txt else "original runs", "). 'no data': recursive result missing from the saved ARIMA file.")) +
  theme_stat568() +
  theme(panel.grid.major = element_blank(), strip.placement = "outside",
        strip.text.y.left = element_text(angle = 0, face = "bold", hjust = 1, size = 10),
        strip.text.x = element_text(hjust = 0.5), axis.text.x.top = element_text(colour = INK_2))
save_fig(p1, "figS1_winner_map", w = 10, h = 6.3)

# --- trend sweep -------------------------------------------------------------
if (sweep_ok) {
  base <- sw %>% filter(strategy == "recursive") %>% select(model, delta, h, rep, rec = rmse)
  rel <- sw %>% filter(strategy %in% c("rolling_52", "rolling_104", "full")) %>%
    inner_join(base, by = c("model", "delta", "h", "rep")) %>%
    mutate(d = 100 * (rmse / rec - 1)) %>%
    group_by(model, delta, strategy, h) %>%
    summarise(m = mean(d), se = sd(d) / sqrt(n()), .groups = "drop")
  write.csv(rel, "sim_trend_sweep_rel.csv", row.names = FALSE)

  r52 <- rel %>% filter(strategy == "rolling_52", h %in% c(1, 8)) %>%
    mutate(hlab = factor(paste0("h = ", h), c("h = 1", "h = 8")))
  ends <- r52 %>% filter(delta == max(delta))
  p2 <- ggplot(r52, aes(delta, m, colour = model)) +
    geom_hline(yintercept = 0, colour = INK, linewidth = 0.5) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = 0, fill = "#eef5fd") +
    geom_hline(yintercept = 0, colour = INK, linewidth = 0.5) +
    geom_errorbar(aes(ymin = m - 2 * se, ymax = m + 2 * se), width = 0.006, linewidth = 0.4) +
    geom_line(linewidth = 0.9) + geom_point(size = 2.2) +
    geom_text(data = ends, aes(label = model), hjust = -0.25, size = 3.2, fontface = "bold", show.legend = FALSE) +
    facet_wrap(~ hlab) +
    scale_colour_manual(values = MODEL_COLS, guide = "none") +
    scale_x_continuous(breaks = unique(r52$delta), expand = expansion(mult = c(0.05, 0.22))) +
    scale_y_continuous(labels = function(x) paste0(ifelse(x > 0, "+", ""), x, "%")) +
    labs(title = "Rolling 52 only pays off once the trend change is steep",
         subtitle = "Rolling 52 vs. recursive (mean RMSE, %; shaded = rolling 52 better). Bars: +/- 2 Monte Carlo SE.",
         x = "Change in trend slope at the break (per period, in sigma units)", y = NULL,
         caption = paste0("Trend-break re-run: AR(1) phi = 0.5 plus a slope change at t = 100; train 1-140. Replications: ", reps_txt, " (time limit).")) +
    theme_stat568()
  save_fig(p2, "figS2_trend_sweep", w = 8, h = 4.2)
  print(as.data.frame(rel %>% arrange(strategy, h, model, delta)))
}
print(table(win$delta < 0))
