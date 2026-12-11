# =============================================================================
# Poster versions of the real-data figures (section 3), large and readable at A0.
# Run from the stat568 folder (needs stat568_overlays.R next to it):
#   setwd("~/Desktop/semestr/3-2/stat568"); source("poster/make_poster_realdata_figs.R")
# Output: figures/poster_real/*.png
# =============================================================================
src <- readLines("stat568_overlays.R")
eval(parse(text = src[1:(grep("^# 6. Run", src) - 2)]))   # functions + data only

OUTP <- file.path("figures", "poster_real")
dir.create(OUTP, recursive = TRUE, showWarnings = FALSE)
BASE <- 19

# bigger theme for the poster (the plot functions pick this up at call time)
theme_stat568 <- function(base = BASE) {
  theme_minimal(base_size = base) %+replace%
    theme(text = element_text(colour = INK),
          axis.text = element_text(colour = INK_2, size = base - 3),
          axis.title = element_text(colour = INK_2, size = base - 3),
          axis.ticks = element_blank(),
          panel.grid.major = element_line(colour = GRID, linewidth = 0.4),
          panel.grid.minor = element_blank(),
          strip.text = element_text(face = "bold", colour = INK, size = base, hjust = 0, margin = margin(b = 6)),
          legend.position = "top", legend.justification = "left", legend.title = element_blank(),
          legend.text = element_text(colour = INK, size = base - 2),
          legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(6, "pt"),
          legend.key.width = unit(30, "pt"),
          panel.spacing = unit(22, "pt"),
          plot.background = element_rect(fill = SURFACE, colour = NA),
          plot.margin = margin(8, 18, 6, 8))
}

# poster cards carry the titles, so strip them; thicken lines, enlarge in-panel text
posterise <- function(p, lw = 0.7) {
  p$labels$title <- NULL; p$labels$subtitle <- NULL; p$labels$caption <- NULL
  SOFT <- "#5f666d"   # softer than pure black for the actual series
  for (i in seq_along(p$layers)) {
    L <- p$layers[[i]]
    if (inherits(L$geom, "GeomText")) L$aes_params$size <- BASE / .pt * 0.85
    if (inherits(L$geom, "GeomLine")) {
      is_act <- identical(L$aes_params$colour, INK)
      if (is_act) { L$aes_params$colour <- SOFT; L$aes_params$linewidth <- 0.75 }
      else if (!is.null(L$aes_params$linewidth)) L$aes_params$linewidth <- L$aes_params$linewidth * lw
      else L$aes_params$linewidth <- 0.4
    }
    if (inherits(L$geom, "GeomPoint")) { L$aes_params$size <- 0.5; L$aes_params$colour <- SOFT }
  }
  p
}
save_p <- function(p, name, w, h) {
  ggsave(file.path(OUTP, paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = SURFACE)
  message("saved ", name)
}

# 1) the series (rebuilt by stat568_figures.R, then restyled) --------------------
fe <- new.env(); sys.source("stat568_figures.R", envir = fe)
for (nm in c("p2c", "p2w")) {
  p <- posterise(fe[[nm]]) + theme_stat568() + theme(panel.grid.major.x = element_blank())
  for (k in seq_along(p$layers)) if (inherits(p$layers[[k]]$geom, "GeomVline")) p$layers[[k]]$aes_params$linewidth <- 0.8
  save_p(p, c(p2c = "covid_series", p2w = "wti_series")[[nm]], w = 9.6, h = 4.1)
}

# 2) best model vs naive (replaces the table) ---------------------------------
bvn <- data.frame(
  data = rep(c("COVID-19", "WTI oil"), each = 3), h = rep(c(1, 4, 8), 2),
  best = c("ETS, rolling 26", "Combo, rolling 52", "Combo, rolling 52",
           "ETS, rolling 52", "ETS, rolling 52", "ETS, rolling 52"),
  gain = c(-8.6, -10.7, -23.4, -0.2, -0.3, -0.7),
  p    = c(0.16, 0.55, 0.21, 0.75, 0.51, 0.31))
bvn$row <- factor(paste0(bvn$data, "   h = ", bvn$h), rev(paste0(bvn$data, "   h = ", bvn$h)))
COLS2 <- c(`COVID-19` = "#e8613c", `WTI oil` = "#1f7a8c")
bvn$inside <- bvn$gain < -3
p_bvn <- ggplot(bvn, aes(gain, row, fill = data)) +
  annotate("rect", xmin = -Inf, xmax = 0, ymin = -Inf, ymax = Inf, fill = "#f7f7f7") +
  geom_col(width = 0.66) +
  geom_vline(xintercept = 0, colour = INK, linewidth = 1) +
  geom_text(aes(label = sprintf("%.1f%%", gain), hjust = ifelse(inside, -0.12, 1.12),
                colour = inside), size = BASE / .pt * 0.95, fontface = "bold") +
  geom_text(aes(x = 1.2, label = best), hjust = 0, size = BASE / .pt * 0.85, colour = INK) +
  geom_text(aes(x = 24, label = sprintf("p = %.2f", p)), hjust = 1, size = BASE / .pt * 0.85, colour = INK_2) +
  annotate("text", x = 1.2, y = 6.85, label = "best model", hjust = 0, size = BASE / .pt * 0.75, colour = INK_2, fontface = "bold") +
  annotate("text", x = 24, y = 6.85, label = "DM vs naive", hjust = 1, size = BASE / .pt * 0.75, colour = INK_2, fontface = "bold") +
  scale_fill_manual(values = COLS2, guide = "none") +
  scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = INK), guide = "none") +
  scale_x_continuous(limits = c(-25, 24.5), breaks = c(-20, -10, 0), labels = c("-20%", "-10%", "0")) +
  scale_y_discrete(expand = expansion(add = c(0.6, 1.1))) +
  labs(x = "RMSE change vs. the naive forecast (left = better)", y = NULL) +
  theme_stat568() +
  theme(panel.grid.major.y = element_blank(), axis.text.y = element_text(colour = INK, size = BASE - 2, face = "bold"))
save_p(p_bvn, "real_best_vs_naive", w = 9.6, h = 4.1)

# 3) overlays, poster size -------------------------------------------------------
save_p(posterise(plot_by_window(DATASETS$wti, 8)), "wti_h8_by_window", w = 9.6, h = 7.2)
save_p(posterise(plot_all_h(DATASETS$wti) + facet_wrap(~ panel, ncol = 1)), "wti_all_horizons", w = 9.6, h = 7.2)
save_p(posterise(plot_by_model(DATASETS$covid, 8)) + theme(legend.key.width = unit(20, "pt"), legend.text = element_text(size = BASE - 4)), "covid_h8_by_model", w = 9.6, h = 7.2)
