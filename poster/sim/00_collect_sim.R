# Collect every simulation result (3 models x 4 break types x size/timing)
# into one tidy table: sim_all_reps.csv (per replication) and sim_summary.csv
suppressPackageStartupMessages(library(dplyr))
files <- c(
  "arima_meanshift/breaksize/simulation_results_arima.rds",
  "arima_meanshift/breaktime/simulation_results_meanshift_timing.rds",
  "arima_varshift/breaksize/simulation_results_variance_breaksize.rds",
  "arima_varshift/breaktime/simulation_results_varshift_timing.rds",
  "arima_trend/breaksize/simulation_results_trend_shift.rds",
  "arima_trend/breaktime/simulation_results_trendshift_timing.rds",
  "arima_pshift/breaksize/simulation_results_persistence_shift.rds",
  "arima_pshift/breaktime/simulation_results_pshift_timing.rds",
  "ets_meanshift/breaksize/ets_meanshift_breaksize.rds",
  "ets_meanshift/breaktime/ets_meanshift_breaktime.rds",
  "ets_varshift/breaksize/ets_varshift_breaksize.rds",
  "ets_varshift/breaktime/ets_varshift_breaktime.rds",
  "ets_trend/breaksize/ets_trend_breaksize.rds",
  "ets_trend/breaktime/ets_trend_breaktime.rds",
  "ets_pshift/breaksize/ets_pshift_breaksize.rds",
  "ets_pshift/breaktime/ets_pshift_breaktime.rds",
  "theta_meanshift/breaksize/theta_meanshift_breaksize.rds",
  "theta_meanshift/breaktime/theta_meanshift_breaktime.rds",
  "theta_varshift/breaksize/theta_varshift_breaksize.rds",
  "theta_varshift/breaktime/theta_varshift_breaktime.rds",
  "theta_trend/breaksize/theta_trend_breaksize.rds",
  "theta_trend/breaktime/theta_trend_breaktime.rds",
  "theta_pshift/breaksize/theta_pshift_breaksize.rds",
  "theta_pshift/breaktime/theta_pshift_breaktime.rds")
BT <- c(meanshift = "Mean", varshift = "Variance", trend = "Trend", pshift = "Persistence")
rows <- list()
for (f in files) {
  parts <- strsplit(f, "/")[[1]]
  mb <- strsplit(parts[1], "_")[[1]]
  x <- readRDS(f)
  for (lev in names(x)) for (st in names(x[[lev]])) for (hh in names(x[[lev]][[st]])) {
    m <- x[[lev]][[st]][[hh]]
    rows[[length(rows) + 1]] <- data.frame(
      model = toupper(mb[1]), break_type = BT[[mb[2]]],
      dimension = ifelse(parts[2] == "breaksize", "size", "timing"),
      level = lev, strategy = st, h = as.integer(sub("h", "", hh)),
      rep = seq_len(nrow(m)), rmse = m[, 1], mae = m[, 2])
  }
}
all <- bind_rows(rows) %>% mutate(model = recode(model, THETA = "Theta"))
cat("colnames of one matrix:", colnames(readRDS(files[1])[[1]][[1]][[1]]), "\n")
write.csv(all, "sim_all_reps.csv", row.names = FALSE)
summ <- all %>% group_by(model, break_type, dimension, level, strategy, h) %>%
  summarise(rmse = mean(rmse), mae = mean(mae), rmse_se = sd(all$rmse[cur_group_rows()]) / sqrt(n()), n = n(), .groups = "drop")
write.csv(summ, "sim_summary.csv", row.names = FALSE)
print(summ %>% filter(break_type == "Trend", strategy %in% c("recursive","rolling_52"), h == 8) %>% as.data.frame())
