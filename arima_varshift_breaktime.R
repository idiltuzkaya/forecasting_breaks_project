# ============================================================
# PHASE: Variance Shift × Break Timing
# Fixed: variance shift, n=200, break_magnitude=1.25 (medium)
# Varying: break_point = 0.25 (early), 0.5 (middle), 0.75 (late)
# ============================================================

library(forecast)
library(parallel)
library(doParallel)
library(foreach)
library(dplyr)

# ============================================================
# PART 1: DATA GENERATION
# ============================================================

set.seed(42)
start <- Sys.time()

n      <- 200
n_reps <- 500
phi    <- 0.5
sigma1 <- 1
mu     <- 0
sigma2 <- sigma1 * 1.25   # fixed medium variance break

break_timings <- list(
  early  = 50,
  middle = 100,
  late   = 150
)

generate_series <- function(n, break_at, phi, sigma1, sigma2, mu) {
  y <- numeric(n)
  y[1] <- mu + rnorm(1, 0, sigma1)
  for (t in 2:n) {
    sigma_t <- ifelse(t < break_at, sigma1, sigma2)
    y[t] <- mu + phi * (y[t-1] - mu) + rnorm(1, 0, sigma_t)
  }
  return(y)
}

sim_data_timing <- list()

for (timing_name in names(break_timings)) {
  break_at     <- break_timings[[timing_name]]
  replications <- matrix(NA, nrow = n, ncol = n_reps)
  for (r in 1:n_reps) {
    replications[, r] <- generate_series(n, break_at, phi, sigma1, sigma2, mu)
  }
  sim_data_timing[[timing_name]] <- replications
}

cat("Data generation complete.\n")

# ============================================================
# PART 2: FORECASTING
# ============================================================

n_cores <- max(1, detectCores() - 1)
cl      <- makeCluster(n_cores)
registerDoParallel(cl)
cat("Running on", n_cores, "cores\n")

train_end <- 140
h_vec     <- c(1, 4, 8)

forecast_arima <- function(y, strategy, train_end, window_size = 52, h = 1) {
  n       <- length(y)
  origins <- train_end:(n - h)
  preds   <- numeric(length(origins))
  
  for (i in seq_along(origins)) {
    origin <- origins[i]
    train  <- switch(strategy,
                     full      = y[1:train_end],
                     rolling   = y[max(1, origin - window_size + 1):origin],
                     recursive = y[1:origin]
    )
    fit <- tryCatch(
      forecast::auto.arima(train, stepwise = TRUE, approximation = TRUE),
      error = function(e) NULL
    )
    preds[i] <- if (is.null(fit)) NA else forecast::forecast(fit, h = h)$mean[h]
  }
  
  actual <- y[origins + h]
  c(rmse = sqrt(mean((actual - preds)^2, na.rm = TRUE)),
    mae  = mean(abs(actual - preds), na.rm = TRUE))
}

strategies <- list(
  full        = list(strategy = "full",      window = NA),
  rolling_26  = list(strategy = "rolling",   window = 26),
  rolling_52  = list(strategy = "rolling",   window = 52),
  rolling_104 = list(strategy = "rolling",   window = 104),
  recursive   = list(strategy = "recursive", window = NA)
)

# ============================================================
# PART 3: MAIN LOOP
# ============================================================

results_var_timing <- list()

for (timing_name in names(sim_data_timing)) {
  cat("\n>>> Break timing:", timing_name, "\n")
  results_var_timing[[timing_name]] <- list()
  
  for (strat_name in names(strategies)) {
    cat("  Strategy:", strat_name, "\n")
    s <- strategies[[strat_name]]
    results_var_timing[[timing_name]][[strat_name]] <- list()
    
    for (h in h_vec) {
      res_mat <- foreach(
        r         = 1:n_reps,
        .packages = "forecast",
        .combine  = rbind
      ) %dopar% {
        forecast_arima(
          y           = sim_data_timing[[timing_name]][, r],
          strategy    = s$strategy,
          train_end   = train_end,
          window_size = ifelse(is.na(s$window), 52, s$window),
          h           = h
        )
      }
      rownames(res_mat) <- NULL
      results_var_timing[[timing_name]][[strat_name]][[paste0("h", h)]] <- res_mat
    }
  }
}

stopCluster(cl)

# ============================================================
# PART 4: SAVE & SUMMARY
# ============================================================

save_path <- "~/Desktop/data_sim/"
dir.create(save_path, showWarnings = FALSE)

saveRDS(results_var_timing,
        paste0(save_path, "simulation_results_varshift_timing.rds"))

results_var_timing_df <- do.call(rbind, lapply(names(results_var_timing), function(timing_name) {
  do.call(rbind, lapply(names(results_var_timing[[timing_name]]), function(strat) {
    do.call(rbind, lapply(names(results_var_timing[[timing_name]][[strat]]), function(h_name) {
      mat <- results_var_timing[[timing_name]][[strat]][[h_name]]
      data.frame(
        break_timing = timing_name,
        strategy     = strat,
        horizon      = h_name,
        rmse         = mat[, "rmse"],
        mae          = mat[, "mae"]
      )
    }))
  }))
}))

results_var_timing_summary <- results_var_timing_df %>%
  group_by(break_timing, strategy, horizon) %>%
  summarise(
    mean_rmse = mean(rmse, na.rm = TRUE),
    mean_mae  = mean(mae,  na.rm = TRUE),
    .groups   = "drop"
  )

write.csv(results_var_timing_summary,
          paste0(save_path, "simulation_results_varshift_timing_summary.csv"),
          row.names = FALSE)
write.csv(results_var_timing_df,
          paste0(save_path, "simulation_results_varshift_timing_raw.csv"),
          row.names = FALSE)

# Save plot
png(paste0(save_path, "plot_varshift_timing.png"), width = 1200, height = 400)
par(mfrow = c(1, 3))
for (timing_name in names(sim_data_timing)) {
  plot(sim_data_timing[[timing_name]][, 1],
       type = "l",
       main = paste("Variance shift timing:", timing_name),
       ylab = "y", xlab = "t")
  abline(v = break_timings[[timing_name]], col = "red", lty = 2)
}
dev.off()

end <- Sys.time()
cat("\nTime taken:"); print(end - start)

cat("\n========== MEAN RMSE & MAE SUMMARY ==========\n")
for (timing_name in names(results_var_timing)) {
  cat("\nBreak timing:", timing_name, "\n")
  for (strat in names(results_var_timing[[timing_name]])) {
    for (h_name in names(results_var_timing[[timing_name]][[strat]])) {
      mat       <- results_var_timing[[timing_name]][[strat]][[h_name]]
      mean_rmse <- mean(mat[, "rmse"], na.rm = TRUE)
      mean_mae  <- mean(mat[, "mae"],  na.rm = TRUE)
      cat(sprintf("  %-15s %s  →  RMSE = %.4f  |  MAE = %.4f\n",
                  strat, h_name, mean_rmse, mean_mae))
    }
  }
}