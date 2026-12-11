# =============================================================================
# Trend-shift slope sweep: one consistent design for ARIMA, ETS and Theta
#
# Why: in the original runs the ARIMA trend x size experiment used much larger
# slopes than the ETS/Theta trend runs and than the ARIMA trend x timing run
# (its "medium" cell does not match the timing "middle" cell, while it does for
# every other model/break). This re-runs trend shifts with ONE documented DGP.
#
# DGP: y_t = e_t + delta * max(0, t - Tb),  e_t AR(1) phi = 0.5, sigma = 1
#      n = 200, Tb = 100, train 1..140, test 141..200, 500 reps, seed 42
# Slope change delta (per period, in sigma units): 0.02, 0.05, 0.10, 0.20
# Strategies (same as the study):
#   full       one fit on y[1:140], never updated: target t forecast from origin 140
#   recursive  refit on y[1:origin] at every origin
#   rolling_w  refit on the last w observations, w = 26, 52, 104
# Horizons h = 1, 4, 8; origins 140..(200-h); one fit per origin gives all h.
# Output: sim_trend_sweep_reps.csv (rmse, mae per rep x model x delta x strategy x h)
# =============================================================================
suppressPackageStartupMessages({ library(forecast); library(parallel) })

N <- 200; TB <- 100; TRAIN_END <- 140; PHI <- 0.5; REPS <- as.integer(Sys.getenv("REPS", "500"))
DELTAS <- c(0.02, 0.05, 0.10, 0.20)
H <- c(1, 4, 8)
MODELS <- strsplit(Sys.getenv("MODELS", "Theta,ARIMA,ETS"), ",")[[1]]
STRATS <- list(full = NA, recursive = Inf, rolling_26 = 26, rolling_52 = 52, rolling_104 = 104)

gen <- function(delta) {
  e <- as.numeric(arima.sim(list(ar = PHI), n = N, sd = 1))
  e + delta * pmax(0, seq_len(N) - TB)
}

fc_path <- function(model, y, hmax) {
  out <- tryCatch(switch(model,
    ARIMA = forecast(auto.arima(y, stepwise = TRUE, approximation = TRUE), h = hmax)$mean,
    ETS   = forecast(ets(y), h = hmax)$mean,
    Theta = thetaf(y, h = hmax)$mean), error = function(e) rep(NA_real_, hmax))
  as.numeric(out)
}

one_rep <- function(y, model) {
  res <- list()
  full_path <- fc_path(model, y[1:TRAIN_END], N - TRAIN_END)
  origins <- TRAIN_END:(N - 1)
  paths <- list()
  for (st in names(STRATS)[-1]) {
    w <- STRATS[[st]]
    paths[[st]] <- t(sapply(origins, function(o) {
      lo <- if (is.infinite(w)) 1 else max(1, o - w + 1)
      fc_path(model, y[lo:o], max(H))
    }))
  }
  for (h in H) {
    org <- TRAIN_END:(N - h); tgt <- org + h; act <- y[tgt]
    preds <- list(full = full_path[tgt - TRAIN_END])
    for (st in names(paths)) preds[[st]] <- paths[[st]][match(org, origins), h]
    for (st in names(preds)) {
      err <- act - preds[[st]]
      res[[length(res) + 1]] <- data.frame(strategy = st, h = h,
        rmse = sqrt(mean(err^2, na.rm = TRUE)), mae = mean(abs(err), na.rm = TRUE))
    }
  }
  do.call(rbind, res)
}

set.seed(42)
data <- lapply(DELTAS, function(d) replicate(REPS, gen(d)))   # same seed -> same series for every model
names(data) <- DELTAS

out_file <- Sys.getenv("OUT", "sim_trend_sweep_reps.csv")
for (m in MODELS) for (d in names(data)) {
  t0 <- Sys.time()
  Y <- data[[d]]
  r <- mclapply(seq_len(REPS), function(i) cbind(rep = i, one_rep(Y[, i], m)),
                mc.cores = max(1, detectCores()))
  r <- do.call(rbind, r); r$model <- m; r$delta <- as.numeric(d)
  write.table(r, out_file, sep = ",", row.names = FALSE,
              col.names = !file.exists(out_file), append = file.exists(out_file))
  message(sprintf("%s delta=%s done in %.1f min", m, d, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
