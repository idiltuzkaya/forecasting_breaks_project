suppressPackageStartupMessages({library(forecast); library(parallel)})
set.seed(42)
n<-200; n_reps<-500; phi<-0.5; sigma1<-1; mu<-0
gen <- function(n, break_at, phi, sigma1, sigma2, mu) { y <- numeric(n); y[1] <- mu + rnorm(1,0,sigma1)
  for (t in 2:n) { s <- ifelse(t < break_at, sigma1, sigma2); y[t] <- mu + phi*(y[t-1]-mu) + rnorm(1,0,s) }; y }
sizes <- c(small=1.10, medium=1.25, large=1.50)
sim <- lapply(sizes, function(m) sapply(1:n_reps, function(r) gen(n,100,phi,sigma1,sigma1*m,mu)))
fa <- function(y, strategy, train_end=140, window_size=52, h=1) {
  origins <- train_end:(length(y)-h); preds <- numeric(length(origins))
  for (i in seq_along(origins)) { o <- origins[i]
    tr <- switch(strategy, full=y[1:train_end], rolling=y[max(1,o-window_size+1):o], recursive=y[1:o])
    fit <- tryCatch(auto.arima(tr, stepwise=TRUE, approximation=TRUE), error=function(e) NULL)
    preds[i] <- if (is.null(fit)) NA else forecast(fit,h=h)$mean[h] }
  a <- y[origins+h]; c(rmse=sqrt(mean((a-preds)^2,na.rm=TRUE)), mae=mean(abs(a-preds),na.rm=TRUE)) }
x <- readRDS("/mnt/user-data/uploads/stat568/data_sim/arima_varshift/breaksize/simulation_results_variance_breaksize.rds")
if (Sys.getenv("CHECK")=="1") {
  for (r in 1:3) print(rbind(mine=fa(sim$large[,r],"rolling",h=8), orig=x$large$rolling_52$h8[r,], mine_rec4=fa(sim$large[,r],"recursive",h=4), orig_rec4=x$large$recursive$h4[r,]))
  quit()
}
t0<-Sys.time()
res <- do.call(rbind, mclapply(1:n_reps, function(r) fa(sim$large[,r],"recursive",h=8), mc.cores=detectCores()))
saveRDS(res, "/tmp/vs/large_recursive_h8.rds"); print(colMeans(res)); print(Sys.time()-t0)
