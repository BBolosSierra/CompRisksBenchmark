
# function that unifies datasets 
prepare_data <- function(df, time_col, event_col) {
  time_col  <- deparse(substitute(time_col))
  event_col <- deparse(substitute(event_col))
  
  nm <- names(df)
  nm[nm == time_col]  <- "time"
  nm[nm == event_col] <- "event"
  names(df) <- nm
  
  df$time  <- as.numeric(df$time)
  df$event <- as.integer(df$event)
  
  # Sort by time maybe not necesary 
  df[order(df$time), , drop = FALSE]
}

## this is like DeepHit 
sim_cmprks <- function(n=30000, 
                       p_block = 4,
                       gammas = 10, # y1 = y2 = y3 = 10
                       cens_frac = 0.5, 
                       seed = 123) {
  
  set.seed(seed)
  
  gamma1 = rep(gammas, p_block)
  gamma2 = rep(gammas, p_block)
  gamma3 = rep(gammas, p_block)
  # covariates that are 4 dimensional
  x1 <- matrix(rnorm(n * p_block), n, p_block)
  x2 <- matrix(rnorm(n * p_block), n, p_block)
  x3 <- matrix(rnorm(n * p_block), n, p_block)
  
  # linear effects and matrix multiplications
  g1_x1 <- as.numeric(x1 %*% gamma1)
  g2_x2 <- as.numeric(x2 %*% gamma2)
  g3_x3 <- as.numeric(x3 %*% gamma3)
  
  # quadratic effects 
  lambda1 <- exp(g3_x3**2 + g1_x1)
  lambda2 <- exp(g3_x3**2 + g2_x2)
  
  # hitting times
  T1 = rexp(n, rate=lambda1)
  T2 <- rexp(n, rate = lambda2)
  si <- pmin(T1, T2)
  
  # censoring
  sc <- rep(Inf, n)
  if (cens_frac > 0) {
    cens_idx <- sample.int(n, size = floor(cens_frac * n))
    sc[cens_idx] <- runif(length(cens_idx), 0, si[cens_idx])
  }
  
  # Tobs and cause
  Tobs  <- pmin(T1, T2, sc) 
  cause <- integer(n) # just 30000 zeroes
  is_cens <- sc <= si # if so is censor
  uncens <- !is_cens
  c1 <- T1[uncens] < T2[uncens]
  c2 <- T2[uncens] < T1[uncens]
  
  # tie handling
  tie <- !(c1 | c2)
  
  tmp <- integer(sum(uncens))
  tmp[c1] <- 1L # integer assiged
  tmp[c2] <- 2L
  if (any(tie)) tmp[tie] <- sample(c(1L, 2L), sum(tie), replace = TRUE)
  
  # final cause
  cause[uncens] <- tmp
  status <- as.integer(cause != 0) # just death/no death
  
  # out
  colnames(x1) <- sprintf("x1_%d", seq_len(p_block))
  colnames(x2) <- sprintf("x2_%d", seq_len(p_block))
  colnames(x3) <- sprintf("x3_%d", seq_len(p_block))
  
  #browser()
  data.frame(Tobs, status, cause, x1, x2, x3)
  
}

stratification <- function(time, event, folds = 5) {
  # stratification by event
  df$event <- factor(df$event)
  # sample
  rsample::vfold_cv(df, v = 5, strata = "event")
  
}



# temporary brier for fgr but should be made to work with any model
metric_brier_rr_mean_fgr <- function(fit_obj, test, times,
                                     cens.method = "ipcw", 
                                     cens.code = 0) {
  
  times <- as.numeric(times)
  
  f_score <- Hist(time, event) ~ 1
  
  K <- length(fit_obj$causes)
  
  cause_scores <- list()
  cause_ibs    <- list()
  for (j in seq_len(K)) {
    cause_j <- fit_obj$causes[j]
    
    sc <- tryCatch(
      riskRegression::Score(
        object        = list(model = fit_obj$fits[[j]]),
        formula       = f_score,
        data          = test,
        metrics       = c("brier"),
        cause         = cause_j,
        times         = times,
        cens.method   = cens.method,
        cens.code     = cens.code,
        summary       = "ibs"
      ),
      error = function(e) NULL
    )
    br  <- sc$Brier$score[model == "model", Brier]
    ibs <- sc$Brier$score[model == "model", IBS] 
    #browser()
    cause_scores[[j]] <- br
    cause_ibs[[j]]    <- ibs
    
  }
  
  list(cause_scores = cause_scores, cause_ibs = cause_ibs)
}


## need to add more metrics
metric_fn <- function(time, event, cif, times, fit_obj = NULL, x_new = NULL) {
  
  brier_rr_mean <- NA_real_
  if (!is.null(fit_obj) && inherits(fit_obj, "cr_model_fgr") && !is.null(x_new)) {
    test_df <- data.frame(
      time  = as.numeric(time),
      event = if (is.factor(event)) as.integer(as.character(event)) else as.integer(event),
      as.data.frame(x_new),
      check.names = FALSE
    )
    brier_rr_mean <- metric_brier_rr_mean_fgr(fit_obj   = fit_obj,
                                              test      = test,
                                              times     = times,
                                              cens.method = "ipcw",
                                              cens.code   = 0)
  }
  
}

