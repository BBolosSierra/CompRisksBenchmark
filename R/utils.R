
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


# generic function to calculate brier
score_from_cifs <- function(out, test, times, causes,
                            time_col = "time", status_col = "event",
                            metrics = c("brier","auc"),
                            summary = c("ibs","risks"),
                            cens.method = "ipcw", cens.model = "km",
                            se.fit = FALSE) {
  d <- dim(out)
  n <- d[1]
  K <- d[2]
  Tm <- d[3]

  f <- as.formula(sprintf("Hist(%s,%s) ~ 1", time_col, status_col))
  
  res <- vector("list", length(causes))
  names(res) <- paste0("cause_", causes)
  
  cause_scores <- list()
  cause_ibs    <- list()
  for (i in seq_along(causes)) {
    k <- causes[i]
    M <- out[, k, , drop = FALSE]
    dim(M) <- c(n, Tm)  # n × T
    # pass CIF matrix as a "model"
    preds_list <- setNames(list(M), paste0("cif_cause_", k))
    res[[i]] <- riskRegression::Score(object = preds_list,
                      formula   = f,
                      data      = test,
                      metrics   = metrics,
                      summary   = summary,
                      times     = times,
                      cause     = k,
                      cens.method = cens.method,
                      cens.model  = cens.model,
                      se.fit    = se.fit)
    
    br  <- res[[i]]$Brier$score[model == paste0("cif_cause_", k), Brier]
    ibs <- res[[i]]$Brier$score[model == paste0("cif_cause_", k), IBS] 
    
    cause_scores[[i]] <- br
    cause_ibs[[i]]    <- ibs
    #browser()
  }
  list(cause_scores = cause_scores, cause_ibs = cause_ibs)
}

# temporary brier for fgr but should be made to work with any model
metric_brier_rr_mean_fgr <- function(fit_obj, time, event, x_new, times,
                                     cens.method = "ipcw", 
                                     cens.code = 0) {
  
  times <- as.numeric(times)
  
  test <- data.frame(
    time  = as.numeric(time),
    event = if (is.factor(event)) as.integer(as.character(event)) else as.integer(event),
    as.data.frame(x_new),
    check.names = FALSE
  )
  
  f_score <- Hist(time, event) ~ 1
  
  K <- length(fit_obj$causes)
  
  cause_scores <- list()
  cause_ibs    <- list()
  for (j in seq_len(K)) {
    cause_j <- fit_obj$causes[j]
    
    sc <-  tryCatch(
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

    cause_scores[[j]] <- br
    cause_ibs[[j]]    <- ibs
    
  }
  
  list(cause_scores = cause_scores, cause_ibs = cause_ibs)
}


## need to add more metrics
metric_fn <- function(time, event, cif, times, fit_obj = NULL, x_new = NULL) {
  
    brier_rr_mean <- metric_brier_rr_mean_fgr(fit_obj   = fit_obj,
                                              time      = time,
                                              event     = event,
                                              x_new     = x_new,
                                              times     = times,
                                              cens.method = "ipcw",
                                              cens.code   = 0)
    
    
    
}



## Calculate the censoring probabilities
## Using prodlim
## Controlling for competing risks
## No covariates in this function
censor.prob.KM <- function(time, status, cens.code){
  tmp <- data.frame(time=time)
  # Sets the value in status equal to cens.code to 0, the rest to 1
  # Controlling for competing risks in censoring status
  tmp$censor.status <- ifelse(status == cens.code, 0, 1) # Not handled in riskRegression with cmprsks
  time.max = ceiling(max(time))
  # Fit prodlim, reversed non-parametric survival KM
  # Switches the censoring status to estimate censoring distribution
  fit = prodlim::prodlim(formula=Surv(time,censor.status)~1,
                         data=tmp,
                         reverse=TRUE)
  # Predict weights at specific times
  prob = stats::predict(fit,
                        #times=seq(0,time.max,0.1), # switch for: tmp$time ?
                        times = sort(unique(time)), # change to this because of exploding times
                        level.chaos=1,
                        mode="matrix",
                        type="surv")
  
  out <- cbind(sort(unique(time)), prob)
  
  out <- na.omit(out)
  
  return(out)
}

## Calculate the censoring probabilities
## Using prodlim
## Controlling for competing risks
## No covariates in this function
censor.prob.KM.individual <- function(time, status, cens.code, predictions){
  tmp <- data.frame(time=time, status=status, predictions = predictions)
  # Sets the value in status equal to cens.code to 0, the rest to 1
  # Controlling for competing risks in censoring status
  tmp$censor.status <- ifelse(status == cens.code, 0, 1) # Not handled in riskRegression with cmprsks
  # create id 
  rownames(tmp)<- 1:length(time)
  time.max = ceiling(max(time))
  # We need to consider that the prodlim needs ordering 
  tmp <- tmp[order(tmp$time),]
  # Fit prodlim, reversed non-parametric survival KM
  # Switches the censoring status to estimate censoring distribution
  fit = prodlim::prodlim(formula=Surv(time,censor.status)~1,
                         data=tmp,
                         reverse=TRUE)
  # Predict weights at subject specific times
  ipcw.subject.times = prodlim::predictSurvIndividual(fit,lag=0)
  
  tmp$ipcw.subject.times <- ipcw.subject.times
  
  return(tmp)
}

# Effective computation of trapezoidal rule for numerical integration 
# of brier scores across time points of interes
trapezoidal.integration <- function(x, y) {
  if (length(x) != length(y)) stop("x and y must have the same length")
  sum(diff(x) * (head(y, -1) + tail(y, -1)) / 2)
}

WeightedBrierScore <- function(predictions, 
                               tau, 
                               time, 
                               status, 
                               cause, 
                               cens.code,
                               cmprsk = FALSE) {
  time   <- as.numeric(time)
  status <- as.integer(status)
  tau    <- as.numeric(tau)
  p      <- as.matrix(predictions)
  n      <- length(p)
  
  # Extract the censoring probabilities
  G <- censor.prob.KM(time = time, 
                      status = status, 
                      cens.code = cens.code)
  
  # Create an empty vector for weights
  W <- rep(0, n)
  
  # Binary indicator for individuals still at risk at tau
  Y_tilde <- (time > tau)
  
  # Binary indicator for individuals experiencing the event of interest by tau
  Y_true <- (time <= tau & status == cause)
  
  # Create a residuals vector for the weighted Brier score
  residuals <- rep(0, n)
  
  for (i in 1:n) {
    # Get the index of censoring time greater or equal than the individual's observed time
    indx1 <- which(G[, 1] >= time[i])
    # Get the index of time points greater or equal than evaluation time
    indx2 <- which(G[, 1] >= tau)
    
    # Calculate G1: censoring probabilities just before observed times T
    G1 <- if (length(indx1) > 0) G[indx1[1], 2] else 1
    
    # Calculate G2: censoring probabilities at tau or greater
    G2 <- if (length(indx2) > 0) G[indx2[1], 2] else 1
    
    if (cmprsk) {
      # Handle weights and residuals considering competing risks
      if (status[i] == cause && time[i] <= tau) {
        # Case 1: Event of interest occurs before tau
        # W[i] <- 1 / G1
        # Where the true outcome is 1, therefore penalizing far from 1 predictions
        residuals[i] <- (1 - predictions[i])^2 / G1
      } else if (status[i] != cause && status[i] != cens.code && time[i] <= tau) {
        # Case 2: Competing risks before tau
        # W[i] <- 1 / G1
        residuals[i] <- (predictions[i]^2) / G1
      } else if (status[i] == cens.code && time[i] <= tau) {
        # Case 3: Censored before tau
        # W[i] <- 0
        residuals[i] <- 0
      } else if (time[i] > tau) {
        # Case 4: Event or censoring after tau
        # W[i] <- 1 / G2
        residuals[i] <- (predictions[i]^2) / G2
      }
    } else {
      # Handle weights and residuals ignoring competing risks
      if (time[i] <= tau && status[i] == cause) {
        # Case 1: Event occurs before tau
        # W[i] <- 1 / G1
        residuals[i] <- (1 - predictions[i])^2 / G1
      } else if (time[i] <= tau && status[i] == cens.code) {
        # Case 2: Censored before tau
        # W[i] <- 0
        residuals[i] <- 0
      } else if (time[i] > tau) {
        # Case 3: Event or censoring after tau
        # W[i] <- 1 / G2
        residuals[i] <- (predictions[i]^2) / G2
      }
    }
  }
  
  # Normalize residuals to compute the weighted Brier score
  BS_we <- mean(residuals)
  
  return(list(weighted.brier.score = BS_we,
              tau = tau,
              n = n,
              n.risk = sum(Y_tilde)))
}

IntegratedBrierScore <- function(prediction_matrix,
                                 taus,
                                 time,
                                 status,
                                 cause, 
                                 cens.code, 
                                 cmprsk){
  
  # Number of times evaluated the brier score
  nt <- dim(prediction_matrix)[2]
  # Initialize a empty vector for brier scores
  bs <- rep(0, nt)
  # Loop through array
  # Rows: individuals, Columns: time points
  for (j in seq(nt)) {
    # Get the model prediction and time of evaluation tau
    tau <- taus[j]
    predictions <- prediction_matrix[,j] 
    # Calculate Weighted Brier Score
    BS_we <- WeightedBrierScore(predictions = predictions,
                                tau = tau,
                                time =  time,
                                status = status,
                                cause = cause, 
                                cens.code = cens.code, 
                                cmprsk = cmprsk)$weighted.brier.score
    # Store value 
    bs[j] <- BS_we
  }
  # Calculate max and min time to normalize with respect to time interval
  t.max = max(taus)
  t.min = min(taus)
  # Apply trapezoidal integration
  ibs <- trapezoidal.integration(taus, bs)/(t.max - t.min)
  # Average across time points
  ibs_mean <- mean(bs)
  
  return(list(integrated.brier.score = ibs,
              average.brier.score = ibs_mean,
              weighted.brier.score = bs,
              taus = taus))
}


summarize_outer_results <- function(results) {
  cfg_rows <- list()
  ibs_rows <- list()
  ibs_time_rows <- list()
  
  for (i in seq_along(results)) {
    r <- results[[i]]
    fold  <- r$fold
    model <- r$model_key
    times <- as.numeric(r$times)
    causes <- r$metrics$causes
    
    # configs per cause
    for (ci in seq_along(causes)) {
      k <- causes[ci]
      nm <- paste0("cause_", k)
      
      # config row 
      cfg_i <- r$best_cfg[[nm]]
      
      cfg_df <- cbind(data.frame(fold = fold, 
                                 model = model, 
                                 cause = k, 
                                 stringsAsFactors = FALSE),
                      as.data.frame(as.list(cfg_i), stringsAsFactors = FALSE))
      
      cfg_rows[[length(cfg_rows) + 1]] <- cfg_df
      
      # IBS  where last value is the integrated brier score
      ibs_vec <- as.numeric(r$metrics$ibs_scores[[ci]])
      
      ibs_rows[[length(ibs_rows) + 1]] <-
        data.frame(fold = fold, 
                   model = model, 
                   cause = k,
                   ibs = tail(ibs_vec, 1), 
                   stringsAsFactors = FALSE)
      
      # IBS acrros time
      Tm <- length(ibs_vec)
      t_used <- if (length(times) == Tm) times else seq_len(Tm)
      ibs_time_rows[[length(ibs_time_rows) + 1]] <-
        data.frame(fold = fold, 
                   model = model, 
                   cause = k,
                   time = t_used, 
                   ibs = ibs_vec, 
                   stringsAsFactors = FALSE)
    }
  }
  
  configs_per_cause  <- rbindlist(cfg_rows,  use.names = TRUE, fill = TRUE)
  ibs_per_fold_cause <- rbindlist(ibs_rows,  use.names = TRUE, fill = TRUE)
  ibs_per_time       <- rbindlist(ibs_time_rows, use.names = TRUE, fill = TRUE)
  
  if (nrow(configs_per_cause) == 0) configs_per_cause <- data.table(fold = integer(), 
                                                                    model = character(), 
                                                                    cause = integer())
  if (nrow(ibs_per_fold_cause) == 0) ibs_per_fold_cause <- data.table(fold = integer(), 
                                                                      model = character(), 
                                                                      cause = integer(), 
                                                                      ibs = numeric())
  if (nrow(ibs_per_time) == 0) ibs_per_time <- data.table(fold = integer(), 
                                                          model = character(), 
                                                          cause = integer(), 
                                                          time = numeric(), 
                                                          ibs = numeric())
  
  # summaries across outer folds per model×cause
  if (nrow(ibs_per_fold_cause)) {
    key <- interaction(ibs_per_fold_cause$model, ibs_per_fold_cause$cause, drop = TRUE)
    
    split_list <- split(ibs_per_fold_cause$ibs, key)
    
    stats <- lapply(split_list, function(x) {
      c(mean = mean(x), sd = sd(x), median = median(x),
        q25 = as.numeric(quantile(x, 0.25, names = FALSE)),
        q75 = as.numeric(quantile(x, 0.75, names = FALSE)))
    })
    
    ibs_summary <- do.call(rbind, stats)
    
    # recover model and cause
    keys  <- names(split_list)
    parts <- read.table(text = keys, sep = ".", stringsAsFactors = FALSE,
                        col.names = c("model","cause"))
    ibs_summary <- cbind(parts, as.data.frame(ibs_summary, row.names = NULL))
    ibs_summary$cause <- as.integer(ibs_summary$cause)
    
    # if it is empty
  } else {
    ibs_summary <- data.frame(model=character(), cause=integer(),
                              mean=numeric(), sd=numeric(), median=numeric(), q25=numeric(), q75=numeric())
  }
  
  list(
    configs_per_cause  = configs_per_cause,
    ibs_per_fold_cause = ibs_per_fold_cause,
    ibs_per_time       = ibs_per_time,
    ibs_summary        = ibs_summary
  )
}
