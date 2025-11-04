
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
  cause_auc    <- list()
  for (i in seq_along(causes)) {
    k <- causes[i]
    M <- out[, k, , drop = FALSE]
    dim(M) <- c(n, Tm)  # n × T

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
    # Brier the lower the better
    br  <- res[[i]]$Brier$score[model == paste0("cif_cause_", k), Brier]
    ibs <- res[[i]]$Brier$score[model == paste0("cif_cause_", k), IBS] 
    # AUCt the higher the better
    auc <- res[[i]]$AUC$score[model == paste0("cif_cause_", k), AUC]
    
    cause_scores[[i]] <- br
    cause_ibs[[i]]    <- ibs
    cause_auc[[i]]    <- auc
    #browser()
  }
  list(cause_bs = cause_scores, 
       cause_ibs = cause_ibs, 
       cause_auc = cause_auc)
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
                               cmprsk = FALSE){
  
  # Allow vector of taus and corresponding prediction columns with minimal changes
  # If predictions is a vector, coerce to a one-column matrix
  if (is.vector(predictions)) {
    predictions <- matrix(as.numeric(predictions), ncol = 1L)
  } else {
    predictions <- as.matrix(predictions)
  }
  tau <- as.numeric(tau)
  # If a single column of predictions is provided with multiple taus, recycle that column
  if (ncol(predictions) == 1L && length(tau) > 1L) {
    predictions <- matrix(predictions[, 1L], nrow = length(predictions), ncol = length(tau))
  }
  if (ncol(predictions) != length(tau)) {
    stop("Number of columns in 'predictions' must match length(tau).")
  }
  
  # Extract the censoring probabilities
  G <- censor.prob.KM(time = time, 
                      status = status, 
                      cens.code = cens.code)
  # Order by id 
  #G <- as.numeric(as.matrix(G[order(G$id),]))
  #G <- G[, -ncol(G)]
  
  # Create an empty vector for weights
  n <- nrow(predictions)
  # W <- rep(0, n)  # not used downstream; keep comment but avoid unused var
  
  # Prepare outputs over possibly multiple taus
  BS_we_all <- numeric(length(tau))
  n_risk_all <- integer(length(tau))
  
  # Loop over evaluation times tau (supports vector taus)
  for (jj in seq_along(tau)) {
    tau_j <- tau[jj]
    p_j   <- predictions[, jj]
    
    # Binary indicator for individuals still at risk at tau
    Y_tilde <- (time > tau_j)
    
    # Binary indicator for individuals experiencing the event of interest by tau
    Y_true <- (time <= tau_j & status == cause)
    
    # Create a residuals vector for the weighted Brier score
    residuals <- rep(0, n)
    
    for (i in 1:n) {
      # Get the index of censoring time greater or equal than the individual's observed time
      indx1 <- which(G[, 1] >= time[i])
      # Get the index of time points greater or equal than evaluation time
      indx2 <- which(G[, 1] >= tau_j)
      
      # Calculate G1: censoring probabilities just before observed times T
      G1 <- if (length(indx1) > 0) G[indx1[1], 2] else 1
      
      # Calculate G2: censoring probabilities at tau or greater
      G2 <- if (length(indx2) > 0) G[indx2[1], 2] else 1
      
      if (cmprsk) {
        # Handle weights and residuals considering competing risks
        if (status[i] == cause && time[i] <= tau_j) {
          # Case 1: Event of interest occurs before tau
          # W[i] <- 1 / G1
          # Where the true outcome is 1, therefore penalizing far from 1 predictions
          residuals[i] <- (1 - p_j[i])^2 / G1
        } else if (status[i] != cause && status[i] != cens.code && time[i] <= tau_j) {
          # Case 2: Competing risks before tau
          # W[i] <- 1 / G1
          residuals[i] <- (p_j[i]^2) / G1
        } else if (status[i] == cens.code && time[i] <= tau_j) {
          # Case 3: Censored before tau
          # W[i] <- 0
          residuals[i] <- 0
        } else if (time[i] > tau_j) {
          # Case 4: Event or censoring after tau
          # W[i] <- 1 / G2
          residuals[i] <- (p_j[i]^2) / G2
        }
      } else {
        # Handle weights and residuals ignoring competing risks
        if (time[i] <= tau_j && status[i] == cause) {
          # Case 1: Event occurs before tau
          # W[i] <- 1 / G1
          residuals[i] <- (1 - p_j[i])^2 / G1
        } else if (time[i] <= tau_j && status[i] == cens.code) {
          # Case 2: Censored before tau
          # W[i] <- 0
          residuals[i] <- 0
        } else if (time[i] > tau_j) {
          # Case 3: Event or censoring after tau
          # W[i] <- 1 / G2
          residuals[i] <- (p_j[i]^2) / G2
        }
      }
    }
    
    # Normalize residuals to compute the weighted Brier score
    BS_we_all[jj] <- mean(residuals)
    n_risk_all[jj] <- sum(Y_tilde)
  }
  
  return(list(weighted.brier.score = BS_we_all,
              tau = tau,
              n = n,
              n.risk = n_risk_all))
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
  # Loop through array
  # Rows: individuals, Columns: time points
  bs <-  WeightedBrierScore(predictions = prediction_matrix,
                            tau = taus,
                            time =  time,
                            status = status,
                            cause = cause, 
                            cens.code = cens.code, 
                            cmprsk = cmprsk)$weighted.brier.score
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