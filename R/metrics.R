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

