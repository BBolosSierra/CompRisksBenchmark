### our own implementation for calibration
# so we have multiple method options:
CalibrationPlot <- function(model_name, 
                            predictions, # any model CIF or S predictions
                            data, 
                            time, 
                            status, 
                            tau, 
                            cause=1, 
                            cens.code=0,
                            predictions.type = c("CIF", "survival"), # only ready for cmprsk
                            method = c("quantiles", "pseudovalues", "subdistribution"),
                            #kernel.smoothing = TRUE,
                            bandwidth = NULL,
                            quantiles=10,
                            n.knots = 5,
                            graph = TRUE) {
  
  if (missing(predictions.type) || is.null(predictions.type)) { stop("Error. Enter the type of predictions 'CIF' or 'survival'")}
  if (predictions.type == "survival") {predictions = 1-predictions}
  #browser()
  # 1) Pseudovalue method
  if (method == "pseudovalues"){
    # 1.1 Calculate pseudovalues with prodlim
    margForm <- prodlim::Hist(time, status,
                              cens.code=cens.code)~1
    margFit  <- prodlim::prodlim(margForm,data=data)
    
    pseudo   <- prodlim::jackknife(margFit,
                                   cause=cause,
                                   times=tau)
    
    # Alternatively with pseudoci
    #cause_col <-  paste0("cause", cause)
    #pseudo <- pseudo::pseudoci(time, status, tmax=tau)$pseudo[[cause_col]]
    
    # 1.2 Nearest neighbors kernel smoothing with prodlim
    #predictions<- round(p,2)
    predictions <- na.omit(predictions)
    bw <- bandwidth
    if (is.null(bandwidth)) {
      bw <- prodlim::neighborhood(predictions, bandwidth)$bandwidth
    }
    nbh <- prodlim::meanNeighbors(x=predictions,y=pseudo,bandwidth=bw)
    plotFrame <- data.frame(pred=nbh$uniqueX,obs=nbh$averageY)
    # Next step: Alternative for neareast neighbours ?
    
    # 2) Quantiles method  
  } else if (method == "quantiles") {
    # Create the 10 levels of intervals for predicted risk
    pcut <- cut(predictions,quantiles,include.lowest=TRUE)
    # Calculate the mean per each of the 10 levels
    Pred=tapply(predictions,pcut,mean)
    # Levels as dataset
    newdata=data.frame(pcut=levels(pcut))
    # Fit prodlim. Discrete predictor variable: pcut 
    qfit <- prodlim::prodlim(formula = prodlim::Hist(time,
                                                     status,
                                                     cens.code) ~ pcut, data = data)
    
    # Observed risk 
    obs = stats::predict(qfit, newdata = data.frame(pcut=levels(pcut)), 
                         cause=cause,
                         mode="matrix",
                         times=tau,
                         type="cuminc") ### what if survival?
    
    # Dataframe with both observed and predicted
    plotFrame=data.frame(pred=tapply(predictions,pcut,mean),
                         obs=obs)
    
    # 3) Subdistribution hazard method
  } else if (method == "subdistribution"){
    # Complementary log-log
    cll_pred        <- log(-log(1 - predictions))
    # Splines
    basis           <- splines::ns(cll_pred, df = n.knots + 1)
    colnames(basis) <- paste0("basisf_", colnames(basis))
    cols            <- colnames(basis)
    basis           <- cbind.data.frame(basis, time)
    basis$status    <- status  
    # Calibrate 
    calib_fgr <- riskRegression::FGR(formula = reformulate(response = "prodlim::Hist(time, status)", termlabels = cols),
                                     cause = cause,
                                     data = basis)
    plotFrame=data.frame(pred=predictions,
                         obs=predict(calib_fgr, times = tau, newdata = basis))
  } else {
    stop("Error. Enter a method to calculate the approximation to observed values. The options are 'pseudovalues', 'quantiles' or 'subdistribution'.")
  }
  
  # Plot and Fit a LOESS smooth curve to the pseudo-values vs predicted CIFs
  if (graph == TRUE) {
    graph <- ggplot(plotFrame, aes(x = pred, y = obs)) +
      geom_smooth(method = "loess", color = "blue") +
      geom_point(alpha = 0.5) +  # Add points for each individual
      geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "red") +  # Ideal calibration line
      labs(
        x = "Predicted",
        y = paste0("Observed (", method, ")"),
        title =  paste0(model_name, " Calibration plot for ", predictions.type, " with ", method, " at time ", round(tau, 1)),
      ) +
      theme_minimal()
    
    return(list(graph=graph, values=plotFrame))
    
  } else {
    return(values = plotFrame)
  }
}


# SurvMetrics function to calculate the C-index CR
# Follows Wolbers notation, but fails to account 
# for varying time of evaluation
# it is also very slow
CindexCR <- function(time, status, predicted, Cause_int = 1) {
  if (any(is.na(time))) {
    stop("The input vector cannot have NA")
  }
  if (any(is.na(status))) {
    stop("The input vector cannot have NA")
  }
  if (any(!(status %in% c(0, 1, 2)))) {
    stop("The status must be 0 or 1 or 2")
  }
  if (any(is.na(predicted))) {
    stop("The input vector cannot have NA")
  }
  if (!(Cause_int %in% status)) {
    stop("Invalid input of Cause_int")
  }
  if (min(time) <= 0) {
    stop("Survival time must be positive")
  }
  
  Time_survival <- time
  Censoring <- ifelse(status == 0, 0, 1)
  Cause <- ifelse(status == 2, 2, 1)
  Prediction <- -log(predicted)
  ### why? so the tau (time of evaluation) is always set to max time.
  Time <- max(Time_survival) + 1
  
  n <- length(Prediction)
  A <- matrix(0, nrow = n, ncol = n)
  B <- matrix(0, nrow = n, ncol = n)
  Q <- matrix(0, nrow = n, ncol = n)
  N_t <- matrix(0, nrow = n, ncol = n)
  Num_mat <- matrix(0, nrow = n, ncol = n)
  Den_mat <- matrix(0, nrow = n, ncol = n)
  Num <- 0
  Den <- 0
  for (i in 1:n) {
    A[i, which(Time_survival[i] < Time_survival)] <- 1
    B[i, intersect(intersect(which((
      Time_survival[i] >= Time_survival
    )), which(Cause != Cause_int)), which(Censoring == 1))] <- 1
    Q[i, which(Prediction[i] > Prediction)] <- 1
  }
  for (i in 1:n) {
    ## if Time is always set to max(Time_Survival)... this is always true
    if (Time_survival[i] <= Time && ## redundant
        Cause[i] == Cause_int && Censoring[i] == 1) {
      N_t[i, ] <- 1
    }
  }
  Num_mat <- (A + B) * Q * N_t
  Den_mat <- (A + B) * N_t
  Num <- sum(Num_mat)
  Den <- sum(Den_mat)
  # only modification I want to know evaluation times tau
  return(list(cindex=Num / Den, time_ev = Time))
}

# generic function to calculate brier
score_from_cifs <- function(out, test, times, causes,
                            time_col = "time", status_col = "event",
                            metrics = c("brier","auc", "cindex_tau"),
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
  cause_cindex_pec  <- list()
  cause_cindex_survM  <- list()
  
  for (i in seq_along(causes)) {
    k <- causes[i]
    M <- out[, k, , drop = FALSE]
    dim(M) <- c(n, Tm)  # n × T
    k_name <- paste0("cif_cause_", k)
    
    preds_list <- setNames(list(M), k_name)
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
    br  <- res[[i]]$Brier$score[model == k_name, Brier]
    ibs <- res[[i]]$Brier$score[model == k_name, IBS] 
    # AUCt the higher the better
    auc <- res[[i]]$AUC$score[model == k_name, AUC]
    
    cause_scores[[i]] <- br
    cause_ibs[[i]]    <- ibs
    cause_auc[[i]]    <- auc
    
    ## pec
    # https://github.com/cran/pec/blob/a3c0ab0f918aa6bf3e8b4025f58a8cb191a02787/src/cindex.c#L4
    cidx_pec <- pec::cindex(
      object     = preds_list,
      formula    = f,
      data       = test,
      eval.times = times,
      pred.times = times,
      cause      = k,
      cens.model = "marginal",
      splitMethod = "noPlan", 
      verbose = FALSE
      
    )
    cause_cindex_pec[[i]] <- cidx_pec$AppCindex[[k_name]]

    ## survmetrics
    ## it does only take a 1d vector of time, event and pred. 
    ## evaluation is always done at max time by design. 
    ## if we want a C-index at each time point, we actually 
    ## need to do that outside of the function
    cif_mat <- preds_list[[k_name]]
    
    cidx_survM <- lapply(seq_len(ncol(cif_mat)), function(j) {
      predicted <- cif_mat[, j]
  
      CindexCR(
        time      = test$time,
        status    = test$event,
        predicted = 1-predicted, ## needs 1-predicted...
        Cause_int = k
      )
    })
    
    cidx_by_time <- sapply(cidx_survM, `[[`, "cindex")
    eval_time <- sapply(cidx_survM, `[[`, "time_ev")
  
    cause_cindex_survM[[i]] <- list(cidx_by_time, eval_time)
  }
  
  list(cause_bs = cause_scores, 
       cause_ibs = cause_ibs, 
       cause_auc = cause_auc, 
       cause_cindex_pec = cause_cindex_pec, 
       cause_cindex_survM = cause_cindex_survM)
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