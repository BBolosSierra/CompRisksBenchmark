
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

stratification <- function(df, time, event, folds = 5) {
  # stratification by event
  #df <- data.frame(time = time, event = as.factor(event))
  df$event <- as.factor(df$event)
  # sample
  rsample::vfold_cv(df, v = folds, strata = "event")
  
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

# # temporary brier for fgr but should be made to work with any model
# metric_brier_rr_mean_fgr <- function(fit_obj, time, event, x_new, times,
#                                      cens.method = "ipcw", 
#                                      cens.code = 0) {
#   
#   times <- as.numeric(times)
#   
#   test <- data.frame(
#     time  = as.numeric(time),
#     event = if (is.factor(event)) as.integer(as.character(event)) else as.integer(event),
#     as.data.frame(x_new),
#     check.names = FALSE
#   )
#   
#   f_score <- Hist(time, event) ~ 1
#   
#   K <- length(fit_obj$causes)
#   
#   cause_scores <- list()
#   cause_ibs    <- list()
#   for (j in seq_len(K)) {
#     cause_j <- fit_obj$causes[j]
#     
#     sc <-  tryCatch(
#       riskRegression::Score(
#         object        = list(model = fit_obj$fits[[j]]),
#         formula       = f_score,
#         data          = test,
#         metrics       = c("brier"),
#         cause         = cause_j,
#         times         = times,
#         cens.method   = cens.method,
#         cens.code     = cens.code,
#         cens.model    = "km",
#         summary       = "ibs"
#         ),
#       error = function(e) NULL
#     )
#     br  <- sc$Brier$score[model == "model", Brier]
#     ibs <- sc$Brier$score[model == "model", IBS] 
# 
#     cause_scores[[j]] <- br
#     cause_ibs[[j]]    <- ibs
#     
#   }
#   
#   list(cause_scores = cause_scores, cause_ibs = cause_ibs)
# }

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
