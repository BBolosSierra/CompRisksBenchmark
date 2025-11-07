library(arrow)
library(jsonlite)
library(dplyr)

# function that unifies datasets 
prepare_data <- function(df, time_col, event_col) {

  nm <- names(df)
  nm[nm == time_col]  <- "time"
  nm[nm == event_col] <- "event"
  names(df) <- nm
  
  df$time  <- as.numeric(df$time)
  df$event <- as.integer(df$event)
  
  # Sort by time maybe not necessary 
  df[order(df$time), , drop = FALSE]
}

create_nested_splits <- function(df, 
                                 time_col, 
                                 event_col,
                                 id_col = NULL,
                                 out_dir = NULL,
                                 outer_folds = 5, 
                                 inner_folds = 3, 
                                 seed = 123, 
                                 times) {
  
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  

  df <- prepare_data(df=df, time_col=time_col, event_col=event_col)

  # ids might be given or not
  if (!is.null(id_col)) {
    df$row_id <- df[[id_col]]
  } else {
    df$row_id <- seq_len(nrow(df))
    id_col <- "row_id"
  }
  
  # get the features cols
  core_cols <- c(time_col, event_col, id_col)
  feature_cols <- setdiff(names(df), core_cols)
  
  # creating a list of results for python to see
  for_python <- list(
    version = 1,
    outer_folds = outer_folds,
    inner_folds = inner_folds,
    features = feature_cols
  )
  
  jsonlite::write_json(for_python, file.path(out_dir, "manifest.json"), auto_unbox = TRUE, pretty = TRUE)
  jsonlite::write_json(times, file.path(out_dir, "times.json"), auto_unbox = TRUE)
  
  set.seed(seed)
  
  # running the stratification on outer splits 
  outer <- rsample::vfold_cv(df, v = outer_folds, strata = "event")
  
  for (v in seq_len(outer_folds)) { 
    split_v <- outer$splits[[v]]
    train <- rsample::analysis(split_v)
    test <- rsample::assessment(split_v)
    
    # create folderfor outer folds
    out_v_dir <- file.path(out_dir, sprintf("outer_%d", v))
    if (!dir.exists(out_v_dir)) dir.create(out_v_dir, recursive = TRUE, showWarnings = FALSE)
    
    # outer train and test in parquet form
    arrow::write_parquet(train %>% select(time, event, all_of(feature_cols), row_id),
                  file.path(out_v_dir, "train.parquet"))
    arrow::write_parquet(test %>% select(time, event, all_of(feature_cols), row_id),
                  file.path(out_v_dir, "test.parquet"))
    
    # inner folds
    set.seed(seed + v)
    inner <- rsample::vfold_cv(train, v = inner_folds, strata = "event")
    
    # create folder for the inner:
    inner_dir <- file.path(out_v_dir, "inner")
    if (!dir.exists(inner_dir)) dir.create(inner_dir, showWarnings = FALSE)
    
    for (j in seq_len(inner_folds)){
      split_j  <- inner$splits[[j]]
      train_in <- rsample::analysis(split_j)
      val_in <- rsample::assessment(split_j)
      
      # create folder 
      fold_j_dir <- file.path(inner_dir, sprintf("fold_%d", j))
      if (!dir.exists(fold_j_dir)) dir.create(fold_j_dir, showWarnings = FALSE)
      
      # save indexes
      idx_payload <- list(
        train_row_id = train_in[["row_id"]],
        val_row_id   = val_in[["row_id"]]
      )
      jsonlite::write_json(idx_payload, file.path(fold_j_dir, "indices.json"), auto_unbox = TRUE)
      
    }
  }
  invisible(TRUE)
}
  
  
  

## this is like DeepHit 
sim_cmprks <- function(n=30000, 
                       p_block = 4,
                       gammas = 10, # y1 = y2 = y3 = 10
                       cens_frac = 0.5, 
                       cap = NULL, # adding a upper limit to eta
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
  eta1 <- (g3_x3)^2 + g1_x1
  eta2 <- (g3_x3)^2 + g2_x2
  
  #might need of limits ... to avoid NA when gamma is high
  if (!is.null(cap)) {
    eta1 <- pmin(pmax(eta1, -cap), cap)
    eta2 <- pmin(pmax(eta2, -cap), cap)
  }
  
  # mean parameter
  mu1 <- exp(eta1)
  mu2 <- exp(eta2)
  
  # hitting times
  T1 <- rexp(n, rate = 1/mu1)
  T2 <- rexp(n, rate = 1/mu2)
  
  # maybe some truncated exponential?
  # u1 <- runif(n)
  # u2 <- runif(n)
  # T1 <- -log(1 - u1 * (1 - exp(-lambda1 * 200))) / lambda1
  # T2 <- -log(1 - u2 * (1 - exp(-lambda2 * 200))) / lambda2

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
  if (any(tie)) {
    # to break the tie
    tmp[tie] <- sample(c(1L, 2L), sum(tie), replace = TRUE)
  } 
  
  # final cause
  cause[uncens] <- tmp

  # out
  colnames(x1) <- sprintf("x1_%d", seq_len(p_block))
  colnames(x2) <- sprintf("x2_%d", seq_len(p_block))
  colnames(x3) <- sprintf("x3_%d", seq_len(p_block))
  
  #browser()
  data.frame(Tobs, cause, x1, x2, x3)
  
}

stratification <- function(df, time, event, folds = 5) {
  # stratification by event
  #df <- data.frame(time = time, event = as.factor(event))
  df$event <- as.factor(df$event)
  # sample
  rsample::vfold_cv(df, v = folds, strata = "event")
  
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


# build path to store cifs later
build_store_paths_r <- function(out_dir, model, fold) {
  p <- file.path(out_dir, model, sprintf("outer_%d", fold))
  if (!dir.exists(p)) dir.create(p, recursive = TRUE)
  p
}


# save cifs in R
save_cif_r <- function(out_dir, cif, times, row_ids, causes) {
  n <- dim(cif)[1]
  K <- dim(cif)[2]
  Tm <- dim(cif)[3]
  
  df <- data.frame(
    row_id = rep(row_ids, each = K * Tm),
    cause  = rep(rep(causes, each = Tm), times = n),
    time   = rep(times, times = n * K),
    cif    = as.vector(cif)
  )
  
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
  arrow::write_parquet(df, file.path(out_dir, "cif.parquet"))
}

summarize_out_of_sample <- function(results, times) {
  tab <- list()
  for (i in seq_along(results)) {
    r <- results[[i]]
    model <- names(results)[[i]]
    outer_folds <- length(r)
    
    for (v in seq_len(outer_folds)) {
      res_fold <- r[[v]]
      causes <- length(res_fold$cause_bs)
      
      for (cause in seq_len(causes)) {
        bs <- res_fold$cause_bs[[cause]]
        ibs <- res_fold$cause_ibs[[cause]]
        auc <- res_fold$cause_auc[[cause]]

        tab[[length(tab) + 1]] <- data.frame(
            model = model,
            fold = v,
            cause = cause,
            bs = bs,
            ibs = ibs,
            auc = auc, 
            times = times
          )
      }
    }
  }
  do.call(rbind, tab)
} 

aggregate_out_of_sample <- function(df) {
  agg_one <- function(metric) {
    
    a <- aggregate(df[[metric]], by = list(model=df$model, 
                                           cause=df$cause, 
                                           time=df$time),
                   FUN = function(x) c(mean = mean(x, na.rm=TRUE),
                                       median = median(x, na.rm=TRUE),
                                       sd = stats::sd(x, na.rm=TRUE), 
                                       n = sum(x), 
                                       lwr = quantile(x, 0.025, na.rm=TRUE, names = FALSE),
                                       upr = quantile(x, 0.975, na.rm=TRUE, names = FALSE)))
  }
  
  bs  <- data.frame(agg_one("bs"))
  ibs <-  data.frame(agg_one("ibs"))
  auc <-  data.frame(agg_one("auc"))
  
  list(bs = bs, ibs = ibs, auc = auc)
}


plot_out_of_sample <- function(agg, metrics = c("bs", "ibs", "auc"), cause = NULL) {

  for (metric in metrics) {
    
    if (metric %in% c("bs", "ibs", "auc")) ylimit <- c(0, 1)

    df <- agg[[metric]]
    
    # if cause no given then the cause 1 
    if (!is.null(cause)) df <- df[df$cause == cause, , drop = FALSE]
  
    p <- ggplot(df, aes(x = time, y = x[, "median"], color = model, fill = model, group = model)) +
      geom_ribbon(aes(ymin = x[, "lwr"], ymax = x[, "upr"]), alpha = 0.15, color = NA) +
      geom_line(size = 0.9) +
      ylim(ylimit) +
      labs(x = "Time", y = toupper(metric), color = "Model", fill = "Model") +
      {if (is.null(cause)) facet_wrap(~ cause, scales = "free_y") else NULL} +
      theme_minimal(base_size = 12) +
      theme(legend.position = "top")
    
    print(p)
  }
  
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
      c(mean = mean(x), sd = sd(x), median = median(x))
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
