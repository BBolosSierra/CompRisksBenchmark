### Nested cross-validation function
## df data frame with time, event and covariates
## model_key character name of registered model 
## grid data frame with hyper parameter grid
## V number of outer folds
## J number of inner folds
## seed
## metric_fn function that gives a score 
## maybe add parallelization

source("~/WORK/Benchmark/R/utils.R")

library(future)
library(future.apply)

Sys.setenv(
  OMP_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  NUMEXPR_NUM_THREADS = "1"
)

#plan(multisession, workers = parallel::detectCores(logical = FALSE) - 1L)
plan(sequential)

nested_cv <- function(df, model_key, 
                      grid = NULL, 
                      times, 
                      outer_folds = 5, 
                      inner_folds = 3, 
                      seed = 123,
                      metric_fn) {
  
  # control for df having the right columns
  stopifnot(all(c("time","event") %in% names(df)))
  set.seed(seed)
  
  # get the model
  mdl <- get_cr_model(model_key)
  meta <- mdl$info()
  
  # grid available? only for some models
  has_grid <- isTRUE(meta$needs_tuning)
  # create outer strata
  outer <- stratification(df$time, df$event, folds = outer_folds)
  results <- vector("list", outer_folds)
  # outer folds:
  for (v in seq(outer_folds)) {
    split_v <- outer$splits[[v]]
    train <- rsample::analysis(split_v)
    test <- rsample::assessment(split_v)

    x_tr_full <- train[, !(names(train) %in% c("time","event")), drop = FALSE]
    x_tst     <- test[, !(names(test) %in% c("time","event")), drop = FALSE]
    
    if (!has_grid) {
      fit  <- mdl$fit(x = x_tr_full, y_time = train$time, y_event = train$event, args = list())
      pred <- mdl$predict_cif(fit, x_tst, times)
      
      perf <- metric_fn(time = test$time, 
                        event = test$event, 
                        cif = pred, 
                        times = times,
                        fit_obj = fit, 
                        x_new = x_tst)

      results[[v]] <- list(fold = v, 
                           model_key = model_key,
                           times = times, 
                           metrics = list(causes = fit_obj$causes,
                                          brier_scores = perf$cause_scores, 
                                          ibs_scores = perf$cause_ibs)
                           )
    } else {
      # inner folds:
      inner <- stratification(time=train$time, event=train$event, folds=inner_folds)
      ## do the inner with parallelization and possibly with the grid search
      # random forest
      # reasonable values for hyper.
      # grid conbinations
      grid_df <- tidyr::expand_grid(!!!grid)
      # as list 
      grid_list <- lapply(seq_len(nrow(grid_df)), function(i) 
        as.list(grid_df[i,,drop=FALSE]))
      
      cat("Total of " , length(grid_list) , "grid combinations \n" )
      
      cfg_scores <- sapply(seq_along(grid_list), function(gi){
        
        cfg <- grid_list[[gi]]
        inner_vals <- numeric(inner_folds)
        
        cat("Grid combination: ", gi, "\n")
        cat("Configuration: ", str(cfg) , "\n")

        for (j in seq_len(inner_folds)){
          cat("Inner folds: ", j, "\n")
          
          split_j  <- inner$splits[[j]]
          train_in <- rsample::analysis(split_j)
          test_in  <- rsample::assessment(split_j)
          
          x_tr_in <- train_in[, !(names(train_in) %in% c("time","event")), drop = FALSE]
          x_tst_in <- test_in[, !(names(test_in) %in% c("time","event")), drop = FALSE]
          # fit with the combination of hyper
          fit_in <- mdl$fit(x = x_tr_in, 
                            y_time = train_in$time, 
                            y_event = train_in$event, 
                            args = cfg)
          cif_in <- mdl$predict_cif(fit_in, x_new = x_tst_in, times = times)
          
          # check with the ibs which is the best combination of grids...
          # perf_in <- metric_fn(time = test_in$time, 
          #                      event = test_in$event, 
          #                      cif = cif_in, 
          #                      times = times,
          #                      fit_obj = fit_in, 
          #                      x_new = x_tst_in)
          
          perf_in <- score_from_cifs(out = cif_in, 
                                test = test_in, 
                                times = times, 
                                causes = causes)
          #browser()
          inner_vals[j] <- perf_in$cause_ibs
          
        }
        mean(inner_vals)
      })
  
      best_idx <- which.min(cfg_scores)
      best_cfg <- grid_list[[best_idx]]
      
      inner_grid_results <- cbind(grid_df, score = cfg_scores)
      
      # now we have to refit on the outer test with the best config
      fit_obj  <- mdl$fit(x = x_tr_full, 
                      y_time = train$time, 
                      y_event = y_tr_event, 
                      args = best_cfg) 
      
      pred <- mdl$predict_cif(fit, x_tst, times)
      
      perf <- metric_fn(time = test$time, 
                        event = y_tst_event, 
                        cif   = pred, 
                        times = times,
                        fit_obj = fit_obj, 
                        x_new = x_tst)
      
      
      results[[v]] <- list(
        fold      = v, 
        model_key = model_key,
        times     = times, 
        best_cfg  = best_cfg,
        inner_grid = inner_grid_results[order(inner_grid_results$score), ],
        metrics = list(causes = fit_obj$causes,
                       brier_scores = perf$cause_scores, 
                       ibs_scores = perf$cause_ibs)
      )
    }
  }
  # retrieve for now
  return(results)
}