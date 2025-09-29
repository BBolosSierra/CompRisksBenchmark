### Nested cross-validation function
## df data frame with time, event and covariates
## model_key character name of registered model 
## grid data frame with hyper parameter grid
## F number of outer folds
## I number of inner folds
## seed
## metric_fn function that gives a score 
## maybe add parallelization

source("~/WORK/Benchmark/R/utils.R")

nested_cv <- function(df, model_key, grid = NULL, times, V = 5, J = 3, seed = 1,
                      metric_fn) {
  
  # control for df having the right columns
  stopifnot(all(c("time","event") %in% names(df)))
  set.seed(seed)
  
  # get the model
  mdl <- get_cr_model(model_key)
  meta <- mdl$info()
  
  # grid available? only for some models
  if (is.null(grid)) grid <- meta$default_grid()
  has_grid <- isTRUE(meta$needs_tuning) && nrow(grid) > 0
  
  if (has_grid) {
    grid_list <- vector("list", nrow(grid))
    for (i in seq_len(nrow(grid))) grid_list[[i]] <- as.list(grid[i, , drop = FALSE])
  } else {
    grid_list <- list(list())
  }
  
  # create outer strata
  outer <- stratification(df$time, df$event)
  results <- vector("list", V)
  # outer folds:
  for (v in seq(V)) {
    split_v <- outer$splits[[v]]
    train <- rsample::analysis(split_v)
    test <- rsample::assessment(split_v)
    
    x_tr_full <- train[, !(names(train) %in% c("time","event")), drop = FALSE]
    x_tst     <- test[, !(names(test) %in% c("time","event")), drop = FALSE]
    
    if (!has_grid) {
      fit  <- mdl$fit(x = x_tr_full, y_time = train$time, y_event = train$event, args = list())
      pred <- mdl$predict_cif(fit, x_tst, times)
      perf <- metric_fn(time = test$time, event = test$event, cif = pred, times = times)
      results[[v]] <- list(best = tibble::tibble(), perf = perf)
      # neeeds to be finished
    } else {
      # inner folds:
      inner <- stratification(time=train$time, event=train$event, folds=J)
      ## do the inner with parallelization and possibly with the grid search
    }
  }
}