### Nested cross-validation function

source("~/WORK/Benchmark/R/utils.R")

library(future)
library(future.apply)

Sys.setenv(
  OMP_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  NUMEXPR_NUM_THREADS = "1"
)

# plan(multisession, workers = parallel::detectCores(logical = FALSE) - 1L)
# plan(sequential)
# plan(multisession)
# 
# nested_cv <- function(df, model_key, 
#                       grid = NULL, 
#                       times, 
#                       outer_folds = 5, 
#                       inner_folds = 3, 
#                       seed = 123,
#                       metric_fn) {
#   
#   # control for df having the right columns
#   stopifnot(all(c("time","event") %in% names(df)))
#   set.seed(seed)
#   
#   # get the model
#   mdl <- get_cr_model(model_key)
#   meta <- mdl$info()
#   
#   # grid available? only for some models
#   has_grid <- isTRUE(meta$needs_tuning)
#   # create outer strata
#   outer <- stratification(df = df, df$time, df$event, folds = outer_folds)
#   results <- vector("list", outer_folds)
#   causes <- sort(unique(df$event[df$event != 0]))
#   # outer folds:
#   for (v in seq(outer_folds)) {
#     cat("Fold" , v , ": \n" )
#     split_v <- outer$splits[[v]]
#     train <- rsample::analysis(split_v)
#     test <- rsample::assessment(split_v)
# 
#     x_tr_full <- train[, !(names(train) %in% c("time","event")), drop = FALSE]
#     x_tst     <- test[, !(names(test) %in% c("time","event")), drop = FALSE]
#     
#     if (!has_grid) {
#       fit  <- mdl$fit(x = x_tr_full, y_time = train$time, y_event = train$event, args = list())
#       pred <- mdl$predict_cif(fit, x_tst, times)
#       
#       # perf <- metric_fn(time = test$time, 
#       #                   event = test$event, 
#       #                   cif = pred, 
#       #                   times = times,
#       #                   fit_obj = fit, 
#       #                   x_new = x_tst)
#       
#       perf <- score_from_cifs(out = pred, 
#                               test = test, 
#                               times = times, 
#                               causes = fit$causes)
# 
#       results[[v]] <- list(fold = v, 
#                            model_key = model_key,
#                            times = times, 
#                            metrics = list(causes = fit$causes,
#                                           brier_scores = perf$cause_scores, 
#                                           ibs_scores = perf$cause_ibs)
#                            )
#     } else {
#       # inner folds:
#       inner <- stratification(df=train, time=train$time, event=train$event, folds=inner_folds)
#       ## do the inner with parallelization and possibly with the grid search
#       # random forest
#       # reasonable values for hyper.
#       # grid conbinations
#       grid_df <- tidyr::expand_grid(!!!grid)
#       # as list 
#       grid_list <- lapply(seq_len(nrow(grid_df)), function(i) 
#         as.list(grid_df[i,,drop=FALSE]))
#       
#       cat("Total of " , length(grid_list) , "grid combinations \n" )
#       
#       #cfg_scores <- future_lapply(seq_along(grid_list), function(gi){
#       cfg_scores <- sapply(seq_along(grid_list), function(gi){  
#         
#         cfg <- grid_list[[gi]]
#         #inner_vals <- numeric(inner_folds)
#         #inner_vals <- matrix(NA_real_, nrow = length(causes), ncol = inner_folds)
#         inner_vals <- matrix(NA_real_, nrow = length(causes), ncol = inner_folds)
#     
#         cat("Grid combination: ", gi, "\n")
#         cat("Configuration: ", str(cfg) , "\n")
# 
#         for (j in seq_len(inner_folds)){
#           cat("Inner folds: ", j, "\n")
#           
#           split_j  <- inner$splits[[j]]
#           train_in <- rsample::analysis(split_j)
#           test_in  <- rsample::assessment(split_j)
# 
#           x_tr_in <- train_in[, !(names(train_in) %in% c("time","event")), drop = FALSE]
#           x_tst_in <- test_in[, !(names(test_in) %in% c("time","event")), drop = FALSE]
#           
#           cat("Fit Inner folds: ", j, "\n")
#           # fit with the combination of hyper
#           fit_in <- mdl$fit(x = x_tr_in, 
#                             y_time = train_in$time, 
#                             y_event = train_in$event, 
#                             args = cfg)
#           cat("Predict Inner folds: ", j, "\n")
#           # predict cif
#           cif_in <- mdl$predict_cif(fit_in, x_new = x_tst_in, times = times)
#           
#           # evaluate on ibs 
#           perf_in <- score_from_cifs(out = cif_in, 
#                                 test = test_in, 
#                                 times = times, 
#                                 causes = fit_in$causes)
#           
#           cat("Evaluate Inner folds: ", j, "\n")
#           
#           #browser()
#           for (ci in seq_along(causes)) {
#             k <- causes[ci]
#             # save the last ibs value per cause
#             ibs_k <- perf_in$cause_ibs[[k]]
#             # save the last ibs, which is the one across all times
#             inner_vals[ci, j] <- tail(perf_in$cause_ibs[[k]], 1)
#           }
#         }
#         inner_vals
#         #browser()
#       # }, 
#       # future.seed = TRUE, 
#       # future.packages = c("survival", "riskRegression", "data.table"))
#       })
#       
#       # cfg_scores: 
#       # rows: fold numbers x causes, columns: number of grids
#       # we can average acros columns (inner folds) to get the ibs per cause and grid
#       ncause <- length(causes)
#       nfolds <- inner_folds
#       ngrids <- length(grid_list)
#       
#       # with no parallelization
#       cfg_mat <- array(as.vector(cfg_scores),
#             dim = c(ncause, nfolds, ngrids),
#             dimnames = list(
#               cause = paste0("cause_", causes),
#               fold  = paste0("fold_",  seq_len(nfolds)),
#               grid  = paste0("cfg_",   seq_len(ngrids))
#             ))
#       
#       # with parallelization cfg is a list
#       # cfg_mat <- array(unlist(cfg_scores),
#       #                  dim = c(ncause, nfolds, ngrids),
#       #                  dimnames = list(
#       #                    cause = paste0("cause_", causes),
#       #                    fold  = paste0("fold_",  seq_len(nfolds)),
#       #                    grid  = paste0("cfg_",   seq_len(ngrids))
#       #                    ))
#       
#       # we can average acros columns (inner folds) to get the ibs per cause and grid
#       cfg_av <- apply(cfg_mat, c(1, 3), mean, na.rm = TRUE)
#       # getting the grid with better results per cause
#       # select the min ibs -> better predictions
#       best_idx <- apply(cfg_av, 1, which.min)
#       best_cfg <- mapply(function(i) grid_list[[i]],
#                          best_idx,
#                          SIMPLIFY = FALSE)
#       
#       #best_cfg[["cause_1"]]   
#       #best_cfg[["cause_2"]] 
#       
#       #inner_grid_results <- cbind(grid_df, score = cfg_scores)
#       
#       fits_by_cause <- vector("list", ncause)
#       pred <- array(NA_real_, dim = c(nrow(x_tst), ncause, length(times)))
#       # refit on the outer test with the best config 
#       # the best config may vary per cause... ?
#       for (ci in seq_along(causes)) {
#         k <- causes[ci]
#         cfg_i <- best_cfg[[paste0("cause_", k)]]
# 
#         fit_i  <- mdl$fit(x = x_tr_full,
#                           y_time  = train$time,
#                           y_event = train$event,
#                           args    = cfg_i)
#         
#         fits_by_cause[[ci]] <- fit_i
#         
#         pred_i <- mdl$predict_cif(fit_i, x_new = x_tst, times = times)
#         
#         # prediction by cause
#         pred[, ci, ] <- pred_i[, ci, ]
#         
#         
#       }
#       #browser()
#       # score on the outer test
#       perf <- score_from_cifs(out    = pred,
#                               test   = test,
#                               times  = times,
#                               causes = causes)
#       
#       # save results
#       results[[v]] <- list(
#         fold      = v, 
#         model_key = model_key,
#         times     = times, 
#         best_cfg  = best_cfg,
#         metrics = list(causes = causes,
#                        #brier_scores = perf$cause_scores, 
#                        ibs_scores = perf$cause_ibs)
#       )
#     }
#   }
#   # retrieve for now
#   return(results)
# }



#### same function but now takes pre-defined sets: 
nested_cv_from_bench <- function(out_dir = "../BenchResults",
                                 model_key,
                                 grid = NULL,
                                 seed = 123,
                                 verbose = TRUE,
                                 impute_method = "median_mode",
                                 m = 1, # mice
                                 maxit = 100, # mice
                                 drop_cols_after_impute = NULL) {
  
  # get all json info 
  manifest_path <- file.path(out_dir, "manifest.json")
  times_path    <- file.path(out_dir, "times.json")
  schema_path   <- file.path(out_dir, "data_types.json")
  
  man   <- jsonlite::fromJSON(manifest_path, simplifyVector = TRUE)
  times <- as.numeric(jsonlite::fromJSON(times_path, simplifyVector = TRUE))
  times <- sort(unique(times))
  
  # contains the data types
  schema <- jsonlite::fromJSON(schema_path, simplifyVector = TRUE)
  
  # get the folds
  outer_folds <- as.integer(man$outer_folds)
  inner_folds <- as.integer(man$inner_folds)
  feature_cols <- setdiff(man$features, "row_id")
  
  # model info just as before
  mdl  <- get_cr_model(model_key)
  meta <- mdl$info()
  has_grid <- isTRUE(meta$needs_tuning)
  
  # expand the list to list
  if (has_grid){
    grid_df <- tidyr::expand_grid(!!!grid)
    # as list 
    grid_list <- lapply(seq_len(nrow(grid_df)), function(i) 
      as.list(grid_df[i,,drop=FALSE]))
    if (verbose) {
      cat("Model:", meta$name, "\n")
      cat("Outer folds:", outer_folds, " | Inner folds:", inner_folds, "\n")
      cat("Has tuning:", has_grid, " | #grid cfgs:", length(grid_list), "\n")
    }
  # No tunning
  } else {
    if (verbose) {
      cat("Model:", meta$name, "\n")
      cat("Outer folds:", outer_folds, "\n")
    }
  }
  
  results <- vector("list", outer_folds)
  
  for (v in seq_len(outer_folds)) {
    fold_dir <- file.path(out_dir, sprintf("outer_%d", v))
    tr_path  <- file.path(fold_dir, "train.parquet")
    te_path  <- file.path(fold_dir, "test.parquet")

    train <- apply_data_types(as.data.frame(arrow::read_parquet(tr_path)),
                              schema = schema)
    test  <- apply_data_types(as.data.frame(arrow::read_parquet(te_path)),
                              schema = schema)
    
    causes <- sort(unique(train$event[train$event != 0]))
    
    if (!("row_id" %in% names(train)) || !("row_id" %in% names(test)))
      stop("row_id column not found in train/test for outer ", v)
    
    rownames(train) <- as.character(train$row_id); train$row_id <- NULL
    rownames(test)  <- as.character(test$row_id);  test$row_id  <- NULL
    
    # features matrix
    #x_tr_full <- as.matrix(train[, feature_cols, drop = FALSE])
    #x_tst     <- as.matrix(test[,  feature_cols, drop = FALSE])
    
    set.seed(seed + v)
    
    if (!has_grid) {
      
      #fit  <- mdl$fit(x = x_tr_full, y_time = train$time, y_event = train$event, args = list())
      #pred <- mdl$predict_cif(fit, x_tst, times)
      # impute if needed
      # detects if missings values are present and then it imputes them
      imp_outer <- impute_split(
        train = train,
        test  = test,
        feature_cols = feature_cols,
        drop_cols_after_impute = drop_cols_after_impute,
        method = impute_method,
        m = m, 
        maxit = maxit,
        seed = seed + 1000L + v
      )
      
      feature_cols <- feature_cols[!feature_cols %in% drop_cols_after_impute]
      
      cif_list <- vector("list", imp_outer$m)
      
      for (k in seq_len(imp_outer$m)) {
        tr_k <- imp_outer$imputations[[k]]$train
        te_k <- imp_outer$imputations[[k]]$test
        
        dm <- remake_X(tr_k, te_k, feature_cols)
        
        x_tr_full <- dm$x_train
        x_tst     <- dm$x_new
        
        #x_tr_full <- as.matrix(tr_k[, feature_cols, drop = FALSE])
        #x_tst     <- as.matrix(te_k[, feature_cols, drop = FALSE])

        fit  <- mdl$fit(x = x_tr_full,
                        y_time  = tr_k$time,
                        y_event = tr_k$event,
                        args    = list())
        
        cif_list[[k]] <- mdl$predict_cif(fit, x_tst, times)
      }
      
      # pool the cifs by computing mean...
      pred <- pool_cifs_mean(cif_list)

      perf <- score_from_cifs(out = pred,
                              test = test,
                              times = times,
                              causes = causes)

      store_dir <- build_store_paths_r(out_dir,
                                       model = model_key, fold = v)
      
      save_cif_r(store_dir, cif = pred, times = times,
                 row_ids = rownames(test), causes = causes)

      results[[v]] <- list(fold = v, 
                           model_key = model_key,
                           times = times, 
                           metrics = list(causes = fit$causes,
                                          cause_bs = perf$cause_bs, 
                                          cause_ibs = perf$cause_ibs)
      )
      if (verbose) {
        cat("[outer", v, "] done (no tuning) \n")}
      
      # when hyperpatameters are needed 
    } else {
      inner_dir <- file.path(fold_dir, "inner")
      inner_dirs <- if (dir.exists(inner_dir)) {
        dd <- list.dirs(inner_dir, recursive = FALSE, full.names = TRUE)
        dd[grepl("fold_[0-9]+$", basename(dd))]
      } 
      
      # going through the grid configurations
      cfg_scores <- sapply(seq_along(grid_list), function(gi){
        cfg <- grid_list[[gi]]
        if (verbose) {
          cat("[outer", v, "] grid", gi, " /", length(grid_list), ":", 
              paste(names(cfg), cfg, collapse=" "), "\n")
        }
        
        inner_vals <- matrix(NA_real_, nrow = length(causes), ncol = inner_folds)
        # going through each inner fold
        for (j in seq_along(inner_dirs)) {
          idx_path <- file.path(inner_dirs[j], "indices.json")
          idx <- jsonlite::fromJSON(idx_path, simplifyVector = TRUE)
          
          # retrieve the indexes that are sotred in json
          tr_ids <- as.character(idx$train_row_id)
          va_ids <- as.character(idx$val_row_id)
          
          train_in <- train[tr_ids, , drop = FALSE]
          val_in   <- train[va_ids, , drop = FALSE]
          
          #x_tr_in <- as.matrix(train_in[, feature_cols, drop = FALSE])
          #x_va_in <- as.matrix(val_in[,   feature_cols, drop = FALSE])

          
          # fit with the combination of hyper
          #fit_in <- mdl$fit(x = x_tr_in, y_time = train_in$time, y_event = train_in$event, args = cfg)
          # predict cif
          #cif_in <- mdl$predict_cif(fit_in, x_new = x_va_in, times = times)
          
          imp_inner <- impute_split(
            train = train_in,
            test  = val_in,
            feature_cols = feature_cols,
            drop_cols_after_impute = drop_cols_after_impute,
            method = impute_method,
            m = m, 
            maxit = maxit,
            seed = seed + 2000L + v*100L + j
          )
          
          feature_cols <- feature_cols[!feature_cols %in% drop_cols_after_impute]
          
          cif_list <- vector("list", imp_inner$m)
          
          for (k in seq_len(imp_inner$m)) {
            tr_k <- imp_inner$imputations[[k]]$train
            va_k <- imp_inner$imputations[[k]]$test
            
            dm <- remake_X(tr_k, va_k, feature_cols)
            
            x_tr_in <- dm$x_train
            x_va_in <- dm$x_new
            
            #x_tr_in <- as.matrix(tr_k[, feature_cols, drop = FALSE])
            #x_va_in <- as.matrix(va_k[, feature_cols, drop = FALSE])

            fit_in <- mdl$fit(x = x_tr_in,
                              y_time  = tr_k$time,
                              y_event = tr_k$event,
                              args    = cfg)
            
            cif_list[[k]] <- mdl$predict_cif(fit_in, x_new = x_va_in, times = times)
          }
          
          cif_in <- pool_cifs_mean(cif_list)

          # compute metric
          perf_in <- score_from_cifs(out = cif_in, 
                                     test = val_in, 
                                     times = times, 
                                     causes = causes)
          
          for (ci in seq_along(causes)) {
            kk <- causes[ci]
            # save the last ibs value per cause
            ibs_k <- perf_in$cause_ibs[[kk]]
            # save the last ibs, which is the one across all times
            inner_vals[ci, j] <- tail(ibs_k, 1)
          }
        }
        inner_vals 
      })
      
      ### AFTER TUNNING 
      ### Outer test fit with best hyperparameters:
      ncause <- length(causes)
      nfolds <- inner_folds
      ngrids <- length(grid_list)
      
      # cfg_scores: 
      # rows: fold numbers x causes, columns: number of grids
      # we can average acros columns (inner folds) to get the ibs per cause and grid
      cfg_mat <- array(as.vector(cfg_scores),
                       dim = c(ncause, nfolds, ngrids),
                       dimnames = list(
                         cause = paste0("cause_", causes),
                         fold  = paste0("fold_",  seq_len(nfolds)),
                         grid  = paste0("cfg_",   seq_len(ngrids))
                       ))
      
      # we can average acros columns (inner folds) to get the ibs per cause and grid
      cfg_av <- apply(cfg_mat, c(1, 3), mean, na.rm = TRUE)
      # getting the grid with better results per cause
      # select the min ibs -> better predictions
      best_idx <- apply(cfg_av, 1, which.min)
      best_cfg <- mapply(function(i) grid_list[[i]],
                         best_idx,
                         SIMPLIFY = FALSE)
      
      # impute too
      imp_outer <- impute_split(
        train = train,
        test  = test,
        feature_cols = feature_cols,
        drop_cols_after_impute = drop_cols_after_impute,
        method = impute_method,
        m = m, 
        maxit = maxit,
        seed = seed + 3000L + v
      )
      
      feature_cols <- feature_cols[!feature_cols %in% drop_cols_after_impute]
      
      #fits_by_cause <- vector("list", ncause)
      
      pred <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
      pred1 <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
      pred2 <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
      
      # refit with the outer train and predict on the outer test with the best config 
      # the best config may vary per cause... 
      for (ci in seq_along(causes)) {
        #browser()
        kk <- causes[ci]
        cfg_i <- best_cfg[[paste0("cause_", kk)]]
        
        # at the moment, although we have sometimes the best config A for cause 1 and 
        # best config B for cause 2. We are in fact fitting the cause 1 with both configs
        # and the same with cause 2. That is ok, some models like cause-specififc CPH can be
        # modelled per cause, some other are joint models though. We can keep it as it is
        
        # fit_i  <- mdl$fit(x = x_tr_full,
        #                   y_time  = train$time,
        #                   y_event = train$event,
        #                   args    = cfg_i)
        
        # pred_i <- mdl$predict_cif(fit_i, x_new = x_tst, times = times)
        
        
        cif_list <- vector("list", imp_outer$m)
        
        for (mii in seq_len(imp_outer$m)) {
          tr_k <- imp_outer$imputations[[mii]]$train
          te_k <- imp_outer$imputations[[mii]]$test
          
          dm <- remake_X(tr_k, te_k, feature_cols)
          
          x_tr_full <- dm$x_train
          x_tst     <- dm$x_new
          
          #x_tr_full <- as.matrix(tr_k[, feature_cols, drop = FALSE])
          #x_tst     <- as.matrix(te_k[, feature_cols, drop = FALSE])
          
          fit_i <- mdl$fit(x = x_tr_full,
                           y_time  = tr_k$time,
                           y_event = tr_k$event,
                           args    = cfg_i)
  
          cif_list[[mii]] <- mdl$predict_cif(fit_i, x_new = x_tst, times = times)
        }
        
        pred_i <- pool_cifs_mean(cif_list)
        
        # prediction by cause 
        # the element pred[, 1, ] will contain the cif per cause 1
        # based on the best cause 1 hyperparameters
        # the element pred[, 2, ] will contain the cif per cause 2
        # based on the best cause 2 hyperparameters
        pred[, ci, ] <- pred_i[, ci, ]
        
        # we are not using this at the moment:
        # contain the cif for both causes
        # based on the best cause 1 hyperparameters
        if (ci == 1) pred1 <- pred_i
        # contain the cif for both causes
        # based on the best cause 2 hyperparameters
        if (ci == 2) pred2 <- pred_i

        
        if (verbose) {cat("[outer", v, "] best cfg idx:", best_idx[paste0("cause_", kk)], 
                          " avg.score (across inner folds):", 
                          sprintf("%.6f", cfg_av[paste0("cause_", kk), paste0("cfg_", best_idx[paste0("cause_", kk)])]), 
                          " cause:", kk, "\n")}
        
      }
      # save cifs
      store_dir <- build_store_paths_r(out_dir,
                                       model = model_key, fold = v)
      # using best configs at the moment
      save_cif_r(store_dir, cif = pred, times = times,
                 row_ids = rownames(test), causes = causes)
      
      # score on the outer test
      perf <- score_from_cifs(out    = pred,
                              test   = test,
                              times  = times,
                              causes = causes)
      #browser()
      # save results of the outer
      results[[v]] <- list(
        fold      = v, 
        model_key = model_key,
        times     = times, 
        best_cfg  = best_cfg,
        metrics = list(causes = causes,
                       cause_ibs = perf$cause_ibs))
      
    }
  }
  results
}

