### Nested cross-validation function

#source("~/WORK/Benchmark/R/utils.R")

#library(future)
#library(future.apply)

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
#### same function but now takes pre-defined sets: 
# nested_cv_from_bench <- function(out_dir = "../BenchResults",
#                                  model_key,
#                                  grid = NULL,
#                                  seed = 123,
#                                  verbose = TRUE) {
#   
#   # get all json info 
#   manifest_path <- file.path(out_dir, "manifest.json")
#   times_path    <- file.path(out_dir, "times.json")
#   
#   man   <- jsonlite::fromJSON(manifest_path, simplifyVector = TRUE)
#   times <- as.numeric(jsonlite::fromJSON(times_path, simplifyVector = TRUE))
#   times <- sort(unique(times))
#   
#   # get the folds
#   outer_folds <- as.integer(man$outer_folds)
#   inner_folds <- as.integer(man$inner_folds)
#   feature_cols <- setdiff(man$features, "row_id")
#   # model info just as before
#   mdl  <- get_cr_model(model_key)
#   meta <- mdl$info()
#   has_grid <- isTRUE(meta$needs_tuning)
#   
#   # expand the list to list
#   if (has_grid){
#     grid_df <- tidyr::expand_grid(!!!grid)
#     # as list 
#     grid_list <- lapply(seq_len(nrow(grid_df)), function(i) 
#       as.list(grid_df[i,,drop=FALSE]))
#     if (verbose) {
#       cat("Model:", meta$name, "\n")
#       cat("Outer folds:", outer_folds, " | Inner folds:", inner_folds, "\n")
#       cat("Has tuning:", has_grid, " | #grid cfgs:", length(grid_list), "\n")
#     }
#     # No tunning
#   } else {
#     if (verbose) {
#       cat("Model:", meta$name, "\n")
#       cat("Outer folds:", outer_folds, "\n")
#     }
#   }
#   
#   results <- vector("list", outer_folds)
#   
#   for (v in seq_len(outer_folds)) {
#     fold_dir <- file.path(out_dir, sprintf("outer_%d", v))
#     tr_path  <- file.path(fold_dir, "train.parquet")
#     te_path  <- file.path(fold_dir, "test.parquet")
#     
#     train <- as.data.frame(arrow::read_parquet(tr_path))
#     test  <- as.data.frame(arrow::read_parquet(te_path))
#     
#     causes <- sort(unique(train$event[train$event != 0]))
#     
#     if (!("row_id" %in% names(train)) || !("row_id" %in% names(test)))
#       stop("row_id column not found in train/test for outer ", v)
#     
#     rownames(train) <- as.character(train$row_id); train$row_id <- NULL
#     rownames(test)  <- as.character(test$row_id);  test$row_id  <- NULL
#     # features matrix
#     x_tr_full <- as.matrix(train[, feature_cols, drop = FALSE])
#     x_tst     <- as.matrix(test[,  feature_cols, drop = FALSE])
#     
#     set.seed(seed + v)
#   
#     if (!has_grid) {
#       
#       fit  <- mdl$fit(x = x_tr_full, y_time = train$time, 
#                       y_event = train$event, args = list())
#       
#       pred <- mdl$predict_cif(fit, x_tst, times)
#       
#       perf <- score_from_cifs(out = pred, 
#                               test = test, 
#                               times = times, 
#                               causes = causes)
#       
#       store_dir <- build_store_paths_r(out_dir,
#                                        model = model_key, fold = v)
#       
#       save_cif_r(store_dir, cif = pred, times = times,
#                  row_ids = rownames(test), causes = causes)
#       
#       results[[v]] <- list(fold = v, 
#                            model_key = model_key,
#                            times = times, 
#                            metrics = list(causes = fit$causes,
#                                           cause_bs = perf$cause_bs, 
#                                           cause_ibs = perf$cause_ibs)
#       )
#       if (verbose) {
#         cat("[outer", v, "] done (no tuning) \n")}
#       
#       # when hyperpatameters are needed 
#     } else {
#       inner_dir <- file.path(fold_dir, "inner")
#       
#       inner_dirs <- if (dir.exists(inner_dir)) {
#         dd <- list.dirs(inner_dir, recursive = FALSE, full.names = TRUE)
#         dd[grepl("fold_[0-9]+$", basename(dd))]
#       } 
#       
#       # going through the grid configurations
#       cfg_scores <- sapply(seq_along(grid_list), function(gi){
#         cfg <- grid_list[[gi]]
#         if (verbose) {
#           cat("[outer", v, "] grid", gi, " /", length(grid_list), ":", 
#               paste(names(cfg), cfg, collapse=" "), "\n")
#         }
#         
#         inner_vals <- matrix(NA_real_, nrow = length(causes), ncol = inner_folds)
#         # going through each inner fold
#         for (j in seq_along(inner_dirs)) {
#           idx_path <- file.path(inner_dirs[j], "indices.json")
#           idx <- jsonlite::fromJSON(idx_path, simplifyVector = TRUE)
#           
#           # retrieve the indexes that are sotred in json
#           tr_ids <- as.character(idx$train_row_id)
#           va_ids <- as.character(idx$val_row_id)
#           
#           train_in <- train[tr_ids, , drop = FALSE]
#           val_in   <- train[va_ids, , drop = FALSE]
#           
#           x_tr_in <- as.matrix(train_in[, feature_cols, drop = FALSE])
#           x_va_in <- as.matrix(val_in[,   feature_cols, drop = FALSE])
#           
#           # fit with the combination of hyper
#           fit_in <- mdl$fit(x = x_tr_in, y_time = train_in$time, 
#                             y_event = train_in$event, args = cfg)
#           # predict cif
#           cif_in <- mdl$predict_cif(fit_in, x_new = x_va_in, times = times)
#           
#           # compute metric
#           perf_in <- score_from_cifs(out = cif_in, 
#                                      test = val_in, 
#                                      times = times, 
#                                      causes = causes)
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
#       })
#       
#       ncause <- length(causes)
#       nfolds <- inner_folds
#       ngrids <- length(grid_list)
#       
#       # cfg_scores: 
#       # rows: fold numbers x causes, columns: number of grids
#       # we can average acros columns (inner folds) to get the ibs per cause and grid
#       cfg_mat <- array(as.vector(cfg_scores),
#                        dim = c(ncause, nfolds, ngrids),
#                        dimnames = list(
#                          cause = paste0("cause_", causes),
#                          fold  = paste0("fold_",  seq_len(nfolds)),
#                          grid  = paste0("cfg_",   seq_len(ngrids))
#                        ))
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
#       fits_by_cause <- vector("list", ncause)
#       
#       pred <- array(NA_real_, dim = c(nrow(x_tst), ncause, length(times)))
#       pred1 <- array(NA_real_, dim = c(nrow(x_tst), ncause, length(times)))
#       pred2 <- array(NA_real_, dim = c(nrow(x_tst), ncause, length(times)))
#       
#       # refit with the outer train and predict on the outer test with the best config 
#       # the best config may vary per cause... 
#       for (ci in seq_along(causes)) {
#         #browser()
#         k <- causes[ci]
#         cfg_i <- best_cfg[[paste0("cause_", k)]]
#         
#         # however this fits again both of the causes with the cfg_i
#         fit_i  <- mdl$fit(x = x_tr_full,
#                           y_time  = train$time,
#                           y_event = train$event,
#                           args    = cfg_i)
#         
#         # at the moment, although we have sometimes the best config A for cause 1 and 
#         # best config B for cause 2. We are in fact fitting the cause 1 with both configs
#         # and the same with cause 2. That is ok, some models like cause-specififc CPH can be
#         # modelled per cause, some other are joint models though. We can keep it as it is
#         
#         #fits_by_cause[[ci]] <- fit_i
#         pred_i <- mdl$predict_cif(fit_i, x_new = x_tst, times = times)
#         
#         # these does not work with the predict function. 
#         #fits_by_cause[[ci]] <- fit_i[[ci]]
#         #pred_i <- mdl$predict_cif(fit_i[[ci]], x_new = x_tst, times = times)
#         
#         
#         # prediction by cause 
#         # the element pred[, 1, ] will contain the cif per cause 1
#         # based on the best cause 1 hyperparameters
#         # the element pred[, 2, ] will contain the cif per cause 2
#         # based on the best cause 2 hyperparameters
#         pred[, ci, ] <- pred_i[, ci, ]
#         
#         # we are not using this at the moment:
#         # contain the cif for both causes
#         # based on the best cause 1 hyperparameters
#         if (ci == 1) pred1 <- pred_i
#         # contain the cif for both causes
#         # based on the best cause 2 hyperparameters
#         if (ci == 2) pred2 <- pred_i
#         
#         
#         if (verbose) {cat("[outer", v, "] best cfg idx:", best_idx[paste0("cause_", k)], 
#                           " avg.score (across inner folds):", 
#                           sprintf("%.6f", cfg_av[paste0("cause_", k), paste0("cfg_", best_idx[paste0("cause_", k)])]), 
#                           " cause:", k, "\n")}
#         
#       }
#       # save cifs
#       store_dir <- build_store_paths_r(out_dir,
#                                        model = model_key, fold = v)
#       # using best configs at the moment
#       save_cif_r(store_dir, cif = pred, times = times,
#                  row_ids = rownames(test), causes = causes)
#       
#       # score on the outer test
#       perf <- score_from_cifs(out    = pred,
#                               test   = test,
#                               times  = times,
#                               causes = causes)
#       #browser()
#       # save results of the outer
#       results[[v]] <- list(
#         fold      = v, 
#         model_key = model_key,
#         times     = times, 
#         best_cfg  = best_cfg,
#         metrics = list(causes = causes,
#                        cause_ibs = perf$cause_ibs))
#       
#     }
#   }
#   results
# }



# #### same function but now takes pre-defined sets: 
# nested_cv_from_bench <- function(out_dir = "../BenchResults",
#                                  model_key,
#                                  grid = NULL,
#                                  seed = 123,
#                                  verbose = TRUE,
#                                  impute_method = "median_mode") {
#   
#   # get all json info 
#   manifest_path <- file.path(out_dir, "manifest.json")
#   times_path    <- file.path(out_dir, "times.json")
#   schema_path   <- file.path(out_dir, "data_types.json")
#   
#   man   <- jsonlite::fromJSON(manifest_path, simplifyVector = TRUE)
#   times <- as.numeric(jsonlite::fromJSON(times_path, simplifyVector = TRUE))
#   times <- sort(unique(times))
#   
#   schema <- jsonlite::fromJSON(schema_path, simplifyVector = TRUE)
#   
#   # get the folds
#   outer_folds <- as.integer(man$outer_folds)
#   inner_folds <- as.integer(man$inner_folds)
#   feature_cols <- setdiff(man$features, "row_id")
#   # model info just as before
#   mdl  <- get_cr_model(model_key)
#   meta <- mdl$info()
#   has_grid <- isTRUE(meta$needs_tuning)
#   
#   # expand the list to list
#   if (has_grid){
#     grid_df <- tidyr::expand_grid(!!!grid)
#     # as list 
#     grid_list <- lapply(seq_len(nrow(grid_df)), function(i) 
#       as.list(grid_df[i,,drop=FALSE]))
#     if (verbose) {
#       cat("Model:", meta$name, "\n")
#       cat("Outer folds:", outer_folds, " | Inner folds:", inner_folds, "\n")
#       cat("Has tuning:", has_grid, " | #grid cfgs:", length(grid_list), "\n")
#     }
#     # No tunning
#   } else {
#     if (verbose) {
#       cat("Model:", meta$name, "\n")
#       cat("Outer folds:", outer_folds, "\n")
#     }
#   }
#   
#   results <- vector("list", outer_folds)
#   
#   for (v in seq_len(outer_folds)) {
#     fold_dir <- file.path(out_dir, sprintf("outer_%d", v))
#     tr_path  <- file.path(fold_dir, "train.parquet")
#     te_path  <- file.path(fold_dir, "test.parquet")
#     
#     train <- apply_data_types(as.data.frame(arrow::read_parquet(tr_path)),
#                               schema = schema)
#     test  <- apply_data_types(as.data.frame(arrow::read_parquet(te_path)),
#                               schema = schema)
#     
#     causes <- sort(unique(train$event[train$event != 0]))
#     
#     if (!("row_id" %in% names(train)) || !("row_id" %in% names(test)))
#       stop("row_id column not found in train/test for outer ", v)
#     
#     rownames(train) <- as.character(train$row_id); train$row_id <- NULL
#     rownames(test)  <- as.character(test$row_id);  test$row_id  <- NULL
#     
#     # features matrix
#     #x_tr_full <- as.matrix(train[, feature_cols, drop = FALSE])
#     #x_tst     <- as.matrix(test[,  feature_cols, drop = FALSE])
#     
#     set.seed(seed + v)
#     
#     if (!has_grid) {
#       
#       #fit  <- mdl$fit(x = x_tr_full, y_time = train$time, y_event = train$event, args = list())
#       #pred <- mdl$predict_cif(fit, x_tst, times)
#       
#       # impute if needed
#       imp_outer <- impute_split(
#         train = train,
#         test  = test,
#         feature_cols = feature_cols,
#         method = impute_method,
#         seed = seed + 1000L + v
#       )
#       
#       cif_list <- vector("list", imp_outer$m)
#       
#       for (k in seq_len(imp_outer$m)) {
#         tr_k <- imp_outer$imputations[[k]]$train
#         te_k <- imp_outer$imputations[[k]]$test
#         
#         dm <- remake_X(tr_k, te_k, feature_cols)
#         
#         x_tr_full <- dm$x_train
#         x_tst     <- dm$x_new
#         
#         #x_tr_full <- as.matrix(tr_k[, feature_cols, drop = FALSE])
#         #x_tst     <- as.matrix(te_k[, feature_cols, drop = FALSE])
#         
#         fit  <- mdl$fit(x = x_tr_full,
#                         y_time  = tr_k$time,
#                         y_event = tr_k$event,
#                         args    = list())
#         
#         cif_list[[k]] <- mdl$predict_cif(fit, x_tst, times)
#       }
#       
#       # pool the cifs by computing mean...
#       pred <- pool_cifs_mean(cif_list)
#       
#       perf <- score_from_cifs(out = pred,
#                               test = test,
#                               times = times,
#                               causes = causes)
#       
#       store_dir <- build_store_paths_r(out_dir,
#                                        model = model_key, fold = v)
#       
#       save_cif_r(store_dir, cif = pred, times = times,
#                  row_ids = rownames(test), causes = causes)
#       
#       results[[v]] <- list(fold = v, 
#                            model_key = model_key,
#                            times = times, 
#                            metrics = list(causes = fit$causes,
#                                           cause_bs = perf$cause_bs, 
#                                           cause_ibs = perf$cause_ibs)
#       )
#       if (verbose) {
#         cat("[outer", v, "] done (no tuning) \n")}
#       
#       # when hyperpatameters are needed 
#     } else {
#       inner_dir <- file.path(fold_dir, "inner")
#       inner_dirs <- if (dir.exists(inner_dir)) {
#         dd <- list.dirs(inner_dir, recursive = FALSE, full.names = TRUE)
#         dd[grepl("fold_[0-9]+$", basename(dd))]
#       } 
#       
#       # going through the grid configurations
#       cfg_scores <- sapply(seq_along(grid_list), function(gi){
#         cfg <- grid_list[[gi]]
#         if (verbose) {
#           cat("[outer", v, "] grid", gi, " /", length(grid_list), ":", 
#               paste(names(cfg), cfg, collapse=" "), "\n")
#         }
#         
#         inner_vals <- matrix(NA_real_, nrow = length(causes), ncol = inner_folds)
#         # going through each inner fold
#         for (j in seq_along(inner_dirs)) {
#           idx_path <- file.path(inner_dirs[j], "indices.json")
#           idx <- jsonlite::fromJSON(idx_path, simplifyVector = TRUE)
#           
#           # retrieve the indexes that are sotred in json
#           tr_ids <- as.character(idx$train_row_id)
#           va_ids <- as.character(idx$val_row_id)
#           
#           train_in <- train[tr_ids, , drop = FALSE]
#           val_in   <- train[va_ids, , drop = FALSE]
#           
#           #x_tr_in <- as.matrix(train_in[, feature_cols, drop = FALSE])
#           #x_va_in <- as.matrix(val_in[,   feature_cols, drop = FALSE])
#           
#           
#           # fit with the combination of hyper
#           #fit_in <- mdl$fit(x = x_tr_in, y_time = train_in$time, y_event = train_in$event, args = cfg)
#           # predict cif
#           #cif_in <- mdl$predict_cif(fit_in, x_new = x_va_in, times = times)
#           
#           imp_inner <- impute_split(
#             train = train_in,
#             test  = val_in,
#             feature_cols = feature_cols,
#             method = impute_method,
#             seed = seed + 2000L + v*100L + j
#           )
#           
#           cif_list <- vector("list", imp_inner$m)
#           
#           for (k in seq_len(imp_inner$m)) {
#             tr_k <- imp_inner$imputations[[k]]$train
#             va_k <- imp_inner$imputations[[k]]$test
#             
#             dm <- remake_X(tr_k, va_k, feature_cols)
#             
#             x_tr_in <- dm$x_train
#             x_va_in <- dm$x_new
#             
#             #x_tr_in <- as.matrix(tr_k[, feature_cols, drop = FALSE])
#             #x_va_in <- as.matrix(va_k[, feature_cols, drop = FALSE])
#             
#             fit_in <- mdl$fit(x = x_tr_in,
#                               y_time  = tr_k$time,
#                               y_event = tr_k$event,
#                               args    = cfg)
#             
#             cif_list[[k]] <- mdl$predict_cif(fit_in, x_new = x_va_in, times = times)
#           }
#           
#           cif_in <- pool_cifs_mean(cif_list)
#           
#           # compute metric
#           perf_in <- score_from_cifs(out = cif_in, 
#                                      test = val_in, 
#                                      times = times, 
#                                      causes = causes)
#           
#           for (ci in seq_along(causes)) {
#             kk <- causes[ci]
#             # save the last ibs value per cause
#             ibs_k <- perf_in$cause_ibs[[kk]]
#             # save the last ibs, which is the one across all times
#             inner_vals[ci, j] <- tail(ibs_k, 1)
#           }
#         }
#         inner_vals 
#       })
#       
#       ### AFTER TUNNING 
#       ### Outer test fit with best hyperparameters:
#       ncause <- length(causes)
#       nfolds <- inner_folds
#       ngrids <- length(grid_list)
#       
#       # cfg_scores: 
#       # rows: fold numbers x causes, columns: number of grids
#       # we can average acros columns (inner folds) to get the ibs per cause and grid
#       cfg_mat <- array(as.vector(cfg_scores),
#                        dim = c(ncause, nfolds, ngrids),
#                        dimnames = list(
#                          cause = paste0("cause_", causes),
#                          fold  = paste0("fold_",  seq_len(nfolds)),
#                          grid  = paste0("cfg_",   seq_len(ngrids))
#                        ))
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
#       # impute too
#       imp_outer <- impute_split(
#         train = train,
#         test  = test,
#         feature_cols = feature_cols,
#         method = impute_method,
#         seed = seed + 3000L + v
#       )
#       
#       #fits_by_cause <- vector("list", ncause)
#       
#       
#       pred <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
#       pred1 <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
#       pred2 <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
#       
#       # refit with the outer train and predict on the outer test with the best config 
#       # the best config may vary per cause... 
#       for (ci in seq_along(causes)) {
#         #browser()
#         kk <- causes[ci]
#         cfg_i <- best_cfg[[paste0("cause_", kk)]]
#         
#         # at the moment, although we have sometimes the best config A for cause 1 and 
#         # best config B for cause 2. We are in fact fitting the cause 1 with both configs
#         # and the same with cause 2. That is ok, some models like cause-specififc CPH can be
#         # modelled per cause, some other are joint models though. We can keep it as it is
#         
#         # fit_i  <- mdl$fit(x = x_tr_full,
#         #                   y_time  = train$time,
#         #                   y_event = train$event,
#         #                   args    = cfg_i)
#         
#         # pred_i <- mdl$predict_cif(fit_i, x_new = x_tst, times = times)
#         
#         
#         cif_list <- vector("list", imp_outer$m)
#         
#         for (mii in seq_len(imp_outer$m)) {
#           tr_k <- imp_outer$imputations[[mii]]$train
#           te_k <- imp_outer$imputations[[mii]]$test
#           
#           dm <- remake_X(tr_k, te_k, feature_cols)
#           
#           x_tr_full <- dm$x_train
#           x_tst     <- dm$x_new
#           
#           #x_tr_full <- as.matrix(tr_k[, feature_cols, drop = FALSE])
#           #x_tst     <- as.matrix(te_k[, feature_cols, drop = FALSE])
#           
#           fit_i <- mdl$fit(x = x_tr_full,
#                            y_time  = tr_k$time,
#                            y_event = tr_k$event,
#                            args    = cfg_i)
#           
#           cif_list[[mii]] <- mdl$predict_cif(fit_i, x_new = x_tst, times = times)
#         }
#         
#         pred_i <- pool_cifs_mean(cif_list)
#         
#         # prediction by cause 
#         # the element pred[, 1, ] will contain the cif per cause 1
#         # based on the best cause 1 hyperparameters
#         # the element pred[, 2, ] will contain the cif per cause 2
#         # based on the best cause 2 hyperparameters
#         pred[, ci, ] <- pred_i[, ci, ]
#         
#         # we are not using this at the moment:
#         # contain the cif for both causes
#         # based on the best cause 1 hyperparameters
#         if (ci == 1) pred1 <- pred_i
#         # contain the cif for both causes
#         # based on the best cause 2 hyperparameters
#         if (ci == 2) pred2 <- pred_i
#         
#         
#         if (verbose) {cat("[outer", v, "] best cfg idx:", best_idx[paste0("cause_", kk)], 
#                           " avg.score (across inner folds):", 
#                           sprintf("%.6f", cfg_av[paste0("cause_", kk), paste0("cfg_", best_idx[paste0("cause_", kk)])]), 
#                           " cause:", kk, "\n")}
#         
#       }
#       # save cifs
#       store_dir <- build_store_paths_r(out_dir,
#                                        model = model_key, fold = v)
#       # using best configs at the moment
#       save_cif_r(store_dir, cif = pred, times = times,
#                  row_ids = rownames(test), causes = causes)
#       
#       # score on the outer test
#       perf <- score_from_cifs(out    = pred,
#                               test   = test,
#                               times  = times,
#                               causes = causes)
#       #browser()
#       # save results of the outer
#       results[[v]] <- list(
#         fold      = v, 
#         model_key = model_key,
#         times     = times, 
#         best_cfg  = best_cfg,
#         metrics = list(causes = causes,
#                        cause_ibs = perf$cause_ibs))
#       
#     }
#   }
#   results
# }

# #### same function but now takes pre-defined sets: 
# nested_cv_from_bench <- function(out_dir = "../BenchResults",
#                                  model_key,
#                                  grid = NULL,
#                                  seed = 123,
#                                  verbose = TRUE,
#                                  impute_method = "median_mode",
#                                  m = 1, # mice
#                                  maxit = 100, # mice
#                                  drop_cols_after_impute = NULL) {
#   
#   # get all json info 
#   manifest_path <- file.path(out_dir, "manifest.json")
#   times_path    <- file.path(out_dir, "times.json")
#   schema_path   <- file.path(out_dir, "data_types.json")
#   
#   man   <- jsonlite::fromJSON(manifest_path, simplifyVector = TRUE)
#   times <- as.numeric(jsonlite::fromJSON(times_path, simplifyVector = TRUE))
#   times <- sort(unique(times))
#   
#   # contains the data types
#   schema <- jsonlite::fromJSON(schema_path, simplifyVector = TRUE)
#   
#   # get the folds
#   outer_folds <- as.integer(man$outer_folds)
#   inner_folds <- as.integer(man$inner_folds)
#   feature_cols <- setdiff(man$features, "row_id")
#   
#   # model info just as before
#   mdl  <- get_cr_model(model_key)
#   meta <- mdl$info()
#   has_grid <- isTRUE(meta$needs_tuning)
#   
#   # expand the list to list
#   if (has_grid){
#     grid_df <- tidyr::expand_grid(!!!grid)
#     # as list 
#     grid_list <- lapply(seq_len(nrow(grid_df)), function(i) 
#       as.list(grid_df[i,,drop=FALSE]))
#     if (verbose) {
#       cat("Model:", meta$name, "\n")
#       cat("Outer folds:", outer_folds, " | Inner folds:", inner_folds, "\n")
#       cat("Has tuning:", has_grid, " | #grid cfgs:", length(grid_list), "\n")
#     }
#   # No tunning
#   } else {
#     if (verbose) {
#       cat("Model:", meta$name, "\n")
#       cat("Outer folds:", outer_folds, "\n")
#     }
#   }
#   
#   results <- vector("list", outer_folds)
#   
#   for (v in seq_len(outer_folds)) {
#     fold_dir <- file.path(out_dir, sprintf("outer_%d", v))
#     tr_path  <- file.path(fold_dir, "train.parquet")
#     te_path  <- file.path(fold_dir, "test.parquet")
# 
#     train <- apply_data_types(as.data.frame(arrow::read_parquet(tr_path)),
#                               schema = schema)
#     test  <- apply_data_types(as.data.frame(arrow::read_parquet(te_path)),
#                               schema = schema)
#     
#     causes <- sort(unique(train$event[train$event != 0]))
#     
#     if (!("row_id" %in% names(train)) || !("row_id" %in% names(test)))
#       stop("row_id column not found in train/test for outer ", v)
#     
#     rownames(train) <- as.character(train$row_id); train$row_id <- NULL
#     rownames(test)  <- as.character(test$row_id);  test$row_id  <- NULL
#     
#     # features matrix
#     #x_tr_full <- as.matrix(train[, feature_cols, drop = FALSE])
#     #x_tst     <- as.matrix(test[,  feature_cols, drop = FALSE])
#     
#     set.seed(seed + v)
#     
#     if (!has_grid) {
#       
#       #fit  <- mdl$fit(x = x_tr_full, y_time = train$time, y_event = train$event, args = list())
#       #pred <- mdl$predict_cif(fit, x_tst, times)
#       # impute if needed
#       # detects if missings values are present and then it imputes them
#       imp_outer <- impute_split(
#         train = train,
#         test  = test,
#         feature_cols = feature_cols,
#         drop_cols_after_impute = drop_cols_after_impute,
#         method = impute_method,
#         m = m, 
#         maxit = maxit,
#         seed = seed + 1000L + v
#       )
#       
#       feature_cols <- feature_cols[!feature_cols %in% drop_cols_after_impute]
#       
#       cif_list <- vector("list", imp_outer$m)
#       
#       for (k in seq_len(imp_outer$m)) {
#         tr_k <- imp_outer$imputations[[k]]$train
#         te_k <- imp_outer$imputations[[k]]$test
#         
#         dm <- remake_X(tr_k, te_k, feature_cols)
#         
#         x_tr_full <- dm$x_train
#         x_tst     <- dm$x_new
#         
#         #x_tr_full <- as.matrix(tr_k[, feature_cols, drop = FALSE])
#         #x_tst     <- as.matrix(te_k[, feature_cols, drop = FALSE])
#         
#         fit  <- mdl$fit(x = x_tr_full,
#                         y_time  = tr_k$time,
#                         y_event = tr_k$event,
#                         args    = list())
#         
#         cif_list[[k]] <- mdl$predict_cif(fit, x_tst, times)
#       }
#       
#       # pool the cifs by computing mean...
#       pred <- pool_cifs_mean(cif_list)
# 
#       perf <- score_from_cifs(out = pred,
#                               test = test,
#                               times = times,
#                               causes = causes)
# 
#       store_dir <- build_store_paths_r(out_dir,
#                                        model = model_key, fold = v)
#       
#       save_cif_r(store_dir, cif = pred, times = times,
#                  row_ids = rownames(test), causes = causes)
# 
#       results[[v]] <- list(fold = v, 
#                            model_key = model_key,
#                            times = times, 
#                            metrics = list(causes = fit$causes,
#                                           cause_bs = perf$cause_bs, 
#                                           cause_ibs = perf$cause_ibs)
#       )
#       if (verbose) {
#         cat("[outer", v, "] done (no tuning) \n")}
#       
#       # when hyperpatameters are needed 
#     } else {
#       inner_dir <- file.path(fold_dir, "inner")
#       inner_dirs <- if (dir.exists(inner_dir)) {
#         dd <- list.dirs(inner_dir, recursive = FALSE, full.names = TRUE)
#         dd[grepl("fold_[0-9]+$", basename(dd))]
#       } 
#       
#       # going through the grid configurations
#       cfg_scores <- sapply(seq_along(grid_list), function(gi){
#         cfg <- grid_list[[gi]]
#         if (verbose) {
#           cat("[outer", v, "] grid", gi, " /", length(grid_list), ":", 
#               paste(names(cfg), cfg, collapse=" "), "\n")
#         }
#         
#         inner_vals <- matrix(NA_real_, nrow = length(causes), ncol = inner_folds)
#         # going through each inner fold
#         for (j in seq_along(inner_dirs)) {
#           idx_path <- file.path(inner_dirs[j], "indices.json")
#           idx <- jsonlite::fromJSON(idx_path, simplifyVector = TRUE)
#           
#           # retrieve the indexes that are sotred in json
#           tr_ids <- as.character(idx$train_row_id)
#           va_ids <- as.character(idx$val_row_id)
#           
#           train_in <- train[tr_ids, , drop = FALSE]
#           val_in   <- train[va_ids, , drop = FALSE]
#           
#           #x_tr_in <- as.matrix(train_in[, feature_cols, drop = FALSE])
#           #x_va_in <- as.matrix(val_in[,   feature_cols, drop = FALSE])
# 
#           
#           # fit with the combination of hyper
#           #fit_in <- mdl$fit(x = x_tr_in, y_time = train_in$time, y_event = train_in$event, args = cfg)
#           # predict cif
#           #cif_in <- mdl$predict_cif(fit_in, x_new = x_va_in, times = times)
#           
#           imp_inner <- impute_split(
#             train = train_in,
#             test  = val_in,
#             feature_cols = feature_cols,
#             drop_cols_after_impute = drop_cols_after_impute,
#             method = impute_method,
#             m = m, 
#             maxit = maxit,
#             seed = seed + 2000L + v*100L + j
#           )
#           
#           feature_cols <- feature_cols[!feature_cols %in% drop_cols_after_impute]
#           
#           cif_list <- vector("list", imp_inner$m)
#           
#           for (k in seq_len(imp_inner$m)) {
#             tr_k <- imp_inner$imputations[[k]]$train
#             va_k <- imp_inner$imputations[[k]]$test
#             
#             dm <- remake_X(tr_k, va_k, feature_cols)
#             
#             x_tr_in <- dm$x_train
#             x_va_in <- dm$x_new
#             
#             #x_tr_in <- as.matrix(tr_k[, feature_cols, drop = FALSE])
#             #x_va_in <- as.matrix(va_k[, feature_cols, drop = FALSE])
# 
#             fit_in <- mdl$fit(x = x_tr_in,
#                               y_time  = tr_k$time,
#                               y_event = tr_k$event,
#                               args    = cfg)
#             
#             cif_list[[k]] <- mdl$predict_cif(fit_in, x_new = x_va_in, times = times)
#           }
#           
#           cif_in <- pool_cifs_mean(cif_list)
# 
#           # compute metric
#           perf_in <- score_from_cifs(out = cif_in, 
#                                      test = val_in, 
#                                      times = times, 
#                                      causes = causes)
#           
#           for (ci in seq_along(causes)) {
#             kk <- causes[ci]
#             # save the last ibs value per cause
#             ibs_k <- perf_in$cause_ibs[[kk]]
#             # save the last ibs, which is the one across all times
#             inner_vals[ci, j] <- tail(ibs_k, 1)
#           }
#         }
#         inner_vals 
#       })
#       
#       ### AFTER TUNNING 
#       ### Outer test fit with best hyperparameters:
#       ncause <- length(causes)
#       nfolds <- inner_folds
#       ngrids <- length(grid_list)
#       
#       # cfg_scores: 
#       # rows: fold numbers x causes, columns: number of grids
#       # we can average acros columns (inner folds) to get the ibs per cause and grid
#       cfg_mat <- array(as.vector(cfg_scores),
#                        dim = c(ncause, nfolds, ngrids),
#                        dimnames = list(
#                          cause = paste0("cause_", causes),
#                          fold  = paste0("fold_",  seq_len(nfolds)),
#                          grid  = paste0("cfg_",   seq_len(ngrids))
#                        ))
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
#       # impute too
#       imp_outer <- impute_split(
#         train = train,
#         test  = test,
#         feature_cols = feature_cols,
#         drop_cols_after_impute = drop_cols_after_impute,
#         method = impute_method,
#         m = m, 
#         maxit = maxit,
#         seed = seed + 3000L + v
#       )
#       
#       feature_cols <- feature_cols[!feature_cols %in% drop_cols_after_impute]
#       
#       #fits_by_cause <- vector("list", ncause)
#       
#       pred <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
#       pred1 <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
#       pred2 <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
#       
#       # refit with the outer train and predict on the outer test with the best config 
#       # the best config may vary per cause... 
#       for (ci in seq_along(causes)) {
#         #browser()
#         kk <- causes[ci]
#         cfg_i <- best_cfg[[paste0("cause_", kk)]]
#         
#         # at the moment, although we have sometimes the best config A for cause 1 and 
#         # best config B for cause 2. We are in fact fitting the cause 1 with both configs
#         # and the same with cause 2. That is ok, some models like cause-specififc CPH can be
#         # modelled per cause, some other are joint models though. We can keep it as it is
#         
#         # fit_i  <- mdl$fit(x = x_tr_full,
#         #                   y_time  = train$time,
#         #                   y_event = train$event,
#         #                   args    = cfg_i)
#         
#         # pred_i <- mdl$predict_cif(fit_i, x_new = x_tst, times = times)
#         
#         
#         cif_list <- vector("list", imp_outer$m)
#         
#         for (mii in seq_len(imp_outer$m)) {
#           tr_k <- imp_outer$imputations[[mii]]$train
#           te_k <- imp_outer$imputations[[mii]]$test
#           
#           dm <- remake_X(tr_k, te_k, feature_cols)
#           
#           x_tr_full <- dm$x_train
#           x_tst     <- dm$x_new
#           
#           #x_tr_full <- as.matrix(tr_k[, feature_cols, drop = FALSE])
#           #x_tst     <- as.matrix(te_k[, feature_cols, drop = FALSE])
#           
#           fit_i <- mdl$fit(x = x_tr_full,
#                            y_time  = tr_k$time,
#                            y_event = tr_k$event,
#                            args    = cfg_i)
#   
#           cif_list[[mii]] <- mdl$predict_cif(fit_i, x_new = x_tst, times = times)
#         }
#         
#         pred_i <- pool_cifs_mean(cif_list)
#         
#         # prediction by cause 
#         # the element pred[, 1, ] will contain the cif per cause 1
#         # based on the best cause 1 hyperparameters
#         # the element pred[, 2, ] will contain the cif per cause 2
#         # based on the best cause 2 hyperparameters
#         pred[, ci, ] <- pred_i[, ci, ]
#         
#         # we are not using this at the moment:
#         # contain the cif for both causes
#         # based on the best cause 1 hyperparameters
#         if (ci == 1) pred1 <- pred_i
#         # contain the cif for both causes
#         # based on the best cause 2 hyperparameters
#         if (ci == 2) pred2 <- pred_i
# 
#         
#         if (verbose) {cat("[outer", v, "] best cfg idx:", best_idx[paste0("cause_", kk)], 
#                           " avg.score (across inner folds):", 
#                           sprintf("%.6f", cfg_av[paste0("cause_", kk), paste0("cfg_", best_idx[paste0("cause_", kk)])]), 
#                           " cause:", kk, "\n")}
#         
#       }
#       # save cifs
#       store_dir <- build_store_paths_r(out_dir,
#                                        model = model_key, fold = v)
#       # using best configs at the moment
#       save_cif_r(store_dir, cif = pred, times = times,
#                  row_ids = rownames(test), causes = causes)
#       
#       # score on the outer test
#       perf <- score_from_cifs(out    = pred,
#                               test   = test,
#                               times  = times,
#                               causes = causes)
#       #browser()
#       # save results of the outer
#       results[[v]] <- list(
#         fold      = v, 
#         model_key = model_key,
#         times     = times, 
#         best_cfg  = best_cfg,
#         metrics = list(causes = causes,
#                        cause_ibs = perf$cause_ibs))
#       
#     }
#   }
#   results
# }

read_bench_parquet <- function(path, schema) {
  df <- apply_data_types(as.data.frame(arrow::read_parquet(path)), 
                         schema = schema)
  if (!("row_id" %in% names(df))) stop("row_id column not found in: ", path, call. = FALSE)
  rownames(df) <- as.character(df$row_id)
  df$row_id <- NULL
  df
}

detect_m_from_dir <- function(dir) {
  f <- list.files(dir, pattern = "^train_imp_[0-9]+\\.parquet$", full.names = FALSE)
  if (!length(f)) return(1)
  ks <- as.integer(sub("^train_imp_([0-9]+)\\.parquet$", "\\1", f))
  ks <- sort(unique(ks[!is.na(ks)]))
  if (!length(ks) || ks[1] != 1) stop("Invalid train_imp_*.parquet numbering in: ", dir, call. = FALSE)
  length(ks)
}

load_outer_data <- function(fold_dir, schema) {
  # prefer imputed parquets if present
  if (file.exists(file.path(fold_dir, "train_imp_1.parquet")) &&
      file.exists(file.path(fold_dir, "test_imp_1.parquet"))) {
    mm <- detect_m_from_dir(fold_dir)
    out <- vector("list", mm)
    for (k in seq_len(mm)) {
      trp <- file.path(fold_dir, sprintf("train_imp_%d.parquet", k))
      tep <- file.path(fold_dir, sprintf("test_imp_%d.parquet",  k))
      out[[k]] <- list(train = read_bench_parquet(trp, schema),
                       test  = read_bench_parquet(tep, schema))
    }
    return(out)
  }
  
  # fallback to original benchmark layout
  tr_path <- file.path(fold_dir, "train.parquet")
  te_path <- file.path(fold_dir, "test.parquet")
  out <- list(list(train = read_bench_parquet(tr_path, schema),
                   test  = read_bench_parquet(te_path, schema)))
  out
}

load_inner_data <- function(fold_dir, schema, outer_train_df) {
  inner_dir <- file.path(fold_dir, "inner")
  inner_dirs <- if (dir.exists(inner_dir)) {
    dd <- list.dirs(inner_dir, recursive = FALSE, full.names = TRUE)
    dd[grepl("fold_[0-9]+$", basename(dd))]
  } else character(0)
  
  if (!length(inner_dirs)) return(list(inner_dirs = inner_dirs, inner_data = list()))
  
  inner_data <- vector("list", length(inner_dirs))
  
  for (j in seq_along(inner_dirs)) {
    idir <- inner_dirs[j]
    
    # if imputed inner parquets exist, load them
    if (file.exists(file.path(idir, "train_imp_1.parquet")) &&
        file.exists(file.path(idir, "val_imp_1.parquet"))) {
      
      mm <- detect_m_from_dir(idir)
      jj <- vector("list", mm)
      for (k in seq_len(mm)) {
        trp <- file.path(idir, sprintf("train_imp_%d.parquet", k))
        vap <- file.path(idir, sprintf("val_imp_%d.parquet",   k))
        jj[[k]] <- list(train = read_bench_parquet(trp, schema),
                        val   = read_bench_parquet(vap, schema))
      }
      inner_data[[j]] <- jj
      next
    }
    
    # fallback: original benchmark layout uses indices.json to subset outer train
    idx_path <- file.path(idir, "indices.json")
    idx <- jsonlite::fromJSON(idx_path, simplifyVector = TRUE)
    tr_ids <- as.character(idx$train_row_id)
    va_ids <- as.character(idx$val_row_id)
    
    train_in <- outer_train_df[tr_ids, , drop = FALSE]
    val_in   <- outer_train_df[va_ids, , drop = FALSE]
    inner_data[[j]] <- list(list(train = train_in, val = val_in))
  }
  
  list(inner_dirs = inner_dirs, inner_data = inner_data)
}

#### same function but now takes pre-defined sets: 
nested_cv_from_bench <- function(out_dir = "../BenchResults",
                                 model_key,
                                 grid = NULL,
                                 seed = 123,
                                 verbose = TRUE,
                                 drop_cols_after_impute = NULL, ...) {
  
  # get all json info 
  manifest_path <- file.path(out_dir, "manifest.json")
  times_path    <- file.path(out_dir, "times.json")
  schema_path   <- file.path(out_dir, "data_types.json")
  
  man   <- jsonlite::fromJSON(manifest_path, simplifyVector = TRUE)
  times <- as.numeric(jsonlite::fromJSON(times_path, simplifyVector = TRUE))
  times <- sort(unique(times))
  
  dots <- list(...)

  # do_importance <- if (!is.null(dots$do_importance)) dots$do_importance else FALSE
  # do_cifshap_t <- if (!is.null(dots$do_cifshap_t)) dots$do_cifshap_t else FALSE
  # cifshap_times <- if (!is.null(dots$cifshap_times)) dots$cifshap_times else NULL
  # cifshap_n_times <- if (!is.null(dots$cifshap_n_times)) dots$cifshap_n_times else 5
  # cifshap_bg_size <- if (!is.null(dots$cifshap_bg_size)) dots$cifshap_bg_size else 50
  # cifshap_n_explain <- if (!is.null(dots$cifshap_n_explain)) dots$cifshap_n_explain else 25
  # cifshap_nsamples <- if (!is.null(dots$cifshap_nsamples)) dots$cifshap_nsamples else 100

  # RSF specfic
  na.action <- if (!is.null(dots$na.action)) dots$na.action else "na.impute"
  nimpute   <- if (!is.null(dots$nimpute)) dots$nimpute else 1
  
  # contains the data types
  schema <- jsonlite::fromJSON(schema_path, simplifyVector = TRUE)
  # get the folds
  outer_folds <- as.integer(man$outer_folds)
  inner_folds <- as.integer(man$inner_folds)
  feature_cols <- setdiff(man$features, "row_id")

  if (!is.null(drop_cols_after_impute)) {
    feature_cols <- setdiff(feature_cols, drop_cols_after_impute)
  }
 
  # model info just as before
  mdl  <- get_cr_model(model_key)
  meta <- mdl$info()
  has_grid <- isTRUE(meta$needs_tuning)
  
  # if the model has importance
  #has_importance <- is.function(mdl$extract_importance)
  #has_cifshap_t <- is.function(mdl$extract_cifshap_t)
  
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
      #cat("Has importance:", has_importance, "\n")
      #cat("Has SHAP(t):", has_cifshap_t, "\n")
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
    # tr_path  <- file.path(fold_dir, "train.parquet")
    # te_path  <- file.path(fold_dir, "test.parquet")
    # 
    # train <- apply_data_types(as.data.frame(arrow::read_parquet(tr_path)),
    #                           schema = schema)
    # test  <- apply_data_types(as.data.frame(arrow::read_parquet(te_path)),
    #                           schema = schema)
    # load outer split data
    outer_data <- load_outer_data(fold_dir, schema)
    m_outer <- length(outer_data)
    
    # reference since all possible imputed outer datasets share time and event
    train <- outer_data[[1]]$train
    test <- outer_data[[1]]$test
    causes <- sort(unique(train$event[train$event != 0]))
    #causes <- sort(unique(train$event[train$event != 0]))
    
    # if (!("row_id" %in% names(train)) || !("row_id" %in% names(test)))
    #   stop("row_id column not found in train/test for outer ", v)
    # 
    # rownames(train) <- as.character(train$row_id); train$row_id <- NULL
    # rownames(test)  <- as.character(test$row_id);  test$row_id  <- NULL
    
    # features matrix
    #x_tr_full <- as.matrix(train[, feature_cols, drop = FALSE])
    #x_tst     <- as.matrix(test[,  feature_cols, drop = FALSE])
    set.seed(seed + v)
    
    if (!has_grid) {
      
      #fit  <- mdl$fit(x = x_tr_full, y_time = train$time, y_event = train$event, args = list())
      #pred <- mdl$predict_cif(fit, x_tst, times)
      # impute if needed
      # detects if missings values are present and then it imputes them
      # imp_outer <- impute_split(
      #   train = train,
      #   test  = test,
      #   feature_cols = feature_cols,
      #   drop_cols_after_impute = drop_cols_after_impute,
      #   method = impute_method,
      #   m = m, 
      #   maxit = maxit,
      #   seed = seed + 1000L + v
      # )

      #feature_cols <- feature_cols[!feature_cols %in% drop_cols_after_impute]
      
      cif_list <- vector("list", m_outer)
      fit_list <- vector("list", m_outer)
      
      store_dir <- build_store_paths_r(out_dir, model = model_key, fold = v)
      dir.create(store_dir, recursive = TRUE, showWarnings = FALSE)
      
      # imprt_list <- vector("list", m_outer)
      # shap_list <- vector("list", m_outer)
      # if (is.null(cifshap_times)) {
      #   times_shap <- times[
      #     unique(round(seq(1, length(times), length.out = min(cifshap_n_times, length(times)))))
      #   ]
      # } else {
      #   times_shap <- as.numeric(cifshap_times)
      # }
      
      for (m in seq_len(m_outer)) {
        tr_m <- outer_data[[m]]$train
        te_m <- outer_data[[m]]$test

        dm <- remake_X(tr_m, te_m, feature_cols)
        #browser()
        x_tr_full <- dm$x_train
        x_tst     <- dm$x_new
        
        #x_tr_full <- as.matrix(tr_k[, feature_cols, drop = FALSE])
        #x_tst     <- as.matrix(te_k[, feature_cols, drop = FALSE])
        
        fit  <- mdl$fit(x = x_tr_full,
                        y_time  = tr_m$time,
                        y_event = tr_m$event,
                        args    = list())
        
        cif_list[[m]] <- mdl$predict_cif(fit, x_tst, times)
        #browser()
        fit_list[[m]] <- fit 
        
        
        # if (has_importance & do_importance) {
        #   imprt_list[[m]] <- mdl$extract_importance(fit)
        # }
        # if (has_cifshap_t & do_cifshap_t) {
        #   x_bg <- x_tr_full
        #   if (nrow(x_bg) > 50) {
        #     set.seed(seed + 10000L + v * 100L + m)
        #     x_bg <- x_bg[sample(seq_len(nrow(x_bg)), 50), , drop = FALSE]
        #   }
        #   
        #   x_exp <- x_tst
        #   if (nrow(x_exp) > 25) {
        #     set.seed(seed + 20000L + v * 100L + m)
        #     idx_exp <- sample(seq_len(nrow(x_exp)), 25)
        #     x_exp <- x_exp[idx_exp, , drop = FALSE]
        #     te_id_exp <- rownames(te_m)[idx_exp]
        #   } else {
        #     te_id_exp <- rownames(te_m)
        #   }
        # 
        #   shap_list[[m]] <- mdl$extract_cifshap_t(
        #     fit_obj = fit,
        #     x_background = x_bg,
        #     x_explain = x_exp,
        #     times = times_shap,
        #     cause_of_interest = cause_of_interest,
        #     nsamples = 100,
        #     seed = seed + 30000L + v * 100L + m
        #   )
        #   
        #   shap_list[[m]]$row_ids <- te_id_exp
        #   shap_list[[m]]$imputation <- m
        # }
      }
       
      saveRDS(fit_list,
              file = file.path(store_dir, "fit_cause.rds"),
              compress = "xz")
      
      # if (has_importance & do_importance) {
      #   imprt_df <- do.call(rbind, lapply(seq_along(imprt_list), function(i) {
      #     cbind(imputation = i, imprt_list[[i]])
      #   }))
      #   by_cause <- split(imprt_df, imprt_df$cause)
      #   
      #   invisible(lapply(names(by_cause), function(k) {
      #     utils::write.csv(
      #       by_cause[[k]],
      #       file = file.path(store_dir, sprintf("best_coef_cause_%s.csv", k)),
      #       row.names = FALSE
      #     )
      #   }))
      # }
      # if (has_cifshap_t & do_cifshap_t) {
      #   saveRDS(
      #     shap_list,
      #     file = file.path(store_dir, "best_shap_cause.rds"),
      #     compress = "xz"
      #   )
      # }
  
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
      if (verbose) cat("[outer", v, "] done (no tuning) \n")
      
      # when hyperpatameters are needed 
    } else {
      # inner_dir <- file.path(fold_dir, "inner")
      # inner_dirs <- if (dir.exists(inner_dir)) {
      #   dd <- list.dirs(inner_dir, recursive = FALSE, full.names = TRUE)
      #   dd[grepl("fold_[0-9]+$", basename(dd))]
      # } 
      
      inner_loaded <- load_inner_data(fold_dir, schema, outer_train_df = train)
      inner_dirs <- inner_loaded$inner_dirs
      inner_data <- inner_loaded$inner_data
      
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
          # idx_path <- file.path(inner_dirs[j], "indices.json")
          # idx <- jsonlite::fromJSON(idx_path, simplifyVector = TRUE)
          # 
          # # retrieve the indexes that are sotred in json
          # tr_ids <- as.character(idx$train_row_id)
          # va_ids <- as.character(idx$val_row_id)
          # 
          # train_in <- train[tr_ids, , drop = FALSE]
          # val_in   <- train[va_ids, , drop = FALSE]
          
          #x_tr_in <- as.matrix(train_in[, feature_cols, drop = FALSE])
          #x_va_in <- as.matrix(val_in[,   feature_cols, drop = FALSE])
          
          
          # fit with the combination of hyper
          #fit_in <- mdl$fit(x = x_tr_in, y_time = train_in$time, y_event = train_in$event, args = cfg)
          # predict cif
          #cif_in <- mdl$predict_cif(fit_in, x_new = x_va_in, times = times)
          
          # imp_inner <- impute_split(
          #   train = train_in,
          #   test  = val_in,
          #   feature_cols = feature_cols,
          #   drop_cols_after_impute = drop_cols_after_impute,
          #   method = impute_method,
          #   m = m, 
          #   maxit = maxit,
          #   seed = seed + 2000L + v*100L + j
          # )
          # 
          # feature_cols <- feature_cols[!feature_cols %in% drop_cols_after_impute]
          # 
          
          jj <- inner_data[[j]]
          m_inner <- length(jj)
          
          cif_list <- vector("list", m_inner)
          
          # multiple inner vals possible
          for (m in seq_len(m_inner)) {
            tr_m <- jj[[m]]$train
            va_m <- jj[[m]]$val

            dm <- remake_X(tr_m, va_m, feature_cols)
            
            x_tr_in <- dm$x_train
            x_va_in <- dm$x_new
            
            #x_tr_in <- as.matrix(tr_k[, feature_cols, drop = FALSE])
            #x_va_in <- as.matrix(va_k[, feature_cols, drop = FALSE])
            
            fit_in <- mdl$fit(x = x_tr_in,
                              y_time   = tr_m$time,
                              y_event  = tr_m$event,
                              args     = cfg,
                              na.action = na.action, # RSF
                              nimpute = nimpute) # RSF
            
            cif_list[[m]] <- mdl$predict_cif(fit_in, x_new = x_va_in, times = times,
                                             na.action = na.action) # RSF
          }
          
          cif_in <- pool_cifs_mean(cif_list)
          
          # compute metric
          # reference first dataset, as the event and time is shared across,
          # and that is what the perfromance metric would do.
          val_ref <- jj[[1]]$val
          perf_in <- score_from_cifs(out = cif_in, 
                                     test = val_ref, 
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
      ### Outer test fit with best hyper parameters:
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
      
      # # impute too
      # imp_outer <- impute_split(
      #   train = train,
      #   test  = test,
      #   feature_cols = feature_cols,
      #   drop_cols_after_impute = drop_cols_after_impute,
      #   method = impute_method,
      #   m = m, 
      #   maxit = maxit,
      #   seed = seed + 3000L + v
      # )
      # 
      # feature_cols <- feature_cols[!feature_cols %in% drop_cols_after_impute]
      # 
      #fits_by_cause <- vector("list", ncause)
      
      pred <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
      pred1 <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
      pred2 <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
    

      # if (is.null(cifshap_times)) {
      #   times_shap <- times[
      #     unique(round(seq(1, length(times), length.out = min(cifshap_n_times, length(times)))))
      #   ]
      # } else {
      #   times_shap <- as.numeric(cifshap_times)
      # }
      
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
        
        
        cif_list <- vector("list", m_outer)
        fit_list <- vector("list", m_outer)

        store_dir <- build_store_paths_r(out_dir, model = model_key, fold = v)
        dir.create(store_dir, recursive = TRUE, showWarnings = FALSE)
        
        # imprt_list <- vector("list", m_outer)
        # shap_list <- vector("list", m_outer)
        
        for (mii in seq_len(m_outer)) {
          tr_k <- outer_data[[mii]]$train
          te_k <- outer_data[[mii]]$test
          
          dm <- remake_X(tr_k, te_k, feature_cols)
          
          x_tr_full <- dm$x_train
          x_tst     <- dm$x_new
          
          #x_tr_full <- as.matrix(tr_k[, feature_cols, drop = FALSE])
          #x_tst     <- as.matrix(te_k[, feature_cols, drop = FALSE])
          
          fit_i <- mdl$fit(x = x_tr_full,
                           y_time  = tr_k$time,
                           y_event = tr_k$event,
                           args    = cfg_i,
                           na.action = na.action, # RSF
                           nimpute = nimpute) # RSF
          #browser()
          cif_list[[mii]] <- mdl$predict_cif(fit_i, x_new = x_tst, times = times,
                                             na.action = na.action) # RSF
          
          fit_list[[mii]]  <- fit_i
          
          # if (has_importance & do_importance) {
          #   imprt_list[[mii]] <- mdl$extract_importance(fit_i)
          # }
          
          # if we have coefficients from fgrp
          # if (frgp_details) {
          #   #browser()
          #   #
          #   coef_list[[mii]] <- extract_fgrp_coefs(fit_i) 
          # }
          # if (rsf_details) {
          #   #browser()
          #   #fit_list[[mii]]  <- fit_i
          #   coef_list[[mii]] <- extract_rsf_imp(fit_i$fits$importance)
          # }
          # if (has_cifshap_t & do_cifshap_t) {
          #   x_bg <- x_tr_full
          #   if (nrow(x_bg) > cifshap_bg_size) {
          #     set.seed(seed + 10000L + v * 100L + ci * 10L + mii)
          #     x_bg <- x_bg[sample(seq_len(nrow(x_bg)), cifshap_bg_size), , drop = FALSE]
          #   }
          #   
          #   x_exp <- x_tst
          #   if (nrow(x_exp) > cifshap_n_explain) {
          #     set.seed(seed + 20000L + v * 100L + ci * 10L + mii)
          #     idx_exp <- sample(seq_len(nrow(x_exp)), cifshap_n_explain)
          #     x_exp <- x_exp[idx_exp, , drop = FALSE]
          #     te_id_exp <- rownames(te_k)[idx_exp]
          #   } else {
          #     te_id_exp <- rownames(te_k)
          #   }
          #   
          #   shap_list[[mii]] <- mdl$extract_cifshap_t(
          #     fit_obj = fit_i,
          #     x_background = x_bg,
          #     x_explain = x_exp,
          #     times = times_shap,
          #     cause_of_interest = kk,
          #     nsamples = cifshap_nsamples,
          #     seed = seed + 30000L + v * 100L + ci * 10L + mii
          #   )
          #   
          #   shap_list[[mii]]$row_ids <- te_id_exp
          #   shap_list[[mii]]$imputation <- mii
          # }
          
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
        
        #store_dir <- build_store_paths_r(out_dir, model = model_key, fold = v)
        
        saveRDS(cfg_i,
                file = file.path(store_dir, sprintf("best_cfg_cause_%s.rds", kk)),
                compress = "xz")
        
        saveRDS(fit_list,
                file = file.path(store_dir, sprintf("best_fit_cause_%s.rds", kk)),
                compress = "xz")
        
        # if (has_importance & do_importance) {
        #   imprt_df <- do.call(rbind, lapply(seq_along(imprt_list), function(i) {
        #     cbind(imputation = i, imprt_list[[i]])
        #   }))
        #   utils::write.csv(imprt_df,
        #                    file = file.path(store_dir, sprintf("best_coef_cause_%s.csv", kk)),
        #                    row.names = FALSE)
        # }
        # if (has_cifshap_t & do_cifshap_t) {
        #   saveRDS(
        #     shap_list,
        #     file = file.path(store_dir, sprintf("best_shap_cause_%s.rds", kk)),
        #     compress = "xz"
        #   )
        # }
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

run_importance <- function(
    out_dir,
    model_key,
    fold,
    cause
) {
  mdl <- get_cr_model(model_key)
  
  if (!is.function(mdl$extract_importance)) {
    stop("Model does not implement `extract_importance()`.")
  }
  
  store_dir <- build_store_paths_r(out_dir, model = model_key, fold = fold)
  fit_path  <- file.path(store_dir, sprintf("best_fit_cause_%s.rds", cause))
  
  if (!file.exists(fit_path)) {
    stop(sprintf("Missing fit file: %s", fit_path))
  }
  
  fit_list <- readRDS(fit_path)
  
  imprt_list <- lapply(seq_along(fit_list), function(i) {
    out <- mdl$extract_importance(fit_list[[i]])
    cbind(imputation = i, out)
  })
  
  imprt_df <- do.call(rbind, imprt_list)
  
  utils::write.csv(
    imprt_df,
    file = file.path(store_dir, sprintf("best_coef_cause_%s.csv", cause)),
    row.names = FALSE
  )
  
  invisible(imprt_df)
}

run_cifshap <- function(
    out_dir,
    model_key,
    fold,
    cause,
    outer_data,
    feature_cols,
    times,
    bg_size = 50,
    n_explain = 25,
    nsamples = 100,
    seed = 123
) {
  mdl <- get_cr_model(model_key)
  
  store_dir <- build_store_paths_r(out_dir, model = model_key, fold = fold)
  fit_path  <- file.path(store_dir, sprintf("best_fit_cause_%s.rds", cause))
  
  if (!file.exists(fit_path)) {
    stop(sprintf("Missing fit file: %s", fit_path))
  }
  
  fit_list <- readRDS(fit_path)
  shap_list <- vector("list", length(fit_list))
  
  for (mii in seq_along(fit_list)) {
    tr_k <- outer_data[[mii]]$train
    te_k <- outer_data[[mii]]$test
    
    dm <- remake_X(tr_k, te_k, feature_cols)
    x_tr_full <- dm$x_train
    x_tst     <- dm$x_new
    
    x_bg <- x_tr_full
    if (nrow(x_bg) > bg_size) {
      set.seed(seed + 10000L + fold * 100L + cause * 10L + mii)
      x_bg <- x_bg[sample(seq_len(nrow(x_bg)), bg_size), , drop = FALSE]
    }
    
    x_exp <- x_tst
    if (nrow(x_exp) > n_explain) {
      set.seed(seed + 20000L + fold * 100L + cause * 10L + mii)
      idx_exp <- sample(seq_len(nrow(x_exp)), n_explain)
      x_exp <- x_exp[idx_exp, , drop = FALSE]
      te_id_exp <- rownames(te_k)[idx_exp]
    } else {
      te_id_exp <- rownames(te_k)
    }
    
    shap_list[[mii]] <- mdl$extract_cifshap_t(
      fit_obj = fit_list[[mii]],
      x_background = x_bg,
      x_explain = x_exp,
      times = times,
      cause_of_interest = cause,
      nsamples = nsamples,
      seed = seed + 30000L + fold * 100L + cause * 10L + mii
    )
    
    shap_list[[mii]]$row_ids <- te_id_exp
    shap_list[[mii]]$imputation <- mii
  }
  
  saveRDS(
    shap_list,
    file = file.path(store_dir, sprintf("best_shap_cause_%s.rds", cause)),
    compress = "xz"
  )
  
  invisible(shap_list)
}


nested_posthoc_interpretability <- function(
    out_dir = "../BenchResults",
    model_key,
    seed = 123,
    verbose = TRUE,
    drop_cols_after_impute = NULL,
    do_importance = FALSE,
    do_cifshap_t = FALSE,
    cause = NULL,
    cifshap_times = NULL,
    cifshap_n_times = 3,
    cifshap_bg_size = 50,
    cifshap_n_explain = 25,
    cifshap_nsamples = 100
) {
  manifest_path <- file.path(out_dir, "manifest.json")
  times_path    <- file.path(out_dir, "times.json")
  schema_path   <- file.path(out_dir, "data_types.json")
  
  man    <- jsonlite::fromJSON(manifest_path, simplifyVector = TRUE)
  times  <- sort(unique(as.numeric(jsonlite::fromJSON(times_path, simplifyVector = TRUE))))
  schema <- jsonlite::fromJSON(schema_path, simplifyVector = TRUE)
  
  outer_folds  <- as.integer(man$outer_folds)
  feature_cols <- setdiff(man$features, "row_id")
  
  if (!is.null(drop_cols_after_impute)) {
    feature_cols <- setdiff(feature_cols, drop_cols_after_impute)
  }
  
  if (is.null(cifshap_times)) {
    times_shap <- times[
      unique(round(seq(1, length(times), length.out = min(cifshap_n_times, length(times)))))
    ]
  } else {
    times_shap <- as.numeric(cifshap_times)
  }
  
  results <- vector("list", outer_folds)
  
  for (v in seq_len(outer_folds)) {
    fold_dir   <- file.path(out_dir, sprintf("outer_%d", v))
    outer_data <- load_outer_data(fold_dir, schema)
    
    train_ref <- outer_data[[1]]$train
    causes <- sort(unique(train_ref$event[train_ref$event != 0]))
    
    if (!is.null(cause)) {
      causes <- intersect(causes, cause)
    }
    
    if (verbose) {
      cat("[outer", v, "] causes:", paste(causes, collapse = ", "), "\n")
    }
    
    fold_res <- vector("list", length(causes))
    names(fold_res) <- paste0("cause_", causes)
    
    for (ci in seq_along(causes)) {
      kk <- causes[ci]
      
      cause_res <- list(cause = kk)
      
      if (do_importance) {
        if (verbose) cat("[outer", v, "] cause", kk, "importance\n")
        cause_res$importance <- run_importance(
          out_dir = out_dir,
          model_key = model_key,
          fold = v,
          cause = kk
        )
      }
      
      if (do_cifshap_t) {
        if (verbose) cat("[outer", v, "] cause", kk, "cifshap\n")
        cause_res$cifshap <- run_cifshap(
          out_dir = out_dir,
          model_key = model_key,
          fold = v,
          cause = kk,
          outer_data = outer_data,
          feature_cols = feature_cols,
          times = times_shap,
          bg_size = cifshap_bg_size,
          n_explain = cifshap_n_explain,
          nsamples = cifshap_nsamples,
          seed = seed
        )
      }
      
      fold_res[[ci]] <- cause_res
    }
    
    results[[v]] <- fold_res
  }
  
  invisible(results)
}