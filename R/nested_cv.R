### Nested cross-validation function

Sys.setenv(
  OMP_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  NUMEXPR_NUM_THREADS = "1"
)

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
  
  # this is just to add the calibration set for conformal metric
  # not allowing just yet for imputing on the calibration
  if (file.exists(file.path(fold_dir, "calib.parquet"))) {
    calib_path <- file.path(fold_dir, "calib.parquet")
    out <- list(list(train = read_bench_parquet(tr_path, schema),
                     test  = read_bench_parquet(te_path, schema), 
                     calib = read_bench_parquet(calib_path, schema)))
  }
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

runtime_single_fold <- function(out_dir = "../BenchResults",
                                      model_key,
                                      outer_fold = 1,
                                      cause_of_interest = 1,
                                      fixed_cfg = list(),
                                      seed = 123,
                                      verbose = TRUE,
                                      drop_cols_after_impute = NULL,
                                      ...) {
  
  manifest_path <- file.path(out_dir, "manifest.json")
  times_path    <- file.path(out_dir, "times.json")
  schema_path   <- file.path(out_dir, "data_types.json")
  
  man <- jsonlite::fromJSON(manifest_path, simplifyVector = TRUE)
  times <- sort(unique(as.numeric(jsonlite::fromJSON(times_path, simplifyVector = TRUE))))
  schema <- jsonlite::fromJSON(schema_path, simplifyVector = TRUE)
  
  dots <- list(...)
  
  na.action <- if (!is.null(dots$na.action)) dots$na.action else "na.impute"
  nimpute <- if (!is.null(dots$nimpute)) dots$nimpute else 1
  product.limit <- if (!is.null(dots$product.limit)) dots$product.limit else TRUE
  
  feature_cols <- setdiff(man$features, "row_id")
  
  if (!is.null(drop_cols_after_impute)) {
    feature_cols <- setdiff(feature_cols, drop_cols_after_impute)
  }
  
  mdl  <- get_cr_model(model_key)
  meta <- mdl$info()
  
  fold <- 1
  fold_dir <- file.path(out_dir, sprintf("outer_%d", fold))
  
  if (verbose) {
    cat("Runtime benchmark\n")
    cat("Model:", meta$name, "\n")
    cat("Fold: outer_1 only\n")
    cat("Fixed config:\n")
    print(fixed_cfg)
  }
  
  set.seed(seed)
  
  outer_data <- load_outer_data(fold_dir, schema)
  m_outer <- length(outer_data)
  
  train <- outer_data[[outer_fold]]$train
  test  <- outer_data[[outer_fold]]$test
  
  causes <- sort(unique(train$event[train$event != 0]))
  stopifnot(cause_of_interest %in% causes)
  
  cif_list <- vector("list", m_outer)
  fit_list <- vector("list", m_outer)
  
  store_dir <- build_store_paths_r(out_dir, model = model_key, fold = fold)
  dir.create(store_dir, recursive = TRUE, showWarnings = FALSE)
  
  start_total <- Sys.time()
  
  fit_seconds <- 0
  #prediction_seconds <- 0
  
  row_ids_test <- rownames(test)
  fit_args <- fixed_cfg
  
  if (!is.null(na.action)) {
    fit_args$na.action <- na.action
  }
  
  if (!is.null(nimpute)) {
    fit_args$nimpute <- nimpute
  }
  
  
  for (m in seq_len(m_outer)) {
    
    tr_m <- outer_data[[m]]$train
    te_m <- outer_data[[m]]$test
    
    dm <- remake_X(tr_m, te_m, feature_cols)
    
    x_tr <- dm$x_train
    x_te <- dm$x_new
    #browser()
    
    #keep_test <- rep(TRUE, nrow(x_te))
    
    #if (na.action == "na.omit") {
    #  keep_test <- stats::complete.cases(x_te)
    #  x_te <- x_te[keep_test, , drop = FALSE]
    #  te_m <- te_m[keep_test, , drop = FALSE]
    #}
    
    
    start_fit <- Sys.time()
    
    fit <- mdl$fit(
      x = x_tr,
      y_time = tr_m$time,
      y_event = tr_m$event,
      args = fit_args
    )
    
    end_fit <- Sys.time()
    
    #start_pred <- Sys.time()
    
    #pred_args <- list(
    #  x_new = x_te,
    #  times = times)
    
    #if (!is.null(product.limit)) {
    #  pred_args$product.limit <- product.limit
    #}
    
    #cif_list[[m]] <- do.call(
    #  mdl$predict_cif,
    #  c(list(fit), pred_args))
    
    #end_pred <- Sys.time()
    
    fit_list[[m]] <- fit
    
    fit_seconds <- fit_seconds +
      as.numeric(difftime(end_fit, start_fit, units = "secs"))
    
    #prediction_seconds <- prediction_seconds +
    #  as.numeric(difftime(end_pred, start_pred, units = "secs"))
  }
  
  #pred <- pool_cifs_mean(cif_list)
  
  #end_total <- Sys.time()
  
  #total_seconds <- as.numeric(difftime(end_total, start_total, units = "secs"))
  
  saveRDS(
    fit_list,
    file = file.path(store_dir, "fit_outer1_fixed_cfg.rds"),
    compress = "xz"
  )
  
  saveRDS(
    fixed_cfg,
    file = file.path(store_dir, "fixed_cfg_outer1.rds"),
    compress = "xz"
  )
  
  #save_cif_r(
  #  store_dir,
  #  cif = pred,
  #  times = times,
  #  cause_of_interest = cause_of_interest,
  #  row_ids = row_ids_test,
  #  causes = causes
  #)
  
  runtime <- list(
    model = model_key,
    model_name = meta$name,
    fold = "outer_1",
    dataset_size = nrow(train) + nrow(test),
    #train_size = nrow(train),
    #test_size = nrow(test),
    m_imputations = m_outer,
    cause_of_interest = cause_of_interest,
    fit_seconds = fit_seconds,
    #prediction_seconds = prediction_seconds,
    #total_seconds = total_seconds,
    fixed_cfg = fixed_cfg,
    seed = seed,
    na_action = na.action,
    nimpute = nimpute#,
    #product_limit = product.limit
  )
  
  jsonlite::write_json(
    runtime,
    path = file.path(store_dir, "runtime_outer1.json"),
    pretty = TRUE,
    auto_unbox = TRUE
  )
  
  if (verbose) {
    print(runtime)
    cat("[outer 1] runtime done\n")
  }
  
  invisible(runtime)
}
#### same function but now takes pre-defined sets: 
nested_cv_from_bench <- function(out_dir = "../BenchResults",
                                 model_key,
                                 optimise_target = "ibs", 
                                 optimise_t = NULL, 
                                 cause_of_interest = 1,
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
  
  # to save cif with more info in file name
  if (optimise_target %in% c("BS", "bs", "brier") && !is.null(optimise_t)) {
    optimised_on <- paste0("bs_", optimise_t) # this might brake at the moment. 
  } else if (optimise_target %in% c("ibs", "IBS")){
    optimised_on <- NULL
  }
  
  dots <- list(...)

  # RSF specfic
  na.action <- if (!is.null(dots$na.action)) dots$na.action else "na.impute"
  nimpute   <- if (!is.null(dots$nimpute)) dots$nimpute else 1
  # csCPH specific
  product.limit <- if (!is.null(dots$product.limit)) dots$product.limit else TRUE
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
    # load outer split data
    outer_data <- load_outer_data(fold_dir, schema)
    m_outer <- length(outer_data)
    
    # reference since all possible imputed outer datasets share time and event
    train <- outer_data[[1]]$train
    test <- outer_data[[1]]$test
    causes <- sort(unique(train$event[train$event != 0]))
    
    # for conformal metrics
    #calib <- if (!is.null(outer_data[[1]]$calib)) outer_data[[1]]$calib else NULL
    #has_calib <- !is.null(calib)
    
    stopifnot(cause_of_interest %in% causes)

    set.seed(seed + v)
    
    #print(args(mdl$predict_cif))
    #print(args(mdl$fit))
    
    if (!has_grid) {

      cif_list <- vector("list", m_outer)
      fit_list <- vector("list", m_outer)
      
      store_dir <- build_store_paths_r(out_dir, model = model_key, fold = v)
      dir.create(store_dir, recursive = TRUE, showWarnings = FALSE)

      
      for (m in seq_len(m_outer)) {
        tr_m <- outer_data[[m]]$train
        te_m <- outer_data[[m]]$test
        
        dm <- remake_X(tr_m, te_m, feature_cols)
        #browser()
        x_tr_full <- dm$x_train
        x_tst     <- dm$x_new

        fit  <- mdl$fit(x = x_tr_full,
                        y_time  = tr_m$time,
                        y_event = tr_m$event,
                        args    = list())
        #browser()
        cif_list[[m]] <- mdl$predict_cif(fit, x_tst, times,
                                         product.limit = product.limit) # cscph
        fit_list[[m]] <- fit 
        
      }
       
      saveRDS(fit_list,
              file = file.path(store_dir, "fit_cause.rds"),
              compress = "xz")
  
      # pool the cifs by computing mean...
      pred <- pool_cifs_mean(cif_list)
      # perf <- score_from_cifs(out = pred,
      #                         test = test,
      #                         times = times,
      #                         causes = causes)
      #browser()
      store_dir <- build_store_paths_r(out_dir,
                                       model = model_key, fold = v)
      
      save_cif_r(store_dir, cif = pred, times = times,
                 cause_of_interest = cause_of_interest,
                 row_ids = rownames(test), causes = causes)
      
      # results[[v]] <- list(fold = v, 
      #                      model_key = model_key,
      #                      times = times, 
      #                      metrics = list(causes = fit$causes,
      #                                     cause_bs = perf$cause_bs, 
      #                                     cause_ibs = perf$cause_ibs)
      
      if (verbose) cat("[outer", v, "] done (no tuning) \n")
      
      # if conformal
      # if (has_calib) {
      #   pred_calib <- pool_cifs_mean(cif_calib_list)
      #   save_cif_r(store_dir, cif = pred_calib, times = times,
      #              cause_of_interest = cause_of_interest,
      #              row_ids = rownames(calib), causes = causes,
      #              split = "calib")
      # }
      # when hyperpatameters are needed 
    } else {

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
        
        inner_vals <- rep(NA_real_, inner_folds)
        # going through each inner fold
        for (j in seq_along(inner_dirs)) {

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

            if (na.action == "na.omit") {
              keep_va <- stats::complete.cases(x_va_in)
              x_va_in <- x_va_in[keep_va, , drop = FALSE]
              va_m <- va_m[keep_va, , drop = FALSE]
            }
            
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
          
          if (na.action == "na.omit") {
            val_ref <- val_ref[keep_va, , drop = FALSE]
          }
          
          perf_in <- score_from_cifs(out = cif_in, 
                                     test = val_ref, 
                                     times = times, 
                                     causes = causes)

          if (optimise_target %in% c("ibs", "IBS")) {
            ibs_target <- perf_in$cause_ibs[[paste0("cause_", as.character(cause_of_interest))]]
            inner_vals[j] <- tail(ibs_target, 1)
          } else if (optimise_target %in% c("BS", "bs", "brier")){
            horizon_idx <- which.min(abs(times - optimise_t))
            bs <- perf_in$cause_bs[[paste0("cause_", as.character(cause_of_interest))]]
            inner_vals[j] <- bs[horizon_idx]

          }
        }
        inner_vals 
      })
      
      ### AFTER TUNNING 
      ### Outer test fit with best hyper parameters:
      ncause <- length(causes)
      nfolds <- inner_folds
      ngrids <- length(grid_list)

      colnames(cfg_scores) <- paste0("cfg_", seq_len(length(grid_list)))
      rownames(cfg_scores) <- paste0("fold_", seq_len(inner_folds))
      
      # we can average acros columns (inner folds) to get the ibs per grid
      cfg_av <- colMeans(cfg_scores, na.rm = TRUE)
      best_idx <- which.min(cfg_av)
      best_cfg <- grid_list[[best_idx]]
      
      pred <- array(NA_real_, dim = c(nrow(test), ncause, length(times)))
        
      cif_list <- vector("list", m_outer)
      fit_list <- vector("list", m_outer)
      
      store_dir <- build_store_paths_r(out_dir, model = model_key, fold = v)
      dir.create(store_dir, recursive = TRUE, showWarnings = FALSE)
        
      for (mii in seq_len(m_outer)) {
        tr_k <- outer_data[[mii]]$train
        te_k <- outer_data[[mii]]$test
        
        dm <- remake_X(tr_k, te_k, feature_cols)
        
        x_tr_full <- dm$x_train
        x_tst     <- dm$x_new
        
        # if na action omit with RSF
        if (na.action == "na.omit") {
          keep_test <- stats::complete.cases(x_tst)
          x_tst <- x_tst[keep_test, , drop = FALSE]
        }
        
        fit_i <- mdl$fit(x = x_tr_full,
                         y_time  = tr_k$time,
                         y_event = tr_k$event,
                         args    = best_cfg,
                         na.action = na.action, # RSF
                         nimpute = nimpute) # RSF
        
        cif_list[[mii]] <- mdl$predict_cif(fit_i, x_new = x_tst, times = times,
                                           na.action = na.action) # RSF
        
        fit_list[[mii]]  <- fit_i
        
      }
      # contains the prediction per cause optimised on the inner validation based only
      # on target cause 1
      pred <- pool_cifs_mean(cif_list)

      if (verbose) {cat("[outer", v, "] best cfg idx cause: ", cause_of_interest, 
                        " avg.score (across inner folds):", 
                        sprintf("%.6f", cfg_av[paste0("cfg_", best_idx)]), 
                        " cause:", cause_of_interest," optimised on", optimised_on, "\n")}
      
      tag <- paste0("cause_", cause_of_interest) #, "_opt_", optimised_on)
      
      saveRDS(best_cfg,
              file = file.path(store_dir, sprintf("best_cfg_%s.rds", tag)),
              compress = "xz")
      
      saveRDS(fit_list,
              file = file.path(store_dir, sprintf("best_fit_%s.rds", tag)),
              compress = "xz")
  

      # save cifs
      store_dir <- build_store_paths_r(out_dir,
                                       model = model_key, fold = v)
      
      row_ids_test <- rownames(test)
      if (na.action == "na.omit") {
        row_ids_test <- row_ids_test[keep_test]
      }
      # using best configs at the moment
      save_cif_r(store_dir, cif = pred, times = times,
                 cause_of_interest = cause_of_interest, 
                 optimised_on = optimised_on,
                 row_ids = row_ids_test, causes = causes)
      
    }
  }
  #results
}


nested_posthoc_interpretability <- function(
    out_dir = "../BenchResults",
    model_key,
    seed = 123,
    verbose = TRUE,
    drop_cols_after_impute = NULL,
    do_importance = FALSE,
    do_cifshap_t = FALSE,
    do_coefficients = FALSE,
    cause = NULL,
    cifshap_times = NULL,
    cifshap_n_times = 3,
    cifshap_bg_size = 50,
    cifshap_n_explain = 25,
    cifshap_nsamples = 100, 
    ids_from_model = NULL,
    save_ids = TRUE,
    n_times_shap = NULL,
    ...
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
      
      if (do_coefficients) {
        if (verbose) cat("[outer", v, "] cause", kk, "coefficients \n")
        cause_res$coef <- run_coefficients(
          out_dir = out_dir,
          model_key = model_key,
          fold = v,
          cause = kk
        )
      }
      if (do_importance) {
        if (verbose) cat("[outer", v, "] cause", kk, "perm. importance \n")
        cause_res$importance <- run_importance(
          out_dir = out_dir,
          model_key = model_key,
          fold = v,
          cause = kk,
          outer_data = outer_data,
          feature_cols = feature_cols,
          times = times,
          seed = seed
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
          seed = seed,
          #ids_from_model = NULL,
          #save_ids = TRUE,
          #n_times_shap = NULL,
        )
      }
      
      fold_res[[ci]] <- cause_res
    }
    
    results[[v]] <- fold_res
  }
  
  invisible(results)
}

run_coefficients <- function(
    out_dir,
    model_key,
    fold,
    cause,
    optimised_on = "ibs"
) {
  mdl <- get_cr_model(model_key)
  meta <- mdl$info()
  has_grid <- isTRUE(meta$needs_tuning)
  fit_file <- if (has_grid) {
    #sprintf("best_fit_cause_%s_opt_%s.rds", cause, optimised_on)
    sprintf("best_fit_cause_%s.rds", cause)
  } else {
    sprintf("fit_cause.rds")
  }

  if (!is.function(mdl$extract_coef)) {
    stop("Model does not implement `extract_importance()`.")
  }
  
  store_dir <- build_store_paths_r(out_dir, model = model_key, fold = fold)
  fit_path <- file.path(store_dir, fit_file)
  
  if (!file.exists(fit_path)) {
    stop(sprintf("Missing fit file: %s", fit_path))
  }
  
  fit_list <- readRDS(fit_path)
  
  imprt_list <- lapply(seq_along(fit_list), function(i) {
    out <- mdl$extract_coef(fit_list[[i]])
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

run_importance <- function(
    out_dir,
    model_key,
    fold,
    cause,
    outer_data,
    feature_cols,
    times,
    n_repeats = 5L,
    seed = 123,
    optimised_on = "ibs"
) {
  mdl <- get_cr_model(model_key)
  meta <- mdl$info()
  has_grid <- isTRUE(meta$needs_tuning)
  fit_file <- if (has_grid) {
    #sprintf("best_fit_cause_%s_opt_%s.rds", cause, optimised_on)
    sprintf("best_fit_cause_%s.rds", cause)
  } else {
    sprintf("fit_cause.rds")
  }

  if (is.null(mdl$extract_importance)) {
    stop(sprintf("Model '%s' does not define extract_importance().", model_key))
  }
  
  store_dir <- build_store_paths_r(out_dir, model = model_key, fold = fold)
  fit_path <- file.path(store_dir, fit_file)
  
  if (!file.exists(fit_path)) {
    stop(sprintf("Missing fit file: %s", fit_path))
  }
  
  fit_list <- readRDS(fit_path)
  imprt_list <- vector("list", length(fit_list))
  
  for (mii in seq_along(fit_list)) {
    tr_k <- outer_data[[mii]]$train
    te_k <- outer_data[[mii]]$test
    
    dm <- remake_X(tr_k, te_k, feature_cols)
    x_tst <- dm$x_new
    
    t_te <- as.numeric(te_k$time)
    e_te <- as.integer(as.character(te_k$event))
    causes <- sort(unique(as.integer(as.character(tr_k$event))[as.integer(as.character(tr_k$event)) != 0]))
    
    imprt_list[[mii]] <- mdl$extract_importance(
      fit_obj = fit_list[[mii]],
      x_te = x_tst,
      t_te = t_te,
      e_te = e_te,
      times = times,
      causes = causes,
      cause_of_interest = cause,
      seed = seed + 40000L + fold * 100L + cause * 10L + mii,
      n_repeats = n_repeats
    )
    
    if (is.data.frame(imprt_list[[mii]])) {
      imprt_list[[mii]]$imputation <- mii
    }
  }
  
  saveRDS(
    imprt_list,
    file = file.path(store_dir, sprintf("best_importance_cause_%s.rds", cause)),
    compress = "xz"
  )
  
  invisible(imprt_list)
}

# run_cifshap <- function(
#     out_dir,
#     model_key,
#     optimised_on = "ibs",
#     fold,
#     cause,
#     outer_data,
#     feature_cols,
#     times,
#     bg_size = 50,
#     n_explain = 25,
#     nsamples = 100,
#     seed = 123, ...
# ) {
#   mdl <- get_cr_model(model_key)
#   meta <- mdl$info()
#   has_grid <- isTRUE(meta$needs_tuning)
#   fit_file <- if (has_grid) {
#     #sprintf("best_fit_cause_%s_opt_%s.rds", cause, optimised_on)
#     sprintf("best_fit_cause_%s.rds", cause)
#   } else {
#     sprintf("fit_cause.rds")
#   }
#   if (is.null(mdl$extract_cifshap_t)) {
#     stop(sprintf("Model '%s' does not define extract_cifshap_t().", model_key))
#   }
#   
#   store_dir <- build_store_paths_r(out_dir, model = model_key, fold = fold)
#   fit_path <- file.path(store_dir, fit_file)
#   
#   if (!file.exists(fit_path)) {
#     stop(sprintf("Missing fit file: %s", fit_path))
#   }
#   
#   fit_list <- readRDS(fit_path)
#   shap_list <- vector("list", length(fit_list))
#   
#   for (mii in seq_along(fit_list)) {
#     tr_k <- outer_data[[mii]]$train
#     te_k <- outer_data[[mii]]$test
#     
#     dm <- remake_X(tr_k, te_k, feature_cols)
#     x_tr_full <- dm$x_train
#     x_tst     <- dm$x_new
#     
#     tr_ids <- rownames(tr_k)
#     te_ids <- rownames(te_k)
#     
#     x_bg <- x_tr_full
#     bg_id_exp <- tr_ids
#     
#     #create background dataset
#     if (nrow(x_bg) > bg_size) {
#       set.seed(seed + 10000L + fold * 100L + cause * 10L + mii)
#       event <- tr_k$event
#       
#       # mantaining the event distrib
#       idx_bg <- unlist(lapply(split(seq_along(event), event), function(idx) {
#         n_take <- round(length(idx) / length(event) * bg_size)
#         sample(idx, min(n_take, length(idx)))
#       }))
#       
#       idx_bg <- sample(idx_bg)
#       
#       x_bg <- x_bg[idx_bg, , drop = FALSE]
#       bg_id_exp <- tr_ids[idx_bg]
#       
#       #prop.table(table(tr_k$event))
#       #prop.table(table(tr_k$event[idx_bg]))
#     }
#   
#     #idx_cause <- which(event_te == cause)
# 
#     #x_exp <- x_tst[idx_cause, , drop = FALSE]
#     #te_id_exp <- te_ids[idx_cause]
#     
#     
#     set.seed(seed + 20000L + fold * 100L + cause * 10L + mii)
#     event_te <- te_k$event
#     
#     idx_exp <- unlist(lapply(split(seq_along(event_te), event_te), function(idx) {
#       n_take <- round(length(idx) / length(event_te) * n_explain)
#       sample(idx, min(n_take, length(idx)))
#     }))
#     
#     #idx_exp <- sample(seq_len(nrow(x_exp)), n_explain)
#     #x_exp <- x_exp[idx_exp, , drop = FALSE]
#     #te_id_exp <- te_ids[idx_exp]
#     
#     idx_exp <- sample(idx_exp)
#     x_exp <- x_tst[idx_exp, , drop = FALSE]
#     te_id_exp <- te_ids[idx_exp]
#     
#     #prop.table(table(te_k$event))
#     #prop.table(table(te_k$event[idx_exp]))
#     
#     #browser()
# 
#     ids_dir <- file.path(store_dir, "cifshap_ids")
#     dir.create(ids_dir, recursive = TRUE, showWarnings = FALSE)
#     
#     # save for python and reproducibility
#     write.csv(
#       data.frame(row_id = bg_id_exp),
#       file = file.path(ids_dir, sprintf("background_ids_fold_%s_imp_%s_cause_%s.csv", fold, mii, cause)),
#       row.names = FALSE
#     )
#     
#     write.csv(
#       data.frame(row_id = te_id_exp),
#       file = file.path(ids_dir, sprintf("explain_ids_fold_%s_imp_%s_cause_%s.csv", fold, mii, cause)),
#       row.names = FALSE
#     )
#     
#     shap_list[[mii]] <- mdl$extract_cifshap_t(
#       fit_obj = fit_list[[mii]],
#       x_background = x_bg,
#       x_explain = x_exp,
#       times = times,
#       cause_of_interest = cause,
#       nsamples = nsamples,
#       seed = seed + 30000L + fold * 100L + cause * 10L + mii
#     )
#     
#     shap_list[[mii]]$row_ids <- te_id_exp
#     shap_list[[mii]]$background_ids <- bg_id_exp
#     shap_list[[mii]]$imputation <- mii
#   }
#   
#   saveRDS(
#     shap_list,
#     file = file.path(store_dir, sprintf("best_shap_cause_%s.rds", cause)),
#     compress = "xz"
#   )
#   
#   invisible(shap_list)
# }

# run_cifshap <- function(
#     out_dir,
#     model_key,
#     fold,
#     cause,
#     outer_data,
#     feature_cols,
#     times,
#     bg_size = 50,
#     n_explain = 25,
#     nsamples = 100,
#     seed = 123, ...
# ) {
#   mdl <- get_cr_model(model_key)
#   meta <- mdl$info()
#   has_grid <- isTRUE(meta$needs_tuning)
#   fit_file <- if (has_grid) {
#     sprintf("best_fit_cause_%s.rds", cause)
#   } else {
#     sprintf("fit_cause.rds")
#   }
#   if (is.null(mdl$extract_cifshap_t)) {
#     stop(sprintf("Model '%s' does not define extract_cifshap_t().", model_key))
#   }
#   
#   store_dir <- build_store_paths_r(out_dir, model = model_key, fold = fold)
#   fit_path <- file.path(store_dir, fit_file)
#   
#   if (!file.exists(fit_path)) {
#     stop(sprintf("Missing fit file: %s", fit_path))
#   }
#   
#   fit_list <- readRDS(fit_path)
#   shap_list <- vector("list", length(fit_list))
#   
#   for (mii in seq_along(fit_list)) {
#     tr_k <- outer_data[[mii]]$train
#     te_k <- outer_data[[mii]]$test
#     
#     dm <- remake_X(tr_k, te_k, feature_cols)
#     x_tr_full <- dm$x_train
#     x_tst     <- dm$x_new
#     
#     x_bg <- x_tr_full
#     if (nrow(x_bg) > bg_size) {
#       set.seed(seed + 10000L + fold * 100L + cause * 10L + mii)
#       x_bg <- x_bg[sample(seq_len(nrow(x_bg)), bg_size), , drop = FALSE]
#     }
#     
#     x_exp <- x_tst
#     if (nrow(x_exp) > n_explain) {
#       set.seed(seed + 20000L + fold * 100L + cause * 10L + mii)
#       idx_exp <- sample(seq_len(nrow(x_exp)), n_explain)
#       x_exp <- x_exp[idx_exp, , drop = FALSE]
#       te_id_exp <- rownames(te_k)[idx_exp]
#     } else {
#       te_id_exp <- rownames(te_k)
#     }
#     
#       cat(
#       "Model =", model_key,
#       "| fold =", fold,
#       "| imp =", mii,
#       "| background =", nrow(x_bg),
#       "| explained =", nrow(x_exp),
#       "| times =", length(times),
#       "| nsamples =", nsamples,
#       "\n"
#     )
#     shap_list[[mii]] <- mdl$extract_cifshap_t(
#       fit_obj = fit_list[[mii]],
#       x_background = x_bg,
#       x_explain = x_exp,
#       times = times,
#       cause_of_interest = cause,
#       nsamples = nsamples,
#       seed = seed + 30000L + fold * 100L + cause * 10L + mii
#     )
#     
#     shap_list[[mii]]$row_ids <- te_id_exp
#     shap_list[[mii]]$imputation <- mii
#   }
#   
#   saveRDS(
#     shap_list,
#     file = file.path(store_dir, sprintf("best_shap_cause_%s.rds", cause)),
#     compress = "xz"
#   )
#   
#   invisible(shap_list)
# }

# accepting ids
run_cifshap <- function(
    out_dir,
    model_key,
    optimised_on = "ibs",
    fold,
    cause,
    outer_data,
    feature_cols,
    times,
    bg_size = 50,
    n_explain = 25,
    nsamples = 100,
    seed = 123,
    ids_from_model = NULL,
    save_ids = TRUE,
    n_times_shap = NULL,
    ...
) {
  mdl <- get_cr_model(model_key)
  meta <- mdl$info()
  has_grid <- isTRUE(meta$needs_tuning)

  fit_file <- if (has_grid) {
    #sprintf("best_fit_cause_%s_opt_%s.rds", cause, optimised_on)
    sprintf("best_fit_cause_%s.rds", cause)
  } else {
    sprintf("fit_cause.rds")
  }

  if (is.null(mdl$extract_cifshap_t)) {
    stop(sprintf("Model '%s' does not define extract_cifshap_t().", model_key))
  }

  store_dir <- build_store_paths_r(out_dir, model = model_key, fold = fold)
  fit_path <- file.path(store_dir, fit_file)

  if (!file.exists(fit_path)) {
    stop(sprintf("Missing fit file: %s", fit_path))
  }

  if (!is.null(n_times_shap) && length(times) > n_times_shap) {
    times <- times[round(seq(1, length(times), length.out = n_times_shap))]
  }

  fit_list <- readRDS(fit_path)
  shap_list <- vector("list", length(fit_list))

  ids_dir <- file.path(store_dir, "cifshap_ids")
  dir.create(ids_dir, recursive = TRUE, showWarnings = FALSE)

  if (!is.null(ids_from_model)) {
    ids_source_dir <- file.path(
      out_dir,
      ids_from_model,
      paste0("outer_", fold),
      "cifshap_ids"
    )
  } else {
    ids_source_dir <- NULL
  }

  for (mii in seq_along(fit_list)) {
    tr_k <- outer_data[[mii]]$train
    te_k <- outer_data[[mii]]$test

    dm <- remake_X(tr_k, te_k, feature_cols)
    x_tr_full <- dm$x_train
    x_tst     <- dm$x_new

    tr_ids <- rownames(tr_k)
    te_ids <- rownames(te_k)

    bg_id_path <- if (!is.null(ids_source_dir)) {
      file.path(
        ids_source_dir,
        sprintf("background_ids_fold_%s_imp_%s_cause_%s.csv", fold, mii, cause)
      )
    } else {
      NULL
    }

    ex_id_path <- if (!is.null(ids_source_dir)) {
      file.path(
        ids_source_dir,
        sprintf("explain_ids_fold_%s_imp_%s_cause_%s.csv", fold, mii, cause)
      )
    } else {
      NULL
    }

    if (!is.null(ids_source_dir) && file.exists(bg_id_path) && file.exists(ex_id_path)) {

      bg_id_exp <- read.csv(bg_id_path, stringsAsFactors = FALSE)$row_id
      te_id_exp <- read.csv(ex_id_path, stringsAsFactors = FALSE)$row_id

      bg_id_exp <- as.character(bg_id_exp)
      te_id_exp <- as.character(te_id_exp)

      tr_ids_chr <- as.character(tr_ids)
      te_ids_chr <- as.character(te_ids)

      idx_bg <- match(bg_id_exp, tr_ids_chr)
      idx_exp <- match(te_id_exp, te_ids_chr)

      if (any(is.na(idx_bg))) {
        stop("Some background IDs from ", ids_from_model, " were not found in training data.")
      }

      if (any(is.na(idx_exp))) {
        stop("Some explained IDs from ", ids_from_model, " were not found in test data.")
      }

      x_bg <- x_tr_full[idx_bg, , drop = FALSE]
      x_exp <- x_tst[idx_exp, , drop = FALSE]

    } else {

      x_bg <- x_tr_full
      bg_id_exp <- tr_ids

      #create background dataset
      if (nrow(x_bg) > bg_size) {
        set.seed(seed + 10000L + fold * 100L + cause * 10L + mii)
        event <- tr_k$event

        # mantaining the event distrib
        idx_bg <- unlist(lapply(split(seq_along(event), event), function(idx) {
          n_take <- round(length(idx) / length(event) * bg_size)
          sample(idx, min(n_take, length(idx)))
        }))

        idx_bg <- sample(idx_bg)

        x_bg <- x_bg[idx_bg, , drop = FALSE]
        bg_id_exp <- tr_ids[idx_bg]

        #prop.table(table(tr_k$event))
        #prop.table(table(tr_k$event[idx_bg]))
      }

      set.seed(seed + 20000L + fold * 100L + cause * 10L + mii)
      event_te <- te_k$event

      idx_exp <- unlist(lapply(split(seq_along(event_te), event_te), function(idx) {
        n_take <- round(length(idx) / length(event_te) * n_explain)
        sample(idx, min(n_take, length(idx)))
      }))

      idx_exp <- sample(idx_exp)
      x_exp <- x_tst[idx_exp, , drop = FALSE]
      te_id_exp <- te_ids[idx_exp]

      #prop.table(table(te_k$event))
      #prop.table(table(te_k$event[idx_exp]))
    }

    cat(
      "Model =", model_key,
      "| fold =", fold,
      "| imp =", mii,
      "| background =", nrow(x_bg),
      "| explained =", nrow(x_exp),
      "| times =", length(times),
      "| nsamples =", nsamples,
      "\n"
    )

    if (save_ids && is.null(ids_from_model)) {
      write.csv(
        data.frame(row_id = bg_id_exp),
        file = file.path(
          ids_dir,
          sprintf("background_ids_fold_%s_imp_%s_cause_%s.csv", fold, mii, cause)
        ),
        row.names = FALSE
      )

      write.csv(
        data.frame(row_id = te_id_exp),
        file = file.path(
          ids_dir,
          sprintf("explain_ids_fold_%s_imp_%s_cause_%s.csv", fold, mii, cause)
        ),
        row.names = FALSE
      )
    }

    shap_list[[mii]] <- mdl$extract_cifshap_t(
      fit_obj = fit_list[[mii]],
      x_background = x_bg,
      x_explain = x_exp,
      times = times,
      cause_of_interest = cause,
      nsamples = nsamples,
      seed = seed + 30000L + fold * 100L + cause * 10L + mii,
      ...
    )

    shap_list[[mii]]$row_ids <- te_id_exp
    shap_list[[mii]]$background_ids <- bg_id_exp
    shap_list[[mii]]$imputation <- mii
  }

  saveRDS(
    shap_list,
    file = file.path(store_dir, sprintf("best_shap_cause_%s.rds", cause)),
    compress = "xz"
  )

  invisible(shap_list)
}

extract_perm_ibs <- function(
    mdl,
    fit_obj,
    x_te,
    t_te,
    e_te,
    times,
    causes,
    cause_of_interest,
    n_repeats = 5L,
    seed = 1L, ...
) {
  x_te <- as.data.frame(x_te)
  t_te <- as.numeric(t_te)
  e_te <- as.integer(as.character(e_te))
  times <- as.numeric(times)
  causes <- as.integer(causes)
  
  n <- nrow(x_te)
  p <- ncol(x_te)
  
  ci <- match(as.integer(cause_of_interest), causes)
  if (is.na(ci)) stop("cause_of_interest not found in causes")

  cif0 <- mdl$predict_cif(fit_obj = fit_obj, x_new = x_te, times = times)
  # just for the cause of interest
  cif0_k <- cif0[, ci, , drop = FALSE][, 1, , drop = TRUE]

  ibs0 <- ibs_permutation_r(
    cif_mat = cif0_k,
    e_va = e_te,
    t_va = t_te,
    times = times,
    cause = cause_of_interest
  )
  
  set.seed(seed)
  imprt <- numeric(p)
  
  for (j in seq_len(p)) {
    ibs_rep <- numeric(n_repeats)
    
    for (r in seq_len(n_repeats)) {
      x_p <- x_te
      perm <- sample.int(n, n, replace = FALSE)
      x_p[[j]] <- x_p[[j]][perm]
      
      cifp <- mdl$predict_cif(fit_obj, x_p, times)
      cifp_k <- cifp[, ci, , drop = FALSE]
      dim(cifp_k) <- c(n, length(times))
      
      ibs_rep[r] <- ibs_permutation_r(
        cif_mat = cifp_k,
        e_va = e_te,
        t_va = t_te,
        times = times,
        cause = cause_of_interest
      )
    }
    
    imprt[j] <- mean(ibs_rep) - ibs0
  }
  
  data.frame(
    cause = as.integer(cause_of_interest),
    col = colnames(x_te),
    imprt = imprt,
    ibs0 = ibs0,
    stringsAsFactors = FALSE
  )
}

# registered model calls
extract_cifshap_t_kernel <- function(mdl, fit_obj,
                                     x_background, x_explain, times,
                                     cause_of_interest,
                                     nsamples = 100, seed = 1, ...) {
  set.seed(seed)

  x_background <- as.data.frame(x_background)
  x_explain <- as.data.frame(x_explain)
  times <- as.numeric(times)

  p <- ncol(x_explain)
  n_explain <- nrow(x_explain)
  Tm <- length(times)

  feature_cols <- colnames(x_explain)
  if (is.null(feature_cols)) feature_cols <- paste0("V", seq_len(p))

  cause_idx <- match(as.integer(cause_of_interest), fit_obj$causes)
  if (is.na(cause_idx)) {
    stop("cause_of_interest not found in fit_obj$causes")
  }

  shap_values <- array(NA_real_, dim = c(n_explain, p, Tm))
  dimnames(shap_values) <- list(NULL, feature_cols, as.character(times))
  expected_values <- rep(NA_real_, Tm)

  for (tt in seq_along(times)) {
    t0 <- times[tt]

    pred_fun <- function(object, newdata, ...) {
      pred <- mdl$predict_cif(fit_obj, newdata, times = t0)
      as.numeric(pred[, cause_idx, 1])
    }

    ks <- kernelshap::kernelshap(
      object = NULL,
      X = x_explain,
      bg_X = x_background,
      pred_fun = pred_fun,
      nsamples = nsamples,
      ...
    )

    shap_values[, , tt] <- as.matrix(ks$S)
    expected_values[tt] <- as.numeric(ks$baseline)
  }

  mean_abs <- apply(abs(shap_values), c(2, 3), mean, na.rm = TRUE)

  integrated <- apply(mean_abs, 1, function(z) {
    sum(diff(times) * (head(z, -1) + tail(z, -1)) / 2)
  })

  list(
    shap_values = shap_values,
    expected_values = expected_values,
    times = times,
    cause_of_interest = cause_of_interest,
    feature_names = feature_cols,
    integrated_importance = integrated
  )
}

# extract_cifshap_t_kernel <- function(mdl, fit_obj,
#                                      x_background, x_explain, times,
#                                      cause_of_interest,
#                                      nsamples = 100, seed = 1,
#                                      n_cores = 2, ...) {
#   set.seed(seed)
#   
#   x_background <- as.data.frame(x_background)
#   x_explain <- as.data.frame(x_explain)
#   times <- as.numeric(times)
#   
#   p <- ncol(x_explain)
#   n_explain <- nrow(x_explain)
#   Tm <- length(times)
#   
#   feature_cols <- colnames(x_explain)
#   if (is.null(feature_cols)) feature_cols <- paste0("V", seq_len(p))
#   
#   cause_idx <- match(as.integer(cause_of_interest), fit_obj$causes)
#   if (is.na(cause_idx)) {
#     stop("cause_of_interest not found in fit_obj$causes")
#   }
#   
#   shap_values <- array(
#     NA_real_,
#     dim = c(n_explain, p, Tm),
#     dimnames = list(NULL, feature_cols, as.character(times))
#   )
#   
#   expected_values <- rep(NA_real_, Tm)
#   
#   run_one_time <- function(tt) {
#     t0 <- times[tt]
#     
#     cat(
#       "[", format(Sys.time(), "%H:%M:%S"), "] ",
#       "starting time ", tt, "/", Tm,
#       " | t = ", round(t0, 4), "\n",
#       sep = ""
#     )
#     
#     pred_fun <- function(object, newdata, ...) {
#       pred <- mdl$predict_cif(fit_obj, newdata, times = t0)
#       as.numeric(pred[, cause_idx, 1])
#     }
#     
#     ks <- kernelshap::kernelshap(
#       object = NULL,
#       X = x_explain,
#       bg_X = x_background,
#       pred_fun = pred_fun,
#       nsamples = nsamples,
#       ...
#     )
#     
#     cat(
#       "[", format(Sys.time(), "%H:%M:%S"), "] ",
#       "finished time ", tt, "/", Tm,
#       " | t = ", round(t0, 4), "\n",
#       sep = ""
#     )
#     
#     list(
#       S = as.matrix(ks$S),
#       baseline = as.numeric(ks$baseline)
#     )
#   }
#   
#   if (n_cores > 1 && .Platform$OS.type == "unix") {
#     if (!requireNamespace("pbmcapply", quietly = TRUE)) {
#       stop("Install pbmcapply first: install.packages('pbmcapply')")
#     }
#     
#     res_list <- pbmcapply::pbmclapply(
#       seq_along(times),
#       run_one_time,
#       mc.cores = n_cores
#     )
#   } else {
#     if (!requireNamespace("pbapply", quietly = TRUE)) {
#       stop("Install pbapply first: install.packages('pbapply')")
#     }
#     
#     res_list <- pbapply::pblapply(
#       seq_along(times),
#       run_one_time
#     )
#   }
#   
#   for (tt in seq_along(times)) {
#     shap_values[, , tt] <- res_list[[tt]]$S
#     expected_values[tt] <- res_list[[tt]]$baseline
#   }
#   
#   mean_abs <- apply(abs(shap_values), c(2, 3), mean, na.rm = TRUE)
#   
#   integrated <- apply(mean_abs, 1, function(z) {
#     sum(diff(times) * (head(z, -1) + tail(z, -1)) / 2)
#   })
#   
#   list(
#     shap_values = shap_values,
#     expected_values = expected_values,
#     times = times,
#     cause_of_interest = cause_of_interest,
#     feature_names = feature_cols,
#     integrated_importance = integrated
#   )
# }
