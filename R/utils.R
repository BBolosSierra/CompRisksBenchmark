library(jsonlite)
library(dplyr)

# function that unifies datasets 
prepare_data <- function(df, time_col, event_col) {

  nm <- names(df)
  nm[nm == time_col]  <- "time"
  nm[nm == event_col] <- "event"
  names(df) <- nm
  
  df$event <- as.numeric(df$event)
  # we can add this minimum value if minimum time is 0, 
  # that is to avoid some metrics not working due to 
  # requirement of min time being > 0. 
  min_time <- suppressWarnings(min(df$time, na.rm = TRUE))
  if (is.finite(min_time) && min_time == 0) {
    df$time <- df$time + 0.01
  }
  
  # Sort by time maybe not necessary 
  df[order(df$time), , drop = FALSE]
}

infer_data_types <- function(df, feature_cols,
                               core_cols = c("time","event","row_id")) {
  types <- setNames(vector("list", length(core_cols) + length(feature_cols)),
                    c(core_cols, feature_cols))
  
  types[["time"]]   <- "numeric"
  types[["event"]]  <- "integer"
  types[["row_id"]] <- "character"
  
  for (cn in feature_cols) {
    if (!cn %in% names(df)) next
    x <- df[[cn]]
    
    if (is.logical(x)) {
      types[[cn]] <- "logical"
    } else if (is.factor(x)) {
      types[[cn]] <- "factor"
    } else if (is.character(x)) {
      types[[cn]] <- "character"
    } else if (is.integer(x)) {
      types[[cn]] <- "integer"
    } else if (is.numeric(x)) {
      types[[cn]] <- "numeric"
    } else {
      types[[cn]] <- "character"
    }
  }
  
  list(
    version = 1L,
    core_cols = core_cols,
    feature_cols = feature_cols,
    types = as.list(types)
  )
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
    #as character always to aavoid collisions
    df$row_id <- as.character(df[[id_col]])
    df[[id_col]] <- NULL
    
  } else {
    df$row_id <- as.character(seq_len(nrow(df)))
  }
  
  # get the features cols
  core_cols <- c("time", "event", "row_id") 
  feature_cols <- setdiff(names(df), core_cols)

  # store data types...
  schema <- infer_data_types(df, feature_cols = feature_cols, core_cols = core_cols)
  jsonlite::write_json(schema, file.path(out_dir, "data_types.json"), auto_unbox = TRUE, pretty = TRUE)

  # creating a list of results for python to see
  for_python <- list(
    version = 1,
    outer_folds = outer_folds,
    inner_folds = inner_folds,
    features = feature_cols, 
    time_col = "time",
    event_col = "event",
    row_id = "row_id"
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
  
create_nested_splits_with_calibration <- function(df,
                                 time_col,
                                 event_col,
                                 id_col = NULL,
                                 out_dir = NULL,
                                 outer_folds = 5,
                                 inner_folds = 3,
                                 seed = 123,
                                 times) {
  
  if (outer_folds < 3) stop("outer_folds must be >= 3 to have train + calibration + test.")
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  
  df <- prepare_data(df = df, time_col = time_col, event_col = event_col)
  
  if (!is.null(id_col)) {
    df$row_id <- as.character(df[[id_col]])
    df[[id_col]] <- NULL
  } else {
    df$row_id <- as.character(seq_len(nrow(df)))
  }
  
  core_cols <- c("time", "event", "row_id")
  feature_cols <- setdiff(names(df), core_cols)
  
  schema <- infer_data_types(df, feature_cols = feature_cols, core_cols = core_cols)
  jsonlite::write_json(schema, file.path(out_dir, "data_types.json"),
                       auto_unbox = TRUE, pretty = TRUE)
  
  for_python <- list(
    version = 2,
    outer_folds = outer_folds,
    inner_folds = inner_folds,
    features = feature_cols,
    time_col = "time",
    event_col = "event",
    row_id = "row_id",
    has_calibration = TRUE,
    calibration_same_size_as_test = TRUE
  )
  jsonlite::write_json(for_python, file.path(out_dir, "manifest.json"),
                       auto_unbox = TRUE, pretty = TRUE)
  jsonlite::write_json(times, file.path(out_dir, "times.json"), auto_unbox = TRUE)
  
  stratified_sample <- function(dat, strata_col, n, seed) {
    set.seed(seed)
    strata <- dat[[strata_col]]
    tab <- table(strata)
    props <- as.numeric(tab) / sum(tab)
    
    n_per <- floor(n * props)
    names(n_per) <- names(tab)
    
    frac <- (n * props) - floor(n * props)
    rem <- n - sum(n_per)
    if (rem > 0) {
      ord <- order(frac, decreasing = TRUE)
      for (i in seq_len(rem)) {
        n_per[ord[i]] <- n_per[ord[i]] + 1
      }
    }
    
    cap <- as.integer(tab)
    names(cap) <- names(tab)
    
    n_per <- pmin(n_per, cap)
    missing <- n - sum(n_per)
    if (missing > 0) {
      while (missing > 0) {
        avail <- which(n_per < cap)
        if (length(avail) == 0) break
        for (i in avail) {
          if (missing == 0) break
          n_per[i] <- n_per[i] + 1
          missing <- missing - 1
        }
      }
    }
    
    idx <- unlist(lapply(names(tab), function(s) {
      rows <- which(strata == s)
      if (n_per[[s]] <= 0) return(integer(0))
      sample(rows, size = n_per[[s]], replace = FALSE)
    }), use.names = FALSE)
    
    dat[idx, , drop = FALSE]
  }
  
  set.seed(seed)
  outer <- rsample::vfold_cv(df, v = outer_folds, strata = "event")
  
  for (v in seq_len(outer_folds)) {
    split_v <- outer$splits[[v]]
    outer_train_full <- rsample::analysis(split_v)
    test <- rsample::assessment(split_v)
    
    n_cal <- nrow(test)
    calib <- stratified_sample(outer_train_full, strata_col = "event",
                               n = n_cal, seed = seed + 1000 + v)
    
    train <- outer_train_full[!(outer_train_full$row_id %in% calib$row_id), , drop = FALSE]
    
    out_v_dir <- file.path(out_dir, sprintf("outer_%d", v))
    if (!dir.exists(out_v_dir)) dir.create(out_v_dir, recursive = TRUE, showWarnings = FALSE)
    
    # write parquet
    arrow::write_parquet(train %>% dplyr::select(time, event, dplyr::all_of(feature_cols), row_id),
                         file.path(out_v_dir, "train.parquet"))
    arrow::write_parquet(calib %>% dplyr::select(time, event, dplyr::all_of(feature_cols), row_id),
                         file.path(out_v_dir, "calibration.parquet"))
    arrow::write_parquet(test %>% dplyr::select(time, event, dplyr::all_of(feature_cols), row_id),
                         file.path(out_v_dir, "test.parquet"))
    
    set.seed(seed + v)
    inner <- rsample::vfold_cv(train, v = inner_folds, strata = "event")
    
    inner_dir <- file.path(out_v_dir, "inner")
    if (!dir.exists(inner_dir)) dir.create(inner_dir, showWarnings = FALSE)
    
    for (j in seq_len(inner_folds)) {
      split_j <- inner$splits[[j]]
      train_in <- rsample::analysis(split_j)
      val_in <- rsample::assessment(split_j)
      
      fold_j_dir <- file.path(inner_dir, sprintf("fold_%d", j))
      if (!dir.exists(fold_j_dir)) dir.create(fold_j_dir, showWarnings = FALSE)
      
      idx_payload <- list(
        train_row_id = train_in[["row_id"]],
        val_row_id   = val_in[["row_id"]]
      )
      jsonlite::write_json(idx_payload, file.path(fold_j_dir, "indices.json"),
                           auto_unbox = TRUE)
    }
  }
  
  invisible(TRUE)
}

apply_data_types <- function(df, schema) {
  out <- df
  types <- schema$types
  
  if ("time" %in% names(out))   out$time  <- as.numeric(out$time)
  if ("event" %in% names(out))  out$event <- as.integer(out$event)
  if ("row_id" %in% names(out)) out$row_id <- as.character(out$row_id)
  
  for (cn in names(types)) {
    if (!cn %in% names(out)) next
    if (cn %in% c("time","event","row_id")) next
    
    typ <- types[[cn]]
    if (typ == "numeric")      out[[cn]] <- as.numeric(out[[cn]])
    else if (typ == "integer") out[[cn]] <- as.integer(out[[cn]])
    else if (typ == "logical") out[[cn]] <- as.logical(out[[cn]])
    else if (typ == "factor")  out[[cn]] <- as.factor(out[[cn]]) 
    else                       out[[cn]] <- as.character(out[[cn]])
  }
  out
}

## detect missing values in the given fold data
split_detect_NA <- function(train, test, cols) {
  anyNA(train[, cols, drop = FALSE]) || anyNA(test[, cols, drop = FALSE])
}

build_imputation_cache <- function(out_dir = "../BenchResults",
                                   impute_method = c("mice", "median_mode"),
                                   seed = 123,
                                   m = 1,
                                   maxit = 20,
                                   drop_cols_after_impute = NULL,
                                   overwrite = FALSE,
                                   verbose = TRUE) {
  impute_method <- match.arg(impute_method)
  
  manifest_path <- file.path(out_dir, "manifest.json")
  schema_path   <- file.path(out_dir, "data_types.json")
  times_path    <- file.path(out_dir, "times.json")
  
  man    <- jsonlite::fromJSON(manifest_path, simplifyVector = TRUE)
  schema <- jsonlite::fromJSON(schema_path,   simplifyVector = TRUE)
  
  outer_folds  <- as.integer(man$outer_folds)
  feature_cols <- setdiff(man$features, "row_id")
  
  cache_dir <- file.path(dirname(out_dir), paste0(basename(out_dir), "_imputed_", impute_method))
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  
  # copy bench metadata unchanged (so the cache dir is usable as an out_dir)
  file.copy(manifest_path, file.path(cache_dir, "manifest.json"), overwrite = TRUE)
  if (file.exists(schema_path)) file.copy(schema_path, file.path(cache_dir, "data_types.json"), overwrite = TRUE)
  if (file.exists(times_path))  file.copy(times_path,  file.path(cache_dir, "times.json"),      overwrite = TRUE)
  
  add_row_id <- function(df) data.frame(row_id = rownames(df), df, check.names = FALSE)
  
  write_if_needed <- function(df, path) {
    if (!overwrite && file.exists(path)) return(invisible(FALSE))
    arrow::write_parquet(df, path, compression = "zstd")
    invisible(TRUE)
  }
  
  write_imp_pair <- function(imp, out_dir_split, test_prefix = "test") {
    dir.create(out_dir_split, recursive = TRUE, showWarnings = FALSE)
    for (k in seq_len(imp$m)) {
      tr_k <- add_row_id(imp$imputations[[k]]$train)
      te_k <- add_row_id(imp$imputations[[k]]$test)
      
      write_if_needed(tr_k, file.path(out_dir_split, sprintf("train_imp_%d.parquet", k)))
      write_if_needed(te_k, file.path(out_dir_split, sprintf("%s_imp_%d.parquet", test_prefix, k)))
    }
  }
  
  for (v in seq_len(outer_folds)) {
    fold_dir <- file.path(out_dir, sprintf("outer_%d", v))
    tr_path  <- file.path(fold_dir, "train.parquet")
    te_path  <- file.path(fold_dir, "test.parquet")
    
    train <- apply_data_types(as.data.frame(arrow::read_parquet(tr_path)), schema = schema)
    test  <- apply_data_types(as.data.frame(arrow::read_parquet(te_path)), schema = schema)
    
    rownames(train) <- as.character(train$row_id); train$row_id <- NULL
    rownames(test)  <- as.character(test$row_id);  test$row_id  <- NULL
    
    out_fold_cache <- file.path(cache_dir, sprintf("outer_%d", v))
    
    if (verbose) cat("[impute->parquet]", impute_method, "outer", v, "\n")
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
    write_imp_pair(imp_outer, out_fold_cache, test_prefix = "test")
    
    inner_dir <- file.path(fold_dir, "inner")
    if (!dir.exists(inner_dir)) next
    
    inner_dirs <- list.dirs(inner_dir, recursive = FALSE, full.names = TRUE)
    inner_dirs <- inner_dirs[grepl("fold_[0-9]+$", basename(inner_dirs))]
    
    for (j in seq_along(inner_dirs)) {
      idx_path <- file.path(inner_dirs[j], "indices.json")
      idx <- jsonlite::fromJSON(idx_path, simplifyVector = TRUE)
      
      tr_ids <- as.character(idx$train_row_id)
      va_ids <- as.character(idx$val_row_id)
      
      train_in <- train[tr_ids, , drop = FALSE]
      val_in   <- train[va_ids, , drop = FALSE]
      
      in_cache_dir <- file.path(out_fold_cache, "inner", basename(inner_dirs[j]))
      dir.create(in_cache_dir, recursive = TRUE, showWarnings = FALSE)
      file.copy(idx_path, file.path(in_cache_dir, "indices.json"), overwrite = TRUE)
      
      if (verbose) cat("[impute->parquet]", impute_method, "outer", v, "inner", j, "\n")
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
      write_imp_pair(imp_inner, in_cache_dir, test_prefix = "val")
    }
  }
  
  invisible(cache_dir)
}

mode_value <- function(x) {
  x <- x[!is.na(x)]
  if (!length(x)) return(NA)
  tab <- table(x)
  names(tab)[which.max(tab)]
}

impute_median_mode_single <- function(train, test, feature_cols, 
                                      drop_cols_after_impute) {
  
  tr <- train
  ts <- test
  cat("Imputation median/mode \n")
  for (feat in feature_cols) {
    f <- tr[[feat]]
    # numeric/integer. We compute the median from train, and apply to train and test
    if (is.numeric(f) || is.integer(f)) {
      med <- stats::median(f, na.rm = TRUE)
      # if all NAs then fallback, we can use a different partition seed for the data
      if (is.na(med)) med <- NA
      
      tr[[feat]][is.na(tr[[feat]])] <- med
      ts[[feat]][is.na(ts[[feat]])] <- med
      next
    }
    # logical then the training mode
    if (is.factor(f) || is.logical(f)) {
      fill <- mode_value(f)
      if (is.na(fill)) fill <- NA
      
      tr[[feat]][is.na(tr[[feat]])] <- fill
      ts[[feat]][is.na(ts[[feat]])] <- fill
      next
    }
    
  }
  # drop columns after impute:
  if (!is.null(drop_cols_after_impute)) {
    cat("Dropping columns after imputation: ", drop_cols_after_impute, "\n")
    tr <- tr[, !(names(tr) %in% drop_cols_after_impute)]
    ts <- ts[, !(names(ts) %in% drop_cols_after_impute)]
  }

  # store
  list(train = tr, test = ts)
}


stop_if_any_na <- function(x, name = deparse(substitute(x))) {
  if (anyNA(x)) {
    na_cells <- sum(is.na(x))
    na_rows  <- sum(rowSums(is.na(x)) > 0)
    na_cols  <- sum(colSums(is.na(x)) > 0)
    
    top_cols <- sort(colSums(is.na(x)), decreasing = TRUE)
    top_cols <- top_cols[top_cols > 0]
    
    stop(
      sprintf(
        "%s contains NA after imputation: %d NA cells across %d rows and %d cols. Top NA cols: %s",
        name, na_cells, na_rows, na_cols,
        paste(sprintf("%s=%d", names(top_cols), as.integer(top_cols)), collapse = ", ")
      ),
      call. = FALSE
    )
  }
  invisible(TRUE)
}

impute_mice <- function(train, test, feature_cols, m, maxit, seed, 
                                      drop_cols_after_impute) {
  
  train_x <- train[, feature_cols, drop = FALSE]
  test_x  <- test[,  feature_cols, drop = FALSE]
  
  meth <- make.method(train_x)
  predM <- make.predictorMatrix(train_x)
  
  imp_train <- mice::mice(
    train_x,
    m = m,
    method = meth,
    predictorMatrix = predM,
    maxit = maxit,
    seed = seed,
    printFlag = FALSE, 
    ridge = 1e-06
  )
  imp_test <- mice.mids(imp_train, newdata = test_x, 
                        printFlag = FALSE)
  # return all complete for test and train
  train_x_imp <- complete(imp_train, action = "all") 
  test_x_imp  <- complete(imp_test,  action = "all") 
  #browser()
  ## add time and event back
  keep_cols <- setdiff(names(train), feature_cols)
  
  # drop useless columns after imputation
  imputations <- vector("list", m)
  for (k in seq_len(m)) {
    tr_k <- cbind(train[, keep_cols, drop = FALSE], train_x_imp[[k]])
    te_k <- cbind(test[,  keep_cols, drop = FALSE], test_x_imp[[k]])
    
    
    if (!is.null(drop_cols_after_impute)) {
      cat("Dropping columns after imputation: ", drop_cols_after_impute, "\n")
      tr_k <- tr_k[, !(names(tr_k) %in% drop_cols_after_impute), drop = FALSE]
      te_k <- te_k[, !(names(te_k) %in% drop_cols_after_impute), drop = FALSE]
    }
    stop_if_any_na(tr_k, sprintf("MICE error, possibly high collinearity between covariates. imputed train (k=%d)", k))
    stop_if_any_na(te_k, sprintf("MICE error, possibly high collinearity between covariates. imputed test  (k=%d)", k))
    
    imputations[[k]] <- list(train = tr_k, test = te_k)
  }
  
  list(m = m, imputations = imputations)

}

impute_split <- function(train, test, feature_cols,
                         method = c("none", "median_mode", "mice"),
                         m = 1,
                         maxit = 100, # for mice
                         seed = 1, 
                         drop_cols_after_impute = NULL) {
  
  method <- match.arg(method)
  
  if(method == "mice") {
    cat("Deafult number of datasets m: ", m , ", and iterations: ", maxit, " seed: ",
        seed, "\n")
  }
  
  if (!split_detect_NA(train, test, feature_cols) || method == "none") {
    return(list(m = 1, imputations = list(list(train = train, test = test))))
  }
  
  if (method == "median_mode") {
    imp <- impute_median_mode_single(train = train, test = test, 
                                     feature_cols = feature_cols, 
                                     drop_cols_after_impute = drop_cols_after_impute)
    return(list(m = 1, imputations = list(list(train = imp$train, test = imp$test))))
  }
  if (method == "mice") {
    cat("Imputation with MICE \n")
    imp <-  impute_mice(train = train, test = test, m, maxit, seed,
                                     feature_cols = feature_cols, 
                                     drop_cols_after_impute = drop_cols_after_impute)
    return(imp)
  }
  
  stop("Unsupported method: ", method)
}

## compute the average of cifs across imputations
## i think this is correct, but need to double check
pool_cifs_mean <- function(cif_list) {
  m <- length(cif_list)
  pooled <- cif_list[[1]]
  if (m > 1) {
    for (i in 2:m) pooled <- pooled + cif_list[[i]]
  }
  pooled / m
}

# as model.matrix would do, expanding factors, and building a numeric matrix
remake_X <- function(train_df, new_df, feature_cols) {
  #browser()
  tr <- train_df[, feature_cols, drop = FALSE]
  nw <- new_df[,  feature_cols, drop = FALSE]
  
  fcols <- names(tr)[vapply(tr, is.factor, logical(1))]
  for (cn in fcols) nw[[cn]] <- factor(nw[[cn]], levels = levels(tr[[cn]]))
  
  # numeric design matrices and droppping the intercept
  tt <- stats::terms(~ ., data = tr)
  mf_tr <- stats::model.frame(tt, data = tr, na.action = stats::na.pass)
  X_tr <- stats::model.matrix(tt, data = mf_tr)[, -1, drop = FALSE]

  tt <- stats::terms(~ ., data = nw)
  mf_nw <- stats::model.frame(tt, data = nw, na.action = stats::na.pass)
  X_nw <- stats::model.matrix(tt, data = mf_nw)[, -1, drop = FALSE]
  
  # changing thinfs like "/" or space by "."
  colnames(X_tr) <- make.names(colnames(X_tr), unique = TRUE)
  colnames(X_nw) <- make.names(colnames(X_nw), unique = TRUE)
  
  # we need that train and test/val have the same columns
  miss <- setdiff(colnames(X_tr), colnames(X_nw))
  if (length(miss)) {
    X_nw <- cbind(X_nw, matrix(0, nrow(X_nw), length(miss),
                               dimnames = list(NULL, miss)))
  }
  X_nw <- X_nw[, colnames(X_tr), drop = FALSE]

  # keep vars that have variability
  # it happens that a column has all the same value in some splits
  # then we need to remove, otherwise models fail
  # singularity problem
  #keep_var <- apply(X_tr, 2, function(z) stats::sd(z) > 0, na.rm = TRUE)
  keep_var <- apply(X_tr, 2, function(z) stats::sd(z, na.rm = TRUE) > 0)
  # if is na bc we are running RSF that handle missing values
  #keep_var[is.na(keep_var)] <- FALSE
  if (any(!keep_var)) {
    X_tr <- X_tr[, keep_var, drop = FALSE]
    X_nw <- X_nw[, keep_var, drop = FALSE]
  }
  #browser()
  # enforce full column rank (kills remaining singularities)
  if (ncol(X_tr) > 0 && !anyNA(X_tr)) {
    q <- qr(X_tr)
    piv <- q$pivot[seq_len(q$rank)]
    X_tr <- X_tr[, piv, drop = FALSE]
    X_nw <- X_nw[, colnames(X_tr), drop = FALSE]
  }
  
  storage.mode(X_tr) <- "double"
  storage.mode(X_nw) <- "double"
  
  list(x_train = X_tr, x_new = X_nw)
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


plot_importance <- function(out_root,
                            dataset,
                            model = "FGRP",
                            outer_folds = 5,
                            cause = 1,
                            top = 30,
                            pool_imputations = c("mean", "median"),
                            pool_folds = c("mean", "median"),
                            save_path = NULL) {
  
  pool_imputations <- match.arg(pool_imputations)
  pool_folds       <- match.arg(pool_folds)
  
  pool_fun1 <- if (pool_imputations == "mean") mean else median
  pool_fun2 <- if (pool_folds == "mean") mean else median
  
  base <- file.path(out_root, dataset, model)
  
  # fold-level importance: pool imputations within each outer fold
  fold_vals <- lapply(seq_len(outer_folds), function(v) {
    fp <- file.path(base, sprintf("outer_%d", v), sprintf("best_coef_cause_%d.csv", cause))
    if (!file.exists(fp)) stop("Missing: ", fp)
    
    df <- readr::read_csv(fp, show_col_types = FALSE)
    
    req <- c("imputation", "cause", "col", "imprt")
    miss <- setdiff(req, names(df))
    if (length(miss)) stop("Missing columns in ", fp, ": ", paste(miss, collapse = ", "))
    
    df %>%
      mutate(
        cause = as.integer(cause),
        col   = as.character(col),
        imprt   = as.numeric(imprt)
      ) %>%
      filter(cause == as.integer(cause)) %>%
      group_by(col) %>%
      summarise(imp_fold = pool_fun1(imprt, na.rm = TRUE), .groups = "drop") %>%
      mutate(fold = v)
  }) %>% bind_rows()
 
  # fill features missing in some folds with 0
  fold_vals <- fold_vals %>%
    tidyr::complete(col, fold = seq_len(outer_folds), fill = list(imp_fold = 0))
  #  summary across folds
  summ <- fold_vals %>%
    group_by(col) %>%
    summarise(
      center = pool_fun2(imp_fold, na.rm = TRUE),
      sd     = stats::sd(imp_fold),
      .groups = "drop"
    ) %>%
    mutate(abs_center = abs(center)) %>%
    arrange(desc(abs_center)) %>%
    dplyr::slice_head(n = top)
  
  p <- ggplot(summ, aes(x = reorder(col, abs_center), y = center)) +
    geom_col() +
    geom_errorbar(aes(ymin = center - sd, ymax = center + sd), width = 0.25) +
    coord_flip() +
    theme_bw() +
    labs(
      x = NULL,
      y = paste0("pooled importance (", pool_folds, " across folds) \u00B1 SD"),
      title = paste0(model, " cause ", cause,
                     " | within-fold pooling over imputations: ", pool_imputations)
    )
  
  if (!is.null(save_path)) {
    ggsave(save_path, p, width = 10, height = max(4, 0.25 * nrow(summ)), dpi = 200)
  }
  
  print(p)
  invisible(list(summary = summ, fold_values = fold_vals, plot = p))
}



summarize_out_of_sample <- function(results, num_causes, times) {
  tab <- list()

  for (i in seq_along(results)) {
    r <- results[[i]]
    model <- names(results)[[i]]
    outer_folds <- length(r)
    
    for (v in seq_len(outer_folds)) {
      res_fold <- r[[v]]
      causes <- num_causes

      for (cause in seq_len(causes)) {
        bs <- res_fold$cause_bs[[cause]]
        ibs <- res_fold$cause_ibs[[cause]]
        auc <- res_fold$cause_auc[[cause]]
        cidx_pec <- res_fold$cause_cindex_pec[[cause]]
        cidx_survM <- res_fold$cause_cindex_survM[[cause]]
        calib_meas <- res_fold$cause_calib_measures[[cause]]
        
        if (!is.null(res_fold$cause_bs[[cause]]))  bs <- res_fold$cause_bs[[cause]] else bs <- array(NA_real_, length(times))
        if (!is.null(res_fold$cause_ibs[[cause]]))  ibs <- res_fold$cause_ibs[[cause]] else ibs <- array(NA_real_, length(times))
        if (!is.null(res_fold$cause_auc[[cause]]))  auc <- res_fold$cause_auc[[cause]] else auc <- array(NA_real_, length(times))
        if (!is.null(res_fold$cause_cindex_pec[[cause]]))  cidx_pec <- res_fold$cause_cindex_pec[[cause]] else cidx_pec <- array(NA_real_, length(times))
        if (!is.null(res_fold$cause_cindex_survM[[cause]]))  cidx_survM <- res_fold$cause_cindex_survM[[cause]] else cidx_survM <- list(cidx_by_time = rep(NA_real_, length(times)),
                                                                                                                                        eval_time    = rep(NA_real_, length(times)))
        if (!is.null(res_fold$cause_calib_measures[[cause]]))  calib_meas <- res_fold$cause_calib_measures[[cause]] else calib_meas <- list(ICI = NA_real_,
                                                                                                                                            E50 = NA_real_,
                                                                                                                                            E90  = NA_real_,
                                                                                                                                            Emax = NA_real_,
                                                                                                                                            RSB = NA_real_)
        tab[[length(tab) + 1]] <- data.frame(
            model = model,
            fold = v,
            cause = cause,
            # riskregression
            bs = bs,
            ibs = ibs,
            auc = auc,
            # pec
            cidx_pec = cidx_pec,
            # survmetrics
            cidx_survM = cidx_survM[[1]], ## survmetrics Cindex
            survM_eval = cidx_survM[[2]], ## survmetrics internally computed tau
            # numerical calibration
            ICI = calib_meas[["ICI"]],
            E50 = calib_meas[["E50"]],
            E90 = calib_meas[["E90"]],
            Emax = calib_meas[["Emax"]],
            RSB = calib_meas[["RSB"]],
            times = times
          )
      }
    }
  }
  do.call(rbind, tab)
} 

aggregate_out_of_sample <- function(df, metrics) {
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
  out <- lapply(metrics, function(m) data.frame(agg_one(m)))
  names(out) <- metrics
  
  if ("cidx_survM" %in% metrics) {
    surv_evalM <- agg_one("survM_eval")
    out[["survM_eval"]] <- surv_evalM 
  }
  
  out
}


plot_out_of_sample <- function(agg, metrics = c("bs", "ibs", "auc", "cidx_pec", "cidx_survM",
                                                "ICI", "E50", "E90", "Emax", "RSB"), 
                               cause = NULL, plot_tau = TRUE) {

  for (metric in metrics) {
    
    if (metric %in% c("bs", "auc", "cidx_pec", "cidx_survM", "ICI", "E50", "E90", "Emax", "RSB")) ylimit <- c(0, 1)

    df <- agg[[metric]]
    # if cause no given then the cause 1 
    if (!is.null(cause)) df <- df[df$cause == cause, , drop = FALSE]
    
    tau <- NULL
    tau_min <- NULL
    tau_max <- NULL 
    tau_med <- NULL 
    tau_mu <- NULL
    
    if (metric == "cidx_survM") {
      if (!is.null(agg$survM_eval)) {
        tau_df <- agg$survM_eval
        # these are the taus in survMetrics
        # tau is by design selected as the max survival times
        # which varies a little by each fold (but the same per model)
        # so we can get the median of taus and mean...
        tau_min <- min(tau_df$x[, "lwr"], na.rm = TRUE)
        tau_max <- max(tau_df$x[, "upr"], na.rm = TRUE)
        tau_med <- unique(tau_df$x[, "median"], na.rm = TRUE)
        tau_mu  <- unique(tau_df$x[, "mean"], na.rm = TRUE)}
        
    } else if (metric %in% c("bs","auc","cidx_pec", "ICI", "E50", "E90", "Emax", "RSB")) {
      tau <- df$time
      #browser()
      if ((length(unique(tau)) == 1) & metric == "cidx_pec") {
        
        df$model <- factor(df$model, levels = unique(df$model))
        
        p <- ggplot(df, aes(x = model, y = x[, "median"], color = model)) +
          geom_point(size = 3) +
          geom_errorbar(aes(ymin = x[, "lwr"], ymax = x[, "upr"]), 
                        width = 0.15, linewidth = 1) +
          ylim(ylimit) +
          labs(x = "Model", y = toupper(metric), color = "Model") +
          theme_minimal(base_size = 12) +
          theme(legend.position = "top")
        
        print(p)
        next

      }
    } 

    p <- ggplot(df, aes(x = time, y = x[, "median"], group = model)) +
      geom_ribbon(aes(ymin = x[, "lwr"], ymax = x[, "upr"], fill = model),
                  alpha = 0.15, color = NA) +
      geom_line(aes(color = model), size = 0.9) +
      ylim(ylimit) +
      labs(x = "Time", y = toupper(metric),
           color = "Model", fill = "Model") +
      { if (is.null(cause)) facet_wrap(~ cause, scales = "free_y") else NULL } +
      theme_minimal(base_size = 12) +
      theme(legend.position = "top")
    
    ## tau adding
    if (plot_tau && metric == "cidx_survM" && !is.null(tau_min) && !is.null(tau_max)) {
      p <- p + 
        geom_rect(aes(xmin = tau_min, xmax = tau_max,
                      ymin = -Inf, ymax = Inf),
                  inherit.aes = FALSE,
                  fill = "grey90", alpha = 0.05)
    }
    if (plot_tau && metric == "cidx_survM" && !is.null(tau_med) && !is.null(tau_mu)) {
      p <- p +
        geom_vline(aes(xintercept = tau_med, linetype = "Median τ"), 
                   color = "grey7")
      p <- p +
        geom_vline(aes(xintercept = tau_mu, linetype = "Mean τ"), 
                   color = "grey7")
      p <- p +
        labs(linetype = NULL) 
    }
    
    if (plot_tau && metric %in% c("bs","auc","cidx_pec", "ICI", "E50", "E90", "Emax", "RSB") && !is.null(tau)) {
      p <- p +
        geom_vline(xintercept = tau, linetype = "dashed", color = "grey70")
    }
    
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


# Used for Brier and RMST computation
trapezoidal.integration <- function(x, y) {
  if (length(x) != length(y)) stop("x and y must have the same length")
  sum(diff(x) * (head(y, -1) + tail(y, -1)) / 2)
}


compute_rmlt_from_cif <- function(out, 
                                  times,
                                  tau = max(times)) {
  # restrict the analysis to times up until tau
  idx_t <- which(times <= tau)
  
  d <- dim(out)
  n <- d[1]
  K <- d[2]
  Tm <- d[3]
  
  idx_t <- which(times <= tau)
  if (length(idx_t) < 2L) {
    # no interval to integrate
    res <- matrix(0, nrow = n, ncol = K)
    colnames(res) <- paste0("cause_", seq_len(K))
    return(res)
  }
  
  times_use <- times[idx_t]
  
  res <- matrix(NA_real_, nrow=n, ncol=K)
  for (k in seq_len(K)) {
    cif_mat <- out[, k, idx_t, drop = FALSE]
    cif_mat <- matrix(cif_mat, nrow = n, ncol = length(idx_t))
    res[, k] <- apply(cif_mat, 1L, trapezoidal.integration, x = times_use)
  }
  
  colnames(res) <- paste0("cause_", seq_len(K))
  res
}



get_results <- function(data_root, 
                        dataset, 
                        dataset_prior_imputation = NULL,
                        python_models = NULL, 
                        r_models = NULL, 
                        outer_folds, 
                        horizon,
                        seed,
                        cause_of_interest, 
                        sample_curves){
  
  res <- list()
  res_rmlt <- list()
  
  all_cifs <- list()
  all_test <- list()
  all_rmlt <- list()
  
  oes <- list()
  
  all_test_folds <- NULL
  
  is_imputed <- grepl("imputed", dataset, fixed = TRUE)
  if (is_imputed && is.null(dataset_prior_imputation)) {
    stop("dataset_prior_imputation must be a non-empty string.", call. = FALSE)
  }
  
  models <- c(python_models, r_models)
  
  for (model in models) {
    fold_dir <- file.path(data_root, dataset, model)
    
    res[[model]] <- vector("list", outer_folds)
    res_rmlt[[model]]  <- vector("list", outer_folds)
    
    for (v in seq_len(outer_folds)) {
      cif_path <- file.path(fold_dir, sprintf("outer_%d", v),
                            "cif.parquet")
      if (!is.null(dataset_prior_imputation)){
        test_path <- file.path(data_root, dataset_prior_imputation, 
                               sprintf("outer_%d", v), "test.parquet")
      } else {
        test_path <- file.path(data_root, dataset, 
                               sprintf("outer_%d", v), "test.parquet")
      }

      df_cif <- read_parquet(cif_path)
      df_test <- read_parquet(test_path)
      
      times  <- sort(unique(df_cif$time))
      causes <- sort(unique(df_cif$cause))
      n  <- nrow(df_test)
      K  <- length(causes)
      Tm <- length(times)
      
      # cause of interest 
      cause_idx = cause_of_interest
      
      if (!("row_id" %in% names(df_cif))) {
        stopifnot(n * K * Tm == nrow(df_cif))
        df_cif$row_id <- rep(df_test$row_id, each = Tm * K)
      }
      
      if (model %in% python_models) {

        ord <- order(match(df_cif$row_id, df_test$row_id), 
                     df_cif$time, df_cif$cause)
        #browser()
        df_cif <- df_cif[ord, , drop = FALSE]
        stopifnot(length(df_cif$cif) == n * K * Tm)
        out <- aperm(array(df_cif$cif, dim = c(K, Tm, n)), c(3, 1, 2))
        

        if (sample_curves){
          set.seed(seed)
          ids <- sample.int(n, min(20, n))
          mat <- out[ids, cause_idx, ] 
          
          p <- ggplot(
            data.frame(
              time = rep(times, each = length(ids)),
              id   = rep(ids, times = length(times)),
              cif  = as.vector(mat)
            ),
            aes(time, cif, group = id)
          ) +
            geom_line(color = "steelblue", alpha = 0.35, linewidth = 0.4) +
            coord_cartesian(ylim = c(0, 1)) +
            labs(
              x = "Time",
              y = paste0("CIF (cause ", causes[cause_idx], ")"),
              title = paste("Fold", v, "- Cause", causes[cause_idx], "- Model", model)
            ) +
            theme_minimal(base_size = 11)
          print(p)
        }
      } else if (model %in% r_models) {
        out <- array(df_cif$cif, dim = c(n, K, Tm))
        
        if (sample_curves){
          set.seed(seed)
          ids <- sample.int(n, min(20, n))
          mat <- out[ids, cause_idx, ]
          
          p <- ggplot(
            data.frame(
              time = rep(times, each = length(ids)),
              id   = rep(ids, times = length(times)),
              cif  = as.vector(mat)
            ),
            aes(time, cif, group = id)
          ) +
            geom_line(color = "steelblue", alpha = 0.35, linewidth = 0.4) +
            coord_cartesian(ylim = c(0, 1)) +
            labs(
              x = "Time",
              y = paste0("CIF (cause ", causes[cause_idx], ")"),
              title = paste("Fold", v, "- Cause", causes[cause_idx], "- Model", model)
            ) +
            theme_minimal(base_size = 11)
          
          print(p)
        }
      } else {
        stop("Model not in lists")
      }
      
      ### evaluation of outer_folds at multiple time points
      res[[model]][[v]] <- score_from_cifs(
        out      = out,
        test     = df_test, 
        times    = times, 
        causes   = causes, 
        time_col = "time", 
        status_col = "event", 
        metrics = c("brier","auc", 
                    #"cidx_pec", "cidx_survM", 
                    "calib_measures"),
        summary = c("ibs"),
        cens.method = "ipcw", 
        cens.model = "km"
      )
      
      all_cifs[[model]][[v]] <- out
      all_test[[v]] <- df_test
      
      ### Computation of RMST
      all_rmlt[[model]][[v]] <- compute_rmlt_from_cif(out, 
                                                      times, 
                                                      tau = max(times))
      ## Evaluation of RMST of 
      res_rmlt[[model]][[v]] <- score_from_rmlt(
        rmlt      = all_rmlt[[model]][[v]],
        test     = df_test,
        times    = max(times),
        causes   = causes,
        time_col = "time",
        status_col = "event",
        metrics = c("cidx_pec"),
        cens.method = "ipcw",
        cens.model = "km"
      )
      
    }
    #browser()
    # concatenate folds cifs results, to get the full prediction test
    all_cifs[[model]] <- abind::abind(all_cifs[[model]], 
                                      along = 1)
    if (is.null(all_test_folds)) {
      all_test_folds <- data.frame(do.call(rbind, all_test))}
    
    ## calibration across all outer folds at once, 
    ## we could potentially do a calibration plot per fold, 
    ## but might be better a global calibration plot
    cause1 <- all_cifs[[model]][ , cause_idx, ]
    horizon_idx <- which.min(abs(times - horizon))
    horizon <- times[horizon_idx] 
    #horizon_idx <- match(horizon, times)
    #browser()
    plotFrame <- CalibrationPlot(model_name = model,
                                 predictions = cause1[, horizon_idx],
                                 data = all_test_folds,
                                 time = all_test_folds$time,
                                 status = all_test_folds$event,
                                 tau = horizon,
                                 cause=cause_idx,
                                 cens.code=0,
                                 loess_smoothing = TRUE,
                                 predictions.type = "CIF",
                                 #method = "subdistribution",
                                 bandwidth = NULL,
                                 graph = TRUE)
    
    OE_summary <- plotFrame$OE_summary
    
    # OE_summary <- OEComputation(data = all_test_folds,
    #                             pred_mat = cause1[, horizon_idx],
    #                             time = all_test_folds$time,
    #                             status = all_test_folds$event,
    #                             times = times,
    #                             tau = horizon)
    
    print(plotFrame$graphs)
    
    col_name <- paste0(
      "cif_cause", cause_idx, "_", model, "_t",
      round(horizon, 1)
    )
    all_test_folds[[col_name]] <- as.numeric(cause1[, horizon_idx])

    oes[[col_name]] <- OE_summary
    
  }
  
  
  predictor_cols <- paste0(
    "cif_cause", cause_idx, "_", models, "_t", round(horizon, 1)
  )
  
  list(all_test_folds = all_test_folds, 
       predictor_cols = predictor_cols, 
       all_cifs = all_cifs, 
       all_rmlt = all_rmlt, 
       res = res, 
       res_rmlt = res_rmlt, 
       oes = oes)
}



extract_cifshap_t_kernel <- function(mdl, fit_obj,
                                     x_background, x_explain, times,
                                     cause_of_interest,
                                     nsamples = 100, seed = 1) {
  set.seed(seed)
  
  x_background <- as.data.frame(x_background)
  x_explain <- as.data.frame(x_explain)
  times <- as.numeric(times)
  
  p <- ncol(x_explain)
  n_explain <- nrow(x_explain)
  Tm <- length(times)
  
  feat_names <- colnames(x_explain)
  if (is.null(feat_names)) feat_names <- paste0("V", seq_len(p))
  
  cause_idx <- match(as.integer(cause_of_interest), fit_obj$causes)
  if (is.na(cause_idx)) {
    stop("cause_of_interest not found in fit_obj$causes")
  }
  
  shap_values <- array(NA_real_, dim = c(n_explain, p, Tm))
  dimnames(shap_values) <- list(NULL, feat_names, as.character(times))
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
      nsamples = nsamples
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
    feature_names = feat_names,
    integrated_importance = integrated
  )
}
