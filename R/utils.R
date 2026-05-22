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
                         file.path(out_v_dir, "calib.parquet"))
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
                                   m = 3,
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
  
  #fcols <- names(tr)[vapply(tr, is.factor, logical(1))]
  
  # for consistency with python
  fcols <- names(tr)[vapply(tr, function(x) is.factor(x) || is.character(x), logical(1))]
  for (cn in fcols) {
    levs <- sort(unique(as.character(tr[[cn]])))
    
    tr[[cn]] <- factor(as.character(tr[[cn]]), levels = levs)
    nw[[cn]] <- factor(as.character(nw[[cn]]), levels = levs)
  }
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
  keep_var[is.na(keep_var)] <- FALSE
  
  X_tr <- X_tr[, keep_var, drop = FALSE]
  X_nw <- X_nw[, keep_var, drop = FALSE]
  
  # if is na bc we are running RSF that handle missing values
  #keep_var[is.na(keep_var)] <- FALSE
  #if (any(!keep_var)) {
  #  X_tr <- X_tr[, keep_var, drop = FALSE]
  #  X_nw <- X_nw[, keep_var, drop = FALSE]
  #}
  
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
save_cif_r <- function(out_dir, cif, times, cause_of_interest, optimised_on = NULL, row_ids, causes, split = "test") {
  n <- dim(cif)[1]
  K <- dim(cif)[2]
  Tm <- dim(cif)[3]
  
  df <- data.frame(
    row_id = rep(row_ids, each = K * Tm),
    cause  = rep(rep(causes, each = Tm), times = n),
    time   = rep(times, times = n * K),
    cif    = as.vector(cif)
  )
  
  split_tag <- if (split == "calib") "_calib" else ""
  
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)
  
  if (is.null(optimised_on)) {
    arrow::write_parquet(df, file.path(out_dir, sprintf("cif%s_cause_of_interest_%s.parquet",
                                                        split_tag, cause_of_interest)))
  } else {
    arrow::write_parquet(df, file.path(out_dir, sprintf("cif%s_cause_of_interest_%s_opt_%s.parquet",
                                                        split_tag, cause_of_interest, optimised_on))
    )
  }
  
}


plot_coefficients <- function(out_root,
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
 
  fold_vals <- fold_vals %>%
    tidyr::complete(col, fold = seq_len(outer_folds), fill = list(imp_fold = 0))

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
      y = paste0("pooled coefficients (", pool_folds, " across folds) \u00B1 SD"),
      title = paste0(model, " cause ", cause,
                     " | within-fold pooling over imputations: ", pool_imputations)
    )
  
  if (!is.null(save_path)) {
    ggsave(save_path, p, width = 10, height = max(4, 0.25 * nrow(summ)), dpi = 200)
  }
  
  print(p)
  invisible(list(summary = summ, fold_values = fold_vals, plot = p))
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
  
  fold_vals <- lapply(seq_len(outer_folds), function(v) {
    fp <- file.path(base, sprintf("outer_%d", v),
                    sprintf("best_importance_cause_%d.rds", cause))
    if (!file.exists(fp)) stop("Missing: ", fp)
    
    obj <- readRDS(fp)
    if (!is.list(obj)) stop("Expected a list in: ", fp)
    
    df <- dplyr::bind_rows(obj)
    
    req <- c("cause", "col", "imprt")
    miss <- setdiff(req, names(df))
    if (length(miss)) stop("Missing columns in ", fp, ": ", paste(miss, collapse = ", "))
    
    df %>%
      dplyr::mutate(
        cause = as.integer(cause),
        col   = as.character(col),
        imprt = as.numeric(imprt)
      ) %>%
      dplyr::filter(cause == as.integer(cause)) %>%
      dplyr::group_by(col) %>%
      dplyr::summarise(
        imp_fold = pool_fun1(imprt, na.rm = TRUE),
        .groups = "drop"
      ) %>%
      dplyr::mutate(fold = v)
  }) %>% dplyr::bind_rows()
  
  fold_vals <- fold_vals %>%
    tidyr::complete(col, fold = seq_len(outer_folds), fill = list(imp_fold = 0))
  
  summ <- fold_vals %>%
    dplyr::group_by(col) %>%
    dplyr::summarise(
      center = pool_fun2(imp_fold, na.rm = TRUE),
      sd     = stats::sd(imp_fold, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    dplyr::mutate(abs_center = abs(center)) %>%
    dplyr::arrange(dplyr::desc(abs_center)) %>%
    dplyr::slice_head(n = top)
  
  p <- ggplot2::ggplot(summ, ggplot2::aes(x = reorder(col, abs_center), y = center)) +
    ggplot2::geom_col() +
    ggplot2::geom_errorbar(
      ggplot2::aes(ymin = center - sd, ymax = center + sd),
      width = 0.25
    ) +
    ggplot2::coord_flip() +
    ggplot2::theme_bw() +
    ggplot2::labs(
      x = NULL,
      y = paste0("pooled permutation importance (", pool_folds, " across folds) \u00B1 SD"),
      title = paste0(model, " cause ", cause,
                     " | within-fold pooling over imputations: ", pool_imputations)
    )
  
  if (!is.null(save_path)) {
    ggplot2::ggsave(
      save_path, p,
      width = 10,
      height = max(4, 0.25 * nrow(summ)),
      dpi = 200
    )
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
                                       n = sum(!is.na(x)), 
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


# plot_out_of_sample <- function(agg, metrics = c("bs", "ibs", "auc", "cidx_pec", "cidx_survM",
#                                                 "ICI", "E50", "E90", "Emax", "RSB"), 
#                                cause = NULL, plot_tau = TRUE) {
#   
#   for (metric in metrics) {
#     
#     if (metric %in% c("auc", "cidx_pec", "cidx_survM", "ICI", "E50", "E90", "Emax", "RSB")) ylimit <- c(0, 1)
#     if (metric %in% c("bs", "ibs")) ylimit <- c(0, 0.25)
#     
#     df <- agg[[metric]]
#     # if cause no given then the cause 1 
#     if (!is.null(cause)) df <- df[df$cause == cause, , drop = FALSE]
#     
#     tau <- NULL
#     tau_min <- NULL
#     tau_max <- NULL 
#     tau_med <- NULL 
#     tau_mu <- NULL
#     
#     if (metric == "cidx_survM") {
#       if (!is.null(agg$survM_eval)) {
#         tau_df <- agg$survM_eval
#         # these are the taus in survMetrics
#         # tau is by design selected as the max survival times
#         # which varies a little by each fold (but the same per model)
#         # so we can get the median of taus and mean...
#         tau_min <- min(tau_df$x[, "lwr"], na.rm = TRUE)
#         tau_max <- max(tau_df$x[, "upr"], na.rm = TRUE)
#         tau_med <- unique(tau_df$x[, "median"], na.rm = TRUE)
#         tau_mu  <- unique(tau_df$x[, "mean"], na.rm = TRUE)}
#       
#     } else if (metric %in% c("bs","auc","cidx_pec", "ICI", "E50", "E90", "Emax", "RSB")) {
#       tau <- df$time
#       #browser()
#       if ((length(unique(tau)) == 1) & metric == "cidx_pec") {
#         
#         df$model <- factor(df$model, levels = unique(df$model))
#         
#         p <- ggplot(df, aes(x = model, y = x[, "median"], color = model)) +
#           geom_point(size = 3) +
#           geom_errorbar(aes(ymin = x[, "lwr"], ymax = x[, "upr"]), 
#                         width = 0.15, linewidth = 1) +
#           ylim(ylimit) +
#           labs(x = "Model", y = toupper(metric), color = "Model") +
#           theme_minimal(base_size = 12) +
#           theme(legend.position = "top")
#         
#         print(p)
#         next
#         
#       }
#     } 
#     
#     p <- ggplot(df, aes(x = time, y = x[, "median"], group = model)) +
#       geom_ribbon(aes(ymin = x[, "lwr"], ymax = x[, "upr"], fill = model),
#                   alpha = 0.15, color = NA) +
#       geom_line(aes(color = model), size = 0.9) +
#       ylim(ylimit) +
#       labs(x = "Time", y = toupper(metric),
#            color = "Model", fill = "Model") +
#       { if (is.null(cause)) facet_wrap(~ cause, scales = "free_y") else NULL } +
#       theme_minimal(base_size = 12) +
#       theme(legend.position = "top")
#     
#     ## tau adding
#     if (plot_tau && metric == "cidx_survM" && !is.null(tau_min) && !is.null(tau_max)) {
#       p <- p + 
#         geom_rect(aes(xmin = tau_min, xmax = tau_max,
#                       ymin = -Inf, ymax = Inf),
#                   inherit.aes = FALSE,
#                   fill = "grey90", alpha = 0.05)
#     }
#     if (plot_tau && metric == "cidx_survM" && !is.null(tau_med) && !is.null(tau_mu)) {
#       p <- p +
#                    color = "grey7")
#       p <- p +
#         geom_vline(aes(xintercept = tau_mu, linetype = "Mean τ"), 
#                    color = "grey7")
#       p <- p +
#         labs(linetype = NULL) 
#     }
#     
#     if (plot_tau && metric %in% c("bs","auc","cidx_pec", "ICI", "E50", "E90", "Emax", "RSB") && !is.null(tau)) {
#       p <- p +
#         geom_vline(xintercept = tau, linetype = "dashed", color = "grey70")
#     }
#     
#     print(p)
#   }
# }
#   

plot_out_of_sample <- function(
    agg,
    metrics = c("bs", "ibs", "auc", "cidx_pec", "cidx_survM",
                "ICI", "E50", "E90", "Emax", "RSB"), 
    cause = NULL,
    plot_tau = TRUE,
    ylimits = NULL, 
    model_lables = NULL
) {
  
  default_ylimits <- list(
    bs = c(0, 0.25),
    ibs = c(0, 0.25),
    auc = c(0, 1),
    cidx_pec = c(0, 1),
    cidx_survM = c(0, 1),
    ICI = c(0, 1),
    E50 = c(0, 1),
    E90 = c(0, 1),
    Emax = c(0, 1),
    RSB = c(0, 1)
  )
  
  if (is.null(ylimits)) {
    ylimits <- default_ylimits
  } else {
    ylimits <- modifyList(default_ylimits, ylimits)
  }
  
  
  for (metric in metrics) {
    
    ylimit <- ylimits[[metric]]
    
    df <- agg[[metric]]
    if (!is.null(cause)) df <- df[df$cause == cause, , drop = FALSE]
    
    tau <- NULL
    tau_min <- NULL
    tau_max <- NULL 
    tau_med <- NULL 
    tau_mu <- NULL
    
    if (metric == "cidx_survM") {
      if (!is.null(agg$survM_eval)) {
        tau_df <- agg$survM_eval
        tau_min <- min(tau_df$x[, "lwr"], na.rm = TRUE)
        tau_max <- max(tau_df$x[, "upr"], na.rm = TRUE)
        tau_med <- unique(tau_df$x[, "median"], na.rm = TRUE)
        tau_mu  <- unique(tau_df$x[, "mean"], na.rm = TRUE)
      }
      
    } else if (metric %in% c("bs","auc","cidx_pec", "ICI", "E50", "E90", "Emax", "RSB")) {
      tau <- df$time
      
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
                   color = "grey7") +
        geom_vline(aes(xintercept = tau_mu, linetype = "Mean τ"), 
                   color = "grey7") +
        labs(linetype = NULL) 
    }
    
    if (plot_tau && metric %in% c("bs","auc","cidx_pec", "ICI", "E50", "E90", "Emax", "RSB") && !is.null(tau)) {
      p <- p +
        geom_vline(xintercept = tau, linetype = "dashed", color = "grey70")
    }
    
    print(p)
  }
}

# plot_out_of_sample <- function(
#     agg,
#     metrics = c("bs", "ibs", "auc", "cidx_pec", "cidx_survM",
#                 "ICI", "E50", "E90", "Emax", "RSB"), 
#     cause = NULL,
#     plot_tau = TRUE,
#     ylimits = NULL
# ) {
#   
#   default_ylimits <- list(
#     bs = c(0, 0.25),
#     ibs = c(0, 0.25),
#     auc = c(0, 1),
#     cidx_pec = c(0, 1),
#     cidx_survM = c(0, 1),
#     ICI = c(0, 1),
#     E50 = c(0, 1),
#     E90 = c(0, 1),
#     Emax = c(0, 1),
#     RSB = c(0, 1)
#   )
#   
#   if (is.null(ylimits)) {
#     ylimits <- default_ylimits
#   } else {
#     ylimits <- modifyList(default_ylimits, ylimits)
#   }
#   
#   model_colors <- c(
#     DeepHit = "#B79F00",
#     DeSurv  = "#00BA38"
#   )
#   
#   for (metric in metrics) {
#     
#     ylimit <- ylimits[[metric]]
#     
#     df <- agg[[metric]]
#     
#     if (is.null(df)) {
#       warning("Metric not found in agg: ", metric)
#       next
#     }
#     
#     df <- as.data.frame(df)
#     
#     if (!all(c("model", "time", "x") %in% names(df))) {
#       warning("Skipping metric because required columns are missing: ", metric)
#       next
#     }
#     
#     if (!is.null(cause)) {
#       df <- df[df$cause == cause, , drop = FALSE]
#     }
#     
#     df$base_model <- sub("_(fixed|earlystop)$", "", df$model)
#     df$train_mode <- ifelse(grepl("earlystop$", df$model), "earlystop", "fixed")
#     
#     tau <- NULL
#     tau_min <- NULL
#     tau_max <- NULL 
#     tau_med <- NULL 
#     tau_mu <- NULL
#     
#     if (metric == "cidx_survM") {
#       if (!is.null(agg$survM_eval)) {
#         tau_df <- agg$survM_eval
#         tau_min <- min(tau_df$x[, "lwr"], na.rm = TRUE)
#         tau_max <- max(tau_df$x[, "upr"], na.rm = TRUE)
#         tau_med <- unique(tau_df$x[, "median"])
#         tau_mu  <- unique(tau_df$x[, "mean"])
#       }
#       
#     } else if (metric %in% c("bs", "auc", "cidx_pec", "ICI", "E50", "E90", "Emax", "RSB")) {
#       tau <- df$time
#       
#       if ((length(unique(tau)) == 1) && metric == "cidx_pec") {
#         
#         df$model <- factor(df$model, levels = unique(df$model))
#         
#         p <- ggplot(
#           df,
#           aes(
#             x = model,
#             y = x[, "median"],
#             color = base_model,
#             linetype = train_mode
#           )
#         ) +
#           geom_point(size = 3) +
#           geom_errorbar(
#             aes(ymin = x[, "lwr"], ymax = x[, "upr"]),
#             width = 0.15,
#             linewidth = 1
#           ) +
#           scale_color_manual(values = model_colors) +
#           scale_linetype_manual(values = c(fixed = "solid", earlystop = "dashed")) +
#           ylim(ylimit) +
#           labs(
#             x = "Model",
#             y = toupper(metric),
#             color = "Model",
#             linetype = "Training"
#           ) +
#           theme_minimal(base_size = 12) +
#           theme(legend.position = "top")
#         
#         print(p)
#         next
#       }
#     }
#     
#     p <- ggplot(
#       df,
#       aes(
#         x = time,
#         y = x[, "median"],
#         group = model
#       )
#     ) +
#       geom_ribbon(
#         aes(
#           ymin = x[, "lwr"],
#           ymax = x[, "upr"],
#           fill = base_model
#         ),
#         alpha = 0.15,
#         color = NA
#       ) +
#       geom_line(
#         aes(
#           color = base_model,
#           linetype = train_mode
#         ),
#         linewidth = 0.9
#       ) +
#       scale_color_manual(values = model_colors) +
#       scale_fill_manual(values = model_colors) +
#       scale_linetype_manual(values = c(fixed = "solid", earlystop = "dashed")) +
#       ylim(ylimit) +
#       labs(
#         x = "Time",
#         y = toupper(metric),
#         color = "Model",
#         fill = "Model",
#         linetype = "Training"
#       ) +
#       { if (is.null(cause)) facet_wrap(~ cause, scales = "free_y") else NULL } +
#       theme_minimal(base_size = 12) +
#       theme(legend.position = "top")
#     
#     if (plot_tau && metric == "cidx_survM" && !is.null(tau_min) && !is.null(tau_max)) {
#       p <- p + 
#         geom_rect(
#           aes(xmin = tau_min, xmax = tau_max, ymin = -Inf, ymax = Inf),
#           inherit.aes = FALSE,
#           fill = "grey90",
#           alpha = 0.05
#         )
#     }
#     
#     if (plot_tau && metric == "cidx_survM" && !is.null(tau_med) && !is.null(tau_mu)) {
#       p <- p +
#         geom_vline(aes(xintercept = tau_med, linetype = "Median τ"), color = "grey7") +
#         geom_vline(aes(xintercept = tau_mu, linetype = "Mean τ"), color = "grey7") +
#         labs(linetype = NULL)
#     }
#     
#     if (plot_tau &&
#         metric %in% c("bs", "auc", "cidx_pec", "ICI", "E50", "E90", "Emax", "RSB") &&
#         !is.null(tau)) {
#       p <- p +
#         geom_vline(xintercept = tau, linetype = "dashed", color = "grey70")
#     }
#     
#     print(p)
#   }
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

# modified from: https://github.com/KarlaMonterrubioG/CompRisksVignettes/blob/035f3b38fc413676739c591c477173eb8447808e/Source/Predictions.Rmd#L113
plot_models_corr <- function(data_root,
                             dataset,
                             dataset_prior_imputation = NULL,
                             python_models = c("DeSurv", "DeepHit"),
                             r_models = c("FGR", "RSF", "FGRP", "csCPH"),
                             outer_folds,
                             t_plot,
                             cause_of_interest = 1,
                             optimise_target = NULL,
                             optimise_t = NULL,
                             id_col = "row_id",
                             value_col = "cif",
                             file_out = NULL,
                             width = 12,
                             height = 12) {
  if (!requireNamespace("arrow", quietly = TRUE)) stop("Install 'arrow'.", call. = FALSE)
  if (!requireNamespace("GGally", quietly = TRUE)) stop("Install 'GGally'.", call. = FALSE)
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("Install 'ggplot2'.", call. = FALSE)
  
  is_imputed <- grepl("imputed", dataset, fixed = TRUE)
  if (is_imputed && is.null(dataset_prior_imputation)) {
    stop("dataset_prior_imputation must be a non-empty string.", call. = FALSE)
  }
  
  if (!is.null(optimise_target) &&
      optimise_target %in% c("BS", "bs", "brier") &&
      !is.null(optimise_t)) {
    optimised_on <- paste0("_opt_bs_", optimise_t)
  } else {
    optimised_on <- ""
  }
  
  models <- c(r_models, python_models)
  models <- models[!is.na(models)]
  if (length(models) < 2) stop("Need at least 2 models.", call. = FALSE)
  
  fold_frames <- vector("list", outer_folds)
  
  for (model in models) {
    fold_dir <- file.path(data_root, dataset, model)
    
    for (v in seq_len(outer_folds)) {
      cif_path <- file.path(
        fold_dir, sprintf("outer_%d", v),
        #sprintf("cif_cause_of_interest_%d%s.parquet", cause_of_interest, optimised_on)
        "cif.parquet"
      ) 
      if (!file.exists(cif_path)) {
        cif_path <- file.path(
          fold_dir, sprintf("outer_%d", v),
          #sprintf("cif_cause_of_interest_%d%s.parquet", cause_of_interest, optimised_on)
          sprintf("cif_cause_of_interest_%d.parquet", cause_of_interest))}
      
      #test_path <- file.path(data_root, dataset, sprintf("outer_%d", v), "test.parquet")
      
      if (!is.null(dataset_prior_imputation)){
        test_path <- file.path(data_root, dataset_prior_imputation, 
                               sprintf("outer_%d", v), "test.parquet")
      } else {
        test_path <- file.path(data_root, dataset, 
                               sprintf("outer_%d", v), "test.parquet")
      }
      
      df_cif  <- arrow::read_parquet(cif_path)
      df_test <- arrow::read_parquet(test_path)
      
      if (!all(c("time", "cause", value_col) %in% names(df_cif))) {
        stop(sprintf("Missing required columns in %s", cif_path), call. = FALSE)
      }
      if (!("row_id" %in% names(df_test))) {
        stop(sprintf("test.parquet must contain row_id (%s).", test_path), call. = FALSE)
      }
      
      times  <- sort(unique(df_cif$time))
      causes <- sort(unique(df_cif$cause))
      n  <- nrow(df_test)
      K  <- length(causes)
      Tm <- length(times)
      
      cause_idx <- cause_of_interest
      
      if (!("row_id" %in% names(df_cif))) {
        stopifnot(n * K * Tm == nrow(df_cif))
        df_cif$row_id <- rep(df_test$row_id, each = Tm * K)
      }
      
      if (model %in% python_models) {
        ord <- order(match(df_cif$row_id, df_test$row_id),
                     df_cif$time, df_cif$cause)
        df_cif <- df_cif[ord, , drop = FALSE]
        stopifnot(length(df_cif[[value_col]]) == n * K * Tm)
        
        out <- aperm(array(df_cif[[value_col]], dim = c(K, Tm, n)), c(3, 1, 2))
        
      } else if (model %in% r_models) {
        out <- array(df_cif[[value_col]], dim = c(n, K, Tm))
        
      } else {
        stop("Model not in lists", call. = FALSE)
      }
      
      t_idx <- which.min(abs(times - t_plot))
      pred_vec <- out[, cause_idx, t_idx]
      
      if (is.null(fold_frames[[v]])) {
        fold_frames[[v]] <- data.frame(
          .key = paste0("outer", v, "_", seq_len(n)),
          row_id = df_test$row_id
        )
      }
      
      fold_frames[[v]][[model]] <- as.numeric(pred_vec)
    }
  }
  pred_all <- do.call(rbind, fold_frames)
  
  rng <- range(as.matrix(pred_all[, models, drop = FALSE]), na.rm = TRUE)
  
  scatter_limitRange <- function(data, mapping, ...) {
    ggplot2::ggplot(data = data, mapping = mapping, ...) +
      ggpointdensity::geom_pointdensity(
        ggplot2::aes(colour = ggplot2::after_stat(density)),
        adjust = 0.7, size = 0.6
      ) +
      ggplot2::geom_abline(intercept = 0, slope = 1, linewidth = 0.4, alpha = 0.6) +
      viridis::scale_color_viridis(option = "D", end = 0.95) +
      ggplot2::scale_x_continuous(limits = rng) +
      ggplot2::scale_y_continuous(limits = rng) +
      ggplot2::theme_classic() +
      ggplot2::theme(legend.position = "none")
  }
  
  dens_limitRange <- function(data, mapping, ...) {
    ggplot2::ggplot(data = data, mapping = mapping, ...) +
      ggplot2::geom_density(..., col = "gray", fill = "gray") +
      ggplot2::scale_x_continuous(limits = rng) +
      ggplot2::theme_classic()
  }
  
  p <- GGally::ggpairs(
    pred_all,
    columns = match(models, names(pred_all)),
    progress = FALSE,
    lower = list(continuous = scatter_limitRange),
    diag  = list(continuous = dens_limitRange),
    columnLabels = models
  )
  
  if (is.null(file_out)) {
    out_dir <- file.path(data_root, dataset)
    file_out <- file.path(out_dir, sprintf("Comparison_predictions_t%s.pdf", t_plot))
  }
  
  if (dir.exists(file_out)) {
    file_out <- file.path(file_out, sprintf("Comparison_predictions_t%s.pdf", t_plot))
  }
  
  ggplot2::ggsave(file_out, plot = p, device = "pdf", width = width, height = height)
  
  invisible(list(pred_all = pred_all, plot = p, file_out = file_out))
}
# modified from: https://github.com/KarlaMonterrubioG/CompRisksVignettes/blob/035f3b38fc413676739c591c477173eb8447808e/Source/Predictions.Rmd#L113
plot_models_corr <- function(data_root,
                             dataset,
                             dataset_prior_imputation = NULL,
                             python_models = c("DeSurv", "DeepHit"),
                             r_models = c("FGR", "RSF", "FGRP", "csCPH"),
                             outer_folds,
                             t_plot,
                             cause_of_interest = 1,
                             optimise_target = NULL,
                             optimise_t = NULL,
                             id_col = "row_id",
                             value_col = "cif",
                             file_out = NULL,
                             width = 12,
                             height = 12) {
  if (!requireNamespace("arrow", quietly = TRUE)) stop("Install 'arrow'.", call. = FALSE)
  if (!requireNamespace("GGally", quietly = TRUE)) stop("Install 'GGally'.", call. = FALSE)
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("Install 'ggplot2'.", call. = FALSE)
  
  is_imputed <- grepl("imputed", dataset, fixed = TRUE)
  if (is_imputed && is.null(dataset_prior_imputation)) {
    stop("dataset_prior_imputation must be a non-empty string.", call. = FALSE)
  }
  
  if (!is.null(optimise_target) &&
      optimise_target %in% c("BS", "bs", "brier") &&
      !is.null(optimise_t)) {
        optimised_on <- paste0("_opt_bs_", optimise_t)
  } else {
    optimised_on <- ""
  }
  
  models <- c(r_models, python_models)
  models <- models[!is.na(models)]
  if (length(models) < 2) stop("Need at least 2 models.", call. = FALSE)
  
  fold_frames <- vector("list", outer_folds)
  
  for (model in models) {
    fold_dir <- file.path(data_root, dataset, model)
    
    for (v in seq_len(outer_folds)) {
      cif_path <- file.path(
        fold_dir, sprintf("outer_%d", v),
        #sprintf("cif_cause_of_interest_%d%s.parquet", cause_of_interest, optimised_on)
        sprintf("cif_cause_of_interest_%d.parquet", cause_of_interest)
      )
      
      #test_path <- file.path(data_root, dataset, sprintf("outer_%d", v), "test.parquet")
      
      if (!is.null(dataset_prior_imputation)){
        test_path <- file.path(data_root, dataset_prior_imputation, 
                               sprintf("outer_%d", v), "test.parquet")
      } else {
        test_path <- file.path(data_root, dataset, 
                               sprintf("outer_%d", v), "test.parquet")
      }
      
      df_cif  <- arrow::read_parquet(cif_path)
      df_test <- arrow::read_parquet(test_path)
      
      if (!all(c("time", "cause", value_col) %in% names(df_cif))) {
        stop(sprintf("Missing required columns in %s", cif_path), call. = FALSE)
      }
      if (!("row_id" %in% names(df_test))) {
        stop(sprintf("test.parquet must contain row_id (%s).", test_path), call. = FALSE)
      }
      
      times  <- sort(unique(df_cif$time))
      causes <- sort(unique(df_cif$cause))
      n  <- nrow(df_test)
      K  <- length(causes)
      Tm <- length(times)
      
      cause_idx <- cause_of_interest
      
      if (!("row_id" %in% names(df_cif))) {
        stopifnot(n * K * Tm == nrow(df_cif))
        df_cif$row_id <- rep(df_test$row_id, each = Tm * K)
      }
      
      if (model %in% python_models) {
        ord <- order(match(df_cif$row_id, df_test$row_id),
                     df_cif$time, df_cif$cause)
        df_cif <- df_cif[ord, , drop = FALSE]
        stopifnot(length(df_cif[[value_col]]) == n * K * Tm)
        
        out <- aperm(array(df_cif[[value_col]], dim = c(K, Tm, n)), c(3, 1, 2))
        
      } else if (model %in% r_models) {
        out <- array(df_cif[[value_col]], dim = c(n, K, Tm))
        
      } else {
        stop("Model not in lists", call. = FALSE)
      }
      
      t_idx <- which.min(abs(times - t_plot))
      pred_vec <- out[, cause_idx, t_idx]
      
      if (is.null(fold_frames[[v]])) {
        fold_frames[[v]] <- data.frame(
          .key = paste0("outer", v, "_", seq_len(n)),
          row_id = df_test$row_id
        )
      }
      
      fold_frames[[v]][[model]] <- as.numeric(pred_vec)
    }
  }
  pred_all <- do.call(rbind, fold_frames)
  
  rng <- range(as.matrix(pred_all[, models, drop = FALSE]), na.rm = TRUE)
  
  scatter_limitRange <- function(data, mapping, ...) {
    ggplot2::ggplot(data = data, mapping = mapping, ...) +
      ggpointdensity::geom_pointdensity(
        ggplot2::aes(colour = ggplot2::after_stat(density)),
        adjust = 0.7, size = 0.6
      ) +
      ggplot2::geom_abline(intercept = 0, slope = 1, linewidth = 0.4, alpha = 0.6) +
      viridis::scale_color_viridis(option = "D", end = 0.95) +
      ggplot2::scale_x_continuous(limits = rng) +
      ggplot2::scale_y_continuous(limits = rng) +
      ggplot2::theme_classic() +
      ggplot2::theme(legend.position = "none")
  }
  
  dens_limitRange <- function(data, mapping, ...) {
    ggplot2::ggplot(data = data, mapping = mapping, ...) +
      ggplot2::geom_density(..., col = "gray", fill = "gray") +
      ggplot2::scale_x_continuous(limits = rng) +
      ggplot2::theme_classic()
  }
  
  p <- GGally::ggpairs(
    pred_all,
    columns = match(models, names(pred_all)),
    progress = FALSE,
    lower = list(continuous = scatter_limitRange),
    diag  = list(continuous = dens_limitRange),
    columnLabels = models
  )
  
  if (is.null(file_out)) {
    out_dir <- file.path(data_root, dataset)
    file_out <- file.path(out_dir, sprintf("Comparison_predictions_t%s.pdf", t_plot))
  }
  
  if (dir.exists(file_out)) {
    file_out <- file.path(file_out, sprintf("Comparison_predictions_t%s.pdf", t_plot))
  }
  
  ggplot2::ggsave(file_out, plot = p, device = "pdf", width = width, height = height)
  
  invisible(list(pred_all = pred_all, plot = p, file_out = file_out))
}


get_results <- function(data_root, 
                        dataset, 
                        dataset_prior_imputation = NULL,
                        python_models = NULL, 
                        r_models = NULL, 
                        #optimise_target = NULL,
                        #optimise_t = NULL,
                        outer_folds, 
                        horizon,
                        seed,
                        cause_of_interest = 1, 
                        sample_curves, 
                        model_labels = NULL){
  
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
  #if (optimise_target %in% c("BS", "bs", "brier") && !is.null(optimise_t)) {
  #  optimised_on <- paste0("_opt_bs_", optimise_t)
  #} else if (optimise_target %in% c("ibs", "IBS") || is.null(optimise_target)){
  #  optimised_on <- "_opt_ibs"
  #} else {
  #  optimised_on <- ""
  #}
  
  for (model in models) {
    fold_dir <- file.path(data_root, dataset, model)
    
    res[[model]] <- vector("list", outer_folds)
    res_rmlt[[model]]  <- vector("list", outer_folds)
    
    for (v in seq_len(outer_folds)) {
      cif_path <- file.path(fold_dir, sprintf("outer_%d", v),
                            #sprintf("cif_cause_of_interest_%d%s.parquet", 
                            #        cause_of_interest, optimised_on))
                            sprintf("cif_cause_of_interest_%d.parquet", 
                                    cause_of_interest))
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
            geom_line(alpha = 0.35, linewidth = 0.4) +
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
            geom_line(alpha = 0.35, linewidth = 0.4) +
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
                                 graph = TRUE, 
                                 model_labels = model_labels)
    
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

read_importance_one_fold <- function(base_dir, v, cause, pool_fun1 = mean) {
  rds_fp  <- file.path(base_dir, sprintf("outer_%d", v),
                       sprintf("best_importance_cause_%d.rds", cause))
  json_fp <- file.path(base_dir, sprintf("outer_%d", v), "importance.json")

  if (file.exists(rds_fp)) {
    obj <- readRDS(rds_fp)
    df  <- dplyr::bind_rows(obj)
    
    df %>%
      dplyr::mutate(
        cause = as.integer(cause),
        col   = as.character(col),
        imprt = as.numeric(imprt)
      ) %>%
      dplyr::filter(.data$cause == as.integer(cause)) %>%
      dplyr::group_by(.data$col) %>%
      dplyr::summarise(imp_fold = pool_fun1(.data$imprt, na.rm = TRUE), .groups = "drop") %>%
      dplyr::mutate(fold = v)
    
  } else if (file.exists(json_fp)) {
    d <- jsonlite::fromJSON(json_fp)
    
    imp <- d$imprt_pooled
    cols <- d$colnames
    
    if (is.list(imp)) {
      key <- paste0("cause_", cause)
      imp  <- imp[[key]]
      cols <- if (is.list(cols)) cols[[key]] else cols
    }
    if (is.matrix(imp)) imp <- imp[, 1]
    
    df <- data.frame(col = as.character(cols), imp_fold = as.numeric(imp))
    df %>% dplyr::mutate(fold = v)
    
  } else {
    stop("Missing importance file in: ", file.path(base_dir, sprintf("outer_%d", v)))
  }
}

# we are using the absolute shap precomputed. 
read_shap_one_fold <- function(base_dir, v, cause, pool_fun1 = mean) {
  rds_fp  <- file.path(base_dir, sprintf("outer_%d", v),
                       sprintf("best_shap_cause_%d.rds", cause))
  json_fp <- file.path(base_dir, sprintf("outer_%d", v), "cifshap_t_summary.json")
  
  if (file.exists(rds_fp)) {
    obj <- readRDS(rds_fp)[[1]]
    #browser()
    df <- data.frame(cause = obj$cause_of_interest, 
                     col   = obj$feature_names, 
                     imp_fold = obj$integrated_importance, 
                     fold = v,
                     stringsAsFactors = FALSE)
    
  } else if (file.exists(json_fp)) {
    d <- jsonlite::fromJSON(json_fp)

    df <- data.frame(
      cause = as.integer(d$cause_of_interest),
      col = as.character(d$feature_names),
      imp_fold = as.numeric(d$integrated_importance),
      fold = v,
      stringsAsFactors = FALSE
    )
    
  } else {
    stop("Missing shap file in: ", file.path(base_dir, sprintf("outer_%d", v)))
  }
}

normalize_feature_names <- function(x) {
  x <- as.character(x)
  
  # 1) Standardize base prefixes first
  x <- sub("^T_stage", "T_Stage", x)
  x <- sub("^N_stage", "N_Stage", x)
  
  # 2) Only add "_" before trailing numeric dummy levels
  #    for variables that are actually factor-expanded
  factor_prefixes_num <- c(
    "Margin_Invasion",
    "Tumour_Budding",
    "Twist_Cytoplasmic",
    "Tumour_Location",
    "SOX9_Nuclear",
    "ZEB1_Nuclear",
    "NRAS",
    "N_Stage",
    "T_Stage"
  )
  
  for (pref in factor_prefixes_num) {
    x <- sub(
      paste0("^", pref, "([0-9]+)$"),
      paste0(pref, "_\\1"),
      x
    )
  }
  
  # 3) Only fix Roman numeral stage levels for T stage
  x <- sub("^T_StageI$",   "T_Stage_I",   x)
  x <- sub("^T_StageII$",  "T_Stage_II",  x)
  x <- sub("^T_StageIII$", "T_Stage_III", x)
  x <- sub("^T_StageIV$",  "T_Stage_IV",  x)
  
  # 4) Collapse accidental repeated underscores
  x <- gsub("_+", "_", x)
  
  x
}
rank_plot_top_vars <- function(out_root,
                               dataset,
                               models,
                               outer_folds = 5,
                               cause = 1,
                               top_per_model = 10,
                               pool_folds = c("mean", "median"),
                               source = c("permutation", "shap"),
                               feature_order = NULL,
                               model_order = NULL,
                               save_path = NULL) {
  
  pool_folds <- match.arg(pool_folds)
  source     <- match.arg(source)
  pool_fun2  <- if (pool_folds == "mean") mean else median
  
  per_model <- lapply(models, function(model) {
    base_dir <- file.path(out_root, dataset, model)
    
    if (source == "permutation") {
      fold_vals <- lapply(seq_len(outer_folds), function(v) {
        read_importance_one_fold(base_dir, v, cause = cause, pool_fun1 = mean)
      }) %>% dplyr::bind_rows()
    } else if (source == "shap") {
      fold_vals <- lapply(seq_len(outer_folds), function(v) {
        read_shap_one_fold(base_dir, v, cause = cause, pool_fun1 = mean)
      }) %>% dplyr::bind_rows()
    } else {
      stop("Invalid source", call. = FALSE)
    }
    
    #fold_vals <- fold_vals %>%
    #  tidyr::complete(col, fold = seq_len(outer_folds), fill = list(imp_fold = 0))
    fold_vals <- fold_vals %>%
      dplyr::mutate(col = normalize_feature_names(col)) %>%
      dplyr::group_by(col, fold) %>%
      dplyr::summarise(imp_fold = mean(imp_fold, na.rm = TRUE), .groups = "drop") %>%
      tidyr::complete(col, fold = seq_len(outer_folds), fill = list(imp_fold = 0))
    
    summ <- fold_vals %>%
      dplyr::group_by(col) %>%
      dplyr::summarise(
        imp  = pool_fun2(imp_fold, na.rm = TRUE),
        sd   = stats::sd(imp_fold, na.rm = TRUE),
        .groups = "drop"
      ) %>%
      dplyr::mutate(
        model = model,
        rank  = rank(-imp, ties.method = "min")
      )
    summ
  })
  
  tag <- if (source == "permutation") {
    "Permutation Importance"
  } else if (source == "shap") {
    "|SHAP|"
  } else {
    source
  }
  
  imp_all <- dplyr::bind_rows(per_model)
  
  top_vars <- imp_all %>%
    dplyr::group_by(model) %>%
    dplyr::arrange(rank, .by_group = TRUE) %>%
    dplyr::slice_head(n = top_per_model) %>%
    dplyr::ungroup() %>%
    dplyr::pull(col) %>%
    unique()
  
  rank_tbl <- imp_all %>%
    dplyr::filter(col %in% top_vars) %>%
    dplyr::group_by(col) %>%
    dplyr::mutate(avg_rank = mean(rank, na.rm = TRUE)) %>%
    dplyr::ungroup()
  
  if (is.null(feature_order)) {
    feature_order <- imp_all %>%
      dplyr::filter(col %in% top_vars) %>%
      dplyr::group_by(col) %>%
      dplyr::summarise(avg_imp = mean(imp, na.rm = TRUE), .groups = "drop") %>%
      dplyr::arrange(dplyr::desc(avg_imp)) %>%
      dplyr::pull(col)
  } else {
    feature_order <- unique(feature_order)
    feature_order <- feature_order[feature_order %in% rank_tbl$col]
  }
  
  rank_tbl$col <- factor(rank_tbl$col, levels = rev(feature_order))
  
  if (is.null(model_order)) {
    model_order <- unique(models)
  } else {
    model_order <- unique(model_order)
  }
  model_order <- model_order[model_order %in% unique(rank_tbl$model)]
  rank_tbl$model <- factor(rank_tbl$model, levels = model_order)
  
  p <- ggplot(rank_tbl, aes(x = model, y = col, fill = rank)) +
    geom_tile(color = "white", linewidth = 0.3) +
    geom_text(aes(label = rank), size = 3) +
    scale_fill_viridis_c(direction = -1) +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
    labs(
      x = NULL, y = NULL,
      fill = "Rank\n(1=best)",
      title = sprintf("Top variable ranks across models for cause %s\nbased on %s", cause, tag)
    ) +
    theme(plot.title = element_text(hjust = 0.5))
  
  if (!is.null(save_path)) {
    ggsave(save_path, p, width = 10, height = max(4, 0.25 * length(feature_order)), dpi = 200)
  }
  
  print(p)
  invisible(list(
    rank_table = rank_tbl,
    plot = p,
    feature_order = feature_order,
    model_order = model_order
  ))
}

# although it is automatically calculated the integrated importance, 
#we can also do it manually here to add absolute vals calculateion
plot_shap_integrated <- function(
    shap_files,
    top_n = 10,
    ci_level = 0.95, 
    absolute_values = FALSE
) {
  zcrit <- qnorm(1 - (1 - ci_level) / 2)
  
  fold_summaries <- lapply(seq_along(shap_files), function(fold_idx) {
    shap_list <- readRDS(shap_files[[fold_idx]])
    shap_list <- Filter(Negate(is.null), shap_list)
    if (length(shap_list) == 0) stop("All SHAP entries are NULL in: ", shap_files[[fold_idx]])
    
    feature_names <- shap_list[[1]]$feature_names
    times <- as.numeric(shap_list[[1]]$times)
    
    arrs <- lapply(shap_list, function(z) z$shap_values)
    dims0 <- dim(arrs[[1]])
    shap_arr <- array(unlist(arrs), dim = c(dims0[1], dims0[2], dims0[3], length(arrs)))
    shap_vals <- apply(shap_arr, c(1, 2, 3), mean, na.rm = TRUE)
    
    if (absolute_values) {
      mean_vals <- apply(abs(shap_vals), c(2, 3), mean, na.rm = TRUE)
    } else {
      mean_vals <- apply(shap_vals, c(2, 3), mean, na.rm = TRUE)
    }
    
    if (is.null(dim(mean_vals))) mean_vals <- matrix(mean_vals, ncol = 1)
    
    rownames(mean_vals) <- feature_names
    colnames(mean_vals) <- as.character(times)
    
    integrated <- if (length(times) > 1) {
      apply(mean_vals, 1, function(z) sum(diff(times) * (head(z, -1) + tail(z, -1)) / 2))
    } else {
      mean_vals[, 1]
    }
    
    data.frame(
      fold = fold_idx,
      feature = names(integrated),
      integrated = as.numeric(integrated),
      stringsAsFactors = FALSE
    )
  })
  
  df <- dplyr::bind_rows(fold_summaries)
  
  summ <- df |>
    dplyr::group_by(feature) |>
    dplyr::summarise(
      mean = mean(integrated, na.rm = TRUE),
      sd = stats::sd(integrated, na.rm = TRUE),
      n = dplyr::n(),
      se = sd / sqrt(n),
      lower = mean - zcrit * se,
      upper = mean + zcrit * se,
      .groups = "drop"
    ) |>
    dplyr::arrange(dplyr::desc(mean)) |>
    dplyr::slice_head(n = top_n)
  
  if (absolute_values) {
    summ <- summ |> dplyr::arrange(dplyr::desc(mean))
  } else {
    summ <- summ |> dplyr::arrange(dplyr::desc(abs(mean)))
  }
  
  summ$feature <- factor(summ$feature, levels = rev(summ$feature))
  
  p <- ggplot2::ggplot(summ, ggplot2::aes(x = feature, y = mean)) +
    ggplot2::geom_col() +
    ggplot2::geom_errorbar(
      ggplot2::aes(ymin = lower, ymax = upper),
      width = 0.2
    ) +
    ggplot2::coord_flip() +
    ggplot2::theme_bw() +
    ggplot2::labs(
      x = NULL,
      y = if (absolute_values) "Integrated mean |SHAP|" else "Integrated mean SHAP",
      title = if (absolute_values) 
        "Feature importance from |SHAP|" else
        "Feature importance from SHAP"
    )
  
  
  print(p)
  
  invisible(list(summary = summ, fold_values = df, plot = p))
}

# plot_shap_time <- function(
#     shap_files,
#     top_n = 10,
#     ci_level = 0.95,
#     absolute_values = FALSE, 
#     color_map = NULL
# ) {
#   zcrit <- qnorm(1 - (1 - ci_level) / 2)
#   
#   fold_df <- lapply(seq_along(shap_files), function(fold_idx) {
#     shap_list <- readRDS(shap_files[[fold_idx]])
#     shap_list <- Filter(Negate(is.null), shap_list)
#     if (length(shap_list) == 0) {
#       stop("All SHAP entries are NULL in: ", shap_files[[fold_idx]])
#     }
#     
#     feature_names <- shap_list[[1]]$feature_names
#     times <- as.numeric(shap_list[[1]]$times)
#     
#     arrs <- lapply(shap_list, function(z) z$shap_values)
#     dims0 <- dim(arrs[[1]])
#     
#     shap_arr <- array(
#       unlist(arrs),
#       dim = c(dims0[1], dims0[2], dims0[3], length(arrs))
#     )
#     shap_vals <- apply(shap_arr, c(1, 2, 3), mean, na.rm = TRUE)  
#     
#     if (absolute_values) {
#       mean_vals <- apply(abs(shap_vals), c(2, 3), mean, na.rm = TRUE)
#     } else {
#       mean_vals <- apply(shap_vals, c(2, 3), mean, na.rm = TRUE)
#     }
#     
#     if (is.null(dim(mean_vals))) {
#       mean_vals <- matrix(mean_vals, ncol = 1)
#     }
#     
#     rownames(mean_vals) <- feature_names
#     colnames(mean_vals) <- as.character(times)
#     
#     value_name <- if (absolute_values) "mean_abs_shap" else "mean_shap"
#     
#     out <- as.data.frame(as.table(mean_vals), stringsAsFactors = FALSE) |>
#       dplyr::rename(feature = Var1, time = Var2, value = Freq) |>
#       dplyr::mutate(
#         time = as.numeric(time),
#         fold = fold_idx
#       )
#     
#     names(out)[names(out) == "value"] <- value_name
#     out
#   }) |>
#     dplyr::bind_rows()
#   
#   value_col <- if (absolute_values) "mean_abs_shap" else "mean_shap"
#   
#   # rank features by integrated SHAP across time, using across folds
#   feature_rank <- fold_df |>
#     dplyr::arrange(fold, feature, time) |>
#     dplyr::group_by(fold, feature) |>
#     dplyr::summarise(
#       integrated = if (dplyr::n() > 1) {
#         vals <- .data[[value_col]]
#         sum(diff(time) * (head(vals, -1) + tail(vals, -1)) / 2)
#       } else {
#         .data[[value_col]][1]
#       },
#       .groups = "drop"
#     ) |>
#     dplyr::group_by(feature) |>
#     dplyr::summarise(
#       rank_score = mean(integrated, na.rm = TRUE),
#       .groups = "drop"
#     )
#   
#   if (absolute_values) {
#     feature_rank <- feature_rank |>
#       dplyr::arrange(dplyr::desc(rank_score))
#   } else {
#     feature_rank <- feature_rank |>
#       dplyr::arrange(dplyr::desc(abs(rank_score)))
#   }
#   
#   feature_rank <- feature_rank |>
#     dplyr::slice_head(n = top_n)
#   
#   keep_features <- feature_rank$feature
#   
#   plot_df <- fold_df |>
#     dplyr::filter(feature %in% keep_features) |>
#     dplyr::group_by(feature, time) |>
#     dplyr::summarise(
#       mean = mean(.data[[value_col]], na.rm = TRUE),
#       sd = stats::sd(.data[[value_col]], na.rm = TRUE),
#       n = dplyr::n(),
#       se = sd / sqrt(n),
#       lower = mean - zcrit * se,
#       upper = mean + zcrit * se,
#       .groups = "drop"
#     )
#   
#   plot_df$feature <- factor(
#     plot_df$feature,
#     levels = keep_features
#   )
#   
#   p <- ggplot2::ggplot(
#     plot_df,
#     ggplot2::aes(x = time, y = mean, colour = feature, fill = feature)
#   ) +
#     ggplot2::geom_ribbon(
#       ggplot2::aes(ymin = lower, ymax = upper),
#       alpha = 0.15,
#       linewidth = 0,
#       show.legend = FALSE
#     ) +
#     ggplot2::geom_line(linewidth = 0.9) +
#     ggplot2::theme_bw() +
#     ggplot2::labs(
#       x = "Time",
#       y = if (absolute_values) "Mean |SHAP|" else "Mean SHAP",
#       title = if (absolute_values) {
#         "|SHAP| across time"
#       } else {
#         "SHAP across time"
#       }
#     )
#   if (!is.null(color_map)) {
#     # ensure names match features
#     if (is.null(names(color_map))) {
#       stop("color_map must be a named vector with feature names")
#     }
#     p <- p +
#       ggplot2::scale_color_manual(values = color_map) +
#       ggplot2::scale_fill_manual(values = color_map) 
#   }
#   
#   if (!absolute_values) {
#     p <- p + ggplot2::geom_hline(yintercept = 0, linetype = 2)
#   }
#   
#   print(p + theme(plot.title = element_text(hjust = 0.5)))
#   
#   invisible(list(
#     fold_values = fold_df,
#     feature_rank = feature_rank,
#     summary = plot_df,
#     plot = p
#   ))
# }

plot_shap_time <- function(
    out_root = "../BenchResults",
    dataset,
    model,
    outer_folds = 5,
    cause = 1,
    top_n = 10,
    ci_level = 0.95,
    absolute_values = FALSE,
    color_map = NULL,
    stratify = FALSE
) {
  zcrit <- qnorm(1 - (1 - ci_level) / 2)
  
  
  shap_files <- file.path(
    out_root,
    dataset,
    model,
    paste0("outer_", seq_len(outer_folds)),
    paste0("best_shap_cause_", cause, ".rds")
  )
  
  shap_files <- shap_files[file.exists(shap_files)]
  
  if (length(shap_files) == 0) {
    stop("No SHAP files found.")
  }
  
  fold_df <- lapply(seq_along(shap_files), function(fold_idx) {
    
    shap_file <- shap_files[[fold_idx]]
    fold_dir <- dirname(shap_file)
    
    shap_list <- readRDS(shap_file)
    shap_list <- Filter(Negate(is.null), shap_list)
    
    if (length(shap_list) == 0) {
      stop("All SHAP entries are NULL in: ", shap_file)
    }
    
    feature_names <- shap_list[[1]]$feature_names
    times <- as.numeric(shap_list[[1]]$times)
    
    arrs <- lapply(shap_list, function(z) z$shap_values)
    dims0 <- dim(arrs[[1]])
    
    shap_arr <- array(
      unlist(arrs),
      dim = c(dims0[1], dims0[2], dims0[3], length(arrs))
    )
    
    shap_vals <- apply(shap_arr, c(1, 2, 3), mean, na.rm = TRUE)
    
    n_explain <- dim(shap_vals)[1]
    
    if (stratify) {
      ids_path <- list.files(
        file.path(fold_dir, "cifshap_ids"),
        pattern = paste0("explain_ids_.*_cause_", cause, "\\.csv$"),
        full.names = TRUE
      )
      
      test_path  <- file.path(
        out_root,
        dataset,
        paste0("outer_", fold_idx),
        "test.parquet"
      )
      if (!file.exists(test_path)) {
        stop("Missing test.parquet in: ", fold_dir)
      }
      
      if (length(ids_path) == 0) {
        stop("Missing explain ID file in: ", file.path(fold_dir, "cifshap_ids"))
      }
      
      ids_df <- read.csv(ids_path[1], stringsAsFactors = FALSE)
      test_df <- as.data.frame(arrow::read_parquet(test_path))
      
      if (!("row_id" %in% names(ids_df))) {
        names(ids_df)[1] <- "row_id"
      }
      
      if (!all(c("row_id", "event") %in% names(test_df))) {
        stop("test.parquet must contain row_id and event.")
      }
      
      event_map <- test_df[, c("row_id", "event")]
      
      ids_df$row_id <- as.character(ids_df$row_id)
      event_map$row_id <- as.character(event_map$row_id)
      
      strat_df <- dplyr::left_join(ids_df, event_map, by = "row_id")
      
      if (nrow(strat_df) != n_explain) {
        stop(
          "Number of explained IDs does not match SHAP dimension: ",
          nrow(strat_df), " IDs vs ", n_explain, " SHAP rows."
        )
      }
      
      strata <- strat_df$event
    } else {
      strata <- rep("all", n_explain)
    }
    
    value_name <- if (absolute_values) "mean_abs_shap" else "mean_shap"
    
    out_list <- lapply(unique(strata), function(ev) {
      idx <- which(strata == ev)
      
      if (absolute_values) {
        mean_vals <- apply(abs(shap_vals[idx, , , drop = FALSE]), c(2, 3), mean, na.rm = TRUE)
      } else {
        mean_vals <- apply(shap_vals[idx, , , drop = FALSE], c(2, 3), mean, na.rm = TRUE)
      }
      
      if (is.null(dim(mean_vals))) {
        mean_vals <- matrix(mean_vals, ncol = 1)
      }
      
      rownames(mean_vals) <- feature_names
      colnames(mean_vals) <- as.character(times)
      
      out <- as.data.frame(as.table(mean_vals), stringsAsFactors = FALSE) |>
        dplyr::rename(feature = Var1, time = Var2, value = Freq) |>
        dplyr::mutate(
          time = as.numeric(time),
          fold = fold_idx,
          event = ev
        )
      
      names(out)[names(out) == "value"] <- value_name
      out
    })
    
    dplyr::bind_rows(out_list)
  }) |>
    dplyr::bind_rows()
  
  value_col <- if (absolute_values) "mean_abs_shap" else "mean_shap"
  
  feature_rank <- fold_df |>
    dplyr::arrange(fold, feature, time) |>
    dplyr::group_by(fold, feature) |>
    dplyr::summarise(
      integrated = if (dplyr::n() > 1) {
        vals <- .data[[value_col]]
        sum(diff(time) * (head(vals, -1) + tail(vals, -1)) / 2)
      } else {
        .data[[value_col]][1]
      },
      .groups = "drop"
    ) |>
    dplyr::group_by(feature) |>
    dplyr::summarise(
      rank_score = mean(integrated, na.rm = TRUE),
      .groups = "drop"
    )
  
  if (absolute_values) {
    feature_rank <- feature_rank |>
      dplyr::arrange(dplyr::desc(rank_score))
  } else {
    feature_rank <- feature_rank |>
      dplyr::arrange(dplyr::desc(abs(rank_score)))
  }
  
  feature_rank <- feature_rank |>
    dplyr::slice_head(n = top_n)
  
  keep_features <- feature_rank$feature
  
  group_vars <- if (stratify) c("event", "feature", "time") else c("feature", "time")
  
  plot_df <- fold_df |>
    dplyr::filter(feature %in% keep_features) |>
    dplyr::group_by(dplyr::across(dplyr::all_of(group_vars))) |>
    dplyr::summarise(
      mean = mean(.data[[value_col]], na.rm = TRUE),
      sd = stats::sd(.data[[value_col]], na.rm = TRUE),
      n = dplyr::n(),
      se = sd / sqrt(n),
      lower = mean - zcrit * se,
      upper = mean + zcrit * se,
      .groups = "drop"
    )
  
  plot_df$feature <- factor(plot_df$feature, levels = keep_features)
  
  p <- ggplot2::ggplot(
    plot_df,
    ggplot2::aes(x = time, y = mean, colour = feature, fill = feature)
  ) +
    ggplot2::geom_ribbon(
      ggplot2::aes(ymin = lower, ymax = upper),
      alpha = 0.15,
      linewidth = 0,
      show.legend = FALSE
    ) +
    ggplot2::geom_line(linewidth = 0.9) +
    ggplot2::theme_bw() +
    ggplot2::labs(
      x = "Time",
      y = if (absolute_values) "Mean |SHAP|" else "Mean SHAP",
      title = if (absolute_values) "|SHAP| across time" else "SHAP across time"
    )
  
  if (stratify) {
    p <- p + ggplot2::facet_wrap(~ event)
  }
  
  if (!is.null(color_map)) {
    if (is.null(names(color_map))) {
      stop("color_map must be a named vector with feature names")
    }
    p <- p +
      ggplot2::scale_color_manual(values = color_map) +
      ggplot2::scale_fill_manual(values = color_map)
  }
  
  if (!absolute_values) {
    p <- p + ggplot2::geom_hline(yintercept = 0, linetype = 2)
  }
  
  print(p + ggplot2::theme(plot.title = ggplot2::element_text(hjust = 0.5)))
  
  invisible(list(
    fold_values = fold_df,
    feature_rank = feature_rank,
    summary = plot_df,
    plot = p
  ))
}
