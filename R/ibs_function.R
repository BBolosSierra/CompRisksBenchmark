# ### wrapper for riskRegression ibs that it is used
# ### by the python models to choose best
# ### hyperparameters.
#
#
# ibs_from_r <- function(out, e_va, t_va, times, causes,
#                             time_col   = "time",
#                             status_col = "event",
#                             cens.method = "ipcw",
#                             cens.model  = "km",
#                             cens.code   = 0) {
# 
#   suppressPackageStartupMessages({
#     library(riskRegression)
#     library(foreach)
#     library(data.table)
#   })
# 
#   d  <- dim(out)
#   n  <- d[1]; K <- d[2]; Tm <- d[3]
# 
#   test = data.frame(time = t_va, event = e_va)
# 
#   test[[time_col]]   <- as.numeric(test[[time_col]])
#   test[[status_col]] <- as.integer(test[[status_col]])
# 
#   # prevent factor/label surprises
#   stopifnot(is.numeric(test[[time_col]]))
#   stopifnot(is.integer(test[[status_col]]))
# 
#   print(table(test[[status_col]], useNA="ifany"))
# 
#   print("Times issues")
# 
#   f <- as.formula(sprintf("Hist(%s, %s) ~ 1", time_col, status_col))
# 
#   ibs_vec <- numeric(length(causes))
# 
#   for (i in seq_along(causes)) {
#     k <- causes[i]
# 
#     tmax_k <- suppressWarnings(max(test[[time_col]][test[[status_col]] == k], na.rm=TRUE))
#     print(c(k=k, tmax_k=tmax_k, n_events=sum(test[[status_col]]==k, na.rm=TRUE)))
# 
#     M <- out[, i, ]
#     dim(M) <- c(n, Tm)
#     storage.mode(M) <- "double"
#     colnames(M) <- as.character(times)
# 
#     model_name <- paste0("cif_cause_", k)
#     preds_list <- setNames(list(M), model_name)
# 
#     print("reached")
#     #sc <- tryCatch(
# 
#     A <- head(M, n=100)
#     preds_list <- setNames(list(A), model_name)
#     test <- head(test,n=100)
# 
#     print(length(unique(times)))
#     print(times)
# 
#     sc <- riskRegression::Score(
#       object      = preds_list,
#       formula     = f,
#       data        = test,
#       metrics     = "brier",
#       summary     = "ibs",
#       plots       = NULL,
#       keep        = NULL,
#       times       = times,
#       cause       = k,
#       cens.method = cens.method,
#       cens.model  = cens.model,
#       split.method = "none",
#       se.fit      = FALSE,
#       conf.int    = FALSE,
#       contrasts   = FALSE,
#       progress.bar = NULL,
#       verbose     = -1,
#       censoring.save.memory = TRUE
#     )#,
#       # error = function(e) {
#       #   cat("\n[rg_ibs_function] Error in Score()\n")
#       #   cat("cause:", k, "\n")
#       #   cat("dim(out):", paste(dim(out), collapse = " x "), "\n")
#       #   cat("dim(M):",   paste(dim(M),   collapse = " x "), "\n")
#       #   cat("head(test):\n")
#       #   print(utils::head(test))
#       #   cat("times (length):", length(times), "\n")
#       #   cat("message:", conditionMessage(e), "\n")
#       #   stop(e)
#       # }
#     #)
# 
#     # extract scalar, avoid printing sc
#     ibs_val <- sc$Brier$score[sc$Brier$score$model == model_name, "IBS"]
#     ibs_vec[i] <- as.numeric(ibs_val)
# 
#     rm(sc); gc(FALSE)
#   }
# 
#   ibs_vec
# }

# library(riskRegression)
# library(lava)
# 
# set.seed(18)
# learndat <- sampleData(48,outcome="binary")
# testdat <- sampleData(40,outcome="binary")
# lr1 = glm(Y~X1+X2+X7+X9,data=learndat,family=binomial)
# lr2 = glm(Y~X3+X5,data=learndat,family=binomial)
# print(lr2)
# x <- riskRegression::Score(
#   list("LR(X1+X2+X7+X9)"=lr1, "LR(X3+X5)"=lr2),
#   formula = Y ~ 1,
#   data = testdat,
#   metrics = c("auc","brier"),
#   se.fit = FALSE,
#   conf.int = FALSE,
#   contrasts = FALSE,
#   progress.bar = FALSE,
#   verbose = -1
# )
#print(x)
#print(x)

ibs_from_r <- function(out, e_va, t_va, times, causes,
                       time_col   = "time",
                       status_col = "event",
                       cens.method = "ipcw",
                       cens.model  = "km",
                       cens.code   = 0,
                       force_sequential = TRUE,
                       quiet = TRUE,
                       log_file = NULL,
                       debug = FALSE,
                       debug_n = 5) {
  
  suppressPackageStartupMessages({
    library(riskRegression)
    library(prodlim)
    library(foreach)
    library(data.table)
    library(survival)
  })
  
  if (isTRUE(force_sequential)) {
    foreach::registerDoSEQ()
    data.table::setDTthreads(1L)
    if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
      RhpcBLASctl::blas_set_num_threads(1L)
      RhpcBLASctl::omp_set_num_threads(1L)
    }
  }
  
  log <- function(...) {
    msg <- paste0(paste(..., collapse = ""), "\n")
    if (!is.null(log_file)) {
      cat(msg, file = log_file, append = TRUE)
    } else if (!isTRUE(quiet)) {
      cat(msg)
    }
  }
  
  d <- dim(out)
  if (length(d) != 3L) stop("`out` must be a 3D array (n, K, T).")
  n  <- d[1]; K <- d[2]; Tm <- d[3]
  log("dim(out) = ", paste(d, collapse = " x "))
  
  if (length(times) != Tm) stop("length(times) must equal dim(out)[3].")
  if (length(causes) != K) stop("length(causes) must equal dim(out)[2].")
  
  times <- as.numeric(times)
  ord <- order(times)
  if (any(ord != seq_along(times))) {
    out <- out[, , ord, drop = FALSE]
    times <- times[ord]
  }
  if (any(duplicated(times))) stop("`times` must be unique.")
  
  test <- data.frame(
    time  = as.numeric(t_va),
    event = as.integer(e_va)
  )
  names(test) <- c(time_col, status_col)
  
  log("head(test):\n"); log(paste(capture.output(utils::head(test, debug_n)), collapse = "\n"), "\n")
  log("event table:\n"); log(paste(capture.output(table(test[[status_col]], useNA="ifany")), collapse = "\n"), "\n")
  log("times head: ", paste(utils::head(times, debug_n), collapse = ", "))
  
  f <- as.formula(sprintf("Hist(%s, %s) ~ 1", time_col, status_col))
  
  # quiet but still keep logging
  run_quiet <- function(expr) {
    if (!isTRUE(quiet)) return(eval.parent(substitute(expr)))
    res <- NULL
    invisible(capture.output({
      res <- withCallingHandlers(
        eval.parent(substitute(expr)),
        warning = function(w) invokeRestart("muffleWarning")
      )
    }))
    res
  }
  
  ibs_mat <- matrix(NA_real_, nrow = length(causes), ncol = length(times),
                    dimnames = list(as.character(causes), as.character(times)))
  
  for (i in seq_len(K)) {
    k <- as.integer(causes[i])
    log("\n--- cause = ", k, " (index ", i, "/", K, ") ---\n")
    
    M <- out[, i, , drop = FALSE]
    dim(M) <- c(n, Tm)
    M <- as.matrix(M)
    storage.mode(M) <- "double"
    colnames(M) <- format(times, scientific = FALSE, trim = TRUE)
    
    log("dim(M) = ", paste(dim(M), collapse = " x "))
    log("range(M) = ", paste(range(M, finite=TRUE), collapse = " .. "))
    
    model_name <- paste0("cif_cause_", k)
    preds_list <- setNames(list(M), model_name)
    
    sc <- run_quiet(
      riskRegression::Score(
        object      = preds_list,
        formula     = f,
        data        = test,
        metrics     = "brier",
        summary     = "ibs",
        times       = times,
        cause       = k,
        cens.method = cens.method,
        cens.model  = cens.model,
        cens.code   = cens.code,
        split.method = "none",
        se.fit       = FALSE,
        conf.int     = FALSE,
        progress.bar = FALSE,
        verbose      = 0,
        censoring.save.memory = TRUE,
        keep  = NULL,
        plots = NULL
      )
    )
    
    ibs_val <- sc$Brier$score[model == model_name, IBS] 
    ibs_mat[i, ] <- as.numeric(ibs_val)
    
    log("IBS = ", paste(signif(ibs_val, 8), collapse = ", "))

    rm(sc, score_tbl, M, preds_list); gc(FALSE)
  }
  
  if (isTRUE(debug)) {
    out_slice <- out[1:min(n,debug_n), 1:min(K,debug_n), 1:min(Tm,debug_n), drop=FALSE]
    return(list(
      ibs = ibs_mat,
      debug = list(
        dim_out = d,
        dim_slice = dim(out_slice),
        times_head = utils::head(times, debug_n),
        causes = causes,
        test_head = utils::head(test, debug_n),
        event_table = table(test[[status_col]], useNA="ifany")
      )
    ))
  }
  
  ibs_mat
}
