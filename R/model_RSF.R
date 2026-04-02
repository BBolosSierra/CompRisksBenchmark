
if (!requireNamespace("randomForestSRC", quietly = TRUE))
  stop("Please install 'randomForestSRC'.")
if (!requireNamespace("survival", quietly = TRUE))
  stop("Please install 'survival'.")
if (!requireNamespace("kernelshap", quietly = TRUE))
  stop("Please install 'kernelshap'.")

register_cr_model(
  key = "RSF",
  
  ## First action is to fit the model
  fit = function(x, y_time, y_event, args = list(), ...) {
    x <- as.data.frame(x)
    y_time <- as.numeric(y_time)
    # causes
    y_event = as.integer(as.character(y_event))
    causes <- sort(unique(y_event[y_event != 0]))
    
    dat <- data.frame(time = as.numeric(y_time), 
                      event = as.integer(y_event), 
                      x, check.names = FALSE)
    
    # hyperparameters using defaults if not given
    # Number of trees grown
    ntree     <- if (!is.null(args$ntree)) args$ntree else 500L
    # Number of variables randomly selected at each node.
    mtry      <- if (!is.null(args$mtry)) args$mtry else NULL
    # Minimum terminal node size.
    nodesize  <- if (!is.null(args$nodesize)) args$nodesize else NULL
    # Split rule "logrankCR" (default): Gray's test-based weighted log-rank splitting.
    splitrule <- if (!is.null(args$splitrule)) args$splitrule else "logrankCR"
    # time constrain, shall we use times here? or later?
    #ntime     <- if (!is.null(args$ntime)) args$ntime else 150
    
    dots <- list(...)
    na.action <- if (!is.null(dots$na.action)) dots$na.action else "na.impute"
    nimpute   <- if (!is.null(dots$nimpute)) dots$nimpute else 1
    
    ## build the formula for correct fit
    covars <- setdiff(names(dat), c("time","event"))
    f_full <- stats::reformulate(covars, response = NULL)
    f_full <- update(f_full, Surv(time, event) ~ .)
    #browser()
    
    # These do not work... since they are not yet linked to predict_cif
    #na.action     <- if (!is.null(args$na.action)) args$na.action else "na.impute"
    #nimpute       <- if (!is.null(args$nimpute)) args$nimpute  else 1

    fits <- randomForestSRC::rfsrc(formula = f_full, 
                          data       = dat,
                          ntree      = ntree,
                          mtry       = mtry,
                          nodesize   = nodesize,
                          splitrule  = splitrule, 
                          na.action  = na.action, 
                          nimpute    = nimpute)
    
    train_times <- fits$time.interest
    structure(list(causes = causes, fits = fits), class = c("cr_model_rsf","cr_model"))
  },
  
  ## Second action is to predict the CIF
  predict_cif = function(fit_obj, x_new, times, ...) {
    
    dots <- list(...)
    na.action <- if (!is.null(dots$na.action)) dots$na.action else "na.impute"
    
    x_new <- as.data.frame(x_new)
    times <- as.numeric(times)
    # get preedictions
    pr <- randomForestSRC::predict.rfsrc(fit_obj$fits, newdata = x_new,  na.action = na.action)
    train_t <- pr$time.interest
    n <- nrow(x_new)
    K <- length(fit_obj$causes)
    Tm <- length(times)
    #browser()
    out <- array(0, dim = c(n, K, Tm))
    for (k in seq_len(K)) {
      # matrix n x ntimes for cause k
      cif_mat <- pr$cif[ , , k, drop = FALSE]
      #browser()
      cif_mat <- as.matrix(cif_mat[,,1])
      for (i in seq_len(n)) {
        # we can approximate it to times?
        out[i, k, ] <- stats::approx(x = train_t,
                                     y = cif_mat[i, ],
                                     xout = times,
                                     rule = 2,
                                     ties = "ordered")$y
      }
    }
    # the cifs
    out 
  },
  
  # extract_importance = function(fit_obj) {
  # 
  #   imprt <- fit_obj$fit$importance
  #   if (is.null(imprt)) return(NULL)
  #   
  #   imprt <- as.matrix(imprt) 
  #   cols <- rownames(imprt)
  #   if (is.null(cols)) cols <- paste0("V", seq_len(nrow(imprt)))
  #   
  #   causes <- colnames(imprt)
  #   causes <- suppressWarnings(as.integer(sub("^event\\.", "", causes)))
  #   
  #   res <- lapply(seq_len(ncol(imprt)), function(j) {
  #     data.frame(
  #       cause = causes[[j]],
  #       col   = cols,
  #       imp   = as.numeric(imprt[, j]),
  #       stringsAsFactors = FALSE
  #     )
  #   })
  #   
  #   do.call(rbind, res)
  # }
  
  extract_coefficients <- function(fit_obj) {
    vi <- randomForestSRC::vimp(fit_obj$fit) # permutation VIMP post-fit
    m  <- as.matrix(vi$importance)# rows=features, cols=event.1,event.2,...
    
    feats <- rownames(m); if (is.null(feats)) feats <- fit_obj$x_cols
    causes <- suppressWarnings(as.integer(sub("^event\\.", "", colnames(m))))
    if (anyNA(causes)) causes <- colnames(m)
    
    do.call(rbind, lapply(seq_len(ncol(m)), function(j) {
      data.frame(
        cause = causes[[j]],
        col   = feats,
        imprt = as.numeric(m[, j]),
        stringsAsFactors = FALSE
      )
    }))
  },
  extract_importance = function(
    fit_obj, x_te, t_te, e_te, times,
    causes, cause_of_interest, seed, n_repeats = 5L
  ) {
    extract_perm_ibs(
      mdl = get_cr_model("RSF"),
      fit_obj = fit_obj,
      x_te = x_te,
      t_te = t_te,
      e_te = e_te,
      times = times,
      causes = causes,
      cause_of_interest = cause_of_interest,
      n_repeats = n_repeats,
      seed = seed
    )
  },
  
  extract_cifshap_t = function(fit_obj, x_background, x_explain, times,
                               cause_of_interest, nsamples = 100, seed = 1, ...) {
    extract_cifshap_t_kernel(
      mdl = get_cr_model("RSF"),
      fit_obj = fit_obj,
      x_background = x_background,
      x_explain = x_explain,
      times = times,
      cause_of_interest = cause_of_interest,
      nsamples = nsamples,
      seed = seed,
      ...
    )
  },
  
  
  info = function() list(
    name = "Random Survival Forest (CR) — randomForestSRC::rfsrc",
    supports = "CIF",
    needs_tuning = TRUE,
    extracts_coefficients = TRUE,
    extracts_importance = TRUE,
    extracts_cifshap_t = TRUE,
    imputation = "na.impute",
    nimpute = 1, 
    default_grid = function() {
      tibble::tibble(
        ntree    = 500L,
        nodesize = NULL,
        mtry     = NULL,
        splitrule = "logrankCR"
      )
    }
  )
)