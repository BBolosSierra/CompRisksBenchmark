
if (!requireNamespace("randomForestSRC", quietly = TRUE))
  stop("Please install 'randomForestSRC'.")
if (!requireNamespace("survival", quietly = TRUE))
  stop("Please install 'survival'.")

register_cr_model(
  key = "RSF",
  
  ## First action is to fit the model
  fit = function(x, y_time, y_event, args = list()) {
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
    
    ## build the formula for correct fit
    covars <- setdiff(names(dat), c("time","event"))
    f_full <- stats::reformulate(covars, response = NULL)
    f_full <- update(f_full, Surv(time, event) ~ .)

    fits <- randomForestSRC::rfsrc(formula = f_full, 
                          data      = dat,
                          ntree     = ntree,
                          mtry      = mtry,
                          nodesize  = nodesize,
                          splitrule = splitrule, 
                          na.action = "na.impute")
    
    train_times <- fits$time.interest
    structure(list(causes = causes, fits = fits), class = c("cr_model_rsf","cr_model"))
  },
  
  ## Second action is to predict the CIF
  predict_cif = function(fit_obj, x_new, times) {
    
    x_new <- as.data.frame(x_new)
    times <- as.numeric(times)
    # get preedictions
    pr <- randomForestSRC::predict.rfsrc(fit_obj$fit, newdata = x_new,  na.action = "na.impute")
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
  
  info = function() list(
    name = "Random Survival Forest (CR) — randomForestSRC::rfsrc",
    supports = "CIF",
    needs_tuning = TRUE,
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