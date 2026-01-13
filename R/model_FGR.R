
if (!requireNamespace("riskRegression", quietly = TRUE))
  stop("Please install 'riskRegression'.")
if (!requireNamespace("prodlim", quietly = TRUE))
  stop("Please install 'prodlim'.")


register_cr_model(
  key = "FGR",
  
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
    
    ## build the formula for correct fit
    covars <- setdiff(names(dat), c("time","event"))
    f_full <- stats::reformulate(covars, response = NULL)
    f_full <- update(f_full, prodlim::Hist(time, event) ~ .)
    
    fits <- lapply(causes, function(k) {
      riskRegression::FGR(f_full, 
                          data = dat,
                          cause = k)
    })
    structure(list(causes = causes, fits = fits), class = c("cr_model_fgr","cr_model"))
  },
  
  ## Second action is to predict the CIF
  predict_cif = function(fit_obj, x_new, times) {
    
    x_new <- as.data.frame(x_new)
    times <- as.numeric(times)
    n <- nrow(x_new)
    K <- length(fit_obj$causes)
    Tm <- length(times)
    out <- array(0, dim = c(n, K, Tm))
    
    for (j in seq_len(K)) {
      pj <- riskRegression::predictRisk(fit_obj$fits[[j]], 
                                        newdata = x_new,
                                        times = times)
      #browser()
      out[, j, ] <- as.matrix(pj)
    }
    # cifs
    out 
  },
  ## Third some info
  info = function() list(
    name = "Fine-Gray (riskRegression::FGR)",
    supports = "CIF",
    # FGR does not need tunning or grid
    needs_tuning = FALSE,
    default_grid = function() tibble::tibble()
  )
)
