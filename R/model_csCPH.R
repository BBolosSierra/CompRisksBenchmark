if (!requireNamespace("riskRegression", quietly = TRUE))
  stop("Please install 'riskRegression'.")
if (!requireNamespace("prodlim", quietly = TRUE))
  stop("Please install 'prodlim'.")

register_cr_model(
  key = "csCPH",
  
  ## First action is to fit the model
  fit = function(x, y_time, y_event, args = list()) {
    x       <- as.data.frame(x)
    y_time  <- as.numeric(y_time)
    y_event <- as.integer(as.character(y_event))
    causes <- sort(unique(y_event[y_event != 0]))
    
    dat <- data.frame(time = as.numeric(y_time), 
                      event = as.integer(y_event), 
                      x, check.names = FALSE)
    
    ## build the formula for correct fit
    covars <- setdiff(names(dat), c("time", "event"))
    f_full <- stats::reformulate(covars, response = NULL)
    f_full <- update(f_full, prodlim::Hist(time, event) ~ .)
    
    # we fit all causes separately, CSC is not a joined mo
    fits <- lapply(causes, function(k) {
      riskRegression::CSC(
        formula = f_full,
        data    = dat,
        cause   = k
      )
    })

    structure(
      list(causes = causes, fits = fits),
      class = c("cr_model_csCPH", "cr_model")
    )
  },
  
  ## Second action is to predict the CIF
  predict_cif = function(fit_obj, x_new, times) {
    
    x_new <- as.data.frame(x_new)
    times <- as.numeric(times)
    n   <- nrow(x_new)
    K   <- length(fit_obj$causes)
    Tm  <- length(times)
    out <- array(0, dim = c(n, K, Tm))
    
    for (j in seq_len(K)) {
      k  <- fit_obj$causes[j]
      #browser()
      pj <- riskRegression::predictRisk(
        fit_obj$fits[[j]],
        newdata = x_new,
        times   = times,
        cause   = k, 
        product.limit = FALSE
      )

      out[, j, ] <- as.matrix(pj)
    }
    
    out
  },
  
  extract_importance = function(fit_obj) {
    
    res <- lapply(seq_along(fit_obj$causes), function(i) {

      model_name <- sprintf("Cause %s", i)
      fp <- fit_obj$fits[[i]]$models[[model_name]]
      
      beta <- fp$coefficients
      
      data.frame(
        cause = fit_obj$causes[[i]],
        col   = names(beta),
        imprt = as.vector(beta),
        stringsAsFactors = FALSE
      )
    })
    
    do.call(rbind, res)
  },
  
  info = function() list(
    name         = "Cause-specific Cox PH — riskRegression::CSC",
    supports     = "CIF",
    needs_tuning = FALSE,
    default_grid = function() tibble::tibble() 
  )
)
