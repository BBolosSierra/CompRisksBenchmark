if (!requireNamespace("riskRegression", quietly = TRUE))
  stop("Please install 'riskRegression'.")
if (!requireNamespace("prodlim", quietly = TRUE))
  stop("Please install 'prodlim'.")

register_cr_model(
  key = "csCPH",
  
  ## First action is to fit the model
  fit = function(x, y_time, y_event, args = list(), ...) {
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
    
    #we fit all causes separately, CSC is not a joined mo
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
  predict_cif = function(fit_obj, x_new, times, product.limit = TRUE) {

    x_new <- as.data.frame(x_new)
    times <- as.numeric(times)
    n   <- nrow(x_new)
    K   <- length(fit_obj$causes)
    Tm  <- length(times)
    out <- array(0, dim = c(n, K, Tm))

    for (j in seq_len(K)) {
      k  <- fit_obj$causes[j]

      pj <- riskRegression::predictRisk(
        fit_obj$fits[[j]],
        newdata = x_new,
        times   = times,
        cause   = k,
        #product.limit = product.limit # THIS GIVES PROBLEMS DOWNSTREAM...
      )

      out[, j, ] <- as.matrix(pj)
    }

    out
  },
  
  extract_coefficients = function(fit_obj) {
    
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
  
  extract_importance = function(
    fit_obj, x_te, t_te, e_te, times,
    causes, cause_of_interest, seed, n_repeats = 5L, ...
  ) {
    extract_perm_ibs(
      mdl = get_cr_model("csCPH"),
      fit_obj = fit_obj,
      x_te = x_te,
      t_te = t_te,
      e_te = e_te,
      times = times,
      causes = causes,
      cause_of_interest = cause_of_interest,
      n_repeats = n_repeats,
      seed = seed, ...
    )
  },
  
  extract_cifshap_t = function(fit_obj, x_background, x_explain, times,
                               cause_of_interest, nsamples = 100, seed = 1, ...) {
    extract_cifshap_t_kernel(
      mdl = get_cr_model("csCPH"),
      fit_obj = fit_obj,
      x_background = x_background,
      x_explain = x_explain,
      times = times,
      cause_of_interest = cause_of_interest,
      nsamples = nsamples,
      seed = seed, ...
    )
  },
  
  info = function() list(
    name         = "Cause-specific Cox PH — riskRegression::CSC",
    supports     = "CIF",
    extracts_coefficients = TRUE,
    extracts_importance = TRUE, 
    extracts_cifshap_t = TRUE,
    needs_tuning = FALSE,
    default_grid = function() tibble::tibble() 
  )
)
