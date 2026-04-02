if (!requireNamespace("fastcmprsk", quietly = TRUE))
  stop("Please install 'fastcmprsk'.")

register_cr_model(
  key = "FGRP",
  
  fit = function(x, y_time, y_event, args = list(), ...) {
    x <- as.data.frame(x)
    x_cols <- names(x) 
    #browser()
    y_time <- as.numeric(y_time)
    y_event <- as.integer(as.character(y_event))
    causes <- sort(unique(y_event[y_event != 0]))
    
    dat <- data.frame(time = y_time, event = y_event, x, check.names = FALSE)
    covars <- setdiff(names(dat), c("time", "event"))
    penalty          <- if (!is.null(args$penalty)) args$penalty else "LASSO"
    standardize      <- if (!is.null(args$standardize)) args$standardize else TRUE
    alpha            <- if (!is.null(args$alpha)) args$alpha else 0
    lambda <- if (!is.null(args$lambda_seq)) {
      as.numeric(args$lambda_seq)
    } else {
      stop("FGRP: lambda_seq must be provided by grid for nested CV (scalar).")
    }
    
    fits <- lapply(causes, function(k) {
      frm_k <- as.formula(
        paste0(
          "fastcmprsk::Crisk(time, event, cencode=0, failcode=", k, ") ~ ",
          paste(covars, collapse = " + ")
        )
      )
      # testing each lambda in list though cv 
      fp <- fastcmprsk::fastCrrp(
        formula          = frm_k,
        data             = dat,
        penalty          = penalty,
        nlambda          = 1,
        lambda           = lambda,
        standardize      = standardize,
        alpha            = alpha
      )
      
      if (!is.null(fp[["coef"]]) && length(fp[["coef"]]) == length(x_cols)) {
        cf <- as.vector(fp[["coef"]])
        names(cf) <- x_cols
        fp[["coef"]] <- cf
      }
      
      list(fp = fp)
    })

    
    structure(list(causes = causes, fits = fits, x_cols = x_cols), class = c("cr_model_fgrp", "cr_model"))
  },
  
  predict_cif = function(fit_obj, x_new, times, ...) {
    x_new <- as.data.frame(x_new)
    times <- as.numeric(times)
    
    n <- nrow(x_new)
    K <- length(fit_obj$causes)
    out <- array(0, dim = c(n, K, length(times)))

    for (k in seq_len(K)) {
      #browser()
      ## fastcmprsk does not calculate the cifs... 
      ## 1) use lasso and remove variables
      ## 2) fit an unpenalised one, but I do not think this is correct
      ## 3) do it manually? 
      
      # just as in cmprsk package 1 - exp(-H(t)) where H(t) is the estimated 
      # cumulative subdistribution hazard
      
      fp  <- fit_obj$fits[[k]]$fp
      df  <- x_new
      
      X <- df[!names(df) %in% c("time", "event", "row_id")]
      X <- as.matrix(X)
      
      beta  <- as.vector(fp[["coef"]]) 
      bfitj <- fp[["breslowJump"]][[2]] 
      tt    <- as.vector(fp[["uftime"]])
      
      # print(ncol(X) == length(beta))
      # print(length(tt) == length(bfitj))
      
      # baseline
      H0 <- cumsum(bfitj) 
      
      # just for the times that we want
      H0_times <- stats::approx(
        x = tt,
        y = H0,
        xout = times,
        method = "constant",
        f = 0,
        rule = 2
      )$y
      
      # lp
      eta <- drop(X %*% beta) 
      # hazards
      lhat <- as.matrix(H0_times) %*% t(exp(eta))
      # cif
      cif <- t(1 - exp(-lhat))
      
      #cif_df <- data.frame(t(cif))
      #colnames(cif_df) <- tt
      
      out[, k, ] <- cif
    
    }
    out
  },
  
  extract_coefficients = function(fit_obj) {
    get_nm <- function(fp, p) {
      nm <- names(fp[["coef"]])
      if (is.null(nm)) nm <- fp[["coefnames"]]
      if (is.null(nm)) nm <- fp[["varnames"]]
      if (is.null(nm)) nm <- paste0("V", seq_len(p))
      nm
    }
    
    res <- lapply(seq_along(fit_obj$causes), function(i) {
      fp   <- fit_obj$fits[[i]]$fp
      beta <- as.vector(fp[["coef"]])
      nm   <- get_nm(fp, length(beta))
      
      data.frame(cause = fit_obj$causes[[i]], col = nm, imprt = beta,
                 stringsAsFactors = FALSE)
    })
    
    do.call(rbind, res)
  },
  
  extract_importance = function(
    fit_obj, x_te, t_te, e_te, times,
    causes, cause_of_interest, seed, n_repeats = 5L
  ) {
    extract_perm_ibs(
      mdl = get_cr_model("FGRP"),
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
      mdl = get_cr_model("FGRP"),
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
    name = "Penalized Fine-Gray — fastcmprsk::fastCrrp (predict via predict.fcrr)",
    extracts_coefficients = TRUE, 
    extracts_importance = TRUE,
    extracts_cifshap_t = TRUE,
    supports = "CIF",
    needs_tuning = TRUE,
    default_grid = function() tibble::tibble(
      penalty = "LASSO",
      lambda_seq = exp(seq(log(1), log(1e-4), length.out = 50))
    )
  )
)

    
    
    
    