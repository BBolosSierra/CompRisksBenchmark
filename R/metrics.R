
### Clinical Utility plot from Daniele Giardiello
# https://www.bmj.com/content/377/bmj-2021-069249
# https://github.com/survival-lumc/ValidationCompRisks/blob/main/R/stdca.R#L26
ClinicalUtility <- function(data,
                  outcome,
                  ttoutcome,
                  timepoint,
                  predictors,
                  xstart = 0.01,
                  xstop = 0.99,
                  xby = 0.01,
                  ymin = -0.05,
                  probability = NULL,
                  harm = NULL,
                  intervention = FALSE,
                  interventionper = 100,
                  smooth = FALSE,
                  loess.span = 0.10,
                  cmprsk = TRUE, 
                  graph = TRUE,
                  model_colors = NULL, 
                  model_labels = NULL) {

  # ONLY KEEPING COMPLETE CASES
  data <- data[complete.cases(data[c(outcome, ttoutcome, predictors)]), c(outcome, ttoutcome, predictors)]
  data <- data.frame(data)
  # outcome MUST BE CODED AS 0 AND 1
  if ((length(data[!(data[outcome] == 0 | data[outcome] == 1), outcome]) > 0) & cmprsk == FALSE) {
    stop("outcome must be coded as 0 and 1")
  }
  
  # data MUST BE A DATA FRAME
  if (class(data) != "data.frame") {
    stop("Input data must be class data.frame")
  }
  
  # xstart IS BETWEEN 0 AND 1
  if (xstart < 0 | xstart > 1) {
    stop("xstart must lie between 0 and 1")
  }
  
  # xstop IS BETWEEN 0 AND 1
  if (xstop < 0 | xstop > 1) {
    stop("xstop must lie between 0 and 1")
  }
  
  # xby IS BETWEEN 0 AND 1
  if (xby <= 0 | xby >= 1) {
    stop("xby must lie between 0 and 1")
  }
  
  # xstart IS BEFORE xstop
  if (xstart >= xstop) {
    stop("xstop must be larger than xstart")
  }
  
  # STORING THE NUMBER OF PREDICTORS SPECIFIED
  pred.n <- length(predictors)
  
  # IF probability SPECIFIED ENSURING THAT EACH PREDICTOR IS INDICATED AS A T OR F
  if (length(probability) > 0 & pred.n != length(probability)) {
    stop("Number of probabilities specified must be the same as the number of predictors being checked.")
  }
  
  
  # IF harm SPECIFIED ENSURING THAT EACH PREDICTOR HAS A SPECIFIED HARM
  if (length(harm) > 0 & pred.n != length(harm)) {
    stop("Number of harms specified must be the same as the number of predictors being checked.")
  }
  
  # INITIALIZING DEFAULT VALUES FOR PROBABILITES AND HARMS IF NOT SPECIFIED
  if (length(harm) == 0) {
    harm <- rep(0, pred.n)
  }
  if (length(probability) == 0) {
    probability <- rep(TRUE, pred.n)
  }
  
  # THE PREDICTOR NAMES CANNOT BE EQUAL TO all OR none.
  if (length(predictors[predictors == "all" | predictors == "none"])) {
    stop("Prediction names cannot be equal to all or none.")
  }
  
  # CHECKING THAT EACH probability ELEMENT IS EQUAL TO T OR F,
  # AND CHECKING THAT PROBABILITIES ARE BETWEEN 0 and 1
  # IF NOT A PROB THEN CONVERTING WITH A COX REGRESSION
  for (m in 1:pred.n) {
    if (probability[m] != TRUE & probability[m] != FALSE) {
      stop("Each element of probability vector must be TRUE or FALSE")
    }
    if (probability[m] == TRUE & (max(data[predictors[m]]) > 1 | min(data[predictors[m]]) < 0)) {
      stop(paste(predictors[m], "must be between 0 and 1 OR sepcified as a non-probability in the probability option", sep = " "))
    }
    if (probability[m] == FALSE) {
      model <- NULL
      pred <- NULL
      model <- survival::coxph(Surv(data.matrix(data[ttoutcome]), data.matrix(data[outcome])) ~ data.matrix(data[predictors[m]]))
      surv.data <- data.frame(0)
      pred <- data.frame(1 - c(summary(survival::survfit(model, newdata = surv.data), time = timepoint, extend = TRUE)$surv))
      names(pred) <- predictors[m]
      data <- cbind(data[names(data) != predictors[m]], pred)
      print(paste(predictors[m], "converted to a probability with Cox regression. Due to linearity and proportional hazards assumption, miscalibration may occur.", sep = " "))
    }
  }
  
  #########  CALCULATING NET BENEFIT   #########
  N <- dim(data)[1]
  
  # getting the probability of the event for all subjects
  # this is used for the net benefit associated with treating all patients
  if (cmprsk == FALSE) {
    km.cuminc <- survival::survfit(Surv(data.matrix(data[ttoutcome]), data.matrix(data[outcome])) ~ 1)
    pd <- 1 - summary(km.cuminc, times = timepoint, extend = TRUE)$surv
  } else {
    cr.cuminc <- cmprsk::cuminc(data[[ttoutcome]], data[[outcome]])
    pd <- cmprsk::timepoints(cr.cuminc, times = timepoint)$est[1]
  }
  
  # creating dataset that is one line per threshold for the treat all and treat none strategies;
  # CREATING DATAFRAME THAT IS ONE LINE PER THRESHOLD PER all AND none STRATEGY
  nb <- data.frame(seq(from = xstart, to = xstop, by = xby))
  names(nb) <- "threshold"
  interv <- nb
  error <- NULL
  
  nb["all"] <- pd - (1 - pd) * nb$threshold / (1 - nb$threshold)
  nb["none"] <- 0
  
  # CYCLING THROUGH EACH PREDICTOR AND CALCULATING NET BENEFIT
  for (m in 1:pred.n) {
    nb[predictors[m]] <- NA
    
    for (t in 1:length(nb$threshold)) {
      # calculating number of true and false postives;
      px <- sum(data[predictors[m]] > nb$threshold[t]) / N
      if (px == 0) {
        error <- rbind(error, paste(predictors[m], ": No observations with risk greater than ", nb$threshold[t] * 100, "%", sep = ""))
        break
      } else {
        # calculate risk using Kaplan Meier
        if (cmprsk == FALSE) {
          km.cuminc <- survival::survfit(Surv(data.matrix(data[data[predictors[m]] > nb$threshold[t], ttoutcome]), data.matrix(data[data[predictors[m]] > nb$threshold[t], outcome])) ~ 1)
          pdgivenx <- (1 - summary(km.cuminc, times = timepoint, extend = TRUE)$surv)
          if (length(pdgivenx) == 0) {
            error <- rbind(error, paste(predictors[m], ": No observations with risk greater than ", nb$threshold[t] * 100, "% that have followup through the timepoint selected", sep = ""))
            break
          }
          # calculate risk using competing risk
        } else {
          idx <- which(data[[predictors[m]]] > nb$threshold[t])
          
          ## if no subjects above threshold, keep old behaviour
          if (length(idx) == 0L) {
            error <- rbind(
              error,
              paste(
                predictors[m],
                ": No observations with risk greater than ",
                nb$threshold[t] * 100, "%", sep = ""
              )
            )
            break
          }
          
          ## NEW: if all are censored (no event of interest or competing event),
          ## skip this threshold to avoid cmprsk::cuminc blowing up
          if (!any(data[[outcome]][idx] != 0, na.rm = TRUE)) {
            # nothing to estimate: everyone is censored in this high-risk subset
            nb[t, predictors[m]] <- NA_real_
            next
          }
          
          cr.cuminc <- cmprsk::cuminc(
            data[[ttoutcome]][idx],
            data[[outcome]][idx]
          )
          pdgivenx <- cmprsk::timepoints(cr.cuminc, times = timepoint)$est[1]
          if (is.na(pdgivenx)) {
            error <- rbind(
              error,
              paste(
                predictors[m],
                ": No observations with risk greater than ",
                nb$threshold[t] * 100,
                "% that have followup through the timepoint selected",
                sep = ""
              )
            )
            break
          }
        }
        # calculating NB based on calculated risk
        nb[t, predictors[m]] <- pdgivenx * px - (1 - pdgivenx) * px * nb$threshold[t] / (1 - nb$threshold[t]) - harm[m]
      }
    }
    interv[predictors[m]] <- (nb[predictors[m]] - nb["all"]) * interventionper / (interv$threshold / (1 - interv$threshold))
  }
  if (length(error) > 0) {
    print(paste(error, ", and therefore net benefit not calculable in this range.", sep = ""))
  }
  
  # CYCLING THROUGH EACH PREDICTOR AND SMOOTH NET BENEFIT AND INTERVENTIONS AVOIDED
  for (m in 1:pred.n) {
    if (smooth == TRUE) {
      lws <- stats::loess(data.matrix(nb[!is.na(nb[[predictors[m]]]), predictors[m]]) ~ data.matrix(nb[!is.na(nb[[predictors[m]]]), "threshold"]), span = loess.span)
      nb[!is.na(nb[[predictors[m]]]), paste(predictors[m], "_sm", sep = "")] <- lws$fitted
      
      lws <- stats::loess(data.matrix(interv[!is.na(nb[[predictors[m]]]), predictors[m]]) ~ data.matrix(interv[!is.na(nb[[predictors[m]]]), "threshold"]), span = loess.span)
      interv[!is.na(nb[[predictors[m]]]), paste(predictors[m], "_sm", sep = "")] <- lws$fitted
    }
  }
  
  
  # PLOTTING GRAPH IF REQUESTED
  if (graph == TRUE) {
    
    # PLOTTING INTERVENTIONS AVOIDED IF REQUESTED
    if (intervention == TRUE) {
      # initialize the legend label, color, and width using the standard specs of the none and all lines
      legendlabel <- NULL
      legendcolor <- NULL
      legendwidth <- NULL
      legendpattern <- NULL
      
      # getting maximum number of avoided interventions
      ymax <- max(interv[predictors], na.rm = TRUE)
      
      # INITIALIZING EMPTY PLOT WITH LABELS
      plot(
        x = nb$threshold, y = nb$all, type = "n", xlim = c(xstart, xstop), ylim = c(ymin, ymax),
        xlab = "Threshold probability",
        ylab = paste("Net reduction in interventions per", interventionper, "patients")
      )
      
      # PLOTTING INTERVENTIONS AVOIDED FOR EACH PREDICTOR
      for (m in 1:pred.n) {
        if (smooth == TRUE) {
          lines(interv$threshold, data.matrix(interv[paste(predictors[m], "_sm", sep = "")]), col = m, lty = 2)
        } else {
          lines(interv$threshold, data.matrix(interv[predictors[m]]), col = m, lty = 2)
        }
        
        # adding each model to the legend
        legendlabel <- c(legendlabel, predictors[m])
        legendcolor <- c(legendcolor, m)
        legendwidth <- c(legendwidth, 1)
        legendpattern <- c(legendpattern, 2)
      }
    } #else {
      # PLOTTING NET BENEFIT IF REQUESTED
      # initialize the legend label, color, and width using the standard specs of the none and all lines
    #   legendlabel <- c("None", "All")
    #   legendcolor <- c(17, 8)
    #   legendwidth <- c(2, 2)
    #   legendpattern <- c(1, 1)
    #   
    #   # getting maximum net benefit
    #   ymax <- max(nb[names(nb) != "threshold"], na.rm = TRUE)
    #   
    #   # inializing new benfit plot with treat all option
    #   plot(x = nb$threshold, y = nb$all, type = "l", col = 8, lwd = 2, xlim = c(xstart, xstop), ylim = c(ymin, ymax), xlab = "Threshold probability", ylab = "Net benefit")
    #   # adding treat none option
    #   lines(x = nb$threshold, y = nb$none, lwd = 2)
    #   # PLOTTING net benefit FOR EACH PREDICTOR
    #   for (m in 1:pred.n) {
    #     if (smooth == TRUE) {
    #       lines(nb$threshold, data.matrix(nb[paste(predictors[m], "_sm", sep = "")]), col = m, lty = 2)
    #     } else {
    #       lines(nb$threshold, data.matrix(nb[predictors[m]]), col = m, lty = 2)
    #     }
    #     # adding each model to the legend
    #     legendlabel <- c(legendlabel, predictors[m])
    #     legendcolor <- c(legendcolor, m)
    #     legendwidth <- c(legendwidth, 1)
    #     legendpattern <- c(legendpattern, 2)
    #   }
    # }
    # # then add the legend
    # legend("topright", legendlabel, cex = 0.8, col = legendcolor, lwd = legendwidth, lty = legendpattern)
  }
  
  # RETURNING RESULTS
  results <- list()
  results$N <- N
  results$predictors <- data.frame(predictor = predictors,
                                   harm.applied = harm,
                                   probability = probability,
                                   stringsAsFactors = FALSE)
  results$interventions.avoided.per <- interventionper
  results$net.benefit <- nb
  results$interventions.avoided <- interv
  
  # ggplot objects (instead of base)
  if (graph) {
    if (intervention) {
      results$plot <- plot_dca_gg(
        nb = interv,
        predictors = predictors,
        ylab = paste("Net reduction in interventions per", interventionper, "patients"),
        ymin = ymin,
        model_cols = model_colors, 
        model_labels = model_labels
      )
    } else {
      results$plot <- plot_dca_gg(
        nb = nb,
        predictors = predictors,
        ylab = "Net benefit",
        ymin = ymin,
        model_cols = model_colors, 
        model_labels = model_labels
      )
    }
  }
  
  return(results)
}

### Make clinical utility plot a bit prettier
# plot_dca_gg <- function(nb, predictors,
#                         ylab = "Net benefit",
#                         ymin = NULL,
#                         model_cols = NULL,
#                         model_labels = NULL) {
#   
#   stopifnot(requireNamespace("ggplot2", quietly = TRUE))
#   stopifnot(requireNamespace("dplyr", quietly = TRUE))
#   stopifnot(requireNamespace("tidyr", quietly = TRUE))
#   stopifnot(requireNamespace("scales", quietly = TRUE))
#   
#   predictors <- as.character(predictors)
#   
#   extract_model <- function(s) {
#     sub("^cif_cause[0-9]+_(.*)_t[0-9.]+$", "\\1", s)
#   }
#   
#   pred_models <- extract_model(predictors)
#   
#   
#   if (is.null(model_cols)) {
#     model_cols <- c(
#       DeepHit_ibs_fixed  = "#00BA38",
#       DeepHit_ctd_fixed  = "#F8766D",
#       DeepHit_loss_fixed = "#619CFF",
#       DeSurv_fixed       = "#00BA38",
#       DeSurv_earlystop   = "#009E73",
#       DeepHit            = "#B79F00",
#       DeSurv             = "#00BA38",
#       csCPH              = "#F8766D",
#       FGR                = "#00BFC4",
#       FGRP               = "#619CFF",
#       RSF                = "#F564E3"
#     )
#   }
#   
#   model_cols <- unlist(model_cols)
#   
#   if (is.null(model_labels)) {
#     model_labels <- stats::setNames(pred_models, pred_models)
#   }
#   
#   missing_cols <- setdiff(pred_models, names(model_cols))
#   if (length(missing_cols) > 0) {
#     stop("Missing colors for models: ", paste(missing_cols, collapse = ", "))
#   }
#   
#   missing_labels <- setdiff(pred_models, names(model_labels))
#   if (length(missing_labels) > 0) {
#     model_labels <- c(
#       model_labels,
#       stats::setNames(missing_labels, missing_labels)
#     )
#   }
#   
#   label_map <- stats::setNames(
#     unname(model_labels[pred_models]),
#     predictors
#   )
#   
#   pred_labels <- unique(unname(label_map[predictors]))
#   
#   col_map <- c(
#     "Treat none" = "black",
#     "Treat all"  = "grey40",
#     stats::setNames(
#       unname(model_cols[pred_models]),
#       pred_labels
#     )
#   )
#   
#   df <- nb |>
#     dplyr::select(threshold, dplyr::all_of(c("all", "none", predictors))) |>
#     tidyr::pivot_longer(
#       cols = -threshold,
#       names_to = "model_raw",
#       values_to = "y"
#     ) |>
#     dplyr::mutate(
#       model = dplyr::case_when(
#         model_raw == "none" ~ "Treat none",
#         model_raw == "all"  ~ "Treat all",
#         TRUE ~ dplyr::recode(model_raw, !!!label_map)
#       ),
#       model = factor(
#         model,
#         levels = c("Treat none", "Treat all", pred_labels)
#       )
#     )
#   
#   p <- ggplot2::ggplot(df, ggplot2::aes(threshold, y, color = model)) +
#     ggplot2::geom_hline(yintercept = 0, color = "grey70", linewidth = 0.6) +
#     ggplot2::geom_line(linewidth = 0.9, na.rm = TRUE) +
#     ggplot2::scale_x_continuous(labels = scales::percent_format(accuracy = 1)) +
#     ggplot2::scale_color_manual(values = col_map) +
#     ggplot2::theme_bw(base_size = 13) +
#     ggplot2::theme(
#       legend.title = ggplot2::element_blank(),
#       legend.text = ggplot2::element_text(size = 10),
#       legend.position = c(0.98, 0.98),
#       legend.justification = c(1, 1)
#     ) +
#     ggplot2::labs(x = "Threshold probability", y = ylab)
#   
#   if (!is.null(ymin)) {
#     p <- p + ggplot2::coord_cartesian(ylim = c(ymin, NA))
#   }
#   p
# }

### Make clinical utility plot a bit prettier
plot_dca_gg <- function(
    nb,
    predictors,
    ylab = "Net benefit",
    ymin = NULL,
    model_cols = NULL,
    model_labels = NULL
) {
  
  stopifnot(requireNamespace("ggplot2", quietly = TRUE))
  stopifnot(requireNamespace("dplyr", quietly = TRUE))
  stopifnot(requireNamespace("tidyr", quietly = TRUE))
  stopifnot(requireNamespace("scales", quietly = TRUE))
  
  predictors <- as.character(predictors)
  
  # extract model name from:
  extract_model <- function(s) {
    sub("^cif_cause[0-9]+_(.*)_t[0-9.]+$", "\\1", s)
  }
  
  pred_models <- extract_model(predictors)
  
  ### default colors
  if (is.null(model_cols)) {
    model_cols <- c(
      DeepHit_ibs_fixed       = "#00BA38",
      DeepHit_ctd_fixed       = "#F8766D",
      DeepHit_loss_fixed      = "#619CFF",
      DeepHit_ibs_earlystop   = "#FFD700",
      DeepHit_loss_earlystop  = "#E69F00",
      csCPH                   = "#F8766D",
      FGR                     = "#00BFC4",
      FGRP                    = "#619CFF",
      RSF                     = "#F564E3",
      DeepHit                 = "#B79F00",
      DeSurv                  = "#00BA38"
    )
  }
  
  model_cols <- unlist(model_cols)
  
  missing_cols <- setdiff(pred_models, names(model_cols))
  if (length(missing_cols) > 0) {
    stop(
      "Missing colors for models: ",
      paste(missing_cols, collapse = ", ")
    )
  }
  
  missing_labels <- setdiff(pred_models, names(model_labels))
  if (length(missing_labels) > 0) {
    model_labels <- c(
      model_labels,
      stats::setNames(missing_labels, missing_labels)
    )
  }
  
  # map predictor names
  label_map <- stats::setNames(
    unname(model_labels[pred_models]),
    predictors
  )
  
  pred_labels <- unique(unname(label_map[predictors]))
  
  # colors mapped to displayed labels
  col_map <- c(
    "Treat none" = "black",
    "Treat all"  = "grey40",
    stats::setNames(
      unname(model_cols[pred_models]),
      unname(model_labels[pred_models])
    )
  )
  
  # reshape
  df <- nb |>
    dplyr::select(
      threshold,
      dplyr::all_of(c("all", "none", predictors))
    ) |>
    tidyr::pivot_longer(
      cols = -threshold,
      names_to = "model_raw",
      values_to = "y"
    ) |>
    dplyr::mutate(
      model = dplyr::case_when(
        model_raw == "none" ~ "Treat none",
        model_raw == "all"  ~ "Treat all",
        TRUE ~ dplyr::recode(model_raw, !!!label_map)
      ),
      model = factor(
        model,
        levels = unique(c(
          "Treat none",
          "Treat all",
          pred_labels
        ))
      )
    )
  
  ### plot
  p <- ggplot2::ggplot(
    df,
    ggplot2::aes(threshold, y, color = model)
  ) +
    ggplot2::geom_hline(
      yintercept = 0,
      color = "grey70",
      linewidth = 0.6
    ) +
    ggplot2::geom_line(
      linewidth = 0.9,
      na.rm = TRUE
    ) +
    ggplot2::scale_x_continuous(
      labels = scales::percent_format(accuracy = 1)
    ) +
    ggplot2::scale_color_manual(
      values = col_map
    ) +
    ggplot2::theme_bw(base_size = 13) +
    ggplot2::theme(
      legend.title = ggplot2::element_blank(),
      legend.text = ggplot2::element_text(size = 10),
      legend.position = c(0.98, 0.98),
      legend.justification = c(1, 1),
      
      axis.title.x = ggplot2::element_text(size = 11),
      axis.title.y = ggplot2::element_text(size = 11),
      
      axis.text.x = ggplot2::element_text(size = 11),
      axis.text.y = ggplot2::element_text(size = 11)
    ) +
    ggplot2::labs(
      x = "Threshold probability",
      y = ylab
    )
  
  if (!is.null(ymin)) {
    p <- p + ggplot2::coord_cartesian(
      ylim = c(ymin, NA)
    )
  }
  
  p
}

OEComputation <- function(data, pred_mat, cause, times, horizon) {
  # needed to calculate the O/E at horizon
  obj <- summary(survival::survfit(
    survival::Surv(time, factor(status, levels = c(0, 1, 2))) ~ 1,
    data = data), times = horizon)
  
  aj <- list("obs" = obj$pstate[, cause + 1], "se" = obj$std.err[, cause + 1])
  
  horizon_idx <- which.min(abs(times - horizon))
  
  OE <- aj$obs / mean(pred_mat[,horizon_idx])
  
  OE_summary <- c(
    "OE" = OE,
    "lower" = exp(log(OE) - qnorm(0.975) * aj$se / aj$obs),
    "upper" = exp(log(OE) + qnorm(0.975) * aj$se / aj$obs)
  )
  names(OE_summary) <- c("OE","lower","upper")
  
  e_txt <- with(as.list(OE_summary), sprintf(", OE = %.3f (CI: %.3f–%.3f)", OE, lower, upper))
  
}

### our own implementation for calibration
## Method is based on pseudovalues
## Smoothing can be done via:
## LOESS or Neareast neighbours with bandwidth
## Inspired by Van Geloven 2022 https://github.com/survival-lumc/ValidationCompRisks/tree/main
CalibrationPlot <- function(model_name=NULL, 
                            predictions, # any model CIF or S predictions
                            data, 
                            time, 
                            status, 
                            tau,
                            cause=1, 
                            cens.code=0,
                            loess_smoothing = TRUE, 
                            predictions.type = c("CIF", "survival"), # only ready for cmprsk
                            bandwidth = NULL,
                            graph = TRUE, 
                            model_labels = NULL) {
  
  if (missing(predictions.type) || is.null(predictions.type)) { stop("Error. Enter the type of predictions 'CIF' or 'survival'")}
  if (predictions.type == "survival") {predictions = 1-predictions}
  
  tau <- as.numeric(tau)
  #print(tau)
  # predictions to matrix
  if (is.null(dim(predictions))) {
    # vector
    if (length(tau) != 1L) {
      stop("If 'predictions' is a vector, 'tau' must have length 1.")
    }
    pred_mat <- cbind(predictions)
  } else {
    pred_mat <- as.matrix(predictions)
    if (ncol(pred_mat) != length(tau)) {
      stop("ncol(predictions) must equal length(tau).")
    }
  }
  plotFrames <- vector("list", length=length(tau))
  measures   <- vector("list", length=length(tau))
  graphs     <- vector("list", length=length(tau))

  # needed to calculate the O/E at horizon
  levels <- seq_along(unique(status)) - 1
  obj <- summary(survival::survfit(
    survival::Surv(time, factor(status, levels = levels)) ~ 1,
    data = data), times = tau)
  
  aj <- list("obs" = obj$pstate[, cause + 1], "se" = obj$std.err[, cause + 1])
  #browser()
  horizon_idx <- which.min(abs(tau - horizon))
                           
  OE <- aj$obs / mean(pred_mat[,horizon_idx])
  
  OE_summary <- c(
    "OE" = OE,
    "lower" = exp(log(OE) - qnorm(0.975) * aj$se / aj$obs),
    "upper" = exp(log(OE) + qnorm(0.975) * aj$se / aj$obs)
  )
  names(OE_summary) <- c("OE","lower","upper")
  # for plot
  e_txt <- with(as.list(OE_summary), sprintf(", OE = %.3f (CI: %.3f–%.3f)", OE, lower, upper))

  
  # Calibration plot + derived numerical measures. 
  for (i in seq_along(tau)){ 
    prediction = pred_mat[,i]
    eval_time = tau[i]
    
    # when all preds are the same value
    # occurs when tau is very small for instance...
    if (length(unique(na.omit(prediction))) <= 1L) {
      # warning(sprintf(
      #   "CalibrationPlot: all predictions identical at tau = %g; skipping.",
      #   eval_time
      # ))
      # save an empty measurement
      measures[[i]] <- data.frame(
        "tau" = eval_time,
        "ICI" = NA,
        "E50" = NA,
        "E90" = NA,
        "Emax" = NA,
        "RSB" = NA
      )
      next
    }
    
    # 1) Pseudovalue method
    # 1.1 Calculate pseudovalues with prodlim
    margForm <- prodlim::Hist(time, status,
                              cens.code=cens.code)~1
    margFit  <- prodlim::prodlim(margForm,data=data)
    
    pseudo   <- prodlim::jackknife(margFit,
                                   cause=cause,
                                   times=eval_time)
    
    # Alternatively with pseudoci
    #cause_col <-  paste0("cause", cause)
    #pseudo <- pseudo::pseudoci(time, status, tmax=tau)$pseudo[[cause_col]]
    
    #predictions<- round(p,2)
    # prediction <- na.omit(prediction)
    # bw <- bandwidth
    # if (is.null(bandwidth)) {
    #   bw <- prodlim::neighborhood(prediction, bandwidth)$bandwidth
    # }
    # nbh <- prodlim::meanNeighbors(x=prediction,y=pseudo,bandwidth=bw)
    # plotFrames[[i]] <- data.frame(pred=nbh$uniqueX,obs=nbh$averageY)
    # # Next step: Alternative for neareast neighbours ?
    
    keep <- !is.na(prediction) & !is.na(pseudo)
    if (sum(keep) < 5L) {
      warning(sprintf(
        "CalibrationPlot (pseudovalues): <5 non-missing points at tau = %g; skipping.",
        eval_time
      ))
      next
    }
    pred_use   <- as.numeric(prediction[keep])
    pseudo_use <- as.numeric(pseudo[keep])
    
    x <- pred_use
    y <- pseudo_use
    
    # adding a small value to avoid label error due to ties
    # error occurrs when many patients have the same prediction...
    # this is adding a tiny perturbation
    if (length(unique(x)) < length(x)) {
      x <- jitter(x, factor = 1e-6)
    }
    
    # 1.2 Nearest neighbors kernel smoothing with prodlim
    if (!loess_smoothing) {
      bw <- bandwidth
      if (is.null(bandwidth)) {
        bw <- prodlim::neighborhood(x, bandwidth)$bandwidth
      }
      
      nbh <- prodlim::meanNeighbors(x = x, y = y, bandwidth = bw)
      
      plotFrames[[i]] <- data.frame(
        pred = nbh$uniqueX,
        obs  = nbh$averageY,
        lower = NA,
        upper = NA
      )
      # if we want uncertainty we need boostrap here..
      
    # 1.3 Smooth using LOESS instead of prodlim::meanNeighbors
    } else {
      # order by risk
      ord <- order(pred_use)
      pred_use   <- pred_use[ord]
      pseudo_use <- pseudo_use[ord]
      
      pseu <- data.frame(
        risk       = pred_use,
        pseudovalue = pseudo_use
      )
      # local linear loess, I guess span can be changed
      # polinomial degree 1
      fit_loess <- stats::loess(
        pseudovalue ~ risk,
        data   = pseu,
        degree = 1,
        span   = 0.3
      )
      
      smooth_pseudos <- predict(fit_loess, se = TRUE)
      
      plotFrames[[i]] <- data.frame(
        pred  = pseu$risk,
        obs   = smooth_pseudos$fit,
        lower = pmax(smooth_pseudos$fit - qt(0.975, smooth_pseudos$df) * smooth_pseudos$se, 0),
        upper = pmin(smooth_pseudos$fit + qt(0.975, smooth_pseudos$df) * smooth_pseudos$se, 1)
      )
    }
    
    # Calculate the error
    error <- plotFrames[[i]]$pred - plotFrames[[i]]$obs
    # Compute the numerical measures
    measures[[i]] <- data.frame(
      tau  = eval_time,
      ICI  = mean(abs(error), na.rm = TRUE),
      E50  = suppressWarnings(unname(quantile(abs(error), 0.5, na.rm = TRUE))),
      E90  = suppressWarnings(unname(quantile(abs(error), 0.9, na.rm = TRUE))),
      Emax = max(abs(error), na.rm = TRUE),
      RSB = sqrt(mean(error^2, na.rm = TRUE))
    )
  
    if (graph == TRUE) {
      df <- plotFrames[[i]]
      # adding barplot spikes as in van geloven 
      spike_bounds <- c(-0.075, 0)
      pred_for_hist <- prediction[!is.na(prediction)]
      
      x_max <- max(df$pred, na.rm = TRUE)
      bin_breaks <- seq(0, x_max, length.out = 100 + 1)
      
      freqs <- table(cut(pred_for_hist,
                         breaks = bin_breaks,
                         include.lowest = TRUE))
      
      bins <- bin_breaks[-1]
      idx_valid      <- which(freqs > 0)
      freqs_valid    <- as.numeric(freqs[idx_valid])
      bins_valid     <- bins[idx_valid]
      
      spikes_df <- NULL
      if (length(freqs_valid) > 0L && max(freqs_valid) > min(freqs_valid)) {
        freqs_rescaled <- spike_bounds[1] +
          (spike_bounds[2] - spike_bounds[1]) *
          (freqs_valid - min(freqs_valid)) /
          (max(freqs_valid) - min(freqs_valid))
        
        spikes_df <- data.frame(
          x  = bins_valid,
          y0 = spike_bounds[1],
          y1 = freqs_rescaled
        )
      }
      
      if (is.null(model_labels)) {
        new_model_name <- model_name
      } else {
        new_model_name <- model_labels[model_name]}
      
      p <- ggplot(df, aes(x = pred, y = obs)) +
        geom_ribbon(aes(ymin = lower, ymax = upper),
                    alpha = 0.2) +
        geom_line(size = 1) +
        geom_abline(slope = 1, intercept = 0,
                    linetype = "dashed", color = "red") +
        scale_y_continuous(
          breaks = seq(0, 0.6, by = 0.1),
          limits = c(spike_bounds[1], 0.6)
        ) +
        coord_cartesian(xlim = c(0, x_max), expand = FALSE) +
        labs(
          x = "Predicted risk",
          y = "Observed proportions (pseudo-values)",
          title = paste0(
            new_model_name, " - Calibration for cause ", cause,
            " at time ", round(eval_time, 1), " months"
            #, e_txt
          )
        ) +
        theme_minimal(base_size = 13) +
        theme(
          axis.title.x = element_text(size = 11),
          axis.title.y = element_text(size = 11),
          axis.text.x  = element_text(size = 11),
          axis.text.y  = element_text(size = 11),
          legend.title = element_text(size = 5),
          legend.text = element_text(size = 5),
          plot.title = element_text(size = 12, face = "plain", hjust = 0.5),
        )
      
      ## add spikes if available
      if (!is.null(spikes_df)) {
        p <- p + geom_segment(
          data = spikes_df,
          inherit.aes = FALSE,
          aes(x = x, xend = x, y = y0, yend = y1)
        )
      }
      
      graphs[[i]] <- p
      
    } else {
      graphs[[i]] <- NULL
    }
  }       
  return(list(graphs=graphs, values = plotFrames, calib.measures=measures, OE_summary=OE_summary))
}


# SurvMetrics function to calculate the C-index CR
# Follows Wolbers notation, but fails to account 
# for varying time of evaluation (always evaluates at tmax)
# it is also very slow
CindexCR <- function(time, status, predicted, Cause_int = 1) {
  if (any(is.na(time))) {
    stop("The input vector cannot have NA")
  }
  if (any(is.na(status))) {
    stop("The input vector cannot have NA")
  }
  if (any(!(status %in% c(0, 1, 2)))) {
    stop("The status must be 0 or 1 or 2")
  }
  if (any(is.na(predicted))) {
    stop("The input vector cannot have NA")
  }
  if (!(Cause_int %in% status)) {
    stop("Invalid input of Cause_int")
  }
  if (min(time) <= 0) {
    stop("Survival time must be positive")
  }
  
  Time_survival <- time
  Censoring <- ifelse(status == 0, 0, 1)
  Cause <- ifelse(status == 2, 2, 1)
  Prediction <- -log(predicted)
  ### why? so the tau (time of evaluation) is always set to max time.
  Time <- max(Time_survival) + 1
  
  n <- length(Prediction)
  A <- matrix(0, nrow = n, ncol = n)
  B <- matrix(0, nrow = n, ncol = n)
  Q <- matrix(0, nrow = n, ncol = n)
  N_t <- matrix(0, nrow = n, ncol = n)
  Num_mat <- matrix(0, nrow = n, ncol = n)
  Den_mat <- matrix(0, nrow = n, ncol = n)
  Num <- 0
  Den <- 0
  for (i in 1:n) {
    A[i, which(Time_survival[i] < Time_survival)] <- 1
    B[i, intersect(intersect(which((
      Time_survival[i] >= Time_survival
    )), which(Cause != Cause_int)), which(Censoring == 1))] <- 1
    Q[i, which(Prediction[i] > Prediction)] <- 1
  }
  for (i in 1:n) {
    ## if Time is always set to max(Time_Survival)... this is always true
    if (Time_survival[i] <= Time && ## redundant
        Cause[i] == Cause_int && Censoring[i] == 1) {
      N_t[i, ] <- 1
    }
  }
  #browser()
  Num_mat <- (A + B) * Q * N_t
  Den_mat <- (A + B) * N_t
  Num <- sum(Num_mat)
  Den <- sum(Den_mat)
  # only modification I want to know evaluation times tau
  return(list(cindex=Num / Den, time_ev = Time))
}

# generic function to calculate brier
score_from_cifs <- function(out, test, times, causes,
                            time_col = "time", status_col = "event",
                            metrics = c("brier","auc", "cindex_pec"),
                            summary = c("ibs","risks"),
                            cens.method = "ipcw", 
                            cens.model = "km",
                            cens.code = 0, 
                            se.fit = FALSE) {
  d <- dim(out)
  n <- d[1]
  K <- d[2]
  Tm <- d[3]
  
  f <- as.formula(sprintf("Hist(%s,%s) ~ 1", time_col, status_col))
  
  comp_brier   <- "brier"        %in% metrics
  comp_auc     <- "auc"          %in% metrics
  comp_pec     <- "cidx_pec"     %in% metrics
  comp_survM   <- "cidx_survM"   %in% metrics
  comp_calib   <- "calib_measures" %in% metrics
  comp_ibs     <- comp_brier && ("ibs" %in% summary)
  

  cause_scores          <- if (comp_brier) vector("list", length(causes)) else NULL
  cause_ibs             <- if (comp_ibs)   vector("list", length(causes)) else NULL
  cause_auc             <- if (comp_auc)   vector("list", length(causes)) else NULL
  cause_cindex_pec      <- if (comp_pec)   vector("list", length(causes)) else NULL
  cause_cindex_survM    <- if (comp_survM) vector("list", length(causes)) else NULL
  cause_calib_measures  <- if (comp_calib) vector("list", length(causes)) else NULL
  
  names_idx <- paste0("cause_", causes)
  if (!is.null(cause_scores))         names(cause_scores)         <- names_idx
  if (!is.null(cause_ibs))            names(cause_ibs)            <- names_idx
  if (!is.null(cause_auc))            names(cause_auc)            <- names_idx
  if (!is.null(cause_cindex_pec))     names(cause_cindex_pec)     <- names_idx
  if (!is.null(cause_cindex_survM))   names(cause_cindex_survM)   <- names_idx
  if (!is.null(cause_calib_measures)) names(cause_calib_measures) <- names_idx

  rr_metrics <- intersect(metrics, c("brier","auc"))
  rr_summary <- intersect(summary, c("ibs","risks"))
  use_Score  <- length(rr_metrics) > 0
  
  for (i in seq_along(causes)) {
    k <- causes[i]
    M <- out[, k, , drop = FALSE]
    dim(M) <- c(n, Tm)  # n × T
    k_name <- paste0("cif_cause_", k)
    preds_list <- setNames(list(M), k_name)
    
    ## Riskregression for brier and auc
    if (use_Score) {
      sc <- riskRegression::Score(object = preds_list,
                                      formula   = f,
                                      data      = test,
                                      metrics   = rr_metrics,
                                      summary   = rr_summary,
                                      times     = times,
                                      cause     = k,
                                      cens.method = cens.method,
                                      cens.model  = cens.model,
                                      se.fit    = se.fit) 
      if (comp_brier) {
        # Brier the lower the better
        br  <- sc$Brier$score[model == k_name, Brier]
        cause_scores[[i]] <- br
      }
      if (comp_ibs) {
        # IBS
        ibs <- sc$Brier$score[model == k_name, IBS] 
        cause_ibs[[i]] <- ibs
      }
      if (comp_auc) {
        # AUCt the higher the better
        auc <- sc$AUC$score[model == k_name, AUC]
        cause_auc[[i]] <- auc
      }
    }
    
    ## pec
    # https://github.com/cran/pec/blob/a3c0ab0f918aa6bf3e8b4025f58a8cb191a02787/src/cindex.c#L4
    if (comp_pec) {
      cidx_pec <- pec::cindex(
        object     = preds_list,
        formula    = f,
        data       = test,
        eval.times = times,
        pred.times = times,
        cause      = k,
        cens.model = "marginal",
        splitMethod = "noPlan", 
        verbose = FALSE
      )
      cause_cindex_pec[[i]] <- cidx_pec$AppCindex[[k_name]]
    }
    
    ## survmetrics
    ## it does only take a 1d vector of time, event and pred. 
    ## evaluation is always done at max time by design. 
    ## if we want a C-index at each time point, we actually 
    ## need to do that outside of the function
    if (comp_survM) {
      cif_mat <- preds_list[[k_name]]
      
      cidx_survM <- lapply(seq_len(ncol(cif_mat)), function(j) {
        predicted <- cif_mat[, j]
        
        CindexCR(
          time      = test$time,
          status    = test$event,
          predicted = 1-predicted, ## needs 1-predicted...
          Cause_int = k
        )
      })

      cidx_by_time <- sapply(cidx_survM, `[[`, "cindex")
      eval_time <- sapply(cidx_survM, `[[`, "time_ev")
      
      cause_cindex_survM[[i]] <- list(cidx_by_time, eval_time)
    }
    
    ### Numerical measures of calibration to be comp. across folds...
    ### not computed by riskregression. 
    if (comp_calib) {
      cif_mat <- preds_list[[k_name]]
      cm <- CalibrationPlot(predictions = cif_mat,
                                   data = test, 
                                   time = test$time, 
                                   status = test$event, 
                                   tau = times, 
                                   cause = k, 
                                   cens.code = cens.code,
                                   predictions.type = "CIF", 
                                   loess_smoothing = TRUE,
                                   bandwidth = NULL,
                                   graph = FALSE)$calib.measures
      #browser()
      # create a data frame for all but na can occurr...
      cm <- do.call(
        rbind,
        Filter(Negate(is.null), cm)
      )
      cause_calib_measures[[i]] <- cm
    }
  }
  
  out_list <- list()
  if (comp_brier) out_list$cause_bs <- cause_scores
  if (comp_ibs) out_list$cause_ibs <- cause_ibs
  if (comp_auc) out_list$cause_auc <- cause_auc
  if (comp_pec) out_list$cause_cindex_pec <- cause_cindex_pec
  if (comp_survM) out_list$cause_cindex_survM <- cause_cindex_survM
  if (comp_calib) out_list$cause_calib_measures <- cause_calib_measures
  #browser()
  out_list
}

### only for c-index pec
score_from_rmlt <- function(rmlt, test, times, causes,
                            time_col = "time", status_col = "event",
                            metrics = c("cidx_pec"),
                            cens.method = "ipcw", 
                            cens.model = "km",
                            cens.code = 0, 
                            se.fit = FALSE) {
  d <- dim(rmlt)
  n <- d[1]
  K <- d[2]
  Tm <- d[3]
  
  f <- as.formula(sprintf("Hist(%s,%s) ~ 1", time_col, status_col))
  
  comp_pec     <- "cidx_pec"     %in% metrics
  comp_survM   <- "cidx_survM"   %in% metrics
  cause_cindex_pec      <- if (comp_pec)   vector("list", length(causes)) else NULL
  cause_cindex_survM    <- if (comp_survM) vector("list", length(causes)) else NULL
  
  names_idx <- paste0("cause_", causes)
  if (!is.null(cause_cindex_pec))     names(cause_cindex_pec)     <- names_idx
  if (!is.null(cause_cindex_survM))   names(cause_cindex_survM)   <- names_idx
   
  for (i in seq_along(causes)) {
    k <- causes[i]
    pred_vec <- rmlt[, i]
    k_name <- paste0("cause_", k)
    #browser()
    ## pec
    # https://github.com/cran/pec/blob/a3c0ab0f918aa6bf3e8b4025f58a8cb191a02787/src/cindex.c#L4
    if (comp_pec) {
      pred_mat <- as.matrix(pred_vec)
      colnames(pred_mat) <- paste0("times_", times)
      
      preds_list <- setNames(list(pred_mat), paste0("cause_", k))
      #browser()
      cidx_pec <- pec::cindex(
        object      = preds_list,
        formula     = f,
        cause       = k, 
        data        = test,
        eval.times  = times,
        cens.model  = "marginal",
        splitMethod = "noPlan",
        verbose     = FALSE
      )
      cause_cindex_pec[[i]] <- cidx_pec$AppCindex[[k_name]]
    }
  }
  out_list <- list()
  if (comp_pec) out_list$cause_cindex_pec <- cause_cindex_pec
  out_list
}

ibs_permutation_r <- function(
    cif_mat,
    e_va,
    t_va,
    times,
    cause,
    time_col = "time",
    status_col = "event",
    cens.method = "ipcw",
    cens.model = "km",
    cens.code = 0,
    quiet = TRUE
) {
  suppressPackageStartupMessages({
    library(riskRegression)
  })
  
  cif_mat <- as.matrix(cif_mat)
  times <- as.numeric(times)
  ord <- order(times)
  browser
  if (any(ord != seq_along(times))) {
    times <- times[ord]
    cif_mat <- cif_mat[, ord, drop = FALSE]
  }

  test <- data.frame(
    time = as.numeric(t_va),
    event = as.integer(e_va)
  )
  names(test) <- c(time_col, status_col)
  
  f <- as.formula(sprintf("Hist(%s, %s) ~ 1", time_col, status_col))

  model_name <- paste0("cif_cause_", as.integer(cause))
  
  sc <- riskRegression::Score(
      object = setNames(list(cif_mat), model_name),
      formula = f,
      data = test,
      metrics = "brier",
      summary = "ibs",
      times = times,
      cause = as.integer(cause),
      cens.method = cens.method,
      cens.model = cens.model,
      cens.code = cens.code,
      split.method = "none",
      se.fit = FALSE,
      conf.int = FALSE,
      progress.bar = FALSE,
      verbose = 0,
      censoring.save.memory = TRUE,
      keep = NULL,
      plots = NULL)
  
  as.numeric(ibs_val <- tail(sc$Brier$score[model == model_name, IBS], 1))
}