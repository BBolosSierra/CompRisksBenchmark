# A registry is useful to add new models.
# Each model each model has to provide these functions:
#   fit(x, y_time, y_event, args) -> model_object
#   predict_cif(model_object, x_new, times) -> array [n, K, |times|]
#   info() -> list(name=..., supports="CIF")
#   extract_importance as null, in case some models do not have it
#   extract_cifshap_t 
#
if (!exists(".survbench_env", envir = .GlobalEnv, inherits = FALSE)) {
  .survbench_env <- new.env(parent = .GlobalEnv)
}

register_cr_model <- function(key, fit, predict_cif, extract_coefficients = NULL, extract_importance = NULL,  extract_cifshap_t = NULL, info) {
  stopifnot(is.character(key), length(key) == 1, nzchar(key))
  stopifnot(is.function(fit), is.function(predict_cif), is.function(info))
  
  if (!exists(".cr_models", envir = .survbench_env, inherits = FALSE)) {
    assign(".cr_models", new.env(parent = emptyenv()), envir = .survbench_env)
  }
  
  if (exists(key, envir = .survbench_env$.cr_models, inherits = FALSE)) {
    warning("Overwriting registered model: ", key, call. = FALSE)
  }
  
  assign(
    key,
    list(fit = fit, predict_cif = predict_cif,  extract_coefficients =  extract_coefficients, 
         extract_importance = extract_importance,  extract_cifshap_t = extract_cifshap_t, info = info),
    envir = .survbench_env$.cr_models
  )
  
  invisible(TRUE)
}


get_cr_model <- function(key) {
  if (!exists(".cr_models", envir = .survbench_env, inherits = FALSE))
    stop("No models have been registered yet.")
  m <- get0(key, envir = .survbench_env$.cr_models, inherits = FALSE)
  if (is.null(m)) stop("Model not registered: ", key, call. = FALSE)
  m
}

list_models <- function() {
  if (!exists(".cr_models", envir = .survbench_env, inherits = FALSE)) character(0)
  else ls(envir = .survbench_env$.cr_models)
}

