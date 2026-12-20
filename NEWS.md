# SWORD 0.1.1

## New features

* New function `VI_permutation()`: permutation importance of a forest on new
  data (typically a test set), with factors permuted as a whole.
* Each tree records how many node problems of the SVM solver stopped at the
  iteration limit; `print()` and `summary()` of trees and forests report the
  total when it is positive.
* `pdp_sword()` gains the arguments `ice` and `ice_n`: with `ice = TRUE` the
  individual conditional expectation (ICE) curves, one per observation, are
  drawn in grey behind the partial dependence and returned as the attribute
  `"ice"` of the result (a matrix with one row per observation and one column
  per grid value). The default behaviour and return value are unchanged. The
  help page and the vignette show how to obtain Friedman's H statistics of
  interaction with the packages 'hstats' and 'iml'.
* `pdp_sword()` and `plot_vi_sword()` draw numeric axes with plain numbers
  instead of scientific notation (unless `xaxt`, `yaxt` or `axes` are
  given), and their default titles use a plain hyphen. With `ice = TRUE` the
  default y-axis label of `pdp_sword()` is "Predicted response".
  `pdp_sword()` now stops with a clear message when `X` is not a data frame
  or `var` is not a single column name.

## Bug fixes

* `predict()` no longer loops indefinitely when `newdata` contains missing
  values in a numeric predictor, and no longer replaces missing values by
  zero when the model includes factors: both cases now stop with an
  informative error.
* Factor levels not seen during fitting are still mapped to zero dummy
  columns, but now with a warning that names the variables and levels.
* Arguments are validated: misspelled choices (e.g. `relation = "pearson"`,
  `weight_scheme = "Robust"`) previously fell back silently to another
  option and now give an error, as do invalid values of `nmin`, `minleaf`,
  `cp`, `n_perc`, `n_top_cor`, `rf_var`, `m`, `cost_c`, `cost_nu`,
  `tolerance` and `timeout_tree`. In particular, `rf_var` must now be a
  whole number: a non-integer value such as `ncol(X) / 3`, previously rounded
  up, now gives an error (use `floor()` or `ceiling()`).
* Random-gamma (`rand_ntopcor = TRUE`) with `rf_var = 2`, including data with
  two predictor columns, drew a single predictor in about half of the splits
  (a quirk of `sample()` with a vector of length one); it now always uses two.
  Results for `rf_var > 2` are unchanged.
* A value of `rf_var` smaller than `n_top_cor` no longer disables the
  predictor subspace.
* `plot_tors_text()` and `plot_tors_visnet()` printed the intercept of the
  original-scale equations (`use_scaled = FALSE`) with the wrong sign.
* `SWORD()` now warns whenever trees are skipped (previously only when at
  least 10% were), reporting the first error, and stops with an error when no
  tree at all could be grown (previously it returned an empty forest, whose
  predictions were `NaN`).
* A tree skipped because of `timeout_tree` is now reported as a timeout
  whatever the language of R's messages, and an error in a tree no longer
  cancels a time limit set by the user with `setTimeLimit()` when
  `timeout_tree` is not used.
* `plot(forest)` and `plot_oob_fit()` accept the usual graphical arguments
  (e.g. `xlab`, `ylab`, `col`), which replace the defaults; before, some of
  them caused an error ("formal argument matched by multiple actual
  arguments") or were ignored.
* `pdp_sword()` profiles only the factor levels present in `X`.

## Changes

* The SWORD paper is now published: Carta and Frigau (2026), Advances in
  Data Analysis and Classification, doi:10.1007/s11634-026-00719-z. The DOI
  is given in DESCRIPTION, CITATION, README, the vignette and `?SWORD`.
  `citation("SWORD")` now also lists the TORS paper (Carta and Frigau 2025,
  Computational Statistics, doi:10.1007/s00180-025-01647-w).
* `timeout_tree` now defaults to `NULL` (no time limit), so that results do
  not depend on the speed of the machine.
* The split coefficients (`coeffs`, `scaled_coeffs`) are stored as sparse
  matrices (class `dgRMatrix` from 'Matrix', now imported). On the Ames
  Housing data a forest takes about a quarter of the memory.
* Faster tree growth (about 40% less time on the Ames Housing data): the
  standard deviations needed to back-transform the coefficients are computed
  only for the predictors used by each split, and reused from the
  standardisation step. Fitted trees and predictions are identical to
  version 0.1.0.
* `plot(forest, which = "oob")` shows the OOB root mean squared error instead
  of the mean squared error, and the OOB plots use readable axis labels
  without scientific notation; further arguments in `...` (e.g. `main`) are
  passed to the plot.
* The warnings "the standard deviation is zero" that `cor()` gave for
  predictors constant within a node are no longer shown: such predictors are
  already excluded from the split.
* Printed output is plain ASCII, and the line "Predictors per split" of
  `print()` and `summary()` for forests is now "Candidates per node", the
  number of candidate predictors drawn at each node (`rf_var`).
* Documentation: `cp` is described as the ratio of the post-split deviance to
  the root deviance; `"nu-classification"` is described as a nu-style
  parametrisation of the C-SVM rather than an exact nu-SVM; the title of the
  SWORD paper in DESCRIPTION is in double quotes.

# SWORD 0.1.0

* First CRAN release.
* Implements TORS (Tree Oblique for Regression with weighted SVM) and the
  SWORD random forest of TORS trees.
* C++ coordinate-descent solver (Rcpp) for fast weighted-SVM splits.
* OIW-VI variable importance, partial dependence plots, and interactive tree
  visualisation via visNetwork.
* Parallel tree fitting via the future/furrr framework (optional).
