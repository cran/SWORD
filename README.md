# SWORD

<!-- badges: start -->
[![CRAN status](https://www.r-pkg.org/badges/version/SWORD)](https://CRAN.R-project.org/package=SWORD)
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
[![License: GPL-3](https://img.shields.io/badge/License-GPL--3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
<!-- badges: end -->

**SWORD** (**S**upport vector machine **W**eighted **O**blique **R**andom
**D**ecision forests) fits random forests of oblique regression trees. At each
internal node a Weighted-SVM classifier with a linear kernel defines the
oblique splitting hyperplane as a linear combination of predictors,
rather than a single axis-aligned threshold.

The base learner is **TORS** (**T**ree **O**blique for **R**egression with
weighted **S**VM), introduced in Carta & Frigau (2025). SWORD is described in Carta & Frigau (2026), *Oblique Random Forests for Regression via Weighted Support Vector Machine*, *Advances in Data Analysis and Classification*, [doi:10.1007/s11634-026-00719-z](https://doi.org/10.1007/s11634-026-00719-z).

## Overview

The main functions are:

- `TORS()` — fit a single TORS oblique regression tree.
- `SWORD()` — fit a SWORD forest of TORS trees with bootstrap sampling and
  out-of-bag (OOB) error estimation.
- `predict()` — S3 prediction method for both `tors_flat` and `sword_flat`
  objects; handles factor/character predictors automatically.
- `VI_SWORD()` — Oblique Impurity-Weighted Variable Importance (OIW-VI).
- `VI_permutation()` — permutation importance on new data (e.g. a test set);
  recommended next to OIW-VI when there are factors with many levels.
- `pdp_sword()` — partial dependence plots for a single predictor, with
  optional individual conditional expectation (ICE) curves (`ice = TRUE`).
- `plot_tors_text()` — text representation of an oblique tree.
- `plot()` — base-R tree graph (`tors_flat`) or OOB convergence curve
  (`sword_flat`).
- `plot_oob_fit()` — OOB predicted vs. observed scatter plot.
- `plot_vi_sword()` — horizontal variable importance barplot.

## Installation

Install the released version from CRAN:

``` r
install.packages("SWORD")
```

or the development version from
[GitHub](https://github.com/acarta88/sword-package):

``` r
# install.packages("remotes")
remotes::install_github("acarta88/sword-package")
```

## Usage

We use the **Boston** housing dataset (`MASS` package): 506 observations,
13 numeric predictors, response `medv` (median house value). The outputs
below were produced with SWORD 0.1.1.

``` r
library(SWORD)
data(Boston, package = "MASS")

set.seed(42)
n     <- nrow(Boston)
train <- sample(n, floor(0.8 * n))
test  <- setdiff(seq_len(n), train)

X_train <- Boston[train, setdiff(names(Boston), "medv")]
y_train <- Boston$medv[train]
X_test  <- Boston[test,  setdiff(names(Boston), "medv")]
y_test  <- Boston$medv[test]
```

### Fit a single TORS tree

``` r
tree <- TORS(X_train, y_train, nmin = 15, cp = 0.02)
tree
#> ---------- TORS (Tree Oblique for Regression with weighted SVM)
#>
#>            N observations: 404
#>              N predictors: 13
#>                   N nodes: 25 (12 internal, 13 leaves)
#>                 Max depth: 4
#>           Avg obs in leaf: 31.1
#>           Min obs in leaf: 7
#>      Top-correlated feats: 2
#>               Correlation: Pearson
#>             Weight scheme: scale
#>
#> -----------------------------------------
```

`plot_tors_text()` prints the oblique hyperplane equation at each internal
node; observations for which the left-hand side is negative go to the left
child. With `use_scaled = TRUE` the coefficients refer to the predictors
standardised at the node, so that their magnitudes can be compared (first
lines shown):

``` r
plot_tors_text(tree, use_scaled = TRUE, top_k = 2)
#> TORS - text representation
#> ------------------------------------------------------------
#> Node 1  n=404  [ - 0.674*rm + 1.991*lstat + 0.419 = 0 ]
#> L-- Node 2  n=193  [ - 1.033*rm + 0.726*lstat + 0.118 = 0 ]
#>   L-- Node 3  n=77  [ - 1.13*rm + 0.51*dis + 0.12 = 0 ]
#>     L-- Node 4  n=30  [ 0.603*ptratio + 1.235*lstat - 0.367 = 0 ]
#>       L-- Leaf  n=18  mean=45.4833
#>       R-- Leaf  n=12  mean=35.8583
#> ...
```

### Fit a SWORD forest

``` r
forest <- SWORD(X_train, y_train, m = 100)
forest
#> ---------- SWORD (SVM-weighted oblique random forest)
#>
#>            N observations: 404
#>              N predictors: 13
#>                   N trees: 100
#>       Candidates per node: 13
#>      Top-correlated feats: random [2, 13]
#>       Avg leaves per tree: 115.910
#>           Min obs in leaf: 2
#>             OOB stat type: RMSE / R2
#>            OOB stat value: 3.8814 / 0.8107
#>             Weight scheme: scale
#>               Correlation: Pearson
#>
#> -----------------------------------------
```

The forest is reproducible without `set.seed()`: tree `i` is grown from the
seed `i + seed_bs` (default `seed_bs = 25`). Forests that are meant to differ
should use values of `seed_bs` at least `m` apart.

### Predict on the test set

``` r
y_hat <- predict(forest, X_test)

cat(sprintf("Test RMSE : %.3f\n", sqrt(mean((y_hat - y_test)^2))))
cat(sprintf("Test MAE  : %.3f\n", mean(abs(y_hat - y_test))))
cat(sprintf("Test R^2  : %.3f\n", cor(y_hat, y_test)^2))
#> Test RMSE : 3.100
#> Test MAE  : 1.943
#> Test R^2  : 0.914
```

`predict()` stops with an error if a predictor has missing values; factor
levels not seen during fitting are mapped to zero dummy columns, with a
warning. Both `TORS()` and `SWORD()` also accept an R formula:

``` r
df      <- cbind(X_train, medv = y_train)
forest2 <- SWORD(medv ~ ., data = df, m = 100)
predict(forest2, Boston[test, ])   # response column is silently dropped
```

### Variable importance

`VI_SWORD()` computes the **OIW-VI** (Oblique Impurity-Weighted Variable
Importance): the deviance reduction at each node is distributed among
predictors proportionally to their normalised absolute Weighted-SVM
coefficients, then averaged across all trees. Here it is shown as a
percentage of the total:

``` r
vi <- VI_SWORD(forest)
round(100 * vi / sum(vi), 1)
#>   lstat      rm ptratio    crim     tax     rad     dis     nox     age
#>    29.8    17.4     8.5     6.2     6.2     6.2     6.1     5.2     4.3
#>   indus   black    chas      zn
#>     4.0     2.8     1.8     1.5

plot_vi_sword(forest, top_n = 13)
```

For factors, the importances of the dummy columns are summed, which favours
factors with many levels; a permutation importance is a useful check in that
case.

### Partial dependence

`pdp_sword()` marginalises forest predictions over the full training set
at a grid of values for a single predictor.

``` r
par(mfrow = c(1, 2))
pdp_sword(forest, X_train, "lstat", main = "PDP: lstat")
pdp_sword(forest, X_train, "rm",    main = "PDP: rm")
```

### OOB diagnostics

``` r
plot(forest, which = "oob")   # OOB MSE vs number of trees
plot_oob_fit(forest, y_train) # OOB predicted vs. observed
```

## Getting help

If you encounter a bug, please file an issue with a minimal reproducible
example on [GitHub](https://github.com/acarta88/sword-package/issues).

## References

Carta, A. and Frigau, L. (2026). Oblique random forests for regression via weighted
support vector machine. *Advances in Data Analysis and Classification*.
[doi:10.1007/s11634-026-00719-z](https://doi.org/10.1007/s11634-026-00719-z)

Carta, A. and Frigau, L. (2025). Tree oblique for regression with weighted
support vector machine. *Computational Statistics*, **40**, 5257–5291.
<https://doi.org/10.1007/s00180-025-01647-w>

Yang, X., Song, Q. and Cao, A. (2005). Weighted support vector machine for
data classification. In *Proceedings of the 2005 IEEE International Joint
Conference on Neural Networks (IJCNN)*.
<https://doi.org/10.1109/IJCNN.2005.1555965>

Xu, T. (2024). *WeightSVM: Subject Weighted Support Vector
Machines*. R package version 1.7-16.
<https://doi.org/10.32614/CRAN.package.WeightSVM>
