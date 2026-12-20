## Tests for the changes of version 0.1.1

set.seed(7)
X <- data.frame(matrix(rnorm(150 * 4), 150, 4,
                       dimnames = list(NULL, paste0("x", 1:4))))
y <- X$x1 - 2 * X$x2 + rnorm(150)

test_that("predict() stops on missing predictors instead of looping", {
  tree   <- TORS(X, y)
  forest <- SWORD(X, y, m = 3)
  X_na <- X[1:5, ]
  X_na$x2[2] <- NA
  expect_error(predict(tree, X_na), "missing values")
  expect_error(predict(forest, X_na), "missing values")
  expect_error(predict(tree, as.matrix(X_na)), "missing values")
})

test_that("predict() stops on a missing factor value", {
  Xf <- data.frame(x1 = X$x1, f = factor(sample(c("a", "b", "c"), 150, TRUE)))
  forest <- SWORD(Xf, y, m = 3)
  Xn <- Xf[1:5, ]
  Xn$f[3] <- NA
  expect_error(predict(forest, Xn), "missing values in predictor\\(s\\): f")
})

test_that("invalid arguments are rejected", {
  expect_error(TORS(X, y, relation = "pearson"), "'relation'")
  expect_error(TORS(X, y, weight_scheme = "Robust"), "'weight_scheme'")
  expect_error(TORS(X, y, type_of_svm = "nu"), "'type_of_svm'")
  expect_error(TORS(X, y, n_top_cor = 0), "'n_top_cor'")
  expect_error(TORS(X, y, nmin = 1), "'nmin'")
  expect_error(TORS(X, y, cp = -0.1), "'cp'")
  expect_error(TORS(X, y, cost_c = 0), "'cost_c'")
  expect_error(TORS(X, y, cost_nu = 2), "'cost_nu'")
  expect_error(TORS(X, y, rf_var = 10), "'rf_var'")
  expect_error(SWORD(X, y, m = 0), "'m'")
  expect_error(SWORD(X, y, m = 2, rf_var = 1000), "'rf_var'")
  expect_error(SWORD(X, y, m = 2, oob = NA), "'oob'")
  expect_error(SWORD(X, y, m = 2, timeout_tree = -1), "'timeout_tree'")
})

test_that("Random-gamma never selects a single predictor when rf_var = 2", {
  draw <- SWORD:::.sword_draw_gamma
  set.seed(1)
  expect_true(all(replicate(200, draw(2)) == 2L))
  expect_setequal(unique(replicate(500, draw(4))), 2:4)
  set.seed(3)
  forest <- SWORD(X[, 1:2], y, m = 10)
  n_vars <- unlist(lapply(forest$trees, function(t) {
    sc <- as.matrix(t$scaled_coeffs)[!t$is_leaf, c("x1", "x2"), drop = FALSE]
    rowSums(sc != 0)
  }))
  ## a single predictor remains possible only in degenerate nodes (a constant
  ## column, or the axis-aligned fallback); in 0.1.0 it was about half
  expect_gt(mean(n_vars == 2L), 0.95)
})

test_that("printed equations on the original scale route observations correctly", {
  Xs <- X
  Xs$x1 <- Xs$x1 + 5
  tree <- TORS(Xs, y, cp = 0.1)
  cf <- SWORD:::.sword_print_coefs(tree, use_scaled = FALSE)[1, ]
  lhs <- as.matrix(Xs) %*% cf[colnames(Xs)] + cf[["Int"]]
  expect_equal(sum(lhs < 0), tree$n_obs[tree$left_child[1]])
})

test_that("split coefficients are stored as sparse matrices", {
  tree <- TORS(X, y)
  expect_s4_class(tree$coeffs, "dgRMatrix")
  expect_s4_class(tree$scaled_coeffs, "dgRMatrix")
  expect_equal(dim(tree$coeffs), c(tree$n_nodes, ncol(X) + 1L))
  expect_true(all(as.matrix(tree$coeffs)[tree$is_leaf, ] == 0))
})

test_that("skipped trees produce a warning; no tree at all is an error", {
  # TORS() is replaced by a function that fails on the first call only, so
  # that the test does not depend on the speed of the machine.
  calls <- 0L
  real_tors <- SWORD:::TORS
  local_mocked_bindings(.package = "SWORD", TORS = function(...) {
    calls <<- calls + 1L
    if (calls == 1L) stop("simulated failure")
    real_tors(...)
  })
  expect_warning(
    f <- suppressMessages(SWORD(X, y, m = 3, oob = FALSE)),
    "1 of 3 trees could not be grown.*simulated failure")
  expect_equal(length(f$trees), 2L)
  expect_equal(f$n_skipped, 1L)

  local_mocked_bindings(.package = "SWORD",
                        TORS = function(...) stop("simulated failure"))
  expect_error(suppressMessages(SWORD(X, y, m = 2)),
               "none of the 2 trees could be grown")
})

test_that("a tree error does not cancel the user's time limit", {
  skip_on_cran()   # takes a few seconds
  local_mocked_bindings(.package = "SWORD",
                        TORS = function(...) stop("simulated failure"))
  on.exit(setTimeLimit(elapsed = Inf, transient = FALSE), add = TRUE)
  setTimeLimit(elapsed = 2, transient = TRUE)
  expect_error(suppressMessages(SWORD(X, y, m = 1)), "could be grown")
  # the user's limit of 2 seconds must still be active
  expect_error(Sys.sleep(4), "time limit|limite")
  setTimeLimit(elapsed = Inf, transient = FALSE)
  expect_false(SWORD:::.sword_is_timeout(NULL, proc.time()))
})

test_that("plot() and plot_oob_fit() accept user graphical arguments", {
  forest <- SWORD(X, y, m = 4)
  pdf(NULL)
  on.exit(dev.off())
  expect_no_error(plot(forest, xlab = "trees", ylab = "error", col = "red"))
  expect_no_error(plot(forest, yaxt = "s"))
  expect_no_error(plot(forest, main = "OOB"))
  expect_no_error(plot_oob_fit(forest, y, xlab = "obs", col = "red",
                               pch = 1))
  expect_no_error(plot_oob_fit(forest, y, axes = FALSE))
})

test_that("non-converged SVM fits are reported only when there are some", {
  forest <- SWORD(X, y, m = 2, oob = FALSE)
  tree   <- TORS(X, y)
  out <- c(capture.output(print(forest)), capture.output(summary(forest)),
           capture.output(print(tree)), capture.output(summary(tree)))
  if (SWORD:::.sword_n_nonconverged(forest) == 0L &&
      SWORD:::.sword_n_nonconverged(tree) == 0L)
    expect_false(any(grepl("Non-converged", out)))
  tree$n_nonconverged <- 3L
  expect_true(any(grepl("Non-converged SVM fits: 3",
                        capture.output(print(tree)))))
  expect_true(any(grepl("Non-converged SVM fits: 3",
                        capture.output(summary(tree)))))
})

test_that("pdp_sword() profiles only the factor levels present in X", {
  Xf <- data.frame(x1 = X$x1,
                   f = factor(sample(c("a", "b"), 150, TRUE), levels = c("a", "b", "z")))
  forest <- SWORD(Xf, y, m = 3)
  pdf(NULL)
  on.exit(dev.off())
  pd <- pdp_sword(forest, Xf, "f")
  expect_setequal(pd$x, c("a", "b"))
})

test_that("the C++ solver matches the exact solution of the dual QP", {
  skip_if_not_installed("quadprog")
  set.seed(11)
  n <- 60
  x <- matrix(rnorm(n * 3), n, 3)
  yb <- ifelse(x[, 1] - x[, 2] + rnorm(n, sd = 0.7) > 0, 1L, -1L)
  w_obs <- runif(n, 0.2, 2)
  C <- 1
  ## dual of the weighted SVM with penalised intercept (augmented feature 1):
  ## min 0.5 a'Qa - 1'a,  0 <= a_i <= C w_i,  Q_ij = y_i y_j (x_i'x_j + 1)
  Z <- cbind(x, 1) * yb
  Q <- tcrossprod(Z) + diag(1e-9, n)
  A <- cbind(diag(n), -diag(n))
  b <- c(rep(0, n), -C * w_obs)
  a <- quadprog::solve.QP(Q, rep(1, n), A, b)$solution
  wb <- colSums(Z * a)
  res <- SWORD:::wsvm_cd_cpp(x, yb, w_obs, C = C, max_iter = 100000L, tol = 1e-10)
  expect_true(res$converged)
  expect_equal(c(res$w, res$b), wb, tolerance = 1e-4)
})

test_that("VI_permutation() reproduces the manual computation", {
  forest <- SWORD(X[1:100, ], y[1:100], m = 10)
  Xt <- X[101:150, ]; yt <- y[101:150]
  set.seed(5)
  vp <- VI_permutation(forest, Xt, yt)
  set.seed(5)
  base <- mean((yt - predict(forest, Xt))^2)
  manual <- sapply(names(Xt), function(v) {
    Xp <- Xt; Xp[[v]] <- sample(Xp[[v]])
    mean((yt - predict(forest, Xp))^2) - base
  })
  expect_equal(vp, manual)
  expect_gt(vp[["x2"]], vp[["x4"]])
  expect_error(VI_permutation(forest, Xt, yt[-1]), "'y'")
})

test_that("non-converged node SVMs are counted", {
  tree <- TORS(X, y)
  expect_true(is.integer(tree$n_nonconverged))
  expect_gte(tree$n_nonconverged, 0L)
  forest <- SWORD(X, y, m = 3)
  expect_equal(SWORD:::.sword_n_nonconverged(forest),
               sum(vapply(forest$trees, `[[`, integer(1), "n_nonconverged")))
})

# --- pdp_sword(ice = TRUE) ----------------------------------------------------

test_that("pdp_sword(ice = TRUE) returns the ICE matrix; its column means are the PD", {
  Xi <- X
  rownames(Xi) <- paste0("obs", seq_len(nrow(Xi)))
  forest <- SWORD(Xi, y, m = 4, oob = FALSE)
  pdf(NULL)
  on.exit(dev.off())
  pd0 <- pdp_sword(forest, Xi, "x1", n_grid = 12)
  pd1 <- pdp_sword(forest, Xi, "x1", n_grid = 12, ice = TRUE)

  # default return value unchanged: plain data frame, no attribute
  expect_s3_class(pd0, "data.frame")
  expect_named(pd0, c("x", "yhat"))
  expect_null(attr(pd0, "ice"))

  ice <- attr(pd1, "ice")
  expect_true(is.matrix(ice))
  expect_equal(dim(ice), c(nrow(Xi), 12L))
  expect_identical(rownames(ice), rownames(Xi))
  expect_identical(pd1$x, pd0$x)
  expect_identical(pd1$yhat, pd0$yhat)
  expect_equal(unname(colMeans(ice)), pd1$yhat)

  # each column is the prediction with x1 fixed at the grid value
  X5 <- Xi
  X5$x1 <- pd1$x[5]
  expect_equal(unname(ice[, 5]), as.numeric(predict(forest, X5)))

  # ice_n limits only the curves drawn, not those returned
  pd2 <- pdp_sword(forest, Xi, "x1", n_grid = 12, ice = TRUE, ice_n = 7)
  expect_identical(attr(pd2, "ice"), ice)
  expect_error(pdp_sword(forest, Xi, "x1", ice = NA), "ice")
  expect_error(pdp_sword(forest, Xi, "x1", ice = TRUE, ice_n = 0), "ice_n")
})

test_that("pdp_sword(ice = TRUE) works for factors and discrete predictors", {
  set.seed(5)
  Xf <- data.frame(x1 = X$x1,
                   f = factor(sample(c("a", "b", "c"), 150, TRUE)),
                   g = sample(1:4, 150, TRUE))
  forest <- SWORD(Xf, y, m = 3, oob = FALSE)
  pdf(NULL)
  on.exit(dev.off())
  for (v in c("f", "g")) {
    pd0 <- pdp_sword(forest, Xf, v)
    pd1 <- pdp_sword(forest, Xf, v, ice = TRUE, ylim = c(-10, 10))
    ice <- attr(pd1, "ice")
    expect_equal(dim(ice), c(150L, nrow(pd0)))
    expect_identical(colnames(ice), as.character(pd0$x))
    expect_identical(pd1$yhat, pd0$yhat)
    expect_equal(unname(colMeans(ice)), pd0$yhat)
  }
})

# --- pdp_sword() / plot_vi_sword(): input checks and axes ---------------------

test_that("pdp_sword() requires a data frame and a single variable name", {
  forest <- SWORD(X, y, m = 3, oob = FALSE)
  pdf(NULL)
  on.exit(dev.off())
  expect_error(pdp_sword(forest, as.matrix(X), "x1"), "data frame")
  expect_error(pdp_sword(forest, X, c("x1", "x2")), "one column")
  expect_error(pdp_sword(forest, X, 1), "one column")
})

test_that("pdp_sword() and plot_vi_sword() accept user axis arguments", {
  Xb <- X
  Xb$x1 <- Xb$x1 * 1e6
  forest <- SWORD(Xb, y * 1e5, m = 3, oob = FALSE)
  pdf(NULL)
  on.exit(dev.off())
  expect_no_error(pdp_sword(forest, Xb, "x1"))
  expect_no_error(pdp_sword(forest, Xb, "x1", ice = TRUE))
  expect_no_error(pdp_sword(forest, Xb, "x1", yaxt = "s", xaxt = "s"))
  expect_no_error(pdp_sword(forest, Xb, "x1", axes = FALSE))
  expect_no_error(plot_vi_sword(forest))
  expect_no_error(plot_vi_sword(forest, axes = TRUE))
  pd <- pdp_sword(forest, Xb, "x1", ylab = "custom")
  expect_named(pd, c("x", "yhat"))
})
