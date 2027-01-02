# Changelog

All notable changes to this project will be documented in this file.

## [11.0.0] - 2027-01-02

Splines are now the default. They also have better default settings, use less memory and are easier to tune.

### Breaking Changes
- **Splines Are the Default:** The default `term_type` in `APLRRegressor` and `APLRClassifier` is now `"spline"` instead of `"aplr"`. To get the same models as before, use `term_type="aplr"`:
  - **In your own code:** Add `term_type="aplr"` if you use `prioritized_predictors_indexes`, which splines do not support. Training otherwise stops with an error.
  - **In `APLRTuner`:** Add `"term_type": ["aplr"]` to your dictionary if you want piecewise linear terms. A dictionary without `term_type` now only trains splines. `ridge_penalty` has no effect on them, and `min_observations_in_split` rarely matters.
  - **Saved models:** These work as before and keep their `term_type`.
- **New Default Settings for Splines:** Models with `term_type="spline"` change when they are trained again. Specify the old values to get the same models as before:

  | Parameter | Before | Now |
  |---|---|---|
  | `spline_degrees_of_freedom` | `3.0` | `0.0` (chosen automatically: 3, 4 or 6) |
  | `interaction_degrees_of_freedom` | `6.0` | `0.0` (twice the value for main effects, as before) |

### Should You Use Splines or Piecewise Linear Terms?
It depends on the data, so try both if you can. `APLRTuner` does this by default. Splines were compared with piecewise linear terms on 69 benchmark datasets with up to 100000 training observations, which were not used to choose the new automatic settings:
- **Prediction error:** 2.9% lower on average with splines, but only 0.3% lower on a typical dataset (the median). The average depends much on a few datasets, and is 1.7% without the one that improved the most. Splines were more than 1% better on 30 datasets and more than 1% worse on 15. The difference on a single dataset was from 57% lower to 36% higher.
- **Interpretation:** Splines gave about 40% fewer main effects and interactions, and these have no kinks. However, main effects changed direction more often, 2.9 times instead of 0.7 on average. Try a lower `spline_degrees_of_freedom` if they are too wiggly.
- **Training time:** 34% lower in total with splines, because they were much faster on some of the datasets that take the longest. On a typical dataset, the training time was about the same, and splines were slower on about half of the datasets.

These figures may be slightly optimistic, because the same datasets were also used to evaluate an earlier version of the new settings.

Compared with the previous default settings for splines, the error was 2.1% lower on average and 0.2% lower on a typical dataset, and training took 34% less time in total. Main effects change direction more often than before, 2.9 times instead of 1.6 on average.

### Added
- **Automatic Degrees of Freedom:** When `spline_degrees_of_freedom` is `0`, the value depends on how much information there is in the response. Use the new method `get_degrees_of_freedom_used` to see the values that were used. The API reference describes the rule.
- **`interaction_degrees_of_freedom_multiplier`:** Decides how important interactions are compared to main effects. The default is 2. Higher values usually make interactions more important. It is not used if `interaction_degrees_of_freedom` is specified.
- **Separate Searches in `APLRTuner`:** `parameters` can now also be a list of dictionaries, for example one for each `term_type`.

### Changed
- **Less Memory for Splines:** Training with splines used 34% to 54% less memory than before in tests with 2 to 7.5 million values in `X`, and less than piecewise linear terms. Training is not slower, and the models are the same when the settings are the same.
- **Better Search for Splines in `APLRTuner`:** The default search trains 33 models instead of 27. For splines, it now tunes `spline_degrees_of_freedom` (3, 4 and 6), `interaction_degrees_of_freedom_multiplier` (1 and 2) and `penalty_for_interactions` (0, 0.5 and 1). Combinations that give identical models are only trained once. The search for piecewise linear terms is the same as before.
- **Updated Examples and Presentation:** These now show how to tune each type of term separately.

### Fixed
- **Splines Without Interactions:** `penalty_for_interactions=1.0` now always gives a model without interactions, as documented. Splines could previously still have interactions if `predictor_penalties_for_interactions` was provided to `fit`.

## [10.30.0] - 2026-12-31

### Added
- **Splines:** The new parameter `term_type` in `APLRRegressor` and `APLRClassifier` can be set to `"spline"`. The model then consists of smoothing splines for main effects and tensor product splines for two-way interactions, normally with one term for each predictor or pair of predictors. Predictors with only two values have ordinary regression coefficients. The default is `"aplr"`, which gives the same models as before. On 49 benchmark datasets with at most 20000 training observations, the prediction error with splines was on average 1.0% lower than with `"aplr"` (median 0.7% lower), with 79 instead of 2108 terms on average. It was more than 1% lower on 22 datasets and more than 1% higher on 12, with changes from -28% to +45%. Choosing the term type with the lowest cross-validation error, which `APLRTuner` can do, reduced the error by 2.9% on average. Details:
  - The new parameters `spline_degrees_of_freedom` (default 3.0) and `interaction_degrees_of_freedom` (default 6.0) are the most important settings for how smooth the main effects and interactions are. Lower values give smoother effects and often predict better on small datasets, while higher values can predict better on large datasets with complex effects. See the API reference for advice. `interaction_knots` limits how detailed interactions can be.
  - Most other options can be used with splines, including monotonic constraints, `max_terms`, predictor specific learning rates and penalties, and starting with linear or main effects. The exceptions are `prioritized_predictors_indexes` and `ridge_penalty`. A `max_interaction_level` above 1 gives the same model as 1.
  - The new method `get_spline_formulas` in `APLRRegressor` returns the exact formula of each spline, so that predictions can be calculated outside of Python. For `APLRClassifier`, use it on the models from `get_logit_model`.
- **Interactions Without Main Effects:** The new argument `interactions_without_main_effects` in `fit` specifies interactions between predictors that cannot have main effects, for example coordinates. This makes it possible to train a model without any main effects.
- **Number of Interactions as a Share:** `max_interactions` can now also be a float, which is interpreted as a share of the number of columns in `X` and rounded up. Note that `1` allows one interaction, while `1.0` allows as many interactions as there are columns.

### Changed
- **`APLRTuner` Also Tries Splines by Default:** The default search space now includes `"term_type": ["aplr", "spline"]`, so the best model can be of either type. This increases the number of models that are trained from 18 to 27 when `parameters` is not provided. Combinations that would give identical spline models, because they only differ in `ridge_penalty` or in a `max_interaction_level` of 1 or higher, are only trained once. Use `"term_type": ["aplr"]` to only get piecewise linear terms, for example if `prioritized_predictors_indexes` is used, since splines do not support it. The default `term_type` in `APLRRegressor` and `APLRClassifier` is still `"aplr"`.
- **Updated Examples:** The examples now also tune `term_type`, and the new example `train_aplr_regression_using_splines.py` shows how to train a model with splines and use their formulas.

### Fixed
- **Models From Earlier Versions on Windows ARM:** Models that were saved by versions before `10.29.0` could give invalid (NaN) predictions in version `10.29.0` on Windows with an ARM processor when `cap_predictions_to_minmax_in_training` was `True`.

## [10.29.0] - 2026-12-27

### Changed
- **Higher Default `m`:** The default maximum number of boosting steps, `m`, has been increased from 3000 to 10000 in `APLRRegressor`, `APLRClassifier` and the default search space of `APLRTuner`. Early stopping still ends training when the validation error stops improving, so models that already stopped before 3000 steps are not expected to change. On 49 benchmark datasets with at most 20000 training observations, the prediction error was lower on 10 datasets, practically unchanged (within 0.05%) on 39 and higher on none. The average reduction was 0.6%, and the largest was 13.6%. Training takes longer when the additional steps are used.
- **Lower Memory Usage:** Training and prediction use less memory, without changing the models or increasing training or prediction time. Memory use during training no longer grows with `m` multiplied by the number of terms. In a test with 10000 boosting steps and 10 cross-validation folds, the peak memory added by training fell from 609 to 73 MB. In tests with 100000 to 300000 rows and few boosting steps, it fell by 24% to 40%. The main reasons are:
  - Only the changes in coefficients are stored for each boosting step, instead of the coefficients of all terms.
  - Fewer copies of the data are made during preprocessing, training and prediction.
  - Data that is only needed during training is freed earlier.
- **Terms Do Not Extrapolate by Default:** When `cap_predictions_to_minmax_in_training` is `True`, the values of each term are now capped to their range in the training data before the predictions are capped as before. Main effects are then constant outside the range of the predictor in the training data. Training is not affected, but prediction took approximately 10% longer in a test. On 49 benchmark datasets with at most 20000 training observations, the prediction error was lower on 28 datasets, practically unchanged (within 0.05%) on 15 and higher on 6. The average change was -0.4%, and the largest changes were -6.5% and +7.0%. In addition:
  - The default value of `cap_predictions_to_minmax_in_training` in `APLRClassifier` has been changed from `False` to `True`.
  - Methods that calculate terms, contributions or importance for provided data now also have this parameter, with `True` as the default, so that they are consistent with predictions. These are `calculate_terms`, `calculate_feature_importance`, `calculate_term_importance`, `calculate_local_feature_contribution`, `calculate_local_term_contribution` and `calculate_local_contribution_from_selected_terms`. `get_main_effect_shape`, `get_unique_term_affiliation_shape` and `plot_affiliation_shape` also have this parameter. For interactions, it matters for combinations of predictor values that are not in the training data. For main effects, it has practically no effect on the shapes.
  - Set the parameter to `False` if the model needs to extrapolate, for example when a predictor is a year and predictions are made for future years.
  - Models that were saved by earlier versions do not contain the ranges of their terms. For these, only predictions are capped until the model has been trained again.
- **Stricter Validation of Input:** `fit` now raises an error if `group` is provided with a different number of rows than `y`, also when `group` is not used by the loss function or validation tuning metric. `set_term_names` raises an error if there are fewer names than predictors.

### Fixed
- **Crashes and Invalid Memory Access:** The following could crash Python or give undefined results, and now raise an error or work as intended:
  - A `group` with too few rows, or too few names in `set_term_names`.
  - Custom functions that return an incorrect number of values.
  - A predictor index in `interaction_constraints` equal to the number of predictors when `preprocess` is `False`.
  - `group_mse_by_prediction_bins` equal to zero when `validation_tuning_metric` is `group_mse_by_prediction`.
  - Sorting of values that contain NaN.
  - Failure to start the threads for `n_jobs`. Training then continues with one thread.
  - Importing or training on Windows when another package had already loaded an older version of the Microsoft C++ runtime. This affected the wheels for Python 3.8 with pandas 2.0.3.
- **Failed Training:** When training fails, for example because of an error in a custom function, the model is now left untrained and its training data is freed. Previously, the model could be left partly trained, and `predict` did not raise an error.
- **Predictions After Linear or Main Effects First:** When `num_first_steps_with_linear_effects_only` or `boosting_steps_before_interactions_are_allowed` is used, the model goes back to its best boosting step before continuing with non-linear effects or interactions. The predictions used in the following boosting steps are now also taken from the best boosting step. Previously, they came from the last one, so the following steps and their validation errors did not match the model. Models trained with these hyperparameters can change. Neither is used by default.
- **Eligibility of Terms:** Terms that are ineligible because of `ineligible_boosting_steps_added` no longer become eligible too early when the number of eligible and ineligible terms exceeds `m`. This could change models trained with a low `m`.
- **Arguments to `fit` in `APLRClassifier`:** `monotonic_constraints`, `interaction_constraints`, `prioritized_predictors_indexes` and the predictor specific arguments now refer to the columns in `X`, as documented and as in `APLRRegressor`. Previously, when preprocessing added or moved columns because of missing values or categorical predictors, they referred to the preprocessed columns. They could then raise an error or be applied to the wrong predictor. If you worked around this by providing arguments for the preprocessed columns, then provide them for the columns in `X` instead.
- **Arguments That Were Ignored:** Arguments to `fit` with an incorrect number of values or invalid predictor indexes now raise an error also when `preprocess` is `True`. Previously, they were ignored or partly used. In addition, constraints now work for a predictor with a name that looks like a preprocessed column, for example `a_is_missing`.
- **Too Large Boosting Steps for Some Loss and Link Functions:** The size of boosting steps depends on the second derivative of the loss, which can be close to zero or negative for some combinations of `loss_function` and `link_function`. Boosting steps could then become so large that training diverged or stopped immediately. The second derivative is now never lower than its expected value. This changes models that use:
  - The log link with other loss functions than `poisson`, `gamma`, `negative_binomial`, `weibull`, and `tweedie` with a `dispersion_parameter` below 2. The most affected combination is `mse` with the log link.
  - The identity link with `poisson`, `gamma`, `tweedie`, `negative_binomial` or `weibull`.
  - Custom link functions, except with `binomial`.

  In a test with six such combinations on 9 datasets that were not used during development, with at most 20000 training observations, the prediction error was lower in 33 cases, practically unchanged (within 0.05%) in 4 and higher in 16. The median change was -3.4%, and the largest changes were -99% and +8%. There was no clear benefit for `mae` and `huber` with the log link. Training typically took 17% longer for these combinations. Models that use `mse` with the identity link, and classification models, are not affected.
- **Negative Binomial Loss:** The second derivative was incorrect, and `dispersion_parameter` was not adjusted for the scaling of the response that is done during training with the log link. The expected second derivative is now used with the log link. In a test on 10 datasets with two values of `dispersion_parameter` and at most 20000 training observations, the prediction error was lower than before in 19 of 20 cases, with a median change of -3.1%. Total training time was approximately 75% lower.
- **Cauchy Loss and Custom Loss Functions With the Log Link:** `dispersion_parameter` is now adjusted for the scaling of the response for `cauchy`. Custom gradient and Hessian functions now receive the original instead of the scaled response and predictions.
- **Exponential Power Loss:** Training no longer fails to converge when `dispersion_parameter` is 1 or lower.
- **Two Categories in `APLRClassifier`:** For the second category, `get_logit_model` returned cross-validation predictions and responses for the first category, and capped predictions used the limits of the first category.
- **Models From `get_logit_model`:** They now accept the same data as the classifier, including missing values and categorical predictors.
- **Weighted Gini:** `negative_gini` now uses `sample_weight` for the response, and no longer depends on the order of observations with equal predictions. This affects `get_cv_error` and tuning, but not the training of a model.
- **Group Losses:** Using `group_mse_cycle` with another `validation_tuning_metric` than the default no longer crashes Python. Groups where all observations have zero `sample_weight` no longer prevent training with `group_mse`.
- **Time Limit:** An infinite or very high `time_limit` no longer stops training after the first boosting step.
- **Early Stopping:** When `num_first_steps_with_linear_effects_only` or `boosting_steps_before_interactions_are_allowed` is used, boosting steps without improvement are now counted from the start of each phase. Previously, training could end shortly after non-linear effects or interactions were allowed.
- **Interactions of Higher Order:** When two or more conditions in an interaction were redundant because of each other, all of them were removed. One of them is now kept. This can only change models with a high `max_interaction_level` or with predictors that contain the same information.
- **Other:** Data frames with column names that are not strings, such as integers, are now accepted. A `sample_weight` that only contains zeros raises an informative error. `APLRTuner` selects a model also when all cross-validation errors are infinite, and no longer keeps the best model from an earlier fit.

## [10.28.0] - 2026-12-23

Models trained with this version differ from those trained with version `10.27.0`, also when hyperparameters are the same. The structure of models has not changed: an uncapped prediction is still the inverse link of a single intercept plus the coefficient multiplied by the value of each term. Default hyperparameters have not changed.

### Changed
- **Faster Training:** `APLRRegressor` and `APLRClassifier` trained approximately 4 to 24 times faster than in version `10.27.0` on 13 regression and classification datasets with 442 to 60000 rows (single-threaded). The main reasons are:
  - Predictors are binned once, and split points are found from sums over bins. The time spent on searching for split points is now proportional to the number of bins instead of the number of bins squared, and data is no longer sorted in each boosting step.
  - Sums, bins and the rows selected by interactions are reused between boosting steps. The memory used for this is bounded.
  - Predictions and gradients are updated once per boosting step instead of twice.
  - Faster imputation of medians, Tweedie calculations and determination of which interactions to consider, as well as less overhead when `n_jobs` is not `1`.
- **Better Predictiveness:** The coefficient of a term is now estimated jointly with a change in the intercept of the model. Previously, predictors with values far from zero, such as years and coordinates, were more difficult to use efficiently. In addition, the linear predictor no longer starts at zero. It starts at the value that makes the initial prediction equal to the weighted average response. With the identity link, the `mae` and `quantile` loss functions instead start at the weighted median and the weighted quantile of the response. Custom loss and link functions still start at zero. The new starting point was introduced so that boosting steps are not spent on finding the overall level of the response, but it had no measurable effect on the prediction error. The ridge penalty is now scaled by the variation of a predictor around its mean instead of around zero, so a given `ridge_penalty` is weaker than before for terms with split points on predictors with values far from zero. On 24 datasets that were not used during development, the prediction error was 2.6% lower on average. It was lower on 19 datasets, practically unchanged (within 0.05%) on 1 and higher on 4. See the benchmark results below.
- **Interpretability:** The number of terms, main effects and interactions in models is on average similar to or lower than before, although it can be higher for some datasets.
- **Fewer Bins:** Bins are now created once for each predictor instead of separately for each interaction. Low values of `bins` can therefore give worse predictions than before. The default value is recommended.

### Added
- **Benchmarks:** Added `benchmark/benchmark_training.py`, which measures training speed, and `benchmark/benchmark_predictiveness.py`, which measures prediction error and model complexity on test data. They use 18 regression, 12 Poisson and Tweedie, and 19 classification datasets, divided into datasets for development and holdout. Both can compare two builds.
- **Tests:** Added tests that verify the split point search against least squares, that predictions can be decomposed into the intercept and contributions from terms, and that reusing calculations does not influence results.

### Benchmark Results

Change in prediction error on test data from version `10.27.0`, for 24 datasets that were not used during development. Negative values mean that version `10.28.0` is better. Models were trained with default hyperparameters on at most 20000 observations, and changes are averages over three random splits into training and test data. For the four insurance datasets, the training data was sampled so that half of the observations have claims, with sample weights adjusted accordingly. The error is 1 - R² for regression, log loss for classification, and deviance divided by the deviance of an intercept-only model for Poisson and Tweedie. Better, tied and worse are numbers of datasets, where tied means a change within 0.05%.

The improvement is clear for regression and for all datasets combined. The changes for Poisson, Tweedie and classification are too uncertain to be distinguished from chance. One dataset with house prices and coordinates contributes about a third of the improvement for regression and almost all of it for Tweedie. The largest increases in error were 5.7% and 4.1%, both on classification datasets.

| Type                                    | Datasets | Average change in error | Better | Tied | Worse | Average number of terms (10.27.0) | Average number of terms (10.28.0) |
| --------------------------------------- | -------: | ----------------------: | -----: | ---: | ----: | --------------------------------: | --------------------------------: |
| Regression                              |        8 |                   -4.5% |      8 |    0 |     0 |                              3441 |                              3240 |
| Regression, without house prices        |        7 |                   -3.5% |      7 |    0 |     0 |                              3620 |                              3338 |
| Poisson, log link                       |        3 |                   -1.9% |      3 |    0 |     0 |                               329 |                               243 |
| Tweedie, log link                       |        3 |                   -4.4% |      2 |    1 |     0 |                               879 |                               971 |
| Tweedie, log link, without house prices |        2 |                   -0.1% |      1 |    1 |     0 |                               167 |                               156 |
| Classification                          |       10 |                   -0.6% |      6 |    0 |     4 |                              1064 |                               896 |
| All                                     |       24 |                   -2.6% |     19 |    1 |     4 |                              1741 |                              1605 |

## [10.27.0] - 2026-09-13

### Added
- **Wall-clock `time_limit` for fitting:** `APLRRegressor` and `APLRClassifier` accept a new optional `time_limit` constructor parameter (seconds, default `NaN` for no limit). The budget is shared across the cross validation folds and, for the classifier, across the one-vs-rest logit models; time saved by a fold or model that stops early is handed to the remaining ones. Boosting for a fold ends after the step that exhausts its share and the completed steps are used for model selection as before, so a limited fit still returns a valid model. The parameter round-trips through `get_params`, `set_params` and pickling, and older pickles load with the limit disabled.

## [10.26.0] - 2026-08-23

### Added
- **Scikit-learn Estimator Compatibility:** `APLRRegressor` and `APLRClassifier` now follow the essential sklearn estimator contract without requiring `scikit-learn` as a runtime dependency. Their `fit()` methods return `self`, both expose `n_features_in_` after fitting, and the standard estimator metadata is now present for compatibility with common sklearn workflows such as cloning, pipelines, and parameter search.
- **Scikit-learn Compatibility Test Coverage:** Added a dedicated `test` extra to `setup.py` (`pytest` and `scikit-learn`) and a focused compatibility suite in `tests/test_sklearn_compatibility.py`. The wheel CI test environment runs this compatibility suite when the target supports `scikit-learn` and skips it cleanly otherwise, while normal installs remain lean.
- **Expanded Unit Test Coverage:** Reworked the C++ tests to use deterministic synthetic data and added broad coverage for preprocessing, losses, links, interactions, constraints, ridge penalties, bin construction, threading, validation, and model APIs. Expanded the Python tests to cover wrapper behavior, callbacks, advanced fit arguments, serialization, plotting, classifier modes, tuner behavior, and error handling.

### Changed
- **Wheel Test Validation:** Unix wheel builds now compile and run `cpp/tests.cpp` before running the Python test suite. The wheel workflows attempt to install `scikit-learn` on supported targets and skip the compatibility test cleanly when it is unavailable, while also running on every push and weekly on the repository's default branch. Uploaded wheel artifacts are retained for seven days. Windows wheel test jobs remain skipped as configured.

## [10.25.0] - 2026-08-16

### Changed
- **Default Interaction Penalty Increased:** Updated the default value of `penalty_for_interactions` from `0.0` to `0.5` in both `APLRRegressor` and `APLRClassifier`. This default was chosen based on empirical evidence, while also improving model interpretability by discouraging unnecessary interactions.
- **Updated Default `APLRTuner` Search Space:** Expanded and rebalanced the default tuning grid to include `penalty_for_interactions` as a tunable parameter. The new defaults are `m=[3000]`, `v=[0.5]`, `max_interaction_level=[1]`, `penalty_for_interactions=[0.0, 0.5, 1.0]`, `min_observations_in_split=[0.3, 0.4, 0.5]`, and `ridge_penalty=[0, 0.0001]`.

### Added
- **Wheel CI Test Gating with Pytest:** Added `pytest` to cibuildwheel on non-Windows wheels; Windows wheel tests are currently skipped.
- **Smoke Test Coverage:** Added a smoke test in `tests/tests.py` that fits both regressor and classifier models on a dataset with 1000 rows and verifies prediction paths.
- **Build Optimization Defaults:** Added conservative cross-platform compiler optimization flags in `setup.py` (`-O2` on Linux/macOS and `/O2` on Windows), which are applied during source extension and wheel builds to provide consistent release performance without aggressive optimizations.

### Documentation
- **API References Updated:** Updated API reference docs for regression, classification, and tuner defaults to reflect the new `penalty_for_interactions` default and updated tuner grid.
- **Examples Updated:** Updated training examples to align with the revised tuning strategy and to include `penalty_for_interactions` in tuning.

## [10.24.1] - 2026-08-13

### Fixed
- **Restored Safe Output Redirection in Python Fit Bindings:** Fixed the regression in version `10.24.0` where the native `fit` bindings wrote C++ training output directly to `stdout` instead of redirecting it through Python. The fix restores a safe redirection guard so training output is captured correctly without bypassing the Python output stream.

## [10.24.0] - 2026-08-12

### Added
- **Python 3.15 Support:** Added compatibility with Python 3.15.

### Fixed
- **Corrected Hessian Usage and Hessian Calculations:** Disabled Hessian-based updates for `binomial` loss and `logit` link models because the non-Hessian formulation is more predictive in those settings. Also corrected the underlying Hessian calculations for the remaining supported cases.
- **Resolved Segmentation Fault in Python Fit Bindings:** Removed the pybind11 output-redirection guard from the native `fit` bindings because it caused a segmentation fault during training in the Python extension. As a result, C++ console output from the training process is emitted directly to the terminal instead of being captured/re-directed by Python.

### Documentation
- **Updated Examples and Presentation:** Examples and the presentation have been updated to mention `penalty_for_non_linearity` and `penalty_for_interactions` instead of `num_first_steps_with_linear_effects_only` and `boosting_steps_before_interactions_are_allowed` respectively.
- **API Reference:** Updated the API reference with information on how to pass the custom function `calculate_custom_differentiate2_predictions_wrt_linear_predictor_function` (second order differentiation).

## [10.23.0] - 2026-05-16

### Added
- **Hessian-Based Optimization:** Integrated second-order derivative information (Hessian) to accelerate convergence for models using non-MSE loss functions or non-identity link functions (e.g., `logit`, `log`). This improvement allows for more precise updates in each boosting step, often leading to better performance in fewer iterations.
- **Custom Hessian Support:** Added the `calculate_custom_hessian_function` parameter to `APLRRegressor`. Users can now provide a custom function to compute the second-order derivative for their own loss functions, ensuring that custom objectives also benefit from faster convergence.

### Deprecated
- **`faster_convergence` Parameter:** The `faster_convergence` parameter in `APLRRegressor` is now deprecated. It is superseded by the more robust and mathematically sound Hessian-based optimization, which is now the standard method for accelerating convergence in relevant tasks.

## [10.22.1] - 2026-04-25

### Fixed
- **Preprocessing-Aware Fit Arguments:** Fixed a bug where predictor-specific fit arguments were not correctly mapped to transformed columns when `preprocess=True`. The model now correctly handles cases where raw features are expanded into multiple columns due to one-hot encoding or the addition of missing value indicator flags. This ensures that constraints (e.g., monotonicity), prioritization, and custom penalties/learning rates are properly applied to the resulting features. For monotonicity, constraints are applied to the primary numeric feature but specifically excluded (set to 0) for generated dummy columns and missing value flags. Affected arguments include `prioritized_predictors_indexes`, `monotonic_constraints`, `interaction_constraints`, `predictor_learning_rates`, `predictor_penalties_for_non_linearity`, `predictor_penalties_for_interactions`, and `predictor_min_observations_in_split`.

## [10.22.0] - 2026-02-24

### Added
- **Sequential Tuning in `APLRTuner`:** Introduced a new `sequential_tuning` boolean parameter to `APLRTuner`. When `True`, hyperparameters are tuned sequentially in the order they appear in the `parameters` dictionary, which can be significantly faster than a full grid search. This method avoids re-testing duplicate parameter combinations.

### Changed
- **`min_observations_in_split` Parameter:** The `min_observations_in_split` and `predictor_min_observations_in_split` parameters are now floats. The default for `min_observations_in_split` has been updated to `0.3`. Values below 1.0 are interpreted as a power of the total number of training observations. For example, with 10,000 training observations, a value of `0.5` results in a minimum of `ceil(10000**0.5) = 100` observations.

### Fixed
- **`APLRClassifier` Type Handling:** Fixed a `TypeError` in `APLRClassifier` that occurred when the target variable `y` was a `pandas.Series` of integers. The model now correctly handles this input by converting it to the expected string format. This also resolves issues when using `APLRTuner` for classification with a `pandas.Series` target.
- **`APLRClassifier` List Handling:** Improved robustness when the target variable `y` is a list. Previously, only the first element was checked to determine if conversion to string was necessary. Now, the entire list is checked, ensuring that mixed-type lists or lists where the first element is a string but others are not are correctly converted to strings.
- **`APLRTuner` Type Hinting:** Corrected the type hint for the `parameters` argument in `APLRTuner` to `Dict[str, List[Any]]`, accurately reflecting that it accepts lists of various value types (e.g., floats, integers, and strings).

### Documentation
- **Updated Examples:** Examples have been updated to reflect the changes to `min_observations_in_split` and to explicitly show the usage of the `sequential_tuning` parameter in `APLRTuner` (set to `False` by default). Additionally, `validation_ratio` is no longer used by default for hyperparameter tuning in the examples.
- **API Reference and Presentation:** Updated documentation to reflect the new behavior of `min_observations_in_split` and `predictor_min_observations_in_split`, the new `sequential_tuning` parameter in `APLRTuner`, and corrected type hints.

## [10.21.0] - 2026-02-21

### Added
- **`validation_ratio` Parameter:** Added `validation_ratio` to the constructor of `APLRRegressor` and `APLRClassifier`. This parameter specifies the ratio of training observations used for validation. When specified, `cv_folds` is ignored. This is useful for speeding up hyperparameter tuning.

### Documentation
- **Updated Examples:** Examples have been updated to use `validation_ratio` for hyperparameter tuning by default, with an option to switch back to cross-validation.
- **API Reference:** Updated documentation to reflect the new `validation_ratio` parameter.
- **README:** Restructured the README to improve navigation. Added a dedicated "Documentation" section consolidating resources, examples, and API references. Added a "Citation" section for the published article.

## [10.20.1] - 2025-12-17

### Fixed
- **Backward Compatibility Regression:** Fixed a regression introduced in version `10.20.0` that caused an `AttributeError` when loading models saved with older versions of APLR.

## [10.20.0] - 2025-12-14

### Breaking Changes
- **Model Compatibility:** Due to the migration of the preprocessing engine from Python to C++, models saved with `aplr` versions `10.18.0` through `10.19.3` are not compatible with version `10.20.0` if they were trained on data that triggered the Python-based preprocessing (e.g., a `pandas.DataFrame` with categorical features or missing values). These older models may fail or produce unexpected results during prediction and must be retrained using version `10.20.0` or newer.

### Changed
- **Preprocessing Engine:** The entire data preprocessing pipeline, including missing value imputation and one-hot encoding, has been moved from Python to C++ for improved robustness. This change ensures that all data transformations are handled within the core engine.

### Added
- **`preprocess` Parameter:** A new boolean parameter `preprocess` has been added to the `APLRRegressor` and `APLRClassifier` constructors.
  - When `True` (default), the model automatically handles missing values and one-hot encodes categorical features in `pandas.DataFrame` inputs.
  - When `False`, automatic preprocessing is disabled. In this mode, the input `X` must be a purely numeric `numpy.ndarray` or `pandas.DataFrame`. This provides greater control for users who prefer to manage their own preprocessing pipelines and can result in performance gains and a lower memory footprint.

## [10.19.3] - 2025-12-07
### Fixed
- **Input Validation for `X_names`**: Resolved a `ValueError` that occurred when a NumPy array was passed to the `X_names` parameter in the `fit` method. The input validation has been enhanced to gracefully handle any list-like iterable (including NumPy arrays and tuples), ensuring robust and predictable behavior when providing feature names for non-DataFrame inputs.

## [10.19.2] - 2025-12-06
### Fixed
- **Memory Optimization:** Optimized the Python preprocessing pipeline to fix a bug that caused unnecessary memory consumption. A "just-in-time" copy mechanism now prevents large data copies during both fitting and prediction, improving memory safety for all input types.
- **Preprocessing Robustness:** Addressed a `RuntimeWarning: Mean of empty slice` that occurred during median imputation in `_preprocess_X_fit` when a column contained only missing values. The median calculation now gracefully handles such cases.
- **Backward Compatibility:** Improved `__setstate__` to safely load older pickled models by initializing new preprocessing attributes to their correct default types (e.g., `[]`), preventing `TypeError` exceptions.

### Changed
- **Code Quality and Maintainability:** The entire Python preprocessing pipeline was refactored into a clean `fit`/`transform` pattern. This separation of concerns removes boolean flags and significantly improves code clarity, making it easier to maintain and debug.
- **Type Hinting:** Added comprehensive type hints to all preprocessing methods for better readability and to enable static analysis.

### Documentation
- Updated API references and changelog for improved clarity and accuracy regarding the automatic preprocessing of `numpy.ndarray` and `pandas.DataFrame` inputs.

## [10.19.1] - 2025-11-22
### Fixed
- Improved thread safety in the parallel processing loop for estimating term split points.

## [10.19.0] - 2025-11-16

### Added
- Cross-validation results (predictions, y-values, sample weights, and observation indexes for each fold) are now stored in the fitted `APLRRegressor` model.
- This allows for more detailed post-training analysis of the cross-validation process.
- The CV results are persisted when the model is pickled.
- New methods in `APLRRegressor` to access this data:
  - `get_num_cv_folds()`
  - `get_cv_validation_predictions(fold_index)`
  - `get_cv_y(fold_index)`
  - `get_cv_sample_weight(fold_index)`
  - `get_cv_validation_indexes(fold_index)`
- New method `clear_cv_results()` in both `APLRRegressor` and `APLRClassifier` to manually clear the stored cross-validation data and free up memory.

### Fixed
- Corrected a bug in `APLRRegressor` where `sample_weight` was not handled correctly. The initialization (if not provided) and normalization of sample weights now occur on the full dataset before it is split into training and validation sets. This ensures consistent weight scaling across all cross-validation folds.

## [10.18.1] - 2025-10-30

### Fixed
- **Improved Backward Compatibility for Saved Models:** Resolved an issue where loading models trained with older versions of `aplr` would fail due to missing attributes. The `__setstate__` method now initializes new preprocessing-related attributes to `None` for older models, ensuring they can be loaded and used without `AttributeError` exceptions.
- **Stability for Unfitted Models:** Fixed a crash that occurred when calling `predict` on an unfitted `APLRClassifier`. The model now correctly raises a `RuntimeError` with an informative message in this scenario, improving stability and user feedback.
- **Restored Flexibility for `X_names` Parameter:** Fixed a regression from v10.18.0 where the `X_names` parameter no longer accepted `numpy.ndarray` or other list-like inputs. The parameter now correctly handles these types again, restoring flexibility for non-DataFrame inputs.

## [10.18.0] - 2025-10-29

### Added
- **Automatic Data Preprocessing with `pandas.DataFrame`**:
  - The model now automatically handles missing values and categorical features.
  - **Missing Value Imputation**: For both `numpy.ndarray` and `pandas.DataFrame` inputs, columns with missing values (`NaN`) are imputed using the column's sample weighted median. A new binary feature (e.g., `feature_name_missing`) is created to indicate where imputation occurred.
  - **Categorical Feature Encoding**: When a `pandas.DataFrame` is provided, columns with `object` or `category` data types are automatically one-hot encoded. The model gracefully handles unseen category levels during prediction by creating columns for all categories seen during training and setting those of them not seen during prediction to zero.

### Changed
- **Enhanced Flexibility in `APLRClassifier`**: The classifier now automatically converts numeric target arrays (e.g., `[0, 1, 0, 1]`) into string representations, simplifying setup for classification tasks.
- **Updated Documentation and Examples**: The API reference and examples have been updated to reflect the new automatic preprocessing capabilities.
