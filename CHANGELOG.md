# Changelog

All notable changes to this project will be documented in this file.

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
