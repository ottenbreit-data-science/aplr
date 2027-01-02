from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import aplr_cpp
import itertools

try:
    from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
except ImportError:

    class BaseEstimator:
        def __sklearn_tags__(self):
            return None

    class ClassifierMixin:
        def __sklearn_tags__(self):
            return None

        def score(self, X, y, sample_weight=None):
            raise ImportError(
                "scikit-learn is required for score() and sklearn estimator compatibility."
            )

    class RegressorMixin:
        def __sklearn_tags__(self):
            return None

        def score(self, X, y, sample_weight=None):
            raise ImportError(
                "scikit-learn is required for score() and sklearn estimator compatibility."
            )


FloatVector = np.ndarray
FloatMatrix = np.ndarray
IntVector = np.ndarray
IntMatrix = np.ndarray


def _get_number_of_interactions(
    max_interactions: Union[int, float], number_of_columns: int
) -> int:
    """Integers are the number of interactions. Floats are relative to the number of columns in X, for example 0.5 for 50%."""
    if not isinstance(max_interactions, (float, np.floating)):
        return max_interactions
    if not np.isfinite(max_interactions) or max_interactions < 0:
        raise ValueError("max_interactions must be finite and cannot be negative.")
    return int(np.ceil(max_interactions * number_of_columns))


def _dataframe_to_cpp_dataframe(df: pd.DataFrame) -> aplr_cpp.CppDataFrame:
    """Converts a pandas DataFrame to a CppDataFrame."""
    cpp_df = aplr_cpp.CppDataFrame()
    for col_name in df.columns:
        col = df[col_name]
        if pd.api.types.is_numeric_dtype(col.dtype):
            # Convert numeric columns to std::vector<double>
            # NaNs are preserved and handled in C++
            cpp_df.add_numeric_column(
                str(col_name), col.to_numpy(dtype=np.float64, na_value=np.nan)
            )
        elif (
            isinstance(col.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(col.dtype)
            or pd.api.types.is_string_dtype(col.dtype)
        ):
            # Convert categorical/object/string columns to std::vector<std::string>
            # Missing values (None, np.nan) are converted to empty strings for C++ handling
            cpp_df.add_categorical_column(
                str(col_name), col.astype(str).fillna("").tolist()
            )
        else:
            raise TypeError(
                f"Unsupported column type for column '{col_name}': {col.dtype}"
            )
    return cpp_df


def _prepare_input_data(
    X: Union[pd.DataFrame, FloatMatrix], preprocess: bool
) -> Union[aplr_cpp.CppDataFrame, FloatMatrix]:
    """
    Prepares the input data for the C++ backend.

    If X is a pandas DataFrame, it's converted. If preprocess is True, it becomes
    a CppDataFrame. If preprocess is False, it's converted to a NumPy array.
    NumPy arrays are passed through as is.
    """
    if isinstance(X, pd.DataFrame):
        if preprocess:
            cpp_df = _dataframe_to_cpp_dataframe(X)
            # It is only used once, so its memory can be freed when the data has been preprocessed
            cpp_df.allow_release_of_data()
            return cpp_df
        else:
            # Check if all columns are numeric before converting
            if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
                raise RuntimeError(
                    "Cannot convert DataFrame to matrix if it contains non-numeric columns. "
                    "Please ensure all columns are numeric or set preprocess=True."
                )
            return X.to_numpy(dtype=np.float64)
    return X


def _build_progress_callback(verbosity: int):
    if verbosity <= 0:
        return None

    def _progress_callback(message: str):
        print(message, flush=True)

    return _progress_callback


class APLRRegressor(RegressorMixin, BaseEstimator):
    _estimator_type = "regressor"

    def __sklearn_tags__(self):
        method = getattr(super(), "__sklearn_tags__", None)
        if method is not None:
            return method()
        return None

    def __init__(
        self,
        m: int = 10000,
        v: float = 0.5,
        random_state: int = 0,
        loss_function: str = "mse",
        link_function: str = "identity",
        n_jobs: int = 0,
        cv_folds: int = 5,
        bins: int = 300,
        max_interaction_level: int = 1,
        max_interactions: Union[int, float] = 100000,
        min_observations_in_split: float = 0.3,
        ineligible_boosting_steps_added: int = 15,
        max_eligible_terms: int = 7,
        verbosity: int = 0,
        dispersion_parameter: float = 1.5,
        validation_tuning_metric: str = "default",
        quantile: float = 0.5,
        calculate_custom_validation_error_function: Optional[
            Callable[
                [
                    FloatVector,
                    FloatVector,
                    FloatVector,
                    FloatVector,
                    FloatMatrix,
                ],
                float,
            ]
        ] = None,
        calculate_custom_loss_function: Optional[
            Callable[
                [
                    FloatVector,
                    FloatVector,
                    FloatVector,
                    FloatVector,
                    FloatMatrix,
                ],
                float,
            ]
        ] = None,
        calculate_custom_negative_gradient_function: Optional[
            Callable[
                [FloatVector, FloatVector, FloatVector, FloatMatrix],
                FloatVector,
            ]
        ] = None,
        calculate_custom_transform_linear_predictor_to_predictions_function: Optional[
            Callable[[FloatVector], FloatVector]
        ] = None,
        calculate_custom_differentiate_predictions_wrt_linear_predictor_function: Optional[
            Callable[[FloatVector], FloatVector]
        ] = None,
        boosting_steps_before_interactions_are_allowed: int = 0,
        monotonic_constraints_ignore_interactions: bool = False,
        group_mse_by_prediction_bins: int = 10,
        group_mse_cycle_min_obs_in_bin: int = 30,
        early_stopping_rounds: int = 200,
        num_first_steps_with_linear_effects_only: int = 0,
        penalty_for_non_linearity: float = 0.0,
        penalty_for_interactions: float = 0.5,
        max_terms: int = 0,
        ridge_penalty: float = 0.0001,
        mean_bias_correction: bool = False,
        faster_convergence: bool = False,
        preprocess: bool = True,
        validation_ratio: float = np.nan,
        calculate_custom_hessian_function: Optional[
            Callable[
                [FloatVector, FloatVector, FloatVector, FloatMatrix],
                FloatVector,
            ]
        ] = None,
        calculate_custom_differentiate2_predictions_wrt_linear_predictor_function: Optional[
            Callable[[FloatVector], FloatVector]
        ] = None,
        time_limit: float = np.nan,
        term_type: str = "spline",
        interaction_knots: int = 10,
        spline_degrees_of_freedom: float = 0.0,
        interaction_degrees_of_freedom: float = 0.0,
        interaction_degrees_of_freedom_multiplier: float = 2.0,
    ):
        self.m = m
        self.v = v
        self.random_state = random_state
        self.loss_function = loss_function
        self.link_function = link_function
        self.n_jobs = n_jobs
        self.cv_folds = cv_folds
        self.bins = bins
        self.max_interaction_level = max_interaction_level
        self.max_interactions = max_interactions
        self.min_observations_in_split = min_observations_in_split
        self.ineligible_boosting_steps_added = ineligible_boosting_steps_added
        self.max_eligible_terms = max_eligible_terms
        self.verbosity = verbosity
        self.dispersion_parameter = dispersion_parameter
        self.validation_tuning_metric = validation_tuning_metric
        self.quantile = quantile
        self.calculate_custom_validation_error_function = (
            calculate_custom_validation_error_function
        )
        self.calculate_custom_loss_function = calculate_custom_loss_function
        self.calculate_custom_negative_gradient_function = (
            calculate_custom_negative_gradient_function
        )
        self.calculate_custom_transform_linear_predictor_to_predictions_function = (
            calculate_custom_transform_linear_predictor_to_predictions_function
        )
        self.calculate_custom_differentiate_predictions_wrt_linear_predictor_function = (
            calculate_custom_differentiate_predictions_wrt_linear_predictor_function
        )
        self.boosting_steps_before_interactions_are_allowed = (
            boosting_steps_before_interactions_are_allowed
        )
        self.monotonic_constraints_ignore_interactions = (
            monotonic_constraints_ignore_interactions
        )
        self.group_mse_by_prediction_bins = group_mse_by_prediction_bins
        self.group_mse_cycle_min_obs_in_bin = group_mse_cycle_min_obs_in_bin
        self.early_stopping_rounds = early_stopping_rounds
        self.num_first_steps_with_linear_effects_only = (
            num_first_steps_with_linear_effects_only
        )
        self.penalty_for_non_linearity = penalty_for_non_linearity
        self.penalty_for_interactions = penalty_for_interactions
        self.max_terms = max_terms
        self.ridge_penalty = ridge_penalty
        self.mean_bias_correction = mean_bias_correction
        self.faster_convergence = faster_convergence
        self.preprocess = preprocess
        self.validation_ratio = validation_ratio
        self.calculate_custom_hessian_function = calculate_custom_hessian_function
        self.calculate_custom_differentiate2_predictions_wrt_linear_predictor_function = (
            calculate_custom_differentiate2_predictions_wrt_linear_predictor_function
        )
        self.time_limit = time_limit
        self.term_type = term_type
        self.interaction_knots = interaction_knots
        self.spline_degrees_of_freedom = spline_degrees_of_freedom
        self.interaction_degrees_of_freedom = interaction_degrees_of_freedom
        self.interaction_degrees_of_freedom_multiplier = interaction_degrees_of_freedom_multiplier

        # Creating aplr_cpp and setting parameters
        self.APLRRegressor = aplr_cpp.APLRRegressor()
        self.__set_params_cpp()

    # Sets parameters for aplr_cpp.APLRRegressor cpp object
    def __set_params_cpp(self):
        self.APLRRegressor.m = self.m
        self.APLRRegressor.v = self.v
        self.APLRRegressor.random_state = self.random_state
        self.APLRRegressor.loss_function = self.loss_function
        self.APLRRegressor.link_function = self.link_function
        self.APLRRegressor.n_jobs = self.n_jobs
        self.APLRRegressor.cv_folds = self.cv_folds
        self.APLRRegressor.bins = self.bins
        self.APLRRegressor.max_interaction_level = self.max_interaction_level
        if not isinstance(self.max_interactions, (float, np.floating)):
            self.APLRRegressor.max_interactions = self.max_interactions
        self.APLRRegressor.min_observations_in_split = self.min_observations_in_split
        self.APLRRegressor.ineligible_boosting_steps_added = (
            self.ineligible_boosting_steps_added
        )
        self.APLRRegressor.max_eligible_terms = self.max_eligible_terms
        self.APLRRegressor.verbosity = self.verbosity
        self.APLRRegressor.dispersion_parameter = self.dispersion_parameter
        self.APLRRegressor.validation_tuning_metric = self.validation_tuning_metric
        self.APLRRegressor.quantile = self.quantile
        self.APLRRegressor.calculate_custom_validation_error_function = (
            self.calculate_custom_validation_error_function
        )
        self.APLRRegressor.calculate_custom_loss_function = (
            self.calculate_custom_loss_function
        )
        self.APLRRegressor.calculate_custom_negative_gradient_function = (
            self.calculate_custom_negative_gradient_function
        )
        self.APLRRegressor.calculate_custom_transform_linear_predictor_to_predictions_function = (
            self.calculate_custom_transform_linear_predictor_to_predictions_function
        )
        self.APLRRegressor.calculate_custom_differentiate_predictions_wrt_linear_predictor_function = (
            self.calculate_custom_differentiate_predictions_wrt_linear_predictor_function
        )
        self.APLRRegressor.boosting_steps_before_interactions_are_allowed = (
            self.boosting_steps_before_interactions_are_allowed
        )
        self.APLRRegressor.monotonic_constraints_ignore_interactions = (
            self.monotonic_constraints_ignore_interactions
        )
        self.APLRRegressor.group_mse_by_prediction_bins = (
            self.group_mse_by_prediction_bins
        )
        self.APLRRegressor.group_mse_cycle_min_obs_in_bin = (
            self.group_mse_cycle_min_obs_in_bin
        )
        self.APLRRegressor.early_stopping_rounds = self.early_stopping_rounds
        self.APLRRegressor.num_first_steps_with_linear_effects_only = (
            self.num_first_steps_with_linear_effects_only
        )
        self.APLRRegressor.penalty_for_non_linearity = self.penalty_for_non_linearity
        self.APLRRegressor.penalty_for_interactions = self.penalty_for_interactions
        self.APLRRegressor.max_terms = self.max_terms
        self.APLRRegressor.ridge_penalty = self.ridge_penalty
        self.APLRRegressor.mean_bias_correction = self.mean_bias_correction
        self.APLRRegressor.faster_convergence = self.faster_convergence
        self.APLRRegressor.preprocess = self.preprocess
        self.APLRRegressor.validation_ratio = self.validation_ratio
        self.APLRRegressor.calculate_custom_hessian_function = (
            self.calculate_custom_hessian_function
        )
        self.APLRRegressor.calculate_custom_differentiate2_predictions_wrt_linear_predictor_function = (
            self.calculate_custom_differentiate2_predictions_wrt_linear_predictor_function
        )
        self.APLRRegressor.time_limit = self.time_limit
        self.APLRRegressor.term_type = self.term_type
        self.APLRRegressor.interaction_knots = self.interaction_knots
        self.APLRRegressor.spline_degrees_of_freedom = (
            self.spline_degrees_of_freedom
        )
        self.APLRRegressor.interaction_degrees_of_freedom = (
            self.interaction_degrees_of_freedom
        )
        self.APLRRegressor.interaction_degrees_of_freedom_multiplier = (
            self.interaction_degrees_of_freedom_multiplier
        )

    def fit(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        y: FloatVector,
        sample_weight: FloatVector = np.empty(0),
        X_names: List[str] = [],
        cv_observations: IntMatrix = np.empty([0, 0]),
        prioritized_predictors_indexes: List[int] = [],
        monotonic_constraints: List[int] = [],
        group: FloatVector = np.empty(0),
        interaction_constraints: List[List[int]] = [],
        other_data: FloatMatrix = np.empty([0, 0]),
        predictor_learning_rates: List[float] = [],
        predictor_penalties_for_non_linearity: List[float] = [],
        predictor_penalties_for_interactions: List[float] = [],
        predictor_min_observations_in_split: List[float] = [],
        interactions_without_main_effects: List[List[int]] = [],
    ):
        self.n_features_in_ = X.shape[1]
        self.__set_params_cpp()
        self.APLRRegressor.max_interactions = _get_number_of_interactions(
            self.max_interactions, X.shape[1]
        )
        X = _prepare_input_data(X, self.preprocess)
        progress_callback = _build_progress_callback(self.verbosity)
        if progress_callback is not None:
            self.APLRRegressor.set_progress_callback(progress_callback)
        else:
            self.APLRRegressor.clear_progress_callback()

        try:
            self.APLRRegressor.fit(
                X,
                y,
                sample_weight,
                X_names,
                cv_observations,
                prioritized_predictors_indexes,
                monotonic_constraints,
                group,
                interaction_constraints,
                other_data,
                predictor_learning_rates,
                predictor_penalties_for_non_linearity,
                predictor_penalties_for_interactions,
                predictor_min_observations_in_split,
                interactions_without_main_effects,
            )
        finally:
            self.APLRRegressor.clear_progress_callback()
        return self

    def predict(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatVector:
        X = _prepare_input_data(X, self.preprocess)

        if self.link_function == "custom_function":
            self.APLRRegressor.calculate_custom_transform_linear_predictor_to_predictions_function = (
                self.calculate_custom_transform_linear_predictor_to_predictions_function
            )
        return self.APLRRegressor.predict(X, cap_predictions_to_minmax_in_training)

    def set_term_names(self, X_names: List[str]):
        self.APLRRegressor.set_term_names(X_names)

    def calculate_feature_importance(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        sample_weight: FloatVector = np.empty(0),
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatVector:
        X = _prepare_input_data(X, self.preprocess)
        return self.APLRRegressor.calculate_feature_importance(
            X, sample_weight, cap_predictions_to_minmax_in_training
        )

    def calculate_term_importance(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        sample_weight: FloatVector = np.empty(0),
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatVector:
        X = _prepare_input_data(X, self.preprocess)
        return self.APLRRegressor.calculate_term_importance(
            X, sample_weight, cap_predictions_to_minmax_in_training
        )

    def calculate_local_feature_contribution(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatMatrix:
        X = _prepare_input_data(X, self.preprocess)
        return self.APLRRegressor.calculate_local_feature_contribution(
            X, cap_predictions_to_minmax_in_training
        )

    def calculate_local_term_contribution(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatMatrix:
        X = _prepare_input_data(X, self.preprocess)
        return self.APLRRegressor.calculate_local_term_contribution(
            X, cap_predictions_to_minmax_in_training
        )

    def calculate_local_contribution_from_selected_terms(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        predictor_indexes: List[int],
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatVector:
        X = _prepare_input_data(X, self.preprocess)
        return self.APLRRegressor.calculate_local_contribution_from_selected_terms(
            X, predictor_indexes, cap_predictions_to_minmax_in_training
        )

    def calculate_terms(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatMatrix:
        X = _prepare_input_data(X, self.preprocess)
        return self.APLRRegressor.calculate_terms(X, cap_predictions_to_minmax_in_training)

    def get_term_names(self) -> List[str]:
        return self.APLRRegressor.get_term_names()

    def get_term_affiliations(self) -> List[str]:
        return self.APLRRegressor.get_term_affiliations()

    def get_unique_term_affiliations(self) -> List[str]:
        return self.APLRRegressor.get_unique_term_affiliations()

    def get_base_predictors_in_each_unique_term_affiliation(self) -> List[List[int]]:
        return self.APLRRegressor.get_base_predictors_in_each_unique_term_affiliation()

    def get_term_coefficients(self) -> FloatVector:
        return self.APLRRegressor.get_term_coefficients()

    def get_validation_error_steps(self) -> FloatMatrix:
        return self.APLRRegressor.get_validation_error_steps()

    def get_feature_importance(self) -> FloatVector:
        return self.APLRRegressor.get_feature_importance()

    def get_term_importance(self) -> FloatVector:
        return self.APLRRegressor.get_term_importance()

    def get_term_main_predictor_indexes(self) -> IntVector:
        return self.APLRRegressor.get_term_main_predictor_indexes()

    def get_term_interaction_levels(self) -> IntVector:
        return self.APLRRegressor.get_term_interaction_levels()

    def get_intercept(self) -> float:
        return self.APLRRegressor.get_intercept()

    def get_optimal_m(self) -> int:
        return self.APLRRegressor.get_optimal_m()

    def get_degrees_of_freedom_used(self) -> Tuple[float, float]:
        """
        Returns the degrees of freedom that were used in training for main effects and interactions.
        Both are NaN if the model has not been trained with term_type "spline".
        """
        return (
            self.APLRRegressor.spline_degrees_of_freedom_used,
            self.APLRRegressor.interaction_degrees_of_freedom_used,
        )

    def get_validation_tuning_metric(self) -> str:
        return self.APLRRegressor.get_validation_tuning_metric()

    def get_main_effect_shape(
        self,
        predictor_index: int,
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> Dict[float, float]:
        return self.APLRRegressor.get_main_effect_shape(
            predictor_index, cap_predictions_to_minmax_in_training
        )

    def get_unique_term_affiliation_shape(
        self,
        unique_term_affiliation: str,
        max_rows_before_sampling: int = 500000,
        additional_points: int = 250,
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatMatrix:
        return self.APLRRegressor.get_unique_term_affiliation_shape(
            unique_term_affiliation,
            max_rows_before_sampling,
            additional_points,
            cap_predictions_to_minmax_in_training,
        )

    def get_spline_formulas(self) -> Dict[str, pd.DataFrame]:
        """
        Gets the exact formula of each spline in the model, for example for calculating predictions outside of Python.

        A spline consists of polynomials that each apply to a range of predictor values. The formulas give the values that
        calculate_terms returns by default, and that are used in predictions by default. To calculate such a value:
        1) Limit the predictor x to the range from the lowest value in "from" to the highest value in "to".
        2) Use the row where "from" <= x <= "to".
        3) z = x if transform_scale is 0. Otherwise, z = asinh((x - transform_center) / transform_scale).
        4) d = z - origin.
        5) value = c0 + c1 * d + c2 * d^2 + c3 * d^3.
        6) Limit the value to the range from min_value to max_value.
        Interactions have the same columns for both predictors, with names that end with _1 and _2 in the same order as in the
        name of the term. Their value is the sum of c<i><j> * d_1^i * d_2^j for all i and j from 0 to 3.

        :return: A dictionary where the keys are term names and the values are DataFrames with one row for each polynomial. It
            is empty if the model has no splines. Terms that are not splines have formulas as names and are not included.
        """
        position = ["from", "to", "transform_center", "transform_scale", "origin"]
        formulas: Dict[str, pd.DataFrame] = {}
        for term in self.APLRRegressor.terms:
            if not term.is_spline:
                continue
            pieces = term.get_spline_pieces()
            if pieces.shape[1] == 9:
                columns = position + [f"c{i}" for i in range(4)]
            else:
                columns = [f"{name}_{k}" for k in (1, 2) for name in position]
                columns += [f"c{i}{j}" for i in range(4) for j in range(4)]
            formula = pd.DataFrame(pieces, columns=columns)
            formula["min_value"] = term.min_value_in_training
            formula["max_value"] = term.max_value_in_training
            formulas[term.name] = formula
        return formulas

    def get_cv_error(self) -> float:
        return self.APLRRegressor.get_cv_error()

    def get_num_cv_folds(self) -> int:
        """
        Gets the number of cross-validation folds used during training.

        :return: The number of folds.
        """
        return self.APLRRegressor.get_num_cv_folds()

    def get_cv_validation_predictions(self, fold_index: int) -> FloatVector:
        """
        Gets the validation predictions for a specific cross-validation fold.

        Note that these predictions may be conservative, as the final model is an ensemble of the models
        from all cross-validation folds, which has a variance-reducing effect similar to bagging.

        :param fold_index: The index of the fold.
        :return: A numpy array containing the validation predictions.
        """
        return self.APLRRegressor.get_cv_validation_predictions(fold_index)

    def get_cv_y(self, fold_index: int) -> FloatVector:
        """
        Gets the validation response values (y) for a specific cross-validation fold.

        :param fold_index: The index of the fold.
        :return: A numpy array containing the validation response values.
        """
        return self.APLRRegressor.get_cv_y(fold_index)

    def get_cv_sample_weight(self, fold_index: int) -> FloatVector:
        """
        Gets the validation sample weights for a specific cross-validation fold.

        :param fold_index: The index of the fold.
        :return: A numpy array containing the validation sample weights.
        """
        return self.APLRRegressor.get_cv_sample_weight(fold_index)

    def get_cv_validation_indexes(self, fold_index: int) -> IntVector:
        """
        Gets the original indexes of the validation observations for a specific cross-validation fold.

        :param fold_index: The index of the fold.
        :return: A numpy array containing the original indexes.
        """
        return self.APLRRegressor.get_cv_validation_indexes(fold_index)

    def set_intercept(self, value: float):
        self.APLRRegressor.set_intercept(value)

    def plot_affiliation_shape(
        self,
        affiliation: str,
        plot: bool = True,
        save: bool = False,
        path: str = "",
        cap_predictions_to_minmax_in_training: bool = True,
    ):
        """
        Plots or saves the shape of a given unique term affiliation.

        For main effects, it produces a line plot. For two-way interactions, it produces a heatmap.
        Plotting for higher-order interactions is not supported.

        :param affiliation: A string specifying which unique_term_affiliation to use.
        :param plot: If True, displays the plot.
        :param save: If True, saves the plot to a file.
        :param path: The file path to save the plot. If empty and save is True, a default path will be used.
        :param cap_predictions_to_minmax_in_training: If True, the values of each term are capped as in predict.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib is required for plotting. Please install it.")

        all_affiliations = self.get_unique_term_affiliations()
        if affiliation not in all_affiliations:
            raise ValueError(
                f"Affiliation '{affiliation}' not found in model. "
                f"Available affiliations are: {all_affiliations}"
            )

        affiliation_index = all_affiliations.index(affiliation)

        predictors_in_each_affiliation = (
            self.get_base_predictors_in_each_unique_term_affiliation()
        )
        predictor_indexes_used = predictors_in_each_affiliation[affiliation_index]

        shape = self.get_unique_term_affiliation_shape(
            affiliation, cap_predictions_to_minmax_in_training=cap_predictions_to_minmax_in_training
        )
        if shape.shape[0] == 0:
            print(f"No shape data available for affiliation '{affiliation}'.")
            return

        predictor_names = affiliation.split(" & ")

        is_main_effect: bool = len(predictor_indexes_used) == 1
        is_two_way_interaction: bool = len(predictor_indexes_used) == 2

        if is_main_effect:
            fig = plt.figure()
            # Sort by predictor value for a clean line plot
            sorted_indices = np.argsort(shape[:, 0])
            plt.plot(shape[sorted_indices, 0], shape[sorted_indices, 1])
            plt.xlabel(predictor_names[0])
            plt.ylabel("Contribution to linear predictor")
            plt.title(f"Main effect of {predictor_names[0]}")
            plt.grid(True)
        elif is_two_way_interaction:
            fig = plt.figure(figsize=(8, 6))

            # Get unique coordinates and their inverse mapping
            y_unique, y_inv = np.unique(shape[:, 0], return_inverse=True)
            x_unique, x_inv = np.unique(shape[:, 1], return_inverse=True)

            # Create grid for sums and counts
            grid_sums = np.zeros((len(y_unique), len(x_unique)))
            grid_counts = np.zeros((len(y_unique), len(x_unique)))

            # Populate sums and counts to later calculate the mean
            np.add.at(grid_sums, (y_inv, x_inv), shape[:, 2])
            np.add.at(grid_counts, (y_inv, x_inv), 1)

            # Calculate mean, avoiding division by zero
            with np.errstate(divide="ignore", invalid="ignore"):
                pivot_table_values = np.true_divide(grid_sums, grid_counts)
                # Where there's no data, pivot_table_values will be nan, which is fine for imshow.

            plt.imshow(
                pivot_table_values,
                aspect="auto",
                origin="lower",
                extent=[
                    x_unique.min(),
                    x_unique.max(),
                    y_unique.min(),
                    y_unique.max(),
                ],
                cmap="Blues_r",
            )
            plt.colorbar(label="Contribution to the linear predictor")
            plt.xlabel(predictor_names[1])
            plt.ylabel(predictor_names[0])
            plt.title(
                f"Interaction between {predictor_names[0]} and {predictor_names[1]}"
            )
        else:
            print(
                f"Plotting for interaction level > 2 is not supported. Affiliation: {affiliation}"
            )
            return

        if save:
            save_path = path or f"shape_of_{affiliation.replace(' & ', '_')}.png"
            plt.savefig(save_path)

        if plot:
            plt.show()

        plt.close(fig)

    def remove_provided_custom_functions(self):
        self.APLRRegressor.remove_provided_custom_functions()
        self.calculate_custom_validation_error_function = None
        self.calculate_custom_loss_function = None
        self.calculate_custom_negative_gradient_function = None
        self.calculate_custom_hessian_function = None

    def clear_cv_results(self):
        """
        Clears the stored cross-validation results (predictions, y, etc.) to free up memory.
        """
        self.APLRRegressor.clear_cv_results()

    # For sklearn
    def get_params(self, deep=True):
        return {
            "m": self.m,
            "v": self.v,
            "random_state": self.random_state,
            "loss_function": self.loss_function,
            "link_function": self.link_function,
            "n_jobs": self.n_jobs,
            "cv_folds": self.cv_folds,
            "bins": self.bins,
            "max_interaction_level": self.max_interaction_level,
            "max_interactions": self.max_interactions,
            "verbosity": self.verbosity,
            "min_observations_in_split": self.min_observations_in_split,
            "ineligible_boosting_steps_added": self.ineligible_boosting_steps_added,
            "max_eligible_terms": self.max_eligible_terms,
            "dispersion_parameter": self.dispersion_parameter,
            "validation_tuning_metric": self.validation_tuning_metric,
            "quantile": self.quantile,
            "calculate_custom_validation_error_function": self.calculate_custom_validation_error_function,
            "calculate_custom_loss_function": self.calculate_custom_loss_function,
            "calculate_custom_negative_gradient_function": self.calculate_custom_negative_gradient_function,
            "calculate_custom_transform_linear_predictor_to_predictions_function": self.calculate_custom_transform_linear_predictor_to_predictions_function,
            "calculate_custom_differentiate_predictions_wrt_linear_predictor_function": self.calculate_custom_differentiate_predictions_wrt_linear_predictor_function,
            "boosting_steps_before_interactions_are_allowed": self.boosting_steps_before_interactions_are_allowed,
            "monotonic_constraints_ignore_interactions": self.monotonic_constraints_ignore_interactions,
            "group_mse_by_prediction_bins": self.group_mse_by_prediction_bins,
            "group_mse_cycle_min_obs_in_bin": self.group_mse_cycle_min_obs_in_bin,
            "early_stopping_rounds": self.early_stopping_rounds,
            "num_first_steps_with_linear_effects_only": self.num_first_steps_with_linear_effects_only,
            "penalty_for_non_linearity": self.penalty_for_non_linearity,
            "penalty_for_interactions": self.penalty_for_interactions,
            "max_terms": self.max_terms,
            "ridge_penalty": self.ridge_penalty,
            "mean_bias_correction": self.mean_bias_correction,
            "faster_convergence": self.faster_convergence,
            "preprocess": self.preprocess,
            "validation_ratio": self.validation_ratio,
            "calculate_custom_hessian_function": self.calculate_custom_hessian_function,
            "calculate_custom_differentiate2_predictions_wrt_linear_predictor_function": self.calculate_custom_differentiate2_predictions_wrt_linear_predictor_function,
            "time_limit": self.time_limit,
            "term_type": self.term_type,
            "interaction_knots": self.interaction_knots,
            "spline_degrees_of_freedom": self.spline_degrees_of_freedom,
            "interaction_degrees_of_freedom": self.interaction_degrees_of_freedom,
            "interaction_degrees_of_freedom_multiplier": self.interaction_degrees_of_freedom_multiplier,
        }

    # For sklearn
    def set_params(self, **parameters):
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        self.__set_params_cpp()
        return self

    def __setstate__(self, state):
        # For backwards compatibility with older pickled models
        if "ridge_penalty" not in state:
            state["ridge_penalty"] = 0.0
        if "mean_bias_correction" not in state:
            state["mean_bias_correction"] = False
        if "faster_convergence" not in state:
            state["faster_convergence"] = False
        if "preprocess" not in state:
            state["preprocess"] = False
        if "validation_ratio" not in state:
            state["validation_ratio"] = np.nan
        if "calculate_custom_hessian_function" not in state:
            state["calculate_custom_hessian_function"] = None
        if (
            "calculate_custom_differentiate2_predictions_wrt_linear_predictor_function"
            not in state
        ):
            state[
                "calculate_custom_differentiate2_predictions_wrt_linear_predictor_function"
            ] = None
        if "time_limit" not in state:
            state["time_limit"] = np.nan
        state.setdefault("term_type", "aplr")
        state.setdefault("interaction_knots", 10)
        state.setdefault("spline_degrees_of_freedom", 0.0)
        state.setdefault("interaction_degrees_of_freedom", 0.0)
        state.setdefault("interaction_degrees_of_freedom_multiplier", 2.0)
        self.__dict__.update(state)
        self.__set_params_cpp()


class APLRClassifier(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"

    def __sklearn_tags__(self):
        method = getattr(super(), "__sklearn_tags__", None)
        if method is not None:
            return method()
        return None

    def __init__(
        self,
        m: int = 10000,
        v: float = 0.5,
        random_state: int = 0,
        n_jobs: int = 0,
        cv_folds: int = 5,
        bins: int = 300,
        verbosity: int = 0,
        max_interaction_level: int = 1,
        max_interactions: Union[int, float] = 100000,
        min_observations_in_split: float = 0.3,
        ineligible_boosting_steps_added: int = 15,
        max_eligible_terms: int = 7,
        boosting_steps_before_interactions_are_allowed: int = 0,
        monotonic_constraints_ignore_interactions: bool = False,
        early_stopping_rounds: int = 200,
        num_first_steps_with_linear_effects_only: int = 0,
        penalty_for_non_linearity: float = 0.0,
        penalty_for_interactions: float = 0.5,
        max_terms: int = 0,
        ridge_penalty: float = 0.0001,
        preprocess: bool = True,
        validation_ratio: float = np.nan,
        time_limit: float = np.nan,
        term_type: str = "spline",
        interaction_knots: int = 10,
        spline_degrees_of_freedom: float = 0.0,
        interaction_degrees_of_freedom: float = 0.0,
        interaction_degrees_of_freedom_multiplier: float = 2.0,
    ):
        self.m = m
        self.v = v
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.cv_folds = cv_folds
        self.bins = bins
        self.verbosity = verbosity
        self.max_interaction_level = max_interaction_level
        self.max_interactions = max_interactions
        self.min_observations_in_split = min_observations_in_split
        self.ineligible_boosting_steps_added = ineligible_boosting_steps_added
        self.max_eligible_terms = max_eligible_terms
        self.boosting_steps_before_interactions_are_allowed = (
            boosting_steps_before_interactions_are_allowed
        )
        self.monotonic_constraints_ignore_interactions = (
            monotonic_constraints_ignore_interactions
        )
        self.early_stopping_rounds = early_stopping_rounds
        self.num_first_steps_with_linear_effects_only = (
            num_first_steps_with_linear_effects_only
        )
        self.penalty_for_non_linearity = penalty_for_non_linearity
        self.penalty_for_interactions = penalty_for_interactions
        self.max_terms = max_terms
        self.ridge_penalty = ridge_penalty
        self.preprocess = preprocess
        self.validation_ratio = validation_ratio
        self.time_limit = time_limit
        self.term_type = term_type
        self.interaction_knots = interaction_knots
        self.spline_degrees_of_freedom = spline_degrees_of_freedom
        self.interaction_degrees_of_freedom = interaction_degrees_of_freedom
        self.interaction_degrees_of_freedom_multiplier = interaction_degrees_of_freedom_multiplier

        # Creating aplr_cpp and setting parameters
        self.APLRClassifier = aplr_cpp.APLRClassifier()
        self.__set_params_cpp()

    # Sets parameters for aplr_cpp.APLRClassifier cpp object
    def __set_params_cpp(self):
        self.APLRClassifier.m = self.m
        self.APLRClassifier.v = self.v
        self.APLRClassifier.random_state = self.random_state
        self.APLRClassifier.n_jobs = self.n_jobs
        self.APLRClassifier.cv_folds = self.cv_folds
        self.APLRClassifier.bins = self.bins
        self.APLRClassifier.verbosity = self.verbosity
        self.APLRClassifier.max_interaction_level = self.max_interaction_level
        if not isinstance(self.max_interactions, (float, np.floating)):
            self.APLRClassifier.max_interactions = self.max_interactions
        self.APLRClassifier.min_observations_in_split = self.min_observations_in_split
        self.APLRClassifier.ineligible_boosting_steps_added = (
            self.ineligible_boosting_steps_added
        )
        self.APLRClassifier.max_eligible_terms = self.max_eligible_terms
        self.APLRClassifier.boosting_steps_before_interactions_are_allowed = (
            self.boosting_steps_before_interactions_are_allowed
        )
        self.APLRClassifier.monotonic_constraints_ignore_interactions = (
            self.monotonic_constraints_ignore_interactions
        )
        self.APLRClassifier.early_stopping_rounds = self.early_stopping_rounds
        self.APLRClassifier.num_first_steps_with_linear_effects_only = (
            self.num_first_steps_with_linear_effects_only
        )
        self.APLRClassifier.penalty_for_non_linearity = self.penalty_for_non_linearity
        self.APLRClassifier.penalty_for_interactions = self.penalty_for_interactions
        self.APLRClassifier.max_terms = self.max_terms
        self.APLRClassifier.ridge_penalty = self.ridge_penalty
        self.APLRClassifier.preprocess = self.preprocess
        self.APLRClassifier.validation_ratio = self.validation_ratio
        self.APLRClassifier.time_limit = self.time_limit
        self.APLRClassifier.term_type = self.term_type
        self.APLRClassifier.interaction_knots = self.interaction_knots
        self.APLRClassifier.spline_degrees_of_freedom = (
            self.spline_degrees_of_freedom
        )
        self.APLRClassifier.interaction_degrees_of_freedom = (
            self.interaction_degrees_of_freedom
        )
        self.APLRClassifier.interaction_degrees_of_freedom_multiplier = (
            self.interaction_degrees_of_freedom_multiplier
        )

    def fit(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        y: Union[FloatVector, List[str]],
        sample_weight: FloatVector = np.empty(0),
        X_names: List[str] = [],
        cv_observations: IntMatrix = np.empty([0, 0]),
        prioritized_predictors_indexes: List[int] = [],
        monotonic_constraints: List[int] = [],
        interaction_constraints: List[List[int]] = [],
        predictor_learning_rates: List[float] = [],
        predictor_penalties_for_non_linearity: List[float] = [],
        predictor_penalties_for_interactions: List[float] = [],
        predictor_min_observations_in_split: List[float] = [],
        interactions_without_main_effects: List[List[int]] = [],
    ):
        self.n_features_in_ = X.shape[1]
        self.__set_params_cpp()
        self.APLRClassifier.max_interactions = _get_number_of_interactions(
            self.max_interactions, X.shape[1]
        )

        X = _prepare_input_data(X, self.preprocess)

        if isinstance(y, (np.ndarray, pd.Series)):
            y = y.astype(str).tolist()
        elif isinstance(y, list) and y and any(not isinstance(item, str) for item in y):
            y = [str(item) for item in y]
        progress_callback = _build_progress_callback(self.verbosity)
        if progress_callback is not None:
            self.APLRClassifier.set_progress_callback(progress_callback)
        else:
            self.APLRClassifier.clear_progress_callback()

        try:
            self.APLRClassifier.fit(
                X,
                y,
                sample_weight,
                X_names,
                cv_observations,
                prioritized_predictors_indexes,
                monotonic_constraints,
                interaction_constraints,
                predictor_learning_rates,
                predictor_penalties_for_non_linearity,
                predictor_penalties_for_interactions,
                predictor_min_observations_in_split,
                interactions_without_main_effects,
            )
        finally:
            self.APLRClassifier.clear_progress_callback()
        # For sklearn
        categories = self.APLRClassifier.get_categories()
        self.classes_ = np.asarray(categories, dtype=object)
        return self

    def predict_class_probabilities(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatMatrix:
        X = _prepare_input_data(X, self.preprocess)

        return self.APLRClassifier.predict_class_probabilities(
            X, cap_predictions_to_minmax_in_training
        )

    def predict(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> List[str]:
        X = _prepare_input_data(X, self.preprocess)

        return self.APLRClassifier.predict(X, cap_predictions_to_minmax_in_training)

    def calculate_local_feature_contribution(
        self,
        X: Union[pd.DataFrame, FloatMatrix],
        cap_predictions_to_minmax_in_training: bool = True,
    ) -> FloatMatrix:
        X = _prepare_input_data(X, self.preprocess)
        return self.APLRClassifier.calculate_local_feature_contribution(
            X, cap_predictions_to_minmax_in_training
        )

    def get_categories(self) -> List[str]:
        return self.APLRClassifier.get_categories()

    def get_logit_model(self, category: str) -> APLRRegressor:
        logit_model_cpp = self.APLRClassifier.get_logit_model(category)

        logit_model_py = APLRRegressor(
            m=self.m,
            v=self.v,
            random_state=self.random_state,
            loss_function="binomial",
            link_function="logit",
            n_jobs=self.n_jobs,
            cv_folds=self.cv_folds,
            bins=self.bins,
            max_interaction_level=self.max_interaction_level,
            max_interactions=self.max_interactions,
            min_observations_in_split=self.min_observations_in_split,
            ineligible_boosting_steps_added=self.ineligible_boosting_steps_added,
            max_eligible_terms=self.max_eligible_terms,
            verbosity=self.verbosity,
            boosting_steps_before_interactions_are_allowed=self.boosting_steps_before_interactions_are_allowed,
            monotonic_constraints_ignore_interactions=self.monotonic_constraints_ignore_interactions,
            early_stopping_rounds=self.early_stopping_rounds,
            num_first_steps_with_linear_effects_only=self.num_first_steps_with_linear_effects_only,
            penalty_for_non_linearity=self.penalty_for_non_linearity,
            penalty_for_interactions=self.penalty_for_interactions,
            max_terms=self.max_terms,
            ridge_penalty=self.ridge_penalty,
            preprocess=self.preprocess,
            validation_ratio=self.validation_ratio,
            time_limit=self.time_limit,
            term_type=self.term_type,
            interaction_knots=self.interaction_knots,
            spline_degrees_of_freedom=self.spline_degrees_of_freedom,
            interaction_degrees_of_freedom=self.interaction_degrees_of_freedom,
            interaction_degrees_of_freedom_multiplier=self.interaction_degrees_of_freedom_multiplier,
        )

        logit_model_py.APLRRegressor = logit_model_cpp

        return logit_model_py

    def get_validation_error_steps(self) -> FloatMatrix:
        return self.APLRClassifier.get_validation_error_steps()

    def get_cv_error(self) -> float:
        return self.APLRClassifier.get_cv_error()

    def get_feature_importance(self) -> FloatVector:
        return self.APLRClassifier.get_feature_importance()

    def get_unique_term_affiliations(self) -> List[str]:
        return self.APLRClassifier.get_unique_term_affiliations()

    def get_base_predictors_in_each_unique_term_affiliation(self) -> List[List[int]]:
        return self.APLRClassifier.get_base_predictors_in_each_unique_term_affiliation()

    def clear_cv_results(self):
        """
        Clears the stored cross-validation results from all underlying logit models to free up memory.
        """
        self.APLRClassifier.clear_cv_results()

    # For sklearn
    def get_params(self, deep=True):
        return {
            "m": self.m,
            "v": self.v,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "cv_folds": self.cv_folds,
            "bins": self.bins,
            "verbosity": self.verbosity,
            "max_interaction_level": self.max_interaction_level,
            "max_interactions": self.max_interactions,
            "min_observations_in_split": self.min_observations_in_split,
            "ineligible_boosting_steps_added": self.ineligible_boosting_steps_added,
            "max_eligible_terms": self.max_eligible_terms,
            "boosting_steps_before_interactions_are_allowed": self.boosting_steps_before_interactions_are_allowed,
            "monotonic_constraints_ignore_interactions": self.monotonic_constraints_ignore_interactions,
            "early_stopping_rounds": self.early_stopping_rounds,
            "num_first_steps_with_linear_effects_only": self.num_first_steps_with_linear_effects_only,
            "penalty_for_non_linearity": self.penalty_for_non_linearity,
            "penalty_for_interactions": self.penalty_for_interactions,
            "max_terms": self.max_terms,
            "ridge_penalty": self.ridge_penalty,
            "preprocess": self.preprocess,
            "validation_ratio": self.validation_ratio,
            "time_limit": self.time_limit,
            "term_type": self.term_type,
            "interaction_knots": self.interaction_knots,
            "spline_degrees_of_freedom": self.spline_degrees_of_freedom,
            "interaction_degrees_of_freedom": self.interaction_degrees_of_freedom,
            "interaction_degrees_of_freedom_multiplier": self.interaction_degrees_of_freedom_multiplier,
        }

    # For sklearn
    def set_params(self, **parameters):
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        self.__set_params_cpp()
        return self

    # For sklearn
    def predict_proba(self, X: FloatMatrix) -> FloatMatrix:
        return self.predict_class_probabilities(X)

    def __setstate__(self, state):
        # For backwards compatibility with older pickled models
        if "ridge_penalty" not in state:
            state["ridge_penalty"] = 0.0
        if "preprocess" not in state:
            state["preprocess"] = False
        if "validation_ratio" not in state:
            state["validation_ratio"] = np.nan
        if "time_limit" not in state:
            state["time_limit"] = np.nan
        state.setdefault("term_type", "aplr")
        state.setdefault("interaction_knots", 10)
        state.setdefault("spline_degrees_of_freedom", 0.0)
        state.setdefault("interaction_degrees_of_freedom", 0.0)
        state.setdefault("interaction_degrees_of_freedom_multiplier", 2.0)
        self.__dict__.update(state)
        self.__set_params_cpp()


class APLRTuner:
    def __init__(
        self,
        parameters: Union[Dict[str, List[Any]], List[Dict[str, List[Any]]]] = [
            {
                "term_type": ["aplr"],
                "m": [10000],
                "v": [0.5],
                "max_interaction_level": [1],
                "penalty_for_interactions": [0.0, 0.5, 1.0],
                "min_observations_in_split": [0.3, 0.4, 0.5],
                "ridge_penalty": [0, 0.0001],
            },
            {
                "term_type": ["spline"],
                "m": [10000],
                "v": [0.5],
                "max_interaction_level": [1],
                "spline_degrees_of_freedom": [3.0, 4.0, 6.0],
                "interaction_degrees_of_freedom_multiplier": [1.0, 2.0],
                "penalty_for_interactions": [0.0, 0.5, 1.0],
            },
        ],
        is_regressor: bool = True,
        sequential_tuning: bool = False,
    ):
        self.parameters = parameters
        self.is_regressor = is_regressor
        self.sequential_tuning = sequential_tuning
        parameter_sets = self._get_parameter_sets()
        if self.sequential_tuning:
            self.parameter_grid = []
        else:
            self.parameter_grid = [
                params
                for parameter_set in parameter_sets
                for params in self._create_parameter_grid(parameter_set)
            ]

    def _get_parameter_sets(self) -> List[Dict[str, List[Any]]]:
        """Each dictionary is a separate search."""
        parameter_sets = (
            [self.parameters] if isinstance(self.parameters, dict) else self.parameters
        )
        if (
            not isinstance(parameter_sets, (list, tuple))
            or not parameter_sets
            or not all(isinstance(p, dict) for p in parameter_sets)
        ):
            raise ValueError(
                "parameters must be a dictionary or a non-empty list of dictionaries"
            )
        return list(parameter_sets)

    def _create_parameter_grid(
        self, parameter_set: Dict[str, List[Any]]
    ) -> List[Dict[str, Any]]:
        items = sorted(parameter_set.items())
        keys, values = zip(*items)
        grid = []
        combinations_in_grid = set()
        # Positions are compared instead of values, because the latter are not always hashable
        for positions in itertools.product(*(range(len(v)) for v in values)):
            params = {k: v[i] for k, v, i in zip(keys, values, positions)}
            combination = self._remove_differences_without_effect(
                params, dict(zip(keys, positions))
            )
            if combination not in combinations_in_grid:
                combinations_in_grid.add(combination)
                grid.append(params)
        return grid

    @staticmethod
    def _remove_differences_without_effect(
        params: Dict[str, Any], identifiers: Dict[str, Any]
    ) -> tuple:
        """
        Combinations of parameters that give the same output also give the same model.

        :param params: The parameters.
        :param identifiers: For each parameter, something hashable that identifies its value.
        """
        identifiers = dict(identifiers)
        term_type = params.get("term_type", "spline")
        if term_type == "spline":
            identifiers.pop("ridge_penalty", None)
            has_interactions = (
                params.get("max_interaction_level", 1) >= 1
                and params.get("penalty_for_interactions", 0.5) < 1
            )
            identifiers["max_interaction_level"] = has_interactions
            if not has_interactions:
                for name in (
                    "penalty_for_interactions",
                    "interaction_degrees_of_freedom",
                    "interaction_degrees_of_freedom_multiplier",
                    "interaction_knots",
                ):
                    identifiers.pop(name, None)
            elif params.get("interaction_degrees_of_freedom", 0) != 0:
                identifiers.pop("interaction_degrees_of_freedom_multiplier", None)
        elif term_type == "aplr":
            for name in (
                "spline_degrees_of_freedom",
                "interaction_degrees_of_freedom",
                "interaction_degrees_of_freedom_multiplier",
                "interaction_knots",
            ):
                identifiers.pop(name, None)
        return tuple(sorted(identifiers.items(), key=lambda item: item[0]))

    def fit(self, X: Union[pd.DataFrame, FloatMatrix], y: FloatVector, **kwargs):
        self.cv_results: List[Dict[str, Any]] = []
        self.best_model = None
        self._best_validation_result = np.inf

        if self.sequential_tuning:
            results_cache = {}
            for parameter_set in self._get_parameter_sets():
                self._tune_sequentially(parameter_set, results_cache, X, y, **kwargs)
        else:
            for params in self.parameter_grid:
                self._fit_model(params, X, y, **kwargs)
        self.cv_results = sorted(self.cv_results, key=lambda x: x["cv_error"])

    def _tune_sequentially(
        self,
        parameter_set: Dict[str, List[Any]],
        results_cache: Dict[tuple, float],
        X: Union[pd.DataFrame, FloatMatrix],
        y: FloatVector,
        **kwargs,
    ):
        current_params = {k: values[0] for k, values in parameter_set.items()}
        for key, values in parameter_set.items():
            best_val_for_key = current_params[key]
            min_error_for_key = np.inf

            for val in values:
                trial_params = {**current_params, key: val}
                params_hash = self._remove_differences_without_effect(
                    trial_params, trial_params
                )
                if params_hash not in results_cache:
                    results_cache[params_hash] = self._fit_model(
                        trial_params, X, y, **kwargs
                    )
                error = results_cache[params_hash]
                if error < min_error_for_key:
                    min_error_for_key = error
                    best_val_for_key = val

            current_params[key] = best_val_for_key

    def _fit_model(
        self,
        params: Dict[str, Any],
        X: Union[pd.DataFrame, FloatMatrix],
        y: FloatVector,
        **kwargs,
    ) -> float:
        """Trains a model, keeps it if it is the best so far and returns its cross-validation error."""
        model = (
            APLRRegressor(**params) if self.is_regressor else APLRClassifier(**params)
        )
        model.fit(X, y, **kwargs)
        error = model.get_cv_error()
        self.cv_results.append({**model.get_params(), "cv_error": error})
        if self.best_model is None or error < self._best_validation_result:
            self._best_validation_result = error
            self.best_model = model
        return error

    def predict(
        self, X: Union[pd.DataFrame, FloatMatrix], **kwargs
    ) -> Union[FloatVector, List[str]]:
        return self.best_model.predict(X, **kwargs)

    def predict_class_probabilities(
        self, X: Union[pd.DataFrame, FloatMatrix], **kwargs
    ) -> FloatMatrix:
        if self.is_regressor == False:
            return self.best_model.predict_class_probabilities(X, **kwargs)
        else:
            raise TypeError(
                "predict_class_probabilities is only possible when is_regressor is False"
            )

    def predict_proba(
        self, X: Union[pd.DataFrame, FloatMatrix], **kwargs
    ) -> FloatMatrix:
        return self.predict_class_probabilities(X, **kwargs)

    def get_best_estimator(self) -> Union[APLRClassifier, APLRRegressor]:
        return self.best_model

    def get_cv_results(self) -> List[Dict[str, Any]]:
        return self.cv_results
