# APLRRegressor

## class aplr.APLRRegressor(m:int = 10000, v:float = 0.5, random_state:int = 0, loss_function:str = "mse", link_function:str = "identity", n_jobs:int = 0, cv_folds:int = 5, bins:int = 300, max_interaction_level:int = 1, max_interactions:int = 100000, min_observations_in_split:float = 0.3, ineligible_boosting_steps_added:int = 15, max_eligible_terms:int = 7, verbosity:int = 0, dispersion_parameter:float = 1.5, validation_tuning_metric:str = "default", quantile:float = 0.5, calculate_custom_validation_error_function:Optional[Callable[[FloatVector, FloatVector, FloatVector, FloatVector, FloatMatrix], float]] = None, calculate_custom_loss_function:Optional[Callable[[FloatVector, FloatVector, FloatVector, FloatVector, FloatMatrix], float]] = None, calculate_custom_negative_gradient_function:Optional[Callable[[FloatVector, FloatVector, FloatVector, FloatMatrix],FloatVector]] = None, calculate_custom_transform_linear_predictor_to_predictions_function:Optional[Callable[[FloatVector], FloatVector]] = None, calculate_custom_differentiate_predictions_wrt_linear_predictor_function:Optional[Callable[[FloatVector], FloatVector]] = None, boosting_steps_before_interactions_are_allowed:int = 0, monotonic_constraints_ignore_interactions:bool = False, group_mse_by_prediction_bins:int = 10, group_mse_cycle_min_obs_in_bin:int = 30, early_stopping_rounds:int = 200, num_first_steps_with_linear_effects_only:int = 0, penalty_for_non_linearity:float = 0.0, penalty_for_interactions:float = 0.5, max_terms:int = 0, ridge_penalty: float = 0.0001, mean_bias_correction:bool = False, faster_convergence:bool = False, preprocess:bool = True, validation_ratio:float = np.nan, calculate_custom_hessian_function:Optional[Callable[[FloatVector, FloatVector, FloatVector, FloatMatrix],FloatVector]] = None, calculate_custom_differentiate2_predictions_wrt_linear_predictor_function:Optional[Callable[[FloatVector], FloatVector]] = None, time_limit:float = np.nan, term_type:str = "spline", interaction_knots:int = 10, spline_degrees_of_freedom:float = 0.0, interaction_degrees_of_freedom:float = 0.0, interaction_degrees_of_freedom_multiplier:float = 2.0)

### Constructor parameters

#### m (default = 10000)
The maximum number of boosting steps. If validation error does not flatten out at the end of the ***m***th boosting step, then try increasing it (or alternatively increase the learning rate).

#### v (default = 0.5)
The learning rate. Must be greater than zero and not more than one. The higher the faster the algorithm learns and the lower ***m*** is required, reducing computational costs potentially at the expense of predictiveness. Empirical evidence suggests that ***v <= 0.5*** gives good results for APLR. For datasets with weak signals or small sizes, a low learning rate, such as 0.1, may be beneficial.

#### random_state (default = 0)
Used to randomly split training observations into cv_folds if ***cv_observations*** is not specified when fitting.

#### loss_function (default = "mse")
Determines the loss function used. Allowed values are "mse", "binomial", "poisson", "gamma", "tweedie", "group_mse", "group_mse_cycle","mae", "quantile", "negative_binomial", "cauchy", "weibull", "huber", "exponential_power" and "custom_function". This is used together with ***link_function***. When ***loss_function*** is "group_mse" then the "group" argument in the ***fit*** method must be provided. In the latter case APLR will try to minimize group MSE when training the model. When using "group_mse_cycle", ***group_mse_cycle_min_obs_in_bin*** controls the minimum amount of observations in each group. For a description of "group_mse_cycle" see ***group_mse_cycle_min_obs_in_bin***. The ***loss_function*** "quantile" is used together with the ***quantile*** constructor parameter. When ***loss_function*** is "custom_function" then the constructor parameters ***calculate_custom_loss_function***, ***calculate_custom_negative_gradient_function*** and ***calculate_custom_hessian_function***, all described below, must be provided.

#### link_function (default = "identity")
Determines how the linear predictor is transformed to predictions. Allowed values are "identity", "logit", "log" and "custom_function". For an ordinary regression model use ***loss_function*** "mse" and ***link_function*** "identity". For logistic regression use ***loss_function*** "binomial" and ***link_function*** "logit". For a multiplicative model use the "log" ***link_function***. The "log" ***link_function*** often works best with a "poisson", "gamma", "tweedie", "negative_binomial" or "weibull" ***loss_function***, depending on the data. The ***loss_function*** "poisson", "gamma", "tweedie", "negative_binomial" or "weibull" should only be used with the "log" ***link_function***. Inappropriate combinations of ***loss_function*** and ***link_function*** may result in a warning message when fitting the model and/or a poor model fit. When ***link_function*** is "custom_function", you must provide the constructor parameters ***calculate_custom_transform_linear_predictor_to_predictions_function***, ***calculate_custom_differentiate_predictions_wrt_linear_predictor_function***, and ***calculate_custom_differentiate2_predictions_wrt_linear_predictor_function***, all described below.

#### n_jobs (default = 0)
Multi-threading parameter. If ***0*** then uses all available cores for multi-threading. Any other positive integer specifies the number of cores to use (***1*** means single-threading).

#### cv_folds (default = 5)
The number of randomly split folds to use in cross validation. The number of boosting steps is automatically tuned to minimize cross validation error. This parameter is ignored if ***validation_ratio*** is specified.

#### bins (default = 300)
Specifies the maximum number of bins to discretize the data into when searching for the best split. The default value works well according to empirical results. Lower values can reduce the training time, but can worsen predictiveness. Must be greater than 1.

#### max_interaction_level (default = 1)
Specifies the maximum allowed depth of interaction terms. ***0*** means that interactions are not allowed. This hyperparameter should be tuned by for example doing a grid search for best predictiveness. For best interpretability use 0 (or 1 if interactions are needed).

#### max_interactions (default = 100000)
The maximum number of interactions allowed in each underlying model. A lower value may be used to reduce computational time or to increase interpretability. A float is interpreted as a share of the number of columns in ***X***. For example, 0.5 allows up to 10 interactions if there are 20 columns.

#### min_observations_in_split (default = 0.3)
The minimum effective number of observations that a term in the model must rely on as well as the minimum number of boundary value observations where there cannot be splits. Values below 1.0 are interpreted as a power of the total number of training observations. For example, with 10,000 training observations, a value of `0.5` results in a minimum of `ceil(10000**0.5) = 100` observations. This hyperparameter should be tuned. Larger values are more appropriate for larger datasets. Larger values result in more robust models (lower variance), potentially at the expense of increased bias. If ***term_type*** is "spline", then this parameter only affects predictors with two values, which must have at least this many observations with each value, and interactions between two such predictors. It is then rarely worth tuning.

#### ineligible_boosting_steps_added (default = 15)
Controls how many boosting steps a term that becomes ineligible has to remain ineligible. The default value works well according to empirical results. This hyperparameter is intended for reducing computational costs.

#### max_eligible_terms (default = 7)
Limits 1) the number of terms already in the model that can be considered as interaction partners in a boosting step and 2) how many terms remain eligible in the next boosting step. The default value works well according to empirical results. This hyperparameter is intended for reducing computational costs.

#### verbosity (default = 0)
***0*** does not print progress reports during fitting. ***1*** prints a summary after running the ***fit*** method. ***2*** prints a summary after each boosting step.

#### dispersion_parameter (default = 1.5)
Specifies the variance power when ***loss_function*** is "tweedie". Specifies a dispersion parameter when ***loss_function*** is "negative_binomial", "cauchy", "weibull" or "exponential_power". For "huber" it specifies the delta parameter.

#### validation_tuning_metric (default = "default")
Specifies which metric to use for assessing the model's cross-validation (CV) error, which is returned by the `get_cv_error()` method. This metric is also used by `APLRTuner` to select the best model when tuning hyperparameters. Note that for model training and for finding the optimal number of boosting steps (***m***), the "default" metric (which corresponds to the chosen ***loss_function***) is always used to ensure stable convergence. When tuning hyperparameters like `dispersion_parameter` or `loss_function`, you should not use "default" because the resulting CV errors will not be comparable across different parameter values. Available options are "default", "mse", "mae", "huber", "negative_gini" (normalized), "group_mse", "group_mse_by_prediction", "neg_top_quantile_mean_response", "bottom_quantile_mean_response", and "custom_function". "group_mse" requires that the "group" argument in the ***fit*** method is provided. "group_mse_by_prediction" groups predictions by up to ***group_mse_by_prediction_bins*** groups and calculates groupwise mse. "neg_top_quantile_mean_response" calculates the negative of the sample weighted mean response for observations with predictions in the top quantile (as specified by the ***quantile*** parameter). For example, if ***quantile*** is 0.95, this metric will be the negative of the sample weighted mean response for the 5% of observations with the highest predictions. "bottom_quantile_mean_response" calculates the sample weighted mean response for observations with predictions in the bottom quantile (as specified by the ***quantile*** parameter). For example, if ***quantile*** is 0.05, this metric will be the sample weighted mean response for the 5% of observations with the lowest predictions. For "custom_function" see ***calculate_custom_validation_error_function*** below.

#### quantile (default = 0.5)
Specifies the quantile to use when ***loss_function*** is "quantile" or when ***validation_tuning_metric*** is "neg_top_quantile_mean_response" or "bottom_quantile_mean_response".

#### calculate_custom_validation_error_function (default = None)
A Python function that calculates validation error if ***validation_tuning_metric*** is "custom_function". Example:

```
def custom_validation_error_function(y, predictions, sample_weight, group, other_data):
    squared_errors = (y-predictions)**2
    return squared_errors.mean()
```

#### calculate_custom_loss_function (default = None)
A Python function that calculates loss if ***loss_function*** is "custom_function". Example:

```
def custom_loss_function(y, predictions, sample_weight, group, other_data):
    squared_errors = (y-predictions)**2
    return squared_errors.mean()
```

#### calculate_custom_negative_gradient_function (default = None)
A Python function that calculates the negative gradient if ***loss_function*** is "custom_function". The negative gradient should be proportional to the negative of the first order differentiation of the custom loss function (***calculate_custom_loss_function***) with respect to the predictions. Example:

```
def custom_negative_gradient_function(y, predictions, group, other_data):
    residuals = y-predictions
    return residuals
```

#### calculate_custom_transform_linear_predictor_to_predictions_function (default = None)
A Python function that transforms the linear predictor to predictions if ***link_function*** is "custom_function". Example:

```
def calculate_custom_transform_linear_predictor_to_predictions(linear_predictor):
    #This particular example is prone to numerical problems (requires small and non-negative response values).
    predictions = np.exp(linear_predictor)
    return predictions
```

#### calculate_custom_differentiate_predictions_wrt_linear_predictor_function (default = None)
A Python function that does a first order differentiation of the predictions with respect to the linear predictor. This is used when `link_function` is "custom_function". Example:

```
def calculate_custom_differentiate_predictions_wrt_linear_predictor(linear_predictor):
    #This particular example is prone to numerical problems (requires small and non-negative response values).
    differentiated_predictions = np.exp(linear_predictor)
    return differentiated_predictions
```

#### calculate_custom_differentiate2_predictions_wrt_linear_predictor_function (default = None)
A Python function that does a second order differentiation of the predictions with respect to the linear predictor. This is used when `link_function` is "custom_function". Example:

```
def calculate_custom_differentiate2_predictions_wrt_linear_predictor(linear_predictor):
    # This example assumes the transformed predictions are exp(linear_predictor).
    second_derivative_predictions = np.exp(linear_predictor)
    return second_derivative_predictions
```

#### boosting_steps_before_interactions_are_allowed (default = 0)
Specifies how many boosting steps to wait before searching for interactions. If for example 800, then the algorithm will be forced to only fit main effects in the first 800 boosting steps, after which it is allowed to search for interactions (given that other hyperparameters that control interactions also allow this). The motivation for fitting main effects first may be 1) to get a cleaner looking model that puts more emphasis on main effects and 2) to speed up the algorithm since looking for interactions is computationally more demanding. Please note that when greater than zero then the algorithm chooses the model from the boosting step with the lowest validation error before proceeding to interaction terms. The latter prevents overfitting.

#### monotonic_constraints_ignore_interactions (default = False)
See ***monotonic_constraints*** in the ***fit*** method.

#### group_mse_by_prediction_bins (default = 10)
Specifies how many groups to bin predictions by when ***validation_tuning_metric*** is "group_mse_by_prediction" (or when ***loss_function*** is "group_mse_cycle" and ***validation_tuning_metric*** is "default").

#### group_mse_cycle_min_obs_in_bin (default = 30)
When ***loss_function*** equals ***group_mse_cycle*** then ***group_mse_cycle_min_obs_in_bin*** specifies the minimum amount of observations in each group. The loss function ***group_mse_cycle*** groups by the first predictor in ***X*** in the first boosting step, then by the second predictor in ***X*** in the second boosting step, etc. So in each boosting step the predictor to group by is changed. If ***validation_tuning_metric*** is "default" then "group_mse_by_prediction" will be used as ***validation_tuning_metric***.

#### early_stopping_rounds (default = 200)
If validation loss does not improve during the last ***early_stopping_rounds*** boosting steps then boosting is aborted. The point with this constructor parameter is to speed up the training and make it easier to select a high ***m***.

#### num_first_steps_with_linear_effects_only (default = 0)
Specifies the number of initial boosting steps that are reserved only for linear effects. 0 means that non-linear effects are allowed from the first boosting step. Reasons for setting this parameter to a higher value than 0 could be to 1) build a more interpretable model with more emphasis on linear effects or 2) build a linear only model by setting ***num_first_steps_with_linear_effects_only*** to no less than ***m***. Please note that when greater than zero then the algorithm chooses the model from the boosting step with the lowest validation error before proceeding to non-linear effects or interactions. The latter prevents overfitting.

#### penalty_for_non_linearity (default = 0.0)
Specifies a penalty in the range [0.0, 1.0] on terms that are not linear effects. A higher value increases model interpretability but can hurt predictiveness. Values outside of the [0.0, 1.0] range are rounded to the nearest boundary within the range.

#### penalty_for_interactions (default = 0.5)
Specifies a penalty in the range [0.0, 1.0] on interaction terms. Increasing this will increase interpretability. Should be tuned for best predictiveness. This parameter has no effect if ***max_interaction_level*** is 0, and setting ***penalty_for_interactions*** to 1.0 also disables interaction search. Values outside of the [0.0, 1.0] range are rounded to the nearest boundary within the range.

#### max_terms (default = 0)
Restricts the maximum number of terms in any of the underlying models trained to ***max_terms***. The default value of 0 means no limit. After the limit is reached, the remaining boosting steps are used to further update the coefficients of already included terms. An optional tuning objective could be to find the lowest positive value of ***max_terms*** that does not increase the prediction error significantly. Low positive values can speed up the training process significantly. Setting a limit with ***max_terms*** may require a higher learning rate for best results.

#### ridge_penalty (default = 0.0001)
Specifies the (weighted) ridge penalty applied to the model. Positive values can smooth model effects and help mitigate boundary problems, such as regression coefficients with excessively high magnitudes near the boundaries. To find the optimal value, consider using a grid search or similar. Negative values are treated as zero. This parameter only has an effect if ***term_type*** is "aplr".

#### mean_bias_correction (default = False)
If true, then a mean bias correction is applied to the model's intercept term. This can be useful for some loss functions, such as "huber", that can otherwise produce biased predictions. The correction is only applied for the "identity" and "log" link functions.

#### faster_convergence (default = False)
Deprecated as of APLR 10.23.0.

#### preprocess (default = True)
Controls whether automatic data preprocessing is enabled. If `True`, the model will automatically handle missing values (imputation) and one-hot encode categorical features for `pandas.DataFrame` inputs. If `False`, no preprocessing is performed, and the input `X` must be a purely numeric `numpy.ndarray` or `pandas.DataFrame`. This provides more control for users who prefer to manage their own preprocessing pipelines and can result in performance gains and a lower memory footprint.

#### validation_ratio (default = NaN)
The ratio of training observations used for validation. Must be strictly between 0.0 and 1.0. If this is specified then ***cv_folds*** is not used. This can be useful to speed up hyperparameter tuning, training the final model by using ***cv_folds*** instead.

#### calculate_custom_hessian_function (default = None)
A Python function that calculates the hessian if ***loss_function*** is "custom_function". The hessian should be the second order differentiation of the custom loss function (***calculate_custom_loss_function***) with respect to the predictions. Example:

```
def custom_hessian_function(y, predictions, group, other_data):
    hessian_for_mse = np.ones(len(y))
    return hessian_for_mse
```

#### time_limit (default = NaN)
An optional wall-clock budget for ***fit()*** in seconds. When it is set, the budget is split evenly across the cross validation folds (and, for ***APLRClassifier***, across the one-vs-rest logit models), with time left over from a fold or model that finishes early passed on to the ones still to be fitted. Boosting for a fold stops after the boosting step that exhausts its share, and the boosting steps completed up to that point are used to select the model as usual. At least one boosting step is always executed. Preprocessing and prediction are not counted. NaN disables the budget and negative values raise an error.

#### term_type (default = "spline")
The kind of terms in the model.
- ***"spline"***: Smooth effects. Main effects are smoothing splines, and interactions are tensor product splines of two predictors. Each boosting step fits splines with few degrees of freedom to the working residuals and adds a part of the best one to the model. The number of boosting steps, which is determined by early stopping, therefore decides how flexible the effects become. The model has one term for each predictor or pair of predictors that is used, for example ***spline(age)*** or ***tensor_spline(age, weight)***, with a coefficient of 1. Predictors with only two values have an ordinary regression coefficient. See ***get_spline_formulas*** for the exact formula of each spline.
- ***"aplr"***: Linear and piecewise linear terms, and interactions between these. This was the default before version 11.0.0.

Splines give effects without kinks, and usually fewer main effects and interactions, with only one term for each. However, the effects often change direction more times than with "aplr", especially on large datasets. Compare the shapes, for example with ***plot_affiliation_shape***. Which one predicts best depends on the data, so consider letting ***APLRTuner*** choose. Its default parameter grid includes both.

How smooth the splines are depends mostly on ***spline_degrees_of_freedom***, which is chosen automatically by default but is worth tuning. How important interactions are compared to main effects depends mostly on ***penalty_for_interactions*** and ***interaction_degrees_of_freedom_multiplier***.

The following is different when ***term_type*** is "spline":
- ***prioritized_predictors_indexes*** cannot be used.
- Interactions are always between two predictors. A ***max_interaction_level*** above 1 therefore gives the same model as 1.
- ***max_terms*** counts each spline as one term. During training, a linear effect and a spline for the same predictor count as two.
- ***penalty_for_non_linearity*** makes linear effects compete with splines. If a predictor gets both, then the linear effect is included in the spline, except when the predictor has long tails and therefore is transformed. The model then has a term for each. This also applies to ***num_first_steps_with_linear_effects_only***. All interactions, except between predictors with two values, are regarded as non-linear.
- ***ridge_penalty*** is not used.
- ***min_observations_in_split*** only affects predictors with two values.

#### interaction_knots (default = 10)
The maximum number of knots for each predictor in interactions when ***term_type*** is "spline". Must be at least 2. Higher values allow more detailed interactions but increase training time.

#### spline_degrees_of_freedom (default = 0.0)
The degrees of freedom, not including the intercept, of the splines that are fitted to main effects in each boosting step when ***term_type*** is "spline". Must be at least 1.0, or 0. The effects in the model can become more flexible than this, because each effect can be updated in many boosting steps.

0 means that the value is chosen automatically, based on the effective number of observations that do not have the most common response value in the data given to ***fit***:

| Effective number of observations | spline_degrees_of_freedom |
|---|---|
| Below 300 | 3.0 |
| From 300 to below 1500 | 4.0 |
| 1500 or more | 6.0 |

For example, in a model for insurance claims, only policies with claims are counted if most policies do not have any, while all observations are counted if the response is continuous. If the observations have weights, then the effective number is the squared sum of the weights divided by the sum of the squared weights, which is lower when the weights differ. Observations that are not used in any fold, because they only have zeros in ***cv_observations***, are not counted. Use ***get_degrees_of_freedom_used*** to see the values that were used.

This is the most important setting for how smooth the effects are. It also affects interactions, unless ***interaction_degrees_of_freedom*** is specified. Plot the effects, for example with ***plot_affiliation_shape***, and adjust this parameter if the effects are too wiggly or too simple:
- **Lower values**, for example 2.0, give smoother effects. This often also predicts better on small datasets or when there is much noise, but can predict clearly worse on large datasets with complex effects.
- **Higher values**, for example 6.0, can predict better on large datasets with complex effects, but give more wiggly effects.
- For the best predictions, train models with 3.0, 4.0 and 6.0, and choose the one with the lowest cross-validation error. ***APLRTuner*** does this by default, in combination with different values of ***penalty_for_interactions*** and ***interaction_degrees_of_freedom_multiplier***.
- Low values require more boosting steps. Increase ***m*** if the output from ***get_optimal_m*** is close to ***m***.

#### interaction_degrees_of_freedom (default = 0.0)
As ***spline_degrees_of_freedom***, but for interactions. Must be at least 1.0, or 0. 0 means that ***interaction_degrees_of_freedom_multiplier*** decides the value, which is then relative to main effects. Values from 1.0 to 3.0 give interactions without curvature, where the effect of each predictor is linear (after transforming predictors with long tails) with a slope that depends on the other predictor.

The values for main effects and interactions are not directly comparable, because the degrees of freedom of an interaction are shared by two predictors. An interaction is approximately as smooth along each predictor as a main effect when ***interaction_degrees_of_freedom*** is (***spline_degrees_of_freedom*** + 1)² - 1, for example 8.0 when ***spline_degrees_of_freedom*** is 2.0. A high value compared to ***spline_degrees_of_freedom*** usually makes the model rely more on interactions and less on main effects.

#### interaction_degrees_of_freedom_multiplier (default = 2.0)
Decides how important interactions are compared to main effects. A higher value usually makes the model rely more on interactions, and a lower value makes it rely more on main effects, which are easier to interpret. Increase ***penalty_for_interactions*** as well if interactions are still too important.

The value is the degrees of freedom of interactions relative to main effects. It is used when ***term_type*** is "spline" and ***interaction_degrees_of_freedom*** is 0. Must be greater than 0. For example, if main effects have 6.0 degrees of freedom, then interactions have 12.0 with the default multiplier. This also applies when ***spline_degrees_of_freedom*** is chosen automatically. The result is never lower than 1.0. This parameter has no effect if ***interaction_degrees_of_freedom*** is specified.

With the multiplier, main effects and interactions can be tuned in an ordinary grid, for example with 3.0, 4.0 and 6.0 for ***spline_degrees_of_freedom*** and 1.0 and 2.0 for the multiplier. If interpretation matters, then also compare the importance of the terms, for example with ***get_term_importance***, and not only the cross-validation errors.

## Method: fit(X:Union[pd.DataFrame, FloatMatrix], y:FloatVector, sample_weight:FloatVector = np.empty(0), X_names:List[str] = [], cv_observations:IntMatrix = np.empty([0, 0]), prioritized_predictors_indexes:List[int] = [], monotonic_constraints:List[int] = [], group:FloatVector = np.empty(0), interaction_constraints:List[List[int]] = [], other_data:FloatMatrix = np.empty([0, 0]), predictor_learning_rates:List[float] = [], predictor_penalties_for_non_linearity:List[float] = [], predictor_penalties_for_interactions:List[float] = [], predictor_min_observations_in_split: List[float] = [], interactions_without_main_effects: List[List[int]] = [])

***This method fits the model to data.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values. If the `preprocess` constructor parameter is `True` (default), the model automatically handles missing values and categorical features. Missing values are imputed with the column's sample weighted median, and a new binary feature is added to indicate that the value was missing. For pandas DataFrames, categorical features (with `object` or `category` dtype) are automatically one-hot encoded. If `preprocess` is `False`, `X` must be a purely numeric `numpy.ndarray` or `pandas.DataFrame` with no missing values.
#### y
A numpy vector with response values.

#### sample_weight
An optional numpy vector with sample weights. If not specified then the observations are weighted equally.

#### X_names
An optional list of strings containing names for each predictor in ***X***. Naming predictors may increase model readability because model terms get names based on ***X_names***. **Note:** This parameter is ignored if ***X*** is a pandas DataFrame; the DataFrame's column names will be used instead.

#### cv_observations
An optional integer matrix specifying how each training observation is used in cross validation. If this is specified then ***cv_folds*** and ***validation_ratio*** are not used. Specifying ***cv_observations*** may be useful for example when modelling time series data (you can place more recent observations in the holdout folds). ***cv_observations*** must contain a column for each desired fold combination. For a given column, row values equalling 1 specify that these rows will be used for training, while row values equalling -1 specify that these rows will be used for validation. Row values equalling 0 will not be used.

#### prioritized_predictors_indexes
An optional list of integers specifying the indexes of predictors (columns) in ***X*** that should be prioritized. Terms of the prioritized predictors will enter the model as long as they reduce the training error and do not contain too few effective observations. They will also be updated more often. Requires that ***term_type*** is "aplr", which is not the default.

#### monotonic_constraints
An optional list of integers specifying monotonic constraints on model terms. For example, if there are three predictors in ***X***, then monotonic_constraints = [1,0,-1] means that 1) all terms using the first predictor in ***X*** as a main effect must have positive regression coefficients, 2) there are no monotonic constraints on terms using the second predictor in ***X***, and 3) all terms using the third predictor in ***X*** as a main effect must have negative regression coefficients. In the above example, if ***monotonic_constraints_ignore_interactions*** is ***False*** (default) then the first and the third predictors in ***X*** cannot be used in interaction terms as secondary effects. The latter guarantees monotonicity but can degrade predictiveness especially if a large proportion of predictors have monotonic constraints (in this case significantly fewer interaction terms can be formed). If ***term_type*** is "spline", then the total effect of each term must instead be monotonic in each predictor with a constraint. This also applies to interactions, where both predictors can have constraints, unless ***monotonic_constraints_ignore_interactions*** is ***True***. For interactions, this is only guaranteed when predictions are capped to the range in the training data, which is the default in ***predict***.

#### group
A numpy vector of integers that is used when ***loss_function*** is "group_mse". For example, ***group*** may represent year (could be useful in a time series model).

#### interaction_constraints
An optional list containing lists of integers. Specifies interaction constraints on model terms. For example, interaction_constraints = [[0,1], [1,2,3]] means that 1) the first and second predictors may interact with each other, and that 2) the second, third and fourth predictors may interact with each other. There are no interaction constraints on predictors not mentioned in interaction_constraints.

#### other_data
An optional numpy matrix with other data. This is used in custom loss, negative gradient and validation error functions.

#### predictor_learning_rates
An optional list of floats specifying learning rates for each predictor. If provided then this supercedes ***v***. For example, if there are two predictors in ***X***, then predictor_learning_rates = [0.1, 0.2] means that all terms using the first predictor in ***X*** as a main effect will have a learning rate of 0.1 and that all terms using the second predictor in ***X*** as a main effect will have a learning rate of 0.2. If ***term_type*** is "spline", then interactions use the geometric mean of the values for the two predictors.

#### predictor_penalties_for_non_linearity
An optional list of floats specifying penalties for non-linearity for each predictor. If provided then this supercedes ***penalty_for_non_linearity***. For example, if there are two predictors in ***X***, then predictor_penalties_for_non_linearity = [0.1,0.2] means that all terms using the first predictor in ***X*** as a main effect will have a penalty for non-linearity of 0.1 and that all terms using the second predictor in ***X*** as a main effect will have a penalty for non-linearity of 0.2. If ***term_type*** is "spline", then the learning rate of an interaction is multiplied by the geometric mean of one minus the penalty for each of the two predictors.

#### predictor_penalties_for_interactions
An optional list of floats specifying interaction penalties for each predictor. If provided then this supercedes ***penalty_for_interactions***. For example, if there are two predictors in ***X***, then predictor_penalties_for_interactions = [0.1,0.2] means that all terms using the first predictor in ***X*** as a main effect will have an interaction penalty of 0.1 and that all terms using the second predictor in ***X*** as a main effect will have an interaction penalty of 0.2. If ***term_type*** is "spline", then the learning rate of an interaction is multiplied by the geometric mean of one minus the penalty for each of the two predictors.

#### predictor_min_observations_in_split
An optional list of floats specifying the minimum effective number of observations in a split for each predictor. If provided then this supercedes ***min_observations_in_split***. Values below 1.0 are interpreted as a power of the total number of training observations. For example, with 10,000 training observations, a value of `0.5` results in a minimum of `ceil(10000**0.5) = 100` observations.

#### interactions_without_main_effects
An optional list containing lists of integers. Each list specifies an interaction between two or more predictors that cannot have main effects. For example, if the first two predictors in ***X*** are coordinates, then interactions_without_main_effects = [[0,1]] means that 1) the model cannot have main effects of any of these, and that 2) interactions between them are considered from the start of training, although no main effect is in the model. The effect of the location is then described by terms that use both coordinates. The model has no main effects at all if no other predictors are found to be important enough. Notes:
- The predictors can still interact with other predictors. Use ***interaction_constraints*** to prevent this, for example with interaction_constraints = [[0,1]].
- With more than two predictors in a list, interactions between any two of them can be formed. Interactions between more than two also require a higher ***max_interaction_level***.
- If ***term_type*** is "aplr" and ***monotonic_constraints_ignore_interactions*** is ***False***, then an interaction between two predictors cannot be formed if both have monotonic constraints.
- Interactions are still limited by ***max_interactions***, ***penalty_for_interactions*** and ***boosting_steps_before_interactions_are_allowed***.


## Method: predict(X:Union[pd.DataFrame, FloatMatrix], cap_predictions_to_minmax_in_training:bool = True)

***Returns a numpy vector containing predictions of the data in X. Requires that the model has been fitted with the fit method.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### cap_predictions_to_minmax_in_training
If ***True*** then the model does not extrapolate beyond the training dataset. First, the values of each term in the model are capped so that they are not less than the minimum and not greater than the maximum value of that term in the training dataset. For a main effect this means that the effect is constant outside the range of the predictor in the training dataset. Then predictions are capped so that they are not less than the minimum and not greater than the maximum prediction or response in the training dataset. This is recommended especially if ***max_interaction_level*** is high. However, if you need the model to extrapolate, for example when a predictor is a year and predictions are made for future years, then set this parameter to ***False***. For models that were saved by a version earlier than 10.29.0, only predictions are capped until the model has been trained again.


## Method: set_term_names(X_names:List[str])

***This method sets the names of terms based on X_names.***

### Parameters

#### X_names
A list of strings containing names for each predictor in the ***X*** matrix that the model was trained on.


## Method: calculate_feature_importance(X:Union[pd.DataFrame, FloatMatrix], sample_weight:FloatVector = np.empty(0), cap_predictions_to_minmax_in_training:bool = True)

***Returns a numpy matrix containing estimated feature importance in X for each predictor.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### cap_predictions_to_minmax_in_training
If ***True*** then the values of each term are capped as in ***predict***, so that the output is consistent with predictions. Use the same value as in ***predict***. Note that ***predict*** also caps the final predictions, which is not reflected here.


## Method: calculate_term_importance(X:Union[pd.DataFrame, FloatMatrix], sample_weight:FloatVector = np.empty(0), cap_predictions_to_minmax_in_training:bool = True)

***Returns a numpy matrix containing estimated term importance in X for each term in the model.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### cap_predictions_to_minmax_in_training
If ***True*** then the values of each term are capped as in ***predict***, so that the output is consistent with predictions. Use the same value as in ***predict***. Note that ***predict*** also caps the final predictions, which is not reflected here.


## Method: calculate_local_feature_contribution(X:Union[pd.DataFrame, FloatMatrix], cap_predictions_to_minmax_in_training:bool = True)

***Returns a numpy matrix containing feature contribution to the linear predictor in X for each predictor.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### cap_predictions_to_minmax_in_training
If ***True*** then the values of each term are capped as in ***predict***, so that the output is consistent with predictions. Use the same value as in ***predict***. Note that ***predict*** also caps the final predictions, which is not reflected here.


## Method: calculate_local_term_contribution(X:Union[pd.DataFrame, FloatMatrix], cap_predictions_to_minmax_in_training:bool = True)

***Returns a numpy matrix containing term contribution to the linear predictor in X for each term in the model.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### cap_predictions_to_minmax_in_training
If ***True*** then the values of each term are capped as in ***predict***, so that the output is consistent with predictions. Use the same value as in ***predict***. Note that ***predict*** also caps the final predictions, which is not reflected here.


## Method: calculate_local_contribution_from_selected_terms(X:Union[pd.DataFrame, FloatMatrix], predictor_indexes:List[int], cap_predictions_to_minmax_in_training:bool = True)

***Returns a numpy vector containing the contribution to the linear predictor from an user specified combination of interacting predictors for each observation in X. This makes it easier to interpret interactions (or main effects if just one predictor is specified), for example by plotting predictor values against the term contribution.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### predictor_indexes
A list of integers specifying the indexes of predictors in X to use. For example, [1, 3] means the second and fourth predictors in X.

#### cap_predictions_to_minmax_in_training
If ***True*** then the values of each term are capped as in ***predict***, so that the output is consistent with predictions. Use the same value as in ***predict***. Note that ***predict*** also caps the final predictions, which is not reflected here.


## Method: calculate_terms(X:Union[pd.DataFrame, FloatMatrix], cap_predictions_to_minmax_in_training:bool = True)

***Returns a numpy matrix containing values of model terms calculated on X.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### cap_predictions_to_minmax_in_training
If ***True*** then the values of each term are capped as in ***predict***, so that the output is consistent with predictions. Use the same value as in ***predict***. Note that ***predict*** also caps the final predictions, which is not reflected here.


## Method: get_term_names()

***Returns a list of strings containing term names.***


## Method: get_term_affiliations()

***Returns a list of strings containing predictor affiliations for terms.***


## Method: get_unique_term_affiliations()

***Returns a list of strings containing unique predictor affiliations for terms.***


## Method: get_base_predictors_in_each_unique_term_affiliation()

***Returns a list of integer lists. The first list contains indexes for the unique base predictors used in the first unique term affiliation. The second list contains indexes for the unique base predictors used in the second unique term affiliation, and so on.***


## Method: get_term_coefficients()

***Returns a numpy vector containing term regression coefficients.***


## Method: get_validation_error_steps()

***Returns a numpy matrix containing the validation error by boosting step for each cv fold. Use this to determine if the maximum number of boosting steps (m) or learning rate (v) should be changed.***


## Method: get_feature_importance()

***Returns a numpy vector containing the estimated feature importance in the training data for each predictor.***


## Method: get_term_importance()

***Returns a numpy vector containing the estimated term importance in the training data for each term.***


## Method: get_term_main_predictor_indexes()

***Returns a numpy vector containing the main predictor index for each term.***


## Method: get_term_interaction_levels()

***Returns a numpy vector containing the interaction level for each term.***


## Method: get_intercept()

***Returns the regression coefficient of the intercept term.***


## Method: get_optimal_m()

***Returns the number of boosting steps in the model (the value that minimized validation error).***


## Method: get_degrees_of_freedom_used()

***Returns a tuple with the degrees of freedom that were used in training for main effects and interactions. This is useful when spline_degrees_of_freedom is 0, which means that it is chosen automatically. Both values are NaN if the model has not been trained or if term_type is "aplr".***


## Method: get_validation_tuning_metric()

***Returns the validation_tuning_metric used.*** 


## Method: get_main_effect_shape(predictor_index:int, cap_predictions_to_minmax_in_training:bool = True)

***For the predictor in X specified by predictor_index, get_main_effect_shape returns a dictionary with keys equal to predictor values and values equal to the corresponding contribution to the linear predictor (interactions with other predictors are ignored). This method makes it easier to interpret main effects, for example by visualizing the output in a line plot.***

### Parameters

#### predictor_index
The index of the predictor. So if ***predictor_index*** is ***1*** then the second predictor in ***X*** is used.

#### cap_predictions_to_minmax_in_training
If ***True*** then the values of each term are capped as in ***predict***, so that the shape is consistent with predictions. This has practically no effect on main effects, because their shapes only cover the range of the predictor in the training dataset. Use the same value as in ***predict***. Note that ***predict*** also caps the final predictions, which is not reflected here.


## Method: get_unique_term_affiliation_shape(unique_term_affiliation:str, max_rows_before_sampling:int = 500000, additional_points: int = 250, cap_predictions_to_minmax_in_training:bool = True)

***Returns a matrix containing one column for each predictor used in the unique term affiliation, in addition to one column for the contribution to the linear predictor. For main effects or two-way interactions this can be visualized in for example line plots and surface plots respectively. See this [example](https://github.com/ottenbreit-data-science/aplr/blob/main/examples/train_aplr_regression.py).***

### Parameters

#### unique_term_affiliation
A string specifying which unique_term_affiliation to use.

#### max_rows_before_sampling
Prevents the output from having significantly more than ***max_rows_before_sampling*** rows by randomly sampling if necessary. This threshold can be triggered for example in interaction terms in larger models.

#### additional_points
Used for two-way or higher-order interactions. Specifies the number of evenly spaced points to add to the output - on top of split points for each predictor and nearby points - before any random sampling is applied. Valid values are zero or greater. This helps generate enough points to visualize the interaction effect smoothly and avoid artifacts from sparse data. If set to 0 then no points are added. A default of 250 is typically sufficient for most use cases, but this may be too high if the number of points is already high enough without added points or if the interaction order is high.

#### cap_predictions_to_minmax_in_training
If ***True*** then the values of each term are capped as in ***predict***, so that the shape is consistent with predictions. This matters for combinations of predictor values that are not in the training dataset. Use the same value as in ***predict***. Note that ***predict*** also caps the final predictions, which is not reflected here.


## Method: get_spline_formulas()

***Returns the exact formula of each spline in the model, for example for calculating predictions outside of Python. The output is a dictionary where the keys are term names and the values are DataFrames. It is empty if there are no splines in the model.***

A spline consists of polynomials that each apply to a range of predictor values. Each row in a DataFrame is one such polynomial. The formulas give the values that ***calculate_terms*** returns by default, and that are used in predictions by default. To calculate the value of a spline of the predictor x:
1. Limit x to the range from the lowest value in the column ***from*** to the highest value in the column ***to***.
2. Use the row where from <= x <= to.
3. Calculate z = x if ***transform_scale*** is 0. Otherwise, calculate z = asinh((x - transform_center) / transform_scale). The latter is used for predictors with long tails.
4. Calculate d = z - origin.
5. Calculate the value c0 + c1 * d + c2 * d^2 + c3 * d^3.
6. Limit the value to the range from ***min_value*** to ***max_value***.

DataFrames for interactions have the same columns for both predictors, with names that end with ***_1*** and ***_2*** in the same order as in the name of the term. The value is then the sum of c<i><j> * d_1^i * d_2^j for all i and j from 0 to 3, where for example ***c12*** is the coefficient for d_1 * d_2^2.

The linear predictor is the intercept plus the sum of these values and the other terms multiplied by their coefficients. By default, ***predict*** also limits predictions to their range in the training data.

## Method: get_cv_error()

***Returns the cv error for the model.***

## Method: get_num_cv_folds()

***Returns the number of cross-validation folds used during training as an integer.***

## Method: get_cv_validation_predictions(fold_index: int)

***Returns a numpy array containing the validation predictions for a specific cross-validation fold. Note that these predictions may be conservative, as the final model is an ensemble of the models from all cross-validation folds, which has a variance-reducing effect similar to bagging.***

### Parameters

#### fold_index
An integer specifying the index of the fold.

## Method: get_cv_y(fold_index: int)

***Returns a numpy array containing the validation response values (y) for a specific cross-validation fold.***

### Parameters

#### fold_index
An integer specifying the index of the fold.

## Method: get_cv_sample_weight(fold_index: int)

***Returns a numpy array containing the validation sample weights for a specific cross-validation fold.***

### Parameters

#### fold_index
An integer specifying the index of the fold.

## Method: get_cv_validation_indexes(fold_index: int)

***Returns a numpy array containing the original indexes of the validation observations for a specific cross-validation fold.***

### Parameters

#### fold_index
An integer specifying the index of the fold.

## Method: set_intercept(value:float)

***Sets the model's intercept term to value. Use if you want to change the intercept.***

### Parameters

#### value
A float representing the new intercept.

## Method: plot_affiliation_shape(affiliation:str, plot:bool = True, save:bool = False, path:str = "", cap_predictions_to_minmax_in_training:bool = True)

***Plots or saves the shape of a given unique term affiliation. For main effects, it produces a line plot. For two-way interactions, it produces a heatmap. Plotting for higher-order interactions is not supported. This method provides a convenient way to visualize model components.***

### Parameters

#### affiliation
A string specifying which unique_term_affiliation to use.

#### plot (default = True)
If True, displays the plot.

#### save (default = False)
If True, saves the plot to a file.

#### path (default = "")
The file path to save the plot. If empty and save is True, a default path will be used, for example "shape_of_my_predictor.png".

#### cap_predictions_to_minmax_in_training (default = True)
If True, the values of each term are capped as in ***predict***, so that the plot is consistent with predictions. Use the same value as in ***predict***. See ***get_unique_term_affiliation_shape*** for details.


## Method: remove_provided_custom_functions()

***Removes any custom functions provided for calculating the loss, negative gradient, or validation error. This is useful after model training with custom functions, ensuring that the APLRRegressor object no longer depends on these functions—so they do not need to be present in the Python environment when loading a saved model.***

## Method: clear_cv_results()

***Clears the stored cross-validation results (predictions, y, etc.) from the model object to free up memory.***