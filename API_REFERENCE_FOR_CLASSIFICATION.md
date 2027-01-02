# APLRClassifier

## class aplr.APLRClassifier(m:int = 10000, v:float = 0.5, random_state:int = 0, n_jobs:int = 0, cv_folds:int = 5, bins:int = 300, verbosity:int = 0, max_interaction_level:int = 1, max_interactions:int = 100000, min_observations_in_split:float = 0.3, ineligible_boosting_steps_added:int = 15, max_eligible_terms:int = 7, boosting_steps_before_interactions_are_allowed: int = 0, monotonic_constraints_ignore_interactions: bool = False, early_stopping_rounds: int = 200, num_first_steps_with_linear_effects_only: int = 0, penalty_for_non_linearity: float = 0.0, penalty_for_interactions: float = 0.5, max_terms: int = 0, ridge_penalty: float = 0.0001, preprocess:bool = True, validation_ratio:float = np.nan, time_limit:float = np.nan, term_type:str = "spline", interaction_knots:int = 10, spline_degrees_of_freedom:float = 0.0, interaction_degrees_of_freedom:float = 0.0, interaction_degrees_of_freedom_multiplier:float = 2.0)

### Constructor parameters

#### m (default = 10000)
The maximum number of boosting steps. If validation error does not flatten out at the end of the ***m***th boosting step, then try increasing it (or alternatively increase the learning rate).

#### v (default = 0.5)
The learning rate. Must be greater than zero and not more than one. The higher the faster the algorithm learns and the lower ***m*** is required, reducing computational costs potentially at the expense of predictiveness. Empirical evidence suggests that ***v <= 0.5*** gives good results for APLR. For datasets with weak signals or small sizes, a low learning rate, such as 0.1, may be beneficial.

#### random_state (default = 0)
Used to randomly split training observations into cv_folds if ***cv_observations*** is not specified when fitting.

#### n_jobs (default = 0)
Multi-threading parameter. If ***0*** then uses all available cores for multi-threading. Any other positive integer specifies the number of cores to use (***1*** means single-threading).

#### cv_folds (default = 5)
The number of randomly split folds to use in cross validation. The number of boosting steps is automatically tuned to minimize cross validation error. This parameter is ignored if ***validation_ratio*** is specified.

#### bins (default = 300)
Specifies the maximum number of bins to discretize the data into when searching for the best split. The default value works well according to empirical results. Lower values can reduce the training time, but can worsen predictiveness. Must be greater than 1.

#### verbosity (default = 0)
***0*** does not print progress reports during fitting. ***1*** prints a summary after running the ***fit*** method. ***2*** prints a summary after each boosting step.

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

#### boosting_steps_before_interactions_are_allowed (default = 0)
Specifies how many boosting steps to wait before searching for interactions. If for example 800, then the algorithm will be forced to only fit main effects in the first 800 boosting steps, after which it is allowed to search for interactions (given that other hyperparameters that control interactions also allow this). The motivation for fitting main effects first may be 1) to get a cleaner looking model that puts more emphasis on main effects and 2) to speed up the algorithm since looking for interactions is computationally more demanding. Please note that when greater than zero then the algorithm chooses the model from the boosting step with the lowest validation error before proceeding to interaction terms. The latter prevents overfitting.

#### monotonic_constraints_ignore_interactions (default = False)
See ***monotonic_constraints*** in the ***fit*** method.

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

#### preprocess (default = True)
Controls whether automatic data preprocessing is enabled. If `True`, the model will automatically handle missing values (imputation) and one-hot encode categorical features for `pandas.DataFrame` inputs. If `False`, no preprocessing is performed, and the input `X` must be a purely numeric `numpy.ndarray` or `pandas.DataFrame`. This provides more control for users who prefer to manage their own preprocessing pipelines and can result in performance gains and a lower memory footprint.

#### validation_ratio (default = NaN)
The ratio of training observations used for validation. Must be strictly between 0.0 and 1.0. If this is specified then ***cv_folds*** is not used. This can be useful to speed up hyperparameter tuning, training the final model by using ***cv_folds*** instead.

#### time_limit (default = NaN)
An optional wall-clock budget for ***fit()*** in seconds. When it is set, the budget is split evenly across the cross validation folds (and, for ***APLRClassifier***, across the one-vs-rest logit models), with time left over from a fold or model that finishes early passed on to the ones still to be fitted. Boosting for a fold stops after the boosting step that exhausts its share, and the boosting steps completed up to that point are used to select the model as usual. At least one boosting step is always executed. Preprocessing and prediction are not counted. NaN disables the budget and negative values raise an error.

#### term_type (default = "spline")
The kind of terms in the model.
- ***"spline"***: Smooth effects. Main effects are smoothing splines, and interactions are tensor product splines of two predictors. Each boosting step fits splines with few degrees of freedom to the working residuals and adds a part of the best one to the model. The number of boosting steps, which is determined by early stopping, therefore decides how flexible the effects become. The model has one term for each predictor or pair of predictors that is used, for example ***spline(age)*** or ***tensor_spline(age, weight)***, with a coefficient of 1. Predictors with only two values have an ordinary regression coefficient. For the exact formula of each spline, use ***get_spline_formulas*** on the output from ***get_logit_model***. It is described in the [API reference for regression](https://github.com/ottenbreit-data-science/aplr/blob/main/API_REFERENCE_FOR_REGRESSION.md).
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

With unbalanced categories, the observations in the largest category are therefore not counted. If the observations have weights, then the effective number is the squared sum of the weights divided by the sum of the squared weights, which is lower when the weights differ. Observations that are not used in any fold, because they only have zeros in ***cv_observations***, are not counted. Use ***get_degrees_of_freedom_used*** on the output from ***get_logit_model*** to see the values that were used.

This is the most important setting for how smooth the effects are. It also affects interactions, unless ***interaction_degrees_of_freedom*** is specified. Plot the effects, for example with ***plot_affiliation_shape*** on the output from ***get_logit_model***, and adjust this parameter if the effects are too wiggly or too simple:
- **Lower values**, for example 2.0, give smoother effects. This often also predicts better on small datasets or when there is much noise, but can predict clearly worse on large datasets with complex effects.
- **Higher values**, for example 6.0, can predict better on large datasets with complex effects, but give more wiggly effects.
- For the best predictions, train models with 3.0, 4.0 and 6.0, and choose the one with the lowest cross-validation error. ***APLRTuner*** does this by default, in combination with different values of ***penalty_for_interactions*** and ***interaction_degrees_of_freedom_multiplier***.
- Low values require more boosting steps. Increase ***m*** if the output from ***get_optimal_m*** for a model from ***get_logit_model*** is close to ***m***.

#### interaction_degrees_of_freedom (default = 0.0)
As ***spline_degrees_of_freedom***, but for interactions. Must be at least 1.0, or 0. 0 means that ***interaction_degrees_of_freedom_multiplier*** decides the value, which is then relative to main effects. Values from 1.0 to 3.0 give interactions without curvature, where the effect of each predictor is linear (after transforming predictors with long tails) with a slope that depends on the other predictor.

The values for main effects and interactions are not directly comparable, because the degrees of freedom of an interaction are shared by two predictors. An interaction is approximately as smooth along each predictor as a main effect when ***interaction_degrees_of_freedom*** is (***spline_degrees_of_freedom*** + 1)² - 1, for example 8.0 when ***spline_degrees_of_freedom*** is 2.0. A high value compared to ***spline_degrees_of_freedom*** usually makes the model rely more on interactions and less on main effects.

#### interaction_degrees_of_freedom_multiplier (default = 2.0)
Decides how important interactions are compared to main effects. A higher value usually makes the model rely more on interactions, and a lower value makes it rely more on main effects, which are easier to interpret. Increase ***penalty_for_interactions*** as well if interactions are still too important.

The value is the degrees of freedom of interactions relative to main effects. It is used when ***term_type*** is "spline" and ***interaction_degrees_of_freedom*** is 0. Must be greater than 0. For example, if main effects have 6.0 degrees of freedom, then interactions have 12.0 with the default multiplier. This also applies when ***spline_degrees_of_freedom*** is chosen automatically. The result is never lower than 1.0. This parameter has no effect if ***interaction_degrees_of_freedom*** is specified.

With the multiplier, main effects and interactions can be tuned in an ordinary grid, for example with 3.0, 4.0 and 6.0 for ***spline_degrees_of_freedom*** and 1.0 and 2.0 for the multiplier. If interpretation matters, then also compare the importance of the terms, for example with ***get_term_importance***, and not only the cross-validation errors.

## Method: fit(X:Union[pd.DataFrame, FloatMatrix], y:Union[FloatVector, List[str]], sample_weight:FloatVector = np.empty(0), X_names:List[str] = [], cv_observations:IntMatrix = np.empty([0, 0]), prioritized_predictors_indexes:List[int] = [], monotonic_constraints:List[int] = [], interaction_constraints:List[List[int]] = [], predictor_learning_rates:List[float] = [], predictor_penalties_for_non_linearity:List[float] = [], predictor_penalties_for_interactions:List[float] = [], predictor_min_observations_in_split: List[float] = [], interactions_without_main_effects: List[List[int]] = [])

***This method fits the model to data.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values. If the `preprocess` constructor parameter is `True` (default), the model automatically handles missing values and categorical features. Missing values are imputed with the column's sample weighted median, and a new binary feature is added to indicate that the value was missing. For pandas DataFrames, categorical features (with `object` or `category` dtype) are automatically one-hot encoded. If `preprocess` is `False`, `X` must be a purely numeric `numpy.ndarray` or `pandas.DataFrame` with no missing values.
#### y
A numpy array or list of strings with response values (class names). Other data types will be converted to strings.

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

#### interaction_constraints
An optional list containing lists of integers. Specifies interaction constraints on model terms. For example, interaction_constraints = [[0,1], [1,2,3]] means that 1) the first and second predictors may interact with each other, and that 2) the second, third and fourth predictors may interact with each other. There are no interaction constraints on predictors not mentioned in interaction_constraints.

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


## Method: predict_class_probabilities(X:Union[pd.DataFrame, FloatMatrix], cap_predictions_to_minmax_in_training:bool = True)

***Returns a numpy matrix containing predictions of the data in X. Requires that the model has been fitted with the fit method.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### cap_predictions_to_minmax_in_training
If ***True*** then the underlying logit models do not extrapolate beyond the training dataset. First, the values of each term are capped so that they are not less than the minimum and not greater than the maximum value of that term in the training dataset. Then the predictions from each logit model are capped so that they are not less than the minimum and not greater than the maximum prediction or response in the training dataset. If you need the model to extrapolate then set this parameter to ***False***. For models that were saved by a version earlier than 10.29.0, only the predictions from each logit model are capped until the model has been trained again.


## Method: predict_proba(X:FloatMatrix)

***Returns the same as predict_class_probabilities with default arguments. The name predict_proba is compatible with scikit-learn.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.


## Method: predict(X:Union[pd.DataFrame, FloatMatrix], cap_predictions_to_minmax_in_training:bool = True)

***Returns a list of strings containing predictions of the data in X. An observation is classified to the category with the highest predicted class probability. Requires that the model has been fitted with the fit method.***

### Parameters
Parameters are the same as in ***predict_class_probabilities()***.


## Method: calculate_local_feature_contribution(X:Union[pd.DataFrame, FloatMatrix], cap_predictions_to_minmax_in_training:bool = True)

***Returns a numpy matrix containing feature contribution to the linear predictor in X for each predictor. For each prediction this method uses calculate_local_feature_contribution() in the logit APLRRegressor model for the category that corresponds to the prediction. Example: If a prediction is "myclass" then the method uses calculate_local_feature_contribution() in the logit model that predicts whether an observation belongs to class "myclass" or not.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### cap_predictions_to_minmax_in_training
If ***True*** then the values of each term are capped as in ***predict***, so that the output is consistent with predictions. Use the same value as in ***predict***. Note that ***predict*** also caps the final predictions from each logit model, which is not reflected here.


## Method: get_categories()

***Returns a list containing the names of each category.***


## Method: get_logit_model(category:str)

***Returns the logit model (of type APLRRegressor) that predicts whether an observation belongs to class ***category*** or not. The logit model can be used for example to inspect which terms are in the model.***

### Parameters

#### category
A string specifying the label of the category.


## Method: get_validation_error_steps()

***Returns a numpy matrix containing the validation error by boosting step for each cv fold (average of log loss for each underlying logit model). Use this to determine if the maximum number of boosting steps (m) or learning rate (v) should be changed.***


## Method: get_cv_error()

***Returns the cv error measured by the average of log loss for each underlying logit model.***


## Method: get_feature_importance()

***Returns a numpy vector containing the feature importance of each predictor, estimated as an average of feature importances for the underlying logit models.***


## Method: get_unique_term_affiliations()

***Returns a list of strings containing unique predictor affiliations for terms.***


## Method: get_base_predictors_in_each_unique_term_affiliation()

***Returns a list of integer lists. The first list contains indexes for the unique base predictors used in the first unique term affiliation. The second list contains indexes for the unique base predictors used in the second unique term affiliation, and so on.***


## Method: clear_cv_results()

***Clears the stored cross-validation results from all underlying logit models to free up memory.***