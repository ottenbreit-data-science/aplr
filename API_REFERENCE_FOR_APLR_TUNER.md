# APLRTuner

## class aplr.APLRTuner(parameters: Union[Dict[str, List[Any]], List[Dict[str, List[Any]]]] = [{"term_type": ["aplr"], "m": [10000], "v": [0.5], "max_interaction_level": [1], "penalty_for_interactions": [0.0, 0.5, 1.0], "min_observations_in_split": [0.3, 0.4, 0.5], "ridge_penalty": [0, 0.0001]}, {"term_type": ["spline"], "m": [10000], "v": [0.5], "max_interaction_level": [1], "spline_degrees_of_freedom": [3.0, 4.0, 6.0], "interaction_degrees_of_freedom_multiplier": [1.0, 2.0], "penalty_for_interactions": [0.0, 0.5, 1.0]}], is_regressor: bool = True, sequential_tuning: bool = False)

### Constructor parameters

#### parameters (default = two dictionaries, see below)
A dictionary where keys are parameter names and values are lists of parameter settings to try, or a list of such dictionaries. With a list, each dictionary is a separate search, and the best model from all of them is chosen. This makes it possible to only combine parameters that belong together, for example to tune different parameters for each ***term_type***.

By default, 33 models are trained, and the best one can be of either type:

| Parameter | Piecewise linear terms (18 models) | Splines (15 models) |
|---|---|---|
| term_type | "aplr" | "spline" |
| m | 10000 | 10000 |
| v | 0.5 | 0.5 |
| max_interaction_level | 1 | 1 |
| penalty_for_interactions | 0.0, 0.5, 1.0 | 0.0, 0.5, 1.0 |
| min_observations_in_split | 0.3, 0.4, 0.5 | Not tuned (0.3) |
| ridge_penalty | 0, 0.0001 | Has no effect |
| spline_degrees_of_freedom | Has no effect | 3.0, 4.0, 6.0 |
| interaction_degrees_of_freedom_multiplier | Has no effect | 1.0, 2.0 (has no effect when ***penalty_for_interactions*** is 1.0) |

***interaction_degrees_of_freedom_multiplier*** and ***penalty_for_interactions*** decide how important interactions are compared to main effects. If training takes too long, use ***APLRTuner({"term_type": ["spline"], "spline_degrees_of_freedom": [3.0, 4.0, 6.0]})*** to only train three models with splines. Parameters that are not in the dictionary have their default values. Example of a more thorough search among splines:

```
parameters = {
    "term_type": ["spline"],
    "penalty_for_interactions": [0.0, 0.5, 1.0],
    "spline_degrees_of_freedom": [2.0, 3.0, 4.0, 6.0],
    "interaction_degrees_of_freedom_multiplier": [1.0, 2.0, 3.0],
}
tuner = APLRTuner(parameters)
```

Notes:
- Only splines are used if ***term_type*** is not in the dictionary. Use ***"term_type": ["aplr"]*** to get piecewise linear terms. This is necessary if ***prioritized_predictors_indexes*** is provided to ***fit***, since splines do not support it.
- Some combinations in the same dictionary always give identical models. These are only trained once, with the first of the values. For splines, they only differ in ***ridge_penalty***, in ***max_interaction_level*** when it is 1 or higher, in ***interaction_degrees_of_freedom_multiplier*** when ***interaction_degrees_of_freedom*** is specified, or in the parameters for interactions when there are no interactions because ***penalty_for_interactions*** is 1.0 or ***max_interaction_level*** is 0. The example above therefore trains 28 models instead of 36. For piecewise linear terms, they only differ in ***spline_degrees_of_freedom***, ***interaction_degrees_of_freedom***, ***interaction_degrees_of_freedom_multiplier*** or ***interaction_knots***. Other combinations are always trained, even if they happen to give identical models.

#### is_regressor (default = True)
Whether you want to use APLRRegressor (True) or APLRClassifier (False).

#### sequential_tuning (default = False)
If True, hyperparameters are tuned sequentially instead of performing a full grid search. The tuning order is determined by the key order in the `parameters` dictionary. If `parameters` is a list of dictionaries, then each dictionary is tuned separately. This can be much faster but may not find the global optimum.


## Method: fit(X: Union[pd.DataFrame, FloatMatrix], y: FloatVector, **kwargs)

***This method tunes the model to data.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### y
A numpy vector with response values.

#### kwargs
Optional parameters sent to the fit methods in the underlying APLRRegressor or APLRClassifier models.


## Method: predict(X: Union[pd.DataFrame, FloatMatrix], **kwargs)

***Returns the predictions of the best tuned model as a numpy array if regression or as a list of strings if classification.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### kwargs
Optional parameters sent to the predict method in the best tuned model.


## Method: predict_class_probabilities(X: Union[pd.DataFrame, FloatMatrix], **kwargs)

***This method returns predicted class probabilities of the best tuned model as a numpy matrix.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### kwargs
Optional parameters sent to the predict_class_probabilities method in the best tuned model.


## Method: predict_proba(X: Union[pd.DataFrame, FloatMatrix], **kwargs)

***This method returns predicted class probabilities of the best tuned model as a numpy matrix. Similar to the predict_class_probabilities method but the name predict_proba is compatible with scikit-learn.***

### Parameters

#### X
A numpy matrix or pandas DataFrame with predictor values.

#### kwargs
Optional parameters sent to the predict_class_probabilities method in the best tuned model.


## Method: get_best_estimator()

***Returns the best tuned model. This is an APLRRegressor or APLRClassifier object.***


## Method: get_cv_results()

***Returns the cv results from the tuning as a list of dictionaries, List[Dict[str, Any]].***