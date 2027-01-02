import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
from aplr import APLRRegressor

# This example shows what is different for models with splines. The same can be done with APLRClassifier, by using get_logit_model to get the
# APLRRegressor model for a category. Please see the other examples for tuning and for more ways to interpret a model.

# Settings
random_state = 0

# Loading data
diabetes = load_diabetes()
data = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
data["target"] = pd.Series(diabetes.target)

# Randomly splitting data into training and test sets
data_train, data_test = train_test_split(data, test_size=0.3, random_state=random_state)
del data

# Predictors and response
predictors = diabetes.feature_names
response = "target"
predicted = "predicted"

# Training model. Main effects are smoothing splines, and interactions are tensor product splines of two predictors. The number of boosting steps
# decides how flexible the effects become and is tuned automatically.
model = APLRRegressor(
    term_type="spline",
    spline_degrees_of_freedom=0.0,  # 0 means automatic. Lower values than those used, for example 2.0, give smoother effects. Should be tuned.
    interaction_degrees_of_freedom_multiplier=2.0,  # Higher values usually make interactions more important compared to main effects. Should be tuned.
    penalty_for_interactions=0.5,  # Should be tuned
    max_terms=0,  # A low value above 0, for example 10, gives a simpler model. Each spline counts as one term.
    random_state=random_state,
    verbosity=2,
)
model.fit(data_train[predictors], data_train[response].values)
print("Done training. Cross-validation error:", model.get_cv_error())
print(
    "Degrees of freedom used for main effects and interactions:",
    model.get_degrees_of_freedom_used(),
)

# Saving model
joblib.dump(model, "spline_model.gz", compress=9)

# Terms in the model. There is one spline for each predictor or pair of predictors that is used, for example "spline(bmi)" or
# "tensor_spline(age, sex)". Splines have a coefficient of 1. Predictors with only two values have an ordinary regression coefficient.
terms = pd.DataFrame(
    {
        "term": model.get_term_names(),
        "coefficient": model.get_term_coefficients(),
        "estimated_term_importance": np.concatenate(
            (np.zeros(1), model.get_term_importance())
        ),
    }
)
print(terms)

# Generate and save plots of main effects and two-way interactions. This is the best way to interpret splines.
for affiliation in model.get_unique_term_affiliations():
    model.plot_affiliation_shape(
        affiliation, plot=False, save=True, path=f"shape of {affiliation}.png"
    )

# The formula of each spline, as a dictionary with a DataFrame for each spline. Each row is a polynomial that applies to a range of predictor values.
spline_formulas = model.get_spline_formulas()


def calculate_main_effect(formula: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    """Calculates a main effect from its formula. This can be implemented in any language, for example SQL."""
    x = np.clip(x, formula["from"].min(), formula["to"].max())
    row = formula.iloc[np.searchsorted(formula["to"].values[:-1], x)]
    if row["transform_scale"].iloc[0] == 0:
        z = x
    else:  # Predictors with long tails are transformed
        z = np.arcsinh(
            (x - row["transform_center"].values) / row["transform_scale"].values
        )
    d = z - row["origin"].values
    values = sum(row[f"c{power}"].values * d**power for power in range(4))
    return np.clip(values, row["min_value"].values, row["max_value"].values)


# Verifying that the formulas of main effects give the same values as the model
calculated_terms = pd.DataFrame(
    model.calculate_terms(data_test[predictors]), columns=model.get_term_names()[1:]
)
for predictor in predictors:
    term_name = f"spline({predictor})"
    if term_name in spline_formulas:
        values = calculate_main_effect(
            spline_formulas[term_name], data_test[predictor].values
        )
        assert np.allclose(values, calculated_terms[term_name])

# PREDICTING AND TESTING ON THE TEST SET
data_test[predicted] = model.predict(data_test[predictors])
mse = ((data_test[response] - data_test[predicted]) ** 2).mean()
print("Mean squared error in the test set:", mse)
