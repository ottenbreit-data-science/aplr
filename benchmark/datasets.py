"""Datasets used by the benchmarks.

DEVELOPMENT datasets are for choosing between algorithms and default hyperparameters. HOLDOUT datasets
should only be used for confirming a choice, so that the choice is not overfitted to the benchmark.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
    load_diabetes,
)

DEVELOPMENT = "development"
HOLDOUT = "holdout"
REGRESSION = "regression"
CLASSIFICATION = "classification"
POISSON = "poisson"  # Regression with log link and Poisson loss
TWEEDIE = "tweedie"  # Regression with log link and Tweedie loss
TASKS = (REGRESSION, POISSON, TWEEDIE, CLASSIFICATION)

# name: (task, group, OpenML data id or None if the dataset is available in scikit-learn, columns to drop)
DATASETS = {
    "diabetes": (REGRESSION, DEVELOPMENT, None, []),
    "house_prices": (REGRESSION, DEVELOPMENT, 42165, ["Id"]),
    "airfoil_self_noise": (REGRESSION, DEVELOPMENT, 43919, []),
    "abalone": (REGRESSION, DEVELOPMENT, 183, []),
    "kin8nm": (REGRESSION, DEVELOPMENT, 189, []),
    "cpu_act": (REGRESSION, DEVELOPMENT, 197, []),
    "sulfur": (REGRESSION, DEVELOPMENT, 23515, []),
    "elevators": (REGRESSION, DEVELOPMENT, 216, []),
    "bike_sharing": (REGRESSION, DEVELOPMENT, 42712, []),
    "california_housing": (REGRESSION, DEVELOPMENT, None, []),
    "energy_efficiency": (REGRESSION, HOLDOUT, 43918, []),
    "moneyball": (REGRESSION, HOLDOUT, 41021, []),
    "space_ga": (REGRESSION, HOLDOUT, 507, []),
    "wine_quality": (REGRESSION, HOLDOUT, 287, []),
    "pol": (REGRESSION, HOLDOUT, 201, []),
    "superconduct": (REGRESSION, HOLDOUT, 43174, []),
    "house_sales": (REGRESSION, HOLDOUT, 42731, ["id", "date"]),
    "diamonds": (REGRESSION, HOLDOUT, 42225, []),
    "mtpl_frequency": (POISSON, DEVELOPMENT, 41214, []),
    "bike_sharing_count": (POISSON, DEVELOPMENT, 42712, []),
    "abalone_rings": (POISSON, DEVELOPMENT, 183, []),
    "mtpl_frequency_holdout": (POISSON, HOLDOUT, 41214, []),
    "moneyball_runs": (POISSON, HOLDOUT, 41021, []),
    "synthetic_frequency": (POISSON, HOLDOUT, None, []),
    "mtpl_pure_premium": (TWEEDIE, DEVELOPMENT, 41214, []),
    "bike_sharing_tweedie": (TWEEDIE, DEVELOPMENT, 42712, []),
    "house_prices_tweedie": (TWEEDIE, DEVELOPMENT, 42165, ["Id"]),
    "mtpl_pure_premium_holdout": (TWEEDIE, HOLDOUT, 41214, []),
    "house_sales_tweedie": (TWEEDIE, HOLDOUT, 42731, ["id", "date"]),
    "synthetic_pure_premium": (TWEEDIE, HOLDOUT, None, []),
    "pima_diabetes": (CLASSIFICATION, DEVELOPMENT, 37, []),
    "vehicle": (CLASSIFICATION, DEVELOPMENT, 54, []),
    "credit_g": (CLASSIFICATION, DEVELOPMENT, 31, []),
    "cmc": (CLASSIFICATION, DEVELOPMENT, 23, []),
    "spambase": (CLASSIFICATION, DEVELOPMENT, 44, []),
    "churn": (CLASSIFICATION, DEVELOPMENT, 40701, ["phone_number"]),
    "phoneme": (CLASSIFICATION, DEVELOPMENT, 1489, []),
    "electricity": (CLASSIFICATION, DEVELOPMENT, 151, []),
    "adult": (CLASSIFICATION, DEVELOPMENT, 1590, []),
    "breast_cancer": (CLASSIFICATION, HOLDOUT, None, []),
    "ilpd": (CLASSIFICATION, HOLDOUT, 1480, []),
    "blood_transfusion": (CLASSIFICATION, HOLDOUT, 1464, []),
    "qsar_biodeg": (CLASSIFICATION, HOLDOUT, 1494, []),
    "kc1": (CLASSIFICATION, HOLDOUT, 1067, []),
    "segment": (CLASSIFICATION, HOLDOUT, 36, []),
    "wilt": (CLASSIFICATION, HOLDOUT, 40983, []),
    "satimage": (CLASSIFICATION, HOLDOUT, 182, []),
    "magic_telescope": (CLASSIFICATION, HOLDOUT, 1120, []),
    "bank_marketing": (CLASSIFICATION, HOLDOUT, 1461, []),
}


def get_task(name):
    return DATASETS[name][0]


def select_datasets(tasks, groups):
    return [
        name
        for name, (task, group, _, _) in DATASETS.items()
        if task in tasks and group in groups
    ]


def get_fit_parameters(name):
    """Hyperparameters that define the task"""
    if get_task(name) in (POISSON, TWEEDIE):
        return {"loss_function": get_task(name), "link_function": "log"}
    return {}


def is_rare_event_dataset(name):
    """Claims are so rare that many rows are needed in order to learn anything"""
    return name.startswith(("mtpl", "synthetic"))


def _load_motor_insurance(data_id, group, is_pure_premium, data_home):
    """French motor third-party liability claims. Development and holdout use different policies."""
    data = fetch_openml(data_id=data_id, data_home=data_home, as_frame=True).frame
    data = data[data["IDpol"].astype(int) % 2 == (0 if group == DEVELOPMENT else 1)]
    exposure = data["Exposure"].clip(upper=1.0).to_numpy(dtype=np.float64)
    if is_pure_premium:
        severity = fetch_openml(data_id=41215, data_home=data_home, as_frame=True).frame
        amounts = severity["ClaimAmount"].clip(upper=100000)
        amounts = amounts.groupby(severity["IDpol"].astype(int)).sum()
        response = data["IDpol"].astype(int).map(amounts).fillna(0.0)
    else:
        response = data["ClaimNb"].clip(upper=4)
    response = response.to_numpy(dtype=np.float64) / exposure
    X = data.drop(columns=["IDpol", "ClaimNb", "Exposure"])
    return X.reset_index(drop=True), response, exposure


def _create_synthetic_insurance(is_pure_premium):
    generator = np.random.default_rng(0)
    rows = 60000
    X = pd.DataFrame(
        {
            "age": generator.integers(18, 90, rows),
            "power": generator.gamma(4.0, 25.0, rows),
            "density": generator.lognormal(5.0, 1.5, rows),
            "bonus": generator.integers(0, 10, rows),
            "region": generator.choice(list("ABCDE"), rows),
            "noise": generator.normal(size=rows),
        }
    )
    log_frequency = (
        -2.8
        + 0.05 * np.maximum(30 - X["age"], 0)
        + 0.02 * np.maximum(X["age"] - 70, 0)
        + 0.15 * X["bonus"]
        + 0.1 * np.log(X["density"])
        + 0.004 * X["power"] * (X["age"] < 25)
        - 0.3 * (X["region"] == "B")
    )
    exposure = generator.uniform(0.1, 1.0, rows)
    claims = generator.poisson(np.exp(log_frequency) * exposure)
    if is_pure_premium:
        mean_severity = np.exp(7.0 + 0.004 * X["power"] + 0.2 * (X["region"] == "C"))
        amounts = np.zeros(rows)
        has_claim = claims > 0
        amounts[has_claim] = generator.gamma(
            claims[has_claim] * 1.5, mean_severity[has_claim] / 1.5
        )
        return X, amounts / exposure, exposure
    return X, claims / exposure, exposure


def load_dataset(name, data_home=None):
    """Returns predictors as a DataFrame, the response as strings for classification and floats otherwise, and
    sample weights (None if there are none)."""
    task, group, data_id, columns_to_drop = DATASETS[name]
    sample_weight = None
    if name.startswith("mtpl"):
        X, y, sample_weight = _load_motor_insurance(
            data_id, group, task == TWEEDIE, data_home
        )
        return _prepare_predictors(X), y, sample_weight
    if name.startswith("synthetic"):
        return _create_synthetic_insurance(task == TWEEDIE)
    if name == "diabetes":
        data = load_diabetes(as_frame=True)
    elif name == "california_housing":
        data = fetch_california_housing(data_home=data_home, as_frame=True)
    elif name == "breast_cancer":
        data = load_breast_cancer(as_frame=True)
    else:
        data = fetch_openml(data_id=data_id, data_home=data_home, as_frame=True)
    X = _prepare_predictors(data.data.drop(columns=columns_to_drop, errors="ignore"))
    if task == CLASSIFICATION:
        return X, np.asarray(data.target.astype(str), dtype=object), sample_weight
    if data.target.dtype == object or str(data.target.dtype) == "category":
        return X, data.target.astype(str).astype(np.float64).to_numpy(), sample_weight
    return X, np.asarray(data.target, dtype=np.float64), sample_weight


def _prepare_predictors(X):
    X = X.copy()
    for column in X.columns:
        if pd.api.types.is_numeric_dtype(X[column]):
            X[column] = X[column].astype(np.float64)
        else:
            X[column] = X[column].astype(object).where(X[column].notna(), "missing")
            X[column] = X[column].astype(str)
    return X
