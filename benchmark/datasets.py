"""Datasets used by the benchmarks.

DEVELOPMENT datasets are for choosing between algorithms and default hyperparameters. HOLDOUT datasets
should only be used for confirming a choice, so that the choice is not overfitted to the benchmark.

There are SMALL and LARGE datasets. At least 100000 training rows are available in the LARGE ones, except that
balanced samples of the insurance datasets can be smaller. They were divided randomly into development and holdout.
"""

import os

import numpy as np
import pandas as pd
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    get_data_home,
    load_breast_cancer,
    load_diabetes,
)

DEVELOPMENT = "development"
HOLDOUT = "holdout"
SMALL = "small"
LARGE = "large"
SIZES = (SMALL, LARGE)
REGRESSION = "regression"
CLASSIFICATION = "classification"
POISSON = "poisson"  # Regression with log link and Poisson loss
TWEEDIE = "tweedie"  # Regression with log link and Tweedie loss
TASKS = (REGRESSION, POISSON, TWEEDIE, CLASSIFICATION)

# name: (task, group, OpenML data id or None if the dataset is available in scikit-learn, columns to drop)
SMALL_DATASETS = {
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

LARGE_DATASETS = {
    "black_friday": (REGRESSION, DEVELOPMENT, 41540, []),
    "social_media_buzz": (REGRESSION, DEVELOPMENT, 4549, []),
    "yolanda": (REGRESSION, DEVELOPMENT, 42705, []),
    "video_game_fps": (REGRESSION, DEVELOPMENT, 42737, []),
    "gpu_kernel": (
        REGRESSION,
        DEVELOPMENT,
        42963,
        ["Run2 (ms)", "Run3 (ms)", "Run4 (ms)"],
    ),
    "particulate_matter": (
        REGRESSION,
        DEVELOPMENT,
        42207,
        ["datetime", "PM.sub.2.5..sub..particulate.matter..Hourly.measured."],
    ),
    "personal_income": (REGRESSION, DEVELOPMENT, 43136, []),
    "station_temperature": (
        REGRESSION,
        DEVELOPMENT,
        48587,
        ["station_id", "valid_date", "split"],
    ),
    "medical_charges": (REGRESSION, HOLDOUT, 44146, []),
    "taxi_tips": (REGRESSION, HOLDOUT, 42729, []),
    "departure_delay": (REGRESSION, HOLDOUT, 42721, []),
    "song_year": (REGRESSION, HOLDOUT, 44027, []),
    "store_sales": (REGRESSION, HOLDOUT, 45647, []),
    "tram_delay": (REGRESSION, HOLDOUT, 45045, []),
    "tree_height": (
        REGRESSION,
        HOLDOUT,
        45081,
        ["reference_id", "crown_radius_m", "height_outlier", "crown_radius_outlier"],
    ),
    "mtpl_frequency_large": (POISSON, DEVELOPMENT, 41214, []),
    "synthetic_frequency_large": (POISSON, DEVELOPMENT, None, []),
    "mtpl_frequency_large_holdout": (POISSON, HOLDOUT, 41214, []),
    "simulated_claims": (POISSON, HOLDOUT, 45106, []),
    "mtpl_pure_premium_large": (TWEEDIE, DEVELOPMENT, 41214, []),
    "mtpl_pure_premium_large_holdout": (TWEEDIE, HOLDOUT, 41214, []),
    "porto_seguro": (CLASSIFICATION, DEVELOPMENT, 42742, []),
    "ad_click": (CLASSIFICATION, DEVELOPMENT, 45556, []),
    "klaverjas": (CLASSIFICATION, DEVELOPMENT, 41228, []),
    "vehicle_loan": (
        CLASSIFICATION,
        DEVELOPMENT,
        46430,
        ["uniqueid", "date.of.birth", "disbursaldate", "mobileno_avl_flag"],
    ),
    "bank_churn": (CLASSIFICATION, DEVELOPMENT, 46362, []),
    "give_me_credit": (CLASSIFICATION, DEVELOPMENT, 45577, []),
    "diabetes_indicators": (CLASSIFICATION, DEVELOPMENT, 46598, []),
    "sky_survey": (
        CLASSIFICATION,
        DEVELOPMENT,
        43652,
        [
            "object_id",
            "spectro_object_id",
            "obs_run_number",
            "rerun_number",
            "field_number",
            "plate_id",
            "observation_date",
            "fiber_id",
        ],
    ),
    "police_incidents": (CLASSIFICATION, DEVELOPMENT, 42344, []),
    "forest_cover": (CLASSIFICATION, HOLDOUT, 44121, []),
    "higgs": (CLASSIFICATION, HOLDOUT, 42769, []),
    "census_income": (CLASSIFICATION, HOLDOUT, 42750, []),
    "bank_account_fraud": (CLASSIFICATION, HOLDOUT, 46646, ["device_fraud_count"]),
    "home_credit": (CLASSIFICATION, HOLDOUT, 45071, ["FLAG_DOCUMENT_2"]),
    "telco_churn": (
        CLASSIFICATION,
        HOLDOUT,
        44228,
        ["CETEL_NUMBER", "CNI_CUSTOMER"],
    ),
    "particle_jets": (CLASSIFICATION, HOLDOUT, 42468, []),
    "rain_tomorrow": (CLASSIFICATION, HOLDOUT, 46315, ["Date"]),
    "skin_segmentation": (CLASSIFICATION, HOLDOUT, 1502, []),
    "loan_interest": (CLASSIFICATION, HOLDOUT, 46456, ["Loan_ID"]),
}

DATASETS = {**SMALL_DATASETS, **LARGE_DATASETS}

# Responses of datasets that have no default response on OpenML
RESPONSES = {
    "gpu_kernel": "Run1 (ms)",
    "personal_income": "PINCP",
    "rain_tomorrow": "RainTomorrow",
    "sky_survey": "class",
}

DEFAULT_MAX_TRAIN_ROWS = {SMALL: 20000, LARGE: 100000}
MAX_ROWS = 200000  # A random sample is used for larger datasets that are not insurance datasets
MAX_CATEGORIES = 20  # Less common categories are merged in the large datasets


def get_task(name):
    return DATASETS[name][0]


def is_large_dataset(name):
    return name in LARGE_DATASETS


def get_default_max_train_rows(name):
    return DEFAULT_MAX_TRAIN_ROWS[LARGE if is_large_dataset(name) else SMALL]


def select_datasets(tasks, groups, sizes=(SMALL,)):
    return [
        name
        for name, (task, group, _, _) in DATASETS.items()
        if task in tasks
        and group in groups
        and (LARGE if is_large_dataset(name) else SMALL) in sizes
    ]


def get_fit_parameters(name):
    """Hyperparameters that define the task"""
    if get_task(name) in (POISSON, TWEEDIE):
        return {"loss_function": get_task(name), "link_function": "log"}
    return {}


def is_rare_event_dataset(name):
    """Claims are so rare that many rows are needed in order to learn anything"""
    return name.startswith(("mtpl", "synthetic", "simulated"))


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


def _create_synthetic_insurance(is_pure_premium, rows=60000):
    generator = np.random.default_rng(0)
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


def _load_large_dataset(name, data_home):
    """The prepared data is stored in the scikit-learn cache folder, because reading the original files is slow"""
    folder = os.path.join(get_data_home(data_home), "aplr_large_datasets")
    path = os.path.join(folder, f"{name}.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    task, _, data_id, columns_to_drop = LARGE_DATASETS[name]
    data = fetch_openml(data_id=data_id, data_home=data_home, as_frame=True)
    response = RESPONSES.get(name) or data.target.name
    frame = data.frame.dropna(subset=[response])
    if len(frame) > MAX_ROWS and not is_rare_event_dataset(name):
        frame = frame.sample(MAX_ROWS, random_state=0)
    y = frame[response].astype(str)
    if task == CLASSIFICATION:
        y = np.asarray(y, dtype=object)
    else:
        y = y.astype(np.float64).to_numpy()
    X = frame.drop(columns=[response, *columns_to_drop], errors="ignore")
    X = _prepare_predictors(X.reset_index(drop=True))
    for column in X.select_dtypes(exclude="number"):
        common = X[column].value_counts().index[:MAX_CATEGORIES]
        X[column] = X[column].where(X[column].isin(common), "other")
    sample_weight = np.ones(len(X)) if is_rare_event_dataset(name) else None
    os.makedirs(folder, exist_ok=True)
    temporary_path = f"{path}.{os.getpid()}"
    pd.to_pickle((X, y, sample_weight), temporary_path)
    os.replace(temporary_path, path)
    return X, y, sample_weight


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
        rows = 600000 if is_large_dataset(name) else 60000
        return _create_synthetic_insurance(task == TWEEDIE, rows)
    if is_large_dataset(name):
        return _load_large_dataset(name, data_home)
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
