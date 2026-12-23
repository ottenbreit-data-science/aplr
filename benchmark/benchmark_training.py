"""Benchmark training speed on standard regression and classification datasets of varying sizes.

Besides timing fit(), the script stores exact fingerprints of the fitted models, so that two builds of aplr
can be compared for both speed and whether the results are identical. Use benchmark_predictiveness.py for
comparing how well models predict.

Usage (requires scikit-learn; most datasets are downloaded on first use):

    python benchmark/benchmark_training.py --output before.json
    # ...change the code and rebuild aplr...
    python benchmark/benchmark_training.py --output after.json --compare before.json

Use PYTHONPATH to select a specific build of aplr. Run nothing else at the same time.
Add --require-identical in order to get exit code 1 if --compare finds a model that differs.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

import aplr
from aplr import APLRClassifier, APLRRegressor
from datasets import (
    CLASSIFICATION,
    DATASETS,
    get_fit_parameters,
    get_task,
    load_dataset,
)

# Datasets and boosting steps. Fewer steps are used for larger datasets in order to keep the run time reasonable.
BOOSTING_STEPS = {
    "diabetes": 300,
    "abalone": 200,
    "wine_quality": 200,
    "california_housing": 100,
    "superconduct": 20,
    "diamonds": 50,
    "bike_sharing_count": 100,
    "synthetic_pure_premium": 30,
    "pima_diabetes": 300,
    "spambase": 100,
    "satimage": 20,
    "adult": 30,
    "electricity": 50,
}


def fingerprint(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
    return digest.hexdigest()


def regressor_result(model, X):
    return {
        "terms": len(model.get_term_names()) - 1,
        "cv_error": model.get_cv_error(),
        "names": hashlib.sha256("\n".join(model.get_term_names()).encode()).hexdigest(),
        "fingerprint": fingerprint(
            [
                model.get_term_coefficients(),
                model.get_validation_error_steps(),
                model.get_term_importance(),
                model.predict(X),
            ]
        ),
    }


def classifier_result(model, X):
    return {
        "cv_error": model.get_cv_error(),
        "fingerprint": fingerprint(
            [
                model.get_validation_error_steps(),
                model.get_feature_importance(),
                model.predict_class_probabilities(X),
            ]
        ),
    }


def run(name, args):
    X, y, sample_weight = load_dataset(name, args.data_home)
    is_classification = get_task(name) == CLASSIFICATION
    if is_classification:
        y = y.tolist()
    parameters = {
        "m": args.m or BOOSTING_STEPS.get(name, 100),
        "n_jobs": args.n_jobs,
        "cv_folds": args.cv_folds,
        "max_interaction_level": args.max_interaction_level,
        **get_fit_parameters(name),
    }
    seconds = []
    for _ in range(args.repeats):
        model = (APLRClassifier if is_classification else APLRRegressor)(**parameters)
        start = time.perf_counter()
        model.fit(
            X, y, sample_weight=np.empty(0) if sample_weight is None else sample_weight
        )
        seconds.append(time.perf_counter() - start)
    result = (classifier_result if is_classification else regressor_result)(model, X)
    return {
        "rows": X.shape[0],
        "predictors": X.shape[1],
        "estimator": type(model).__name__,
        "parameters": parameters,
        "seconds": min(seconds),
        "result": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=list(BOOSTING_STEPS)
    )
    parser.add_argument("--m", type=int, help="override the number of boosting steps")
    parser.add_argument("--n-jobs", type=int, default=1, help="0 uses all cores")
    parser.add_argument("--cv-folds", type=int, default=2)
    parser.add_argument("--max-interaction-level", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1, help="the best time is kept")
    parser.add_argument("--data-home", help="scikit-learn dataset cache folder")
    parser.add_argument("--output", help="write the results to this JSON file")
    parser.add_argument("--compare", help="JSON file from an earlier run")
    parser.add_argument("--require-identical", action="store_true")
    args = parser.parse_args()

    print(f"aplr loaded from {os.path.dirname(aplr.__file__)}")
    previous = {}
    if args.compare:
        with open(args.compare) as file:
            previous = json.load(file)
    results = {}
    all_identical = True
    for name in args.datasets:
        results[name] = run(name, args)
        current = results[name]
        line = f"{name:24}{current['rows']:>7} x {current['predictors']:<4}{current['seconds']:9.3f} s"
        if name in previous:
            settings = ("estimator", "parameters")
            if any(previous[name][key] != current[key] for key in settings):
                sys.exit(f"{name}: --compare was run with different settings")
            identical = previous[name]["result"] == current["result"]
            all_identical = all_identical and identical
            speedup = previous[name]["seconds"] / current["seconds"]
            line += f"  before {previous[name]['seconds']:9.3f} s  speedup {speedup:6.2f}x"
            line += "  identical" if identical else "  results differ"
        print(line, flush=True)
    if args.output:
        with open(args.output, "w") as file:
            json.dump(results, file, indent=2)
    sys.exit(1 if args.require_identical and not all_identical else 0)


if __name__ == "__main__":
    main()
