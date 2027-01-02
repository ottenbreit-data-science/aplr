"""Benchmark how well models predict on regression and classification datasets.

Each dataset is repeatedly split into training and test data. Errors on the test data are reported as
1 - R^2 for regression, log loss for classification, and deviance divided by the deviance of a constant
prediction for the Poisson and Tweedie tasks, which use the log link. Lower is better for all of them.

A quarter of each dataset is used for testing. Claims are rare in the insurance datasets, so their training data
is a random sample where half of the rows have claims. Sample weights are adjusted so that rows with and without
claims keep their original total weights. Test data is neither sampled nor reweighted.

Interpretability is measured by the number of terms, main effects and interactions in the model (the latter
two are what a user has to inspect, one shape each) and by the interactions' share of the importance of all
terms. Lower is better for all of them. For classification they are averages over the logit models.

Usage (requires scikit-learn; most datasets are downloaded on first use):

    python benchmark/benchmark_predictiveness.py --output before.json
    # ...change the code and rebuild aplr...
    python benchmark/benchmark_predictiveness.py --output after.json --compare before.json

Use for example --max-train-rows 2000 for quick checks. Results for single datasets are then less reliable, so
confirm small differences with the default. Only compare results that were created with the same settings.

By default, only the small datasets are used, with at most 20000 training rows. Use --size large for datasets where
at least 100000 training rows are available, or --size all for both. At most 100000 training rows are then used for
each large dataset. The balanced samples of the large insurance datasets can be smaller, because claims are rare.

Several values for --max-train-rows show how results depend on the amount of training data. For a given split of a
large dataset, smaller training samples are then subsets of larger ones, and the test data is always the same:

    python benchmark/benchmark_predictiveness.py --size large --max-train-rows 500 2000 8000 30000 100000

Datasets are fitted in parallel with one thread each, so the reported CPU seconds are only indicative.
Use benchmark_training.py for measuring training speed.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from sklearn.metrics import log_loss, mean_tweedie_deviance, roc_auc_score
from sklearn.model_selection import train_test_split

import aplr
from aplr import APLRClassifier, APLRRegressor
from datasets import (
    CLASSIFICATION,
    DATASETS,
    DEVELOPMENT,
    HOLDOUT,
    POISSON,
    SIZES,
    SMALL,
    TASKS,
    TWEEDIE,
    get_default_max_train_rows,
    get_fit_parameters,
    get_task,
    is_large_dataset,
    is_rare_event_dataset,
    load_dataset,
    select_datasets,
)


def select_first_rows(y, max_rows, is_classification):
    """Selects rows from data in random order, so that smaller selections are subsets of larger ones. Keeps the
    proportions of the classes for classification."""
    if not is_classification:
        return np.arange(min(max_rows, len(y)))
    position = np.empty(len(y))
    for category in np.unique(y):
        rows = np.flatnonzero(y == category)
        position[rows] = (np.arange(len(rows)) + 0.5) / len(rows)
    return np.sort(np.argsort(position, kind="stable")[:max_rows])


def sample_balanced_rows(y, sample_weight, max_rows, seed, is_nested=False):
    """Randomly selects equally many rows with and without claims. Returns row indexes and adjusted sample weights,
    which have the same total as the original ones both for rows with claims and for rows without claims.
    If is_nested is True then the data must be in random order, and smaller samples are subsets of larger ones."""
    generator = np.random.default_rng(seed)
    groups = [np.flatnonzero(y > 0), np.flatnonzero(y == 0)]
    rows_per_group = min(max_rows // 2, *(len(group) for group in groups))
    adjusted_weight = np.zeros(len(y))
    for group in groups:
        if is_nested:
            rows = group[:rows_per_group]
        else:
            rows = generator.choice(group, rows_per_group, replace=False)
        factor = sample_weight[group].sum() / sample_weight[rows].sum()
        adjusted_weight[rows] = sample_weight[rows] * factor
    selected = np.flatnonzero(adjusted_weight > 0)
    return selected, adjusted_weight[selected]


def measure_interpretability(model):
    """Works for APLRRegressor and for the logit models in APLRClassifier"""
    importance = np.asarray(model.get_term_importance())
    levels = np.asarray(model.get_term_interaction_levels())
    affiliations = np.asarray(model.get_term_affiliations())
    is_interaction = levels > 0
    return {
        "terms": len(levels),
        "main_effects": len(set(affiliations[~is_interaction])),
        "interactions": len(set(affiliations[is_interaction])),
        "interaction_share": float(
            importance[is_interaction].sum() / max(importance.sum(), 1e-300)
        ),
    }


def evaluate(name, seed, parameters, max_train_rows, data_home):
    X, y, sample_weight = load_dataset(name, data_home)
    is_weighted = sample_weight is not None
    if not is_weighted:
        sample_weight = np.ones(len(X))
    is_classification = get_task(name) == CLASSIFICATION
    is_large = is_large_dataset(name)
    test_rows = len(X) // 4
    train_rows = len(X) - test_rows
    if not is_rare_event_dataset(name) and not is_large:
        train_rows = min(train_rows, max_train_rows)
    X_train, X_test, y_train, y_test, weight_train, weight_test = train_test_split(
        X,
        y,
        sample_weight,
        test_size=test_rows,
        train_size=train_rows,
        random_state=seed,
        stratify=y if is_classification else None,
    )
    if is_rare_event_dataset(name):
        rows, weight_train = sample_balanced_rows(
            y_train, weight_train, max_train_rows, seed, is_nested=is_large
        )
        X_train, y_train = X_train.iloc[rows], y_train[rows]
    elif is_large:
        rows = select_first_rows(y_train, max_train_rows, is_classification)
        X_train, y_train = X_train.iloc[rows], y_train[rows]
        weight_train = weight_train[rows]
    model = (APLRClassifier if is_classification else APLRRegressor)(
        **{"n_jobs": 1, **get_fit_parameters(name), **parameters}
    )
    start = time.process_time()
    model.fit(
        X_train,
        y_train.tolist() if is_classification else y_train,
        sample_weight=weight_train if is_weighted else np.empty(0),
    )
    result = {
        "cpu_seconds": time.process_time() - start,
        "train_rows": len(y_train),
    }
    if not is_classification:
        power = {POISSON: 1.0, TWEEDIE: 1.5}.get(get_task(name), 0.0)
        predictions = np.asarray(model.predict(X_test))
        constant = np.full(len(y_test), np.average(y_train, weights=weight_train))
        deviances = [
            mean_tweedie_deviance(y_test, p, sample_weight=weight_test, power=power)
            for p in (predictions, constant)
        ]
        result["error"] = float(deviances[0] / deviances[1])
        result["calibration"] = float(
            np.average(predictions, weights=weight_test)
            / np.average(y_test, weights=weight_test)
        )
        result.update(measure_interpretability(model))
    else:
        categories = model.get_categories()
        probabilities = np.asarray(model.predict_class_probabilities(X_test))
        probabilities = np.clip(probabilities, 1e-15, 1.0)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        result["error"] = float(log_loss(y_test, probabilities, labels=categories))
        if len(categories) == 2:
            auc = roc_auc_score(y_test == categories[1], probabilities[:, 1])
        else:
            auc = roc_auc_score(
                y_test, probabilities, multi_class="ovr", labels=categories
            )
        result["auc"] = float(auc)
        measures = [
            measure_interpretability(model.get_logit_model(category))
            for category in categories
        ]
        for key in measures[0]:
            result[key] = float(np.mean([measure[key] for measure in measures]))
    return result


def get_dataset_name(result_name):
    """Result names are dataset names, followed by @ and the number of training rows if there are several"""
    return result_name.split("@")[0]


def print_comparison(results, previous):
    for task in TASKS:
        names = [
            name
            for name in results
            if get_task(get_dataset_name(name)) == task and name in previous
        ]
        if not names:
            continue
        ratios = []
        print(f"\n{task:28}{'before':>10}{'after':>10}{'change':>9}   better in splits")
        for name in names:
            seeds = [seed for seed in results[name] if seed in previous[name]]
            before = np.array([previous[name][seed]["error"] for seed in seeds])
            after = np.array([results[name][seed]["error"] for seed in seeds])
            ratios.append(np.exp(np.mean(np.log(after / before))))
            print(
                f"{name:28}{before.mean():10.4f}{after.mean():10.4f}"
                f"{100 * (ratios[-1] - 1):8.1f}%   {np.sum(after < before)} of {len(seeds)}"
            )
        ratios = np.array(ratios)
        print(
            f"Geometric mean change in error: {100 * (np.exp(np.log(ratios).mean()) - 1):.2f}%. "
            f"Better on {np.sum(ratios < 1)} of {len(ratios)} datasets."
        )
        for key in ("terms", "main_effects", "interactions", "interaction_share"):
            totals = [
                np.mean([np.mean([r[key] for r in source[n].values()]) for n in names])
                for source in (previous, results)
            ]
            print(f"Average {key}: {totals[0]:.2f} -> {totals[1]:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=TASKS,
        default=list(TASKS),
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=[DEVELOPMENT, HOLDOUT],
        default=[DEVELOPMENT, HOLDOUT],
    )
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument(
        "--size",
        choices=[*SIZES, "all"],
        default=SMALL,
        help="size of the datasets to use, unless --datasets is given",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        nargs="+",
        help="one or more limits, by default 20000 for small and 100000 for large datasets",
    )
    parser.add_argument(
        "--parameters", type=json.loads, default={}, help="hyperparameters as JSON"
    )
    parser.add_argument("--processes", type=int, default=max(1, os.cpu_count() // 4))
    parser.add_argument("--data-home", help="scikit-learn dataset cache folder")
    parser.add_argument("--output", help="write the results to this JSON file")
    parser.add_argument("--compare", help="JSON file from an earlier run")
    args = parser.parse_args()

    print(f"aplr loaded from {os.path.dirname(aplr.__file__)}")
    sizes = SIZES if args.size == "all" else (args.size,)
    datasets = args.datasets or select_datasets(args.tasks, args.groups, sizes)
    runs = {}  # Name of the result: (name of the dataset, maximum number of training rows)
    for name in datasets:
        limits = args.max_train_rows or [get_default_max_train_rows(name)]
        for limit in limits:
            runs[name if len(limits) == 1 else f"{name}@{limit}"] = (name, limit)
    names = list(runs)
    results = {name: {} for name in names}
    with ProcessPoolExecutor(args.processes) as executor:
        futures = {
            executor.submit(
                evaluate,
                dataset,
                seed,
                args.parameters,
                limit,
                args.data_home,
            ): (name, str(seed))
            for seed in range(args.splits)
            for name, (dataset, limit) in runs.items()
        }
        for future in as_completed(futures):
            name, seed = futures[future]
            results[name][seed] = future.result()

    print(f"{'dataset':28}{'error':>10}{'auc':>8}{'terms':>8}{'main':>6}{'inter':>7}{'share':>7}{'cpu s':>9}")
    for name in names:
        values = results[name].values()
        mean = {
            key: np.mean([value[key] for value in values])
            for key in next(iter(values))
        }
        auc = f"{mean['auc']:8.4f}" if "auc" in mean else " " * 8
        print(
            f"{name:28}{mean['error']:10.4f}{auc}{mean['terms']:8.0f}{mean['main_effects']:6.0f}"
            f"{mean['interactions']:7.0f}{mean['interaction_share']:7.2f}{mean['cpu_seconds']:9.2f}"
        )
    if args.output:
        with open(args.output, "w") as file:
            json.dump(results, file, indent=2)
    if args.compare:
        with open(args.compare) as file:
            print_comparison(results, json.load(file))


if __name__ == "__main__":
    main()
