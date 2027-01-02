import pickle
import unittest
from unittest.mock import ANY

import numpy as np
import pandas as pd

from aplr import APLRClassifier, APLRRegressor, APLRTuner


class SplineRegressor(APLRRegressor):
    def __init__(self, term_type="spline", **parameters):
        super().__init__(term_type=term_type, **parameters)


class SplineClassifier(APLRClassifier):
    def __init__(self, term_type="spline", **parameters):
        super().__init__(term_type=term_type, **parameters)


def _create_data(rows=1500, seed=0):
    generator = np.random.default_rng(seed)
    X = generator.uniform(-1, 1, (rows, 5))
    signal = np.sin(4 * X[:, 0]) + X[:, 1] ** 2 + 2 * X[:, 2] + 2 * X[:, 3] * X[:, 4]
    return X, signal, generator


def _smoothing_spline(x, y, degrees_of_freedom):
    """Dense reference calculation of a smoothing spline with a knot at each x, centered."""
    size = len(x)
    h = np.diff(x)
    Q = np.zeros((size, size - 2))
    R = np.zeros((size - 2, size - 2))
    for i in range(size - 2):
        Q[i : i + 3, i] = 1 / h[i], -1 / h[i] - 1 / h[i + 1], 1 / h[i + 1]
        R[i, i] = (h[i] + h[i + 1]) / 3
        if i < size - 3:
            R[i, i + 1] = R[i + 1, i] = h[i + 1] / 6
    values, vectors = np.linalg.eigh(Q @ np.linalg.solve(R, Q.T))
    values = np.maximum(values, 0)
    low, high = -14.0, 8.0
    for _ in range(80):
        middle = (low + high) / 2
        shrinkage = 1 / (1 + 10**middle * values)
        if shrinkage.sum() - 1 > degrees_of_freedom:
            low = middle
        else:
            high = middle
    fitted = vectors @ (shrinkage * (vectors.T @ y))
    return fitted - fitted.mean()


class TestSplineRegressor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.signal, generator = _create_data()
        cls.y = cls.signal + generator.normal(0, 0.3, len(cls.signal))
        cls.X_test, cls.signal_test, _ = _create_data(seed=1)
        cls.model = SplineRegressor(n_jobs=2).fit(cls.X, cls.y)

    def _rmse(self, model):
        errors = model.predict(self.X_test) - self.signal_test
        return np.sqrt(np.mean(errors**2))

    def test_finds_main_effects_and_interaction(self):
        self.assertLess(self._rmse(self.model), 0.12)
        self.assertIn("X4 & X5", self.model.get_unique_term_affiliations())
        no_interactions = SplineRegressor(n_jobs=2, max_interaction_level=0)
        no_interactions.fit(self.X, self.y)
        self.assertEqual(no_interactions.get_term_interaction_levels().max(), 0)
        self.assertGreater(self._rmse(no_interactions), 0.5)

    def test_matches_dense_smoothing_spline(self):
        generator = np.random.default_rng(3)
        x = np.sort(generator.normal(size=100))
        x_validation = generator.uniform(x[0], x[-1], 100)
        y = np.sin(2 * x) + generator.normal(0, 0.2, 100)
        model = SplineRegressor(m=1, v=1.0, max_interactions=0, bins=300, spline_degrees_of_freedom=3.0).fit(
            np.r_[x, x_validation][:, None],
            np.r_[y, np.sin(2 * x_validation)],
            cv_observations=np.r_[np.ones(100), -np.ones(100)][:, None].astype(int),
        )
        # Knots without observations in the training fold do not change a smoothing spline
        expected = _smoothing_spline(x, y, 3.0)
        fitted = model.calculate_terms(x[:, None])[:, 0]
        np.testing.assert_allclose(fitted - fitted.mean(), expected, atol=1e-4)

    def test_predictions_are_coefficients_times_terms(self):
        for model in (self.model,):
            coefficients = model.get_term_coefficients()
            for cap in (True, False):
                terms = model.calculate_terms(self.X_test, cap)
                predictions = coefficients[0] + terms @ coefficients[1:]
                if cap:
                    limits = model.APLRRegressor
                    predictions = np.clip(
                        predictions,
                        limits.min_training_prediction_or_response,
                        limits.max_training_prediction_or_response,
                    )
                np.testing.assert_allclose(predictions, model.predict(self.X_test, cap))

    def test_output_is_consistent(self):
        for model in (self.model,):
            names = model.get_term_names()
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(len(names), len(model.get_term_coefficients()))
            self.assertEqual(len(names) - 1, len(model.get_term_importance()))
            self.assertEqual(len(names) - 1, len(model.get_unique_term_affiliations()))
            self.assertEqual(model.get_validation_error_steps().shape[1], 5)
            self.assertLessEqual(
                model.get_optimal_m(), len(model.get_validation_error_steps())
            )
            shape = model.get_main_effect_shape(0)
            x = np.array(list(shape))
            X = np.zeros((len(x), 5))
            X[:, 0] = x
            contributions = model.calculate_local_contribution_from_selected_terms(X, [0])
            np.testing.assert_allclose(list(shape.values()), contributions)
            shape = model.get_unique_term_affiliation_shape("X4 & X5")
            X = np.zeros((len(shape), 5))
            X[:, 3:] = shape[:, :2]
            contributions = model.calculate_local_contribution_from_selected_terms(X, [3, 4])
            np.testing.assert_allclose(shape[:, 2], contributions, atol=1e-12)

    def test_long_tails(self):
        generator = np.random.default_rng(8)
        X = np.exp(generator.normal(0, 2, (3000, 2)))
        signal = np.sin(2 * np.log1p(X[:, 0])) + 0.5 * np.log1p(X[:, 1])
        model = SplineRegressor(n_jobs=2).fit(X, signal + generator.normal(0, 0.1, 3000))
        errors = model.predict(X) - signal
        self.assertLess(np.sqrt(np.mean(errors**2)), 0.03)
        shape = model.get_main_effect_shape(0)
        self.assertGreater(len(shape), 100)
        self.assertGreaterEqual(min(shape), X[:, 0].min())
        self.assertLessEqual(max(shape), X[:, 0].max())
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.predict(2 * X, False), model.predict(2 * X, False))

    def test_sparse_combination_of_categories(self):
        # Only one observation has both categories, and it has an extreme response
        generator = np.random.default_rng(9)
        X = (generator.uniform(size=(4000, 3)) < 0.1).astype(float)
        X[X[:, 0] == 1, 1] = 0
        y = generator.poisson(np.exp(-2 + X[:, 0] + X[:, 1])).astype(float)
        X[0, :2] = 1
        y[0] = 100
        folds = -np.ones((4000, 1), dtype=int)
        folds[:3000] = 1
        model = SplineRegressor(
            loss_function="poisson", link_function="log", m=20, early_stopping_rounds=20
        ).fit(X, y, cv_observations=folds)
        self.assertLess(model.predict(X).max(), 10)

    def test_correlated_predictors(self):
        generator = np.random.default_rng(5)
        common = generator.normal(size=2000)
        X = common[:, None] + 0.5 * generator.normal(size=(2000, 2))
        y = X[:, 0] ** 2 - 2 * np.abs(X[:, 1])
        model = SplineRegressor(n_jobs=2, max_interactions=0).fit(X, y)
        self.assertLess(model.get_cv_error(), 0.02 * np.var(y))

    def test_pickle(self):
        for model in (self.model,):
            restored = pickle.loads(pickle.dumps(model))
            self.assertEqual(restored.get_params()["max_interactions"], 100000)
            for cap in (True, False):
                np.testing.assert_array_equal(
                    restored.predict(3 * self.X_test, cap), model.predict(3 * self.X_test, cap)
                )
            np.testing.assert_array_equal(
                restored.fit(self.X, self.y).predict(self.X), model.predict(self.X)
            )

    def test_threads_do_not_change_the_model(self):
        one_thread = SplineRegressor(n_jobs=1).fit(self.X, self.y)
        np.testing.assert_allclose(
            one_thread.predict(self.X_test), self.model.predict(self.X_test), rtol=1e-6
        )

    def _evaluate_formula(self, formula, x):
        """Follows the documentation of get_spline_formulas."""
        d, selected = [], np.ones((x.shape[1], len(formula)), dtype=bool)
        for values, suffix in zip(x, ("",) if len(x) == 1 else ("_1", "_2")):
            lower, upper = formula["from" + suffix].to_numpy(), formula["to" + suffix].to_numpy()
            values = np.clip(values, lower.min(), upper.max())[:, None]
            selected &= (lower <= values) & (values <= upper)
            center, scale = formula["transform_center" + suffix][0], formula["transform_scale" + suffix][0]
            d.append((values if scale == 0 else np.arcsinh((values - center) / scale)) - formula["origin" + suffix].to_numpy())
        self.assertTrue(selected.any(axis=1).all())
        rows, pieces = np.arange(x.shape[1]), selected.argmax(axis=1)
        d = [values[rows, pieces] for values in d]
        if len(x) == 1:
            output = sum(formula[f"c{i}"].to_numpy()[pieces] * d[0] ** i for i in range(4))
        else:
            output = sum(
                formula[f"c{i}{j}"].to_numpy()[pieces] * d[0] ** i * d[1] ** j for i in range(4) for j in range(4)
            )
        return np.clip(output, formula["min_value"][0], formula["max_value"][0])

    def test_spline_formulas(self):
        generator = np.random.default_rng(12)
        X = self.X.copy()
        X[:, 2] = np.exp(2.5 * X[:, 2] + generator.normal(size=len(X)))  # Is transformed because of the long tail
        X[:, 4] = X[:, 4] > 0
        y = self.y + np.log(X[:, 2]) * (1 + X[:, 1]) + X[:, 3] * X[:, 4]
        model = SplineRegressor(n_jobs=2, bins=100).fit(X, y, X_names=list("abcde"), monotonic_constraints=[0, 0, 1, 0, 0])
        X_new = 1.5 * X[generator.permuted(np.tile(np.arange(len(X)), (5, 1)), axis=1), np.arange(5)[:, None]].T
        terms = model.calculate_terms(X_new)
        names = model.get_term_names()[1:]
        formulas = model.get_spline_formulas()
        self.assertEqual(set(formulas), {name for name in names if "spline(" in name})
        kinds = {(name.startswith("tensor"), "c" in name.split("(")[1]) for name in formulas}
        self.assertEqual(len(kinds), 4)
        for name, formula in formulas.items():
            predictors = ["abcde".index(p) for p in name.split("(")[1][:-1].split(", ")]
            expected = terms[:, names.index(name)]
            np.testing.assert_allclose(
                self._evaluate_formula(formula, X_new[:, predictors].T), expected, atol=1e-9 * np.ptp(expected)
            )
        self.assertEqual(APLRRegressor(m=5, term_type="aplr").fit(X, y).get_spline_formulas(), {})

    def test_max_terms(self):
        folds = np.where(np.arange(len(self.y)) % 5, 1, -1)[:, None]
        errors = []
        for max_terms in (1, 3, 5, 0):
            model = SplineRegressor(n_jobs=2, max_terms=max_terms)
            model.fit(self.X, self.y, cv_observations=folds)
            if max_terms > 0:
                self.assertLessEqual(len(model.get_term_names()) - 1, max_terms)
                self.assertGreater(len(model.get_validation_error_steps()), max_terms)
            errors.append(self._rmse(model))
        self.assertEqual(errors[:3], sorted(errors[:3], reverse=True))
        # Four terms are needed
        self.assertLess(errors[2], 0.15)
        self.assertGreater(errors[1], 0.3)

    def test_max_interactions(self):
        for max_interactions, limit in ((1, 1), (0.4, 2), (1.0, 5)):
            model = SplineRegressor(
                n_jobs=2, max_interactions=max_interactions, validation_ratio=0.2
            ).fit(self.X, self.y)
            interactions = [
                a for a in model.get_unique_term_affiliations() if " & " in a
            ]
            self.assertLessEqual(len(interactions), limit)
            self.assertIn("X4 & X5", interactions)
        for invalid, error in ((-1.0, ValueError), (np.nan, ValueError), ("3", TypeError)):
            with self.assertRaises(error):
                SplineRegressor(max_interactions=invalid).fit(self.X, self.y)

    def test_interaction_constraints(self):
        model = SplineRegressor(n_jobs=2).fit(
            self.X, self.y, interaction_constraints=[[0, 3], [4]]
        )
        for used in model.get_base_predictors_in_each_unique_term_affiliation():
            if len(used) == 2:
                self.assertIn(set(used), ({0, 3}, {1, 2}))

    def test_loss_functions(self):
        mean = np.exp(self.signal / 2)
        generator = np.random.default_rng(6)
        counts = generator.poisson(mean).astype(float)
        positive = mean * generator.gamma(3, 1 / 3, len(mean))
        for loss_function, y in (
            ("poisson", counts),
            ("negative_binomial", counts),
            ("tweedie", positive),
            ("gamma", positive),
            ("weibull", positive),
        ):
            model = SplineRegressor(
                n_jobs=2, loss_function=loss_function, link_function="log"
            ).fit(self.X, y)
            correlation = np.corrcoef(
                np.log(model.predict(self.X_test)), self.signal_test
            )[0, 1]
            self.assertGreater(correlation, 0.95, loss_function)
        for loss_function in ("mae", "quantile", "huber", "cauchy"):
            model = SplineRegressor(n_jobs=2, loss_function=loss_function)
            self.assertLess(self._rmse(model.fit(self.X, self.y)), 0.35, loss_function)

    def test_custom_loss(self):
        model = SplineRegressor(
            loss_function="custom_function",
            calculate_custom_loss_function=lambda y, p, w, g, o: np.mean((y - p) ** 2),
            calculate_custom_negative_gradient_function=lambda y, p, g, o: y - p,
            calculate_custom_hessian_function=lambda y, p, g, o: np.ones(len(y)),
            max_interactions=1,
            m=100,
            validation_ratio=0.2,
        ).fit(self.X, self.y)
        self.assertLess(self._rmse(model), 0.3)

    def test_sample_weight(self):
        weight = np.where(self.X[:, 1] > 0, 1.0, 0.0)
        y = np.where(weight > 0, self.y, 100.0)
        model = SplineRegressor(n_jobs=2).fit(self.X, y, sample_weight=weight)
        rows = self.X_test[:, 1] > 0.05
        errors = model.predict(self.X_test[rows]) - self.signal_test[rows]
        self.assertLess(np.sqrt(np.mean(errors**2)), 0.2)

    def test_edge_cases(self):
        X = np.column_stack(
            [np.zeros(200), np.arange(200) % 2, np.arange(200) % 3, np.arange(200.0)]
        )
        X[-1, 3] = 1e9
        for y in (X[:, 1] + X[:, 2], np.ones(200)):
            predictions = SplineRegressor().fit(X, y).predict(X)
            np.testing.assert_allclose(predictions, y, atol=0.05)
        only_constant = SplineRegressor().fit(X[:, :1], X[:, 1])
        np.testing.assert_allclose(only_constant.predict(X[:, :1]), 0.5, atol=0.1)

    def test_time_limit(self):
        model = SplineRegressor(time_limit=0.0).fit(self.X, self.y)
        self.assertTrue(np.isfinite(model.predict(self.X)).all())

    def test_group_losses(self):
        group = np.digitize(self.X[:, 0], np.linspace(-1, 1, 11))
        for loss_function in ("group_mse", "group_mse_cycle"):
            model = SplineRegressor(
                n_jobs=2, loss_function=loss_function, m=1000
            ).fit(self.X, self.y, group=group)
            # These losses compare averages of groups
            predictions = model.predict(self.X)
            for g in np.unique(group):
                rows = group == g
                self.assertLess(abs(np.mean(predictions[rows] - self.y[rows])), 0.2)
            self.assertLess(self._rmse(model), 0.6 * np.std(self.signal_test) if loss_function == "group_mse_cycle" else np.inf)
        for metric in ("group_mse", "group_mse_by_prediction"):
            model = SplineRegressor(n_jobs=2, validation_tuning_metric=metric)
            self.assertLess(self._rmse(model.fit(self.X, self.y, group=group)), 0.4)

    def _smallest_changes(self, model, predictor, sign, columns=5):
        """Lowest change when increasing one predictor, for many values of the others, relative to the range of the predictions."""
        generator = np.random.default_rng(11)
        grid = np.linspace(-1.1, 1.1, 400)
        lowest = np.inf
        for _ in range(40):
            X = np.repeat(generator.uniform(-1.1, 1.1, (1, columns)), len(grid), axis=0)
            X[:, predictor] = grid
            lowest = min(lowest, np.diff(sign * model.predict(X)).min())
        return lowest

    def test_monotonic_constraints(self):
        # The effects of these predictors are not monotonic, or have the opposite direction in parts of the data
        for constraints in ([1, 0, 0, 0, 0], [0, -1, -1, 0, 0], [0, 0, 1, 1, 0], [-1, 1, 1, 1, -1]):
            model = SplineRegressor(n_jobs=2, cv_folds=2).fit(self.X, self.y, monotonic_constraints=constraints)
            for predictor, constraint in enumerate(constraints):
                if constraint != 0:
                    self.assertGreater(self._smallest_changes(model, predictor, constraint), -1e-9)
            restored = pickle.loads(pickle.dumps(model))
            np.testing.assert_array_equal(restored.predict(self.X), model.predict(self.X))
        poisson = SplineRegressor(n_jobs=2, cv_folds=2, loss_function="poisson", link_function="log")
        poisson.fit(self.X, np.exp(self.y / 2), monotonic_constraints=[1, 1, 0, 1, 1])
        for predictor in (0, 1, 3, 4):
            self.assertGreater(self._smallest_changes(poisson, predictor, 1), -1e-9)

    def test_monotonic_constraints_at_the_ends_of_the_range(self):
        # The outermost knots are inside of the range in training when there are many different predictor values
        ends = np.array([self.X.min(axis=0), self.X.max(axis=0)])
        for random_state in range(6):
            model = SplineRegressor(n_jobs=2, cv_folds=2, random_state=random_state)
            model.fit(self.X, self.y, monotonic_constraints=[0, -1, -1, 0, 0])
            for predictor in (1, 2):
                for other in (0, 3, 4):
                    for end in ends[:, other]:
                        X = np.zeros((400, 5))
                        X[:, other] = end
                        X[:, predictor] = np.linspace(-1.1, 1.1, 400)
                        self.assertLess(np.diff(model.predict(X)).max(), 1e-9)

    def test_monotonic_constraints_do_not_hurt_monotonic_effects(self):
        y = self.y - np.sin(4 * self.X[:, 0]) + 2 * np.tanh(5 * self.X[:, 0]) + 2 * self.X[:, 3] + 2 * self.X[:, 4]
        signal = self.signal_test - np.sin(4 * self.X_test[:, 0]) + 2 * np.tanh(5 * self.X_test[:, 0]) + 2 * self.X_test[:, 3] + 2 * self.X_test[:, 4]
        errors = []
        for constraints in ([], [1, 0, 1, 1, 1]):
            model = SplineRegressor(n_jobs=2).fit(self.X, y, monotonic_constraints=constraints)
            errors.append(np.sqrt(np.mean((model.predict(self.X_test) - signal) ** 2)))
        self.assertIn("X4 & X5", model.get_unique_term_affiliations())
        self.assertLess(errors[1], 1.1 * errors[0])

    def test_monotonic_constraints_can_ignore_interactions(self):
        constraints = [0, 0, 0, 1, 0]
        strict = SplineRegressor(n_jobs=2).fit(self.X, self.y, monotonic_constraints=constraints)
        model = SplineRegressor(n_jobs=2, monotonic_constraints_ignore_interactions=True)
        model.fit(self.X, self.y, monotonic_constraints=constraints)
        self.assertLess(self._rmse(model), 0.15)
        self.assertGreater(self._rmse(strict), 0.3)
        self.assertLess(self._smallest_changes(model, 3, 1), -1e-3)
        if "X4" in model.get_unique_term_affiliations():
            self.assertGreaterEqual(np.diff(list(model.get_main_effect_shape(3).values())).min(), -1e-9)

    def test_monotonic_constraint_gives_the_best_monotonic_spline(self):
        # A decreasing response gives a constant if the effect must be increasing
        x = np.linspace(0, 1, 400)[:, None]
        model = SplineRegressor(n_jobs=1).fit(x, -x[:, 0], monotonic_constraints=[1])
        np.testing.assert_allclose(model.predict(x), -0.5, atol=0.02)
        two_values = np.repeat([0.0, 1.0], 200)[:, None]
        for constraint, effect in ((1, 0.0), (-1, -1.0)):
            model = SplineRegressor().fit(two_values, -two_values[:, 0], monotonic_constraints=[constraint])
            predictions = model.predict(np.array([[0.0], [1.0]]))
            self.assertAlmostEqual(predictions[1] - predictions[0], effect, delta=0.02)

    def _get_kinds(self, model):
        names = model.get_term_names()[1:]
        return {n.split("(")[0] if "spline(" in n else "linear" for n in names}

    def test_linear_effects_first(self):
        model = SplineRegressor(n_jobs=2, num_first_steps_with_linear_effects_only=10000)
        model.fit(self.X, self.y)
        self.assertEqual(self._get_kinds(model), {"linear"})
        X = np.column_stack([np.ones(len(self.X)), self.X])
        best = X @ np.linalg.lstsq(X, self.y, rcond=None)[0]
        self.assertLess(np.sqrt(np.mean((model.predict(self.X) - best) ** 2)), 0.1)
        model = SplineRegressor(n_jobs=2, num_first_steps_with_linear_effects_only=20)
        model.fit(self.X, self.y, monotonic_constraints=[0, 0, 1, 0, 0])
        self.assertLess(self._rmse(model), 0.13)
        self.assertGreater(self._smallest_changes(model, 2, 1), 0 - 1e-9)

    def test_linear_effects_are_merged_into_splines(self):
        generator = np.random.default_rng(4)
        X = self.X[:, :4].copy()
        X[:, 1] = np.exp(2 * X[:, 1] + generator.normal(size=len(X)))  # Is transformed because of the long tail
        X[:, 3] = X[:, 3] > 0
        X[:, 0] += 100
        y = self.y + X[:, 0] + np.log(X[:, 1]) + 0.1 * X[:, 1] + X[:, 3]
        for parameters in ({"num_first_steps_with_linear_effects_only": 20}, {"penalty_for_non_linearity": 0.5}):
            model = SplineRegressor(n_jobs=2, cv_folds=2, max_interaction_level=0, **parameters)
            model.fit(X, y, X_names=list("abcd"))
            names = model.get_term_names()[1:]
            self.assertIn("spline(a)", names)
            self.assertNotIn("a", names)
            # A spline of a transformed predictor cannot be exactly linear
            self.assertTrue({"b", "spline(b)"} <= set(names))
            self.assertIn("d", names)
            # The errors in boosting steps were calculated before merging
            np.testing.assert_allclose(
                model.get_validation_error_steps().min(axis=0).mean(), model.get_cv_error(), rtol=1e-2
            )
            errors = model.predict(X) - y
            self.assertLess(np.sqrt(np.mean(errors**2)), 0.9 * np.std(y - X[:, 0]))
            contributions = np.asarray(model.calculate_local_term_contribution(X, False))
            np.testing.assert_allclose(model.predict(X, False), model.get_intercept() + contributions.sum(axis=1))
            self.assertLess(abs(contributions[:, names.index("spline(a)")].mean()), 0.05)

    def test_interactions_later(self):
        model = SplineRegressor(n_jobs=2, boosting_steps_before_interactions_are_allowed=10000)
        self.assertEqual(self._get_kinds(model.fit(self.X, self.y)), {"spline"})
        for steps in (30, 1000):  # Early stopping ends the first phase in the latter case
            model = SplineRegressor(
                n_jobs=2,
                num_first_steps_with_linear_effects_only=10,
                boosting_steps_before_interactions_are_allowed=steps,
            )
            model.fit(self.X, self.y)
            self.assertIn("X4 & X5", model.get_unique_term_affiliations())
            self.assertGreater(len(model.get_validation_error_steps()), steps)
            self.assertLess(self._rmse(model), 0.13)
            # Predictions in the boosting steps and those of the model must be consistent
            errors = model.get_validation_error_steps()
            np.testing.assert_allclose(errors.min(axis=0).mean(), model.get_cv_error(), rtol=1e-2)

    def test_penalties_and_learning_rates_for_predictors(self):
        model = SplineRegressor(n_jobs=2).fit(self.X, self.y, predictor_learning_rates=[0.5, 0.5, 0.5, 0.0, 0.5])
        self.assertFalse(any("X4" in a for a in model.get_unique_term_affiliations()))
        model.fit(self.X, self.y, predictor_penalties_for_interactions=[0.5, 0.5, 0.5, 0.5, 1.0])
        self.assertFalse(any("&" in a and "X5" in a for a in model.get_unique_term_affiliations()))
        model.fit(self.X, self.y, predictor_penalties_for_non_linearity=[0, 0, 1.0, 0, 0])
        self.assertIn("X3", model.get_term_names())
        self.assertFalse(any("X3" in name for name in model.get_term_names() if "spline(" in name))
        self.assertLess(self._rmse(model), 0.12)
        for penalty in (0.5, 1.0):
            penalized = SplineRegressor(n_jobs=2, penalty_for_non_linearity=penalty).fit(self.X, self.y)
            self.assertEqual("spline" in self._get_kinds(penalized), penalty < 1)
        same = SplineRegressor(n_jobs=2, v=0.3, penalty_for_interactions=0.2).fit(self.X, self.y)
        model.fit(self.X, self.y, predictor_learning_rates=[0.3] * 5, predictor_penalties_for_interactions=[0.2] * 5)
        # The learning rate for the intercept is the only difference
        np.testing.assert_allclose(same.predict(self.X), model.predict(self.X), atol=0.1)

    def test_unsupported_parameters(self):
        for parameters, arguments in (
            ({}, {"prioritized_predictors_indexes": [1]}),
            ({"interaction_knots": 1}, {}),
            ({"spline_degrees_of_freedom": 0.5}, {}),
            ({"interaction_degrees_of_freedom": 0.5}, {}),
            ({"interaction_degrees_of_freedom_multiplier": -1.0}, {}),
        ):
            with self.assertRaises(RuntimeError):
                SplineRegressor(**parameters).fit(self.X, self.y, **arguments)
        with self.assertRaises(RuntimeError):
            APLRRegressor(term_type="both").fit(self.X, self.y)

    def test_high_max_interaction_level_is_the_same_as_one(self):
        labels = np.where(self.y > np.median(self.y), "b", "a").tolist()
        for model_class, response, predict in (
            (SplineRegressor, self.y, "predict"),
            (SplineClassifier, labels, "predict_class_probabilities"),
        ):
            models = [
                model_class(m=100, n_jobs=2, max_interaction_level=level).fit(self.X, response) for level in (1, 3)
            ]
            predictions = [getattr(model, predict)(self.X) for model in models]
            np.testing.assert_array_equal(*predictions)
            self.assertEqual(models[1].max_interaction_level, 3)

    def test_parameters(self):
        model = APLRRegressor(term_type="spline", max_interactions=0.5, interaction_knots=8)
        copy = APLRRegressor(**model.get_params())
        for name, value in model.get_params().items():
            np.testing.assert_equal(getattr(copy, name), value)
        self.assertIs(model.set_params(max_interactions=1.5), model)
        self.assertEqual((model.max_interactions, model.interaction_knots), (1.5, 8))

    def test_defaults(self):
        for model_class in (APLRRegressor, APLRClassifier):
            model = model_class()
            self.assertEqual(model.spline_degrees_of_freedom, 0.0)
            self.assertEqual(model.interaction_degrees_of_freedom, 0.0)
            self.assertEqual(model.interaction_degrees_of_freedom_multiplier, 2.0)
            self.assertEqual(model.interaction_knots, 10)
            self.assertEqual(model.penalty_for_interactions, 0.5)

    def test_automatic_degrees_of_freedom(self):
        generator = np.random.default_rng(0)
        X = generator.normal(size=(1501, 2))
        y = X[:, 0] + generator.normal(size=1501)
        few_claims = np.where(np.arange(1501) < 750, np.exp(y), 0.0)
        weights = np.ones(1501)
        weights[:10] = 1000.0
        options = {"m": 2, "n_jobs": 2}
        for response, arguments, parameters, expected in (
            (y[:300], {}, {}, (3, 6)),  # One of them has the most common value
            (y[:301], {}, {}, (4, 8)),
            (y[:1500], {}, {}, (4, 8)),
            (y, {}, {}, (6, 12)),
            (few_claims, {}, {}, (4, 8)),  # Only observations with claims are counted
            (y, {"sample_weight": weights}, {}, (3, 6)),
            (y, {"sample_weight": np.full(1501, 0.1)}, {}, (6, 12)),
            (y, {}, {"spline_degrees_of_freedom": 2.0}, (2, 4)),
            (y, {}, {"interaction_degrees_of_freedom_multiplier": 1.5}, (6, 9)),
            (y, {}, {"spline_degrees_of_freedom": 4.0, "interaction_degrees_of_freedom_multiplier": 3.0}, (4, 12)),
            (y, {}, {"interaction_degrees_of_freedom": 5.0}, (6, 5)),
            (y, {}, {"interaction_degrees_of_freedom": 5.0, "interaction_degrees_of_freedom_multiplier": 3.0}, (6, 5)),
        ):
            model = SplineRegressor(**options, **parameters).fit(X[: len(response)], response, **arguments)
            self.assertEqual(model.get_degrees_of_freedom_used(), expected)
            self.assertEqual(pickle.loads(pickle.dumps(model)).get_degrees_of_freedom_used(), expected)
        self.assertEqual(model.get_params()["spline_degrees_of_freedom"], 0.0)
        self.assertTrue(np.isnan(SplineRegressor().get_degrees_of_freedom_used()).all())
        self.assertTrue(np.isnan(APLRRegressor(term_type="aplr", **options).fit(X, y).get_degrees_of_freedom_used()).all())

        rare = np.where(np.arange(1501) < 200, "rare", "common")
        classifier = SplineClassifier(**options).fit(X, rare)
        for category in classifier.get_categories():
            self.assertEqual(classifier.get_logit_model(category).get_degrees_of_freedom_used(), (3, 6))

    def test_automatic_degrees_of_freedom_without_unused_rows(self):
        generator = np.random.default_rng(0)
        X = generator.normal(size=(1000, 2))
        y = X[:, 0] + generator.normal(size=1000)
        labels = np.where(y > 0, "b", "a")
        labels[:200] = "c"
        folds = np.ones((1000, 2), dtype=int)
        folds[::2, 0] = -1
        folds[1::2, 1] = -1
        folds[250:] = 0  # Not used in any fold
        model = SplineRegressor(m=2, n_jobs=2).fit(X, y, cv_observations=folds)
        self.assertEqual(model.get_degrees_of_freedom_used(), (3, 6))
        classifier = SplineClassifier(m=2, n_jobs=2)
        weights = np.ones(1000)
        weights[:10] = 1000.0
        for arguments, expected in (
            ({}, (4, 8)),
            ({"cv_observations": folds}, (3, 6)),
            ({"sample_weight": weights}, (3, 6)),
        ):
            classifier.fit(X, labels, **arguments)
            for category in classifier.get_categories():
                self.assertEqual(classifier.get_logit_model(category).get_degrees_of_freedom_used(), expected)

    def test_degrees_of_freedom_in_classification(self):
        labels = np.where(self.y > np.median(self.y), "b", "a")
        options = {"m": 30, "n_jobs": 2}
        predictions = {}
        for name, parameters, expected in (
            ("default", {}, (4, 8)),
            ("multiplier", {"interaction_degrees_of_freedom_multiplier": 3.0}, (4, 12)),
            ("specified", {"interaction_degrees_of_freedom": 12.0}, (4, 12)),
            ("both", {"interaction_degrees_of_freedom": 12.0, "interaction_degrees_of_freedom_multiplier": 1.5}, (4, 12)),
            ("main effects", {"spline_degrees_of_freedom": 4.0, "interaction_degrees_of_freedom_multiplier": 1.5}, (4, 6)),
        ):
            model = SplineClassifier(**options, **parameters).fit(self.X, labels)
            for category in model.get_categories():
                self.assertEqual(model.get_logit_model(category).get_degrees_of_freedom_used(), expected, name)
            predictions[name] = model.predict_class_probabilities(self.X)
            restored = pickle.loads(pickle.dumps(model))
            self.assertEqual(restored.get_params(), {**model.get_params(), "validation_ratio": ANY, "time_limit": ANY})
            for refitted in (restored, SplineClassifier(**model.get_params())):
                refitted.fit(self.X, labels)
                np.testing.assert_array_equal(refitted.predict_class_probabilities(self.X), predictions[name])
        np.testing.assert_array_equal(predictions["multiplier"], predictions["specified"])
        np.testing.assert_array_equal(predictions["both"], predictions["specified"])
        self.assertFalse(np.array_equal(predictions["default"], predictions["specified"]))
        for invalid in (0.0, np.inf, np.nan):
            with self.assertRaises(RuntimeError):
                SplineClassifier(interaction_degrees_of_freedom_multiplier=invalid, **options).fit(self.X, labels)

    def test_models_saved_by_version_10_30_0(self):
        """That version did not save the multiplier and the degrees of freedom that were used"""
        labels = np.where(self.y > np.median(self.y), "b", "a")
        options = {"m": 50, "n_jobs": 2, "spline_degrees_of_freedom": 3.0, "interaction_degrees_of_freedom": 6.0}
        for model_class, y, predict, size in (
            (SplineRegressor, self.y, "predict", 63),
            (SplineClassifier, labels, "predict_class_probabilities", 36),
        ):
            model = model_class(penalty_for_interactions=0.5, **options).fit(self.X, y)
            expected = getattr(model, predict)(self.X)
            name = "APLRRegressor" if model_class is SplineRegressor else "APLRClassifier"
            cpp_model = getattr(model, name)
            older_cpp_model = type(cpp_model).__new__(type(cpp_model))
            older_cpp_model.__setstate__(cpp_model.__getstate__()[:size])
            state = {k: v for k, v in model.__dict__.items() if k != "interaction_degrees_of_freedom_multiplier"}
            older_model = model_class.__new__(model_class)
            older_model.__setstate__({**state, name: older_cpp_model})
            np.testing.assert_array_equal(getattr(older_model, predict)(self.X), expected)
            self.assertEqual(older_model.get_params()["interaction_degrees_of_freedom_multiplier"], 2.0)
            if model_class is SplineRegressor:
                self.assertEqual(older_model.get_degrees_of_freedom_used(), (3, 6))
            older_model.fit(self.X, y)
            np.testing.assert_array_equal(getattr(older_model, predict)(self.X), expected)

    def test_degrees_of_freedom_determine_smoothness(self):
        """Compares with only one boosting step, since the number of steps otherwise adjusts to the degrees of freedom."""
        x = np.linspace(-1, 1, 200)
        for name, y, options in (
            ("spline_degrees_of_freedom", self.y, {"max_interaction_level": 0}),
            ("interaction_degrees_of_freedom_multiplier", 5 * np.sin(4 * self.X[:, 0] * self.X[:, 1]), {}),
        ):
            arguments = {} if options else {"interactions_without_main_effects": [[0, 1]]}
            X = self.X[:, :1] if options else self.X[:, :2]
            curvature = []
            for value in (20.0, 6.0, 3.5) if options else (10.0, 3.0, 1.5):
                model = SplineRegressor(m=1, **{name: value}, **options).fit(X, y, **arguments)
                self.assertEqual(len(model.get_term_names()), 2)
                line = np.column_stack([x, np.full(200, 0.9)])[:, : X.shape[1]]
                curvature.append(np.mean(np.diff(model.predict(line, False), 2) ** 2))
            self.assertEqual(curvature, sorted(curvature, reverse=True), name)

    def test_default_tuner_tries_both_term_types(self):
        grid = APLRTuner().parameter_grid
        self.assertEqual({parameters["term_type"] for parameters in grid}, {"aplr", "spline"})

    def test_splines_are_the_default(self):
        labels = np.where(self.y > np.median(self.y), "b", "a")
        for model_class, y, predict in (
            (APLRRegressor, self.y, "predict"),
            (APLRClassifier, labels, "predict_class_probabilities"),
        ):
            model = model_class(m=20, n_jobs=2).fit(self.X, y)
            self.assertEqual(model.term_type, "spline")
            explicit = model_class(m=20, n_jobs=2, term_type="spline", penalty_for_interactions=0.5).fit(self.X, y)
            np.testing.assert_array_equal(getattr(model, predict)(self.X), getattr(explicit, predict)(self.X))
            with self.assertRaisesRegex(RuntimeError, 'Use term_type "aplr"'):
                model_class(m=20).fit(self.X, y, prioritized_predictors_indexes=[1])

    def test_models_from_versions_without_splines(self):
        labels = np.where(self.y > np.median(self.y), "b", "a")
        for model_class, y, predict in (
            (APLRRegressor, self.y, "predict"),
            (APLRClassifier, labels, "predict_class_probabilities"),
        ):
            model = model_class(m=20, n_jobs=2, term_type="aplr", penalty_for_interactions=0.5).fit(self.X, y)
            state = model.__getstate__() if hasattr(model, "__getstate__") else model.__dict__
            state = {name: value for name, value in state.items() if "degrees_of_freedom" not in name and name != "term_type"}
            older_model = model_class()
            older_model.__setstate__(state)
            self.assertEqual(older_model.term_type, "aplr")
            np.testing.assert_array_equal(getattr(model, predict)(self.X), getattr(older_model, predict)(self.X))
            older_model.fit(self.X, y)  # Still piecewise linear terms when trained again
            np.testing.assert_array_equal(getattr(model, predict)(self.X), getattr(older_model, predict)(self.X))

    def test_tuner_without_term_type(self):
        """Dictionaries without term_type use the default, where ridge_penalty has no effect"""
        parameters = {"m": [30], "min_observations_in_split": [0.3, 0.5], "ridge_penalty": [0, 0.1]}
        for term_type, sequential_tuning, number_of_models in (
            (None, False, 2),
            (None, True, 2),
            ("aplr", False, 4),
            ("aplr", True, 3),
        ):
            with self.subTest(term_type=term_type, sequential_tuning=sequential_tuning):
                grid = parameters if term_type is None else {**parameters, "term_type": [term_type]}
                tuner = APLRTuner(grid, sequential_tuning=sequential_tuning)
                tuner.fit(self.X, self.y)
                self.assertEqual(len(tuner.get_cv_results()), number_of_models)
                self.assertEqual(tuner.get_best_estimator().term_type, term_type or "spline")

    def test_default_tuner_grid_for_each_term_type(self):
        grid = APLRTuner().parameter_grid
        splines = [parameters for parameters in grid if parameters["term_type"] == "spline"]
        self.assertEqual((len(grid), len(splines)), (33, 15))
        self.assertEqual({p["spline_degrees_of_freedom"] for p in splines}, {3, 4, 6})
        self.assertEqual({p["interaction_degrees_of_freedom_multiplier"] for p in splines}, {1, 2})
        self.assertEqual({p["penalty_for_interactions"] for p in splines}, {0, 0.5, 1})
        for parameters in grid:  # Only parameters that have an effect
            self.assertEqual("ridge_penalty" in parameters, parameters["term_type"] == "aplr")
            self.assertEqual("spline_degrees_of_freedom" in parameters, parameters["term_type"] == "spline")
            APLRRegressor(**parameters)

    def test_tuner_with_several_dictionaries(self):
        parameters = [
            {"term_type": ["aplr"], "m": [30], "ridge_penalty": [0, 0.1], "max_interaction_level": [0, 1]},
            {"term_type": ["spline"], "m": [30], "spline_degrees_of_freedom": [2.0, 4.0]},
        ]
        for sequential_tuning, expected in ((False, {"aplr": 4, "spline": 2}), (True, {"aplr": 3, "spline": 2})):
            tuner = APLRTuner(parameters, sequential_tuning=sequential_tuning)
            tuner.fit(self.X, self.y)
            results = tuner.get_cv_results()
            for term_type, number_of_models in expected.items():
                self.assertEqual(sum(r["term_type"] == term_type for r in results), number_of_models)
            self.assertEqual(tuner.get_best_estimator().get_cv_error(), min(r["cv_error"] for r in results))

    def test_tuner_with_several_dictionaries_in_classification(self):
        labels = np.where(self.y > np.median(self.y), "b", "a")
        parameters = [
            {"term_type": ["aplr"], "m": [20], "min_observations_in_split": [0.3, 0.5]},
            {"term_type": ["spline"], "m": [20], "spline_degrees_of_freedom": [3.0, 6.0]},
        ]
        for sequential_tuning in (False, True):
            tuner = APLRTuner(parameters, is_regressor=False, sequential_tuning=sequential_tuning)
            tuner.fit(self.X, labels)
            results = tuner.get_cv_results()
            self.assertEqual(sorted(r["term_type"] for r in results), ["aplr", "aplr", "spline", "spline"])
            best = tuner.get_best_estimator()
            self.assertIsInstance(best, APLRClassifier)
            self.assertEqual(best.get_cv_error(), results[0]["cv_error"])
            np.testing.assert_array_equal(tuner.predict_proba(self.X), best.predict_proba(self.X))

    def test_tuner_skips_identical_models_with_piecewise_linear_terms(self):
        parameters = {
            "spline_degrees_of_freedom": [2.0, 3.0],
            "interaction_degrees_of_freedom": [0.0, 6.0],
            "interaction_degrees_of_freedom_multiplier": [1.5, 2.0],
            "interaction_knots": [5, 10],
        }
        self.assertEqual(len(APLRTuner({"term_type": ["aplr"], **parameters}).parameter_grid), 1)
        self.assertEqual(len(APLRTuner(parameters).parameter_grid), 12)
        self.assertEqual(len(APLRTuner({"term_type": ["spline"], **parameters}).parameter_grid), 12)
        self.assertEqual(len(APLRTuner({"term_type": ["aplr", "spline"], **parameters}).parameter_grid), 13)

    def test_tuner_skips_identical_spline_models(self):
        parameters = {
            "term_type": ["aplr", "spline"],
            "max_interaction_level": [0, 1, 2],
            "ridge_penalty": [0, 0.0001],
            "m": [30],
            "n_jobs": [2],
        }
        tuner = APLRTuner(parameters)
        tuner.fit(self.X, self.y)
        results = tuner.get_cv_results()
        self.assertEqual(sum(r["term_type"] == "aplr" for r in results), 6)
        splines = [(r["max_interaction_level"], r["ridge_penalty"]) for r in results if r["term_type"] == "spline"]
        self.assertEqual(sorted(splines), [(0, 0), (1, 0)])
        # The models that are not trained would have given the same errors
        errors = {
            level: {
                SplineRegressor(m=30, n_jobs=2, max_interaction_level=level, ridge_penalty=ridge_penalty)
                .fit(self.X, self.y)
                .get_cv_error()
                for ridge_penalty in (0, 0.0001)
            }
            for level in (0, 1, 2)
        }
        self.assertEqual(errors[1], errors[2])
        for r in results:
            if r["term_type"] == "spline":
                self.assertEqual(errors[r["max_interaction_level"]], {r["cv_error"]})
        # Values that are not hashable
        self.assertEqual(len(APLRTuner({"a": [[1], [2]], **parameters}).parameter_grid), 16)

        parameters["term_type"] = ["spline"]
        tuner = APLRTuner(parameters, sequential_tuning=True)
        tuner.fit(self.X, self.y)
        self.assertEqual(len(tuner.get_cv_results()), 2)

    def test_data_size_does_not_change_how_models_are_trained(self):
        # Less is stored for each observation when there are more than 1000000 values. The models are
        # the same just below and above this limit, because the additional predictors are constant.
        rng = np.random.default_rng(3)
        X = rng.normal(size=(5000, 4))
        X[:, 1] = np.exp(2 * X[:, 1])  # Long tail, so this predictor is transformed
        X[:, 2] = X[:, 2] > 0
        y = np.sin(2 * X[:, 0]) + np.log(X[:, 1]) * X[:, 2] + X[:, 3] * X[:, 0] + rng.normal(size=5000) * 0.1
        small_X, large_X = (np.hstack((X, np.zeros((5000, columns)))) for columns in (195, 197))
        self.assertLess(small_X.size, 1000000)
        self.assertGreater(large_X.size, 1000000)
        group = np.arange(5000) % 7
        for options, fit_options in (
            ({}, {}),
            ({"penalty_for_non_linearity": 0.3}, {}),
            ({"num_first_steps_with_linear_effects_only": 5}, {}),
            ({"loss_function": "group_mse_cycle", "validation_tuning_metric": "mse"}, {"group": group}),
        ):
            with self.subTest(options):
                small, large = (
                    SplineRegressor(n_jobs=2, m=30, **options).fit(data, y, **fit_options) for data in (small_X, large_X)
                )
                self.assertEqual(small.get_cv_error(), large.get_cv_error())
                np.testing.assert_allclose(small.predict(small_X), large.predict(large_X), rtol=1e-12)

    def test_no_interactions_when_penalty_is_one(self):
        for fit_options in (
            {},
            {"predictor_penalties_for_interactions": [0.0] * self.X.shape[1]},
            {"interactions_without_main_effects": [[0, 1]]},
        ):
            with self.subTest(fit_options):
                model = SplineRegressor(n_jobs=2, m=30, penalty_for_interactions=1.0)
                model.fit(self.X, self.y, **fit_options)
                self.assertFalse([t for t in model.get_unique_term_affiliations() if "&" in t])

    def test_tuner_skips_identical_spline_models_without_interactions(self):
        parameters = {
            "m": [30],
            "max_interaction_level": [0, 1],
            "penalty_for_interactions": [0.0, 1.0],
            "interaction_degrees_of_freedom": [0.0, 6.0],
            "interaction_degrees_of_freedom_multiplier": [1.0, 2.0],
            "interaction_knots": [5, 10],
        }
        grid = APLRTuner(parameters).parameter_grid
        # Without interactions, only one model is needed
        with_interactions = [p for p in grid if p["max_interaction_level"] == 1 and p["penalty_for_interactions"] == 0]
        self.assertEqual((len(grid), len(with_interactions)), (7, 6))
        errors = {
            SplineRegressor(n_jobs=2, m=30, **options).fit(self.X, self.y).get_cv_error()
            for options in (
                {"max_interaction_level": 0},
                {"penalty_for_interactions": 1.0},
                {"penalty_for_interactions": 1.0, "interaction_degrees_of_freedom": 6.0, "interaction_knots": 5},
                {"penalty_for_interactions": 1.0, "interaction_degrees_of_freedom_multiplier": 1.0},
            )
        }
        self.assertEqual(len(errors), 1)

    def test_tuner(self):
        tuner = APLRTuner({"term_type": ["aplr", "spline"], "m": [200], "n_jobs": [2]})
        tuner.fit(self.X, self.y)
        errors = {r["term_type"]: r["cv_error"] for r in tuner.get_cv_results()}
        self.assertEqual(tuner.get_best_estimator().term_type, min(errors, key=errors.get))


class TestSplineClassifier(unittest.TestCase):
    def test_classification_with_data_frame(self):
        X, signal, generator = _create_data()
        frame = pd.DataFrame(X, columns=list("abcde"))
        frame["category"] = generator.choice(["u", "v", "w"], len(frame))
        frame.loc[::7, "a"] = np.nan
        two_classes = np.where(
            generator.uniform(size=len(X)) < 1 / (1 + np.exp(-signal)), "yes", "no"
        )
        three_classes = np.digitize(signal, [-1, 1])
        for y in (two_classes, three_classes):
            model = SplineClassifier(n_jobs=2).fit(frame, y)
            probabilities = model.predict_proba(frame)
            self.assertEqual(probabilities.shape, (len(X), len(set(y))))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1)
            accuracy = np.mean(np.array(model.predict(frame)) == y.astype(str))
            self.assertGreater(accuracy, 0.7)
            self.assertFalse(np.isnan(model.get_validation_error_steps()).any())
            restored = pickle.loads(pickle.dumps(model))
            np.testing.assert_array_equal(restored.predict_proba(frame), probabilities)
            logit_model = model.get_logit_model(model.get_categories()[0])
            self.assertEqual(logit_model.term_type, "spline")
            self.assertGreater(len(logit_model.get_term_names()), 1)
            formulas = logit_model.get_spline_formulas()
            self.assertEqual(set(formulas), {name for name in logit_model.get_term_names() if "spline(" in name})
            self.assertGreater(len(formulas), 0)

    def test_options(self):
        X, signal, _ = _create_data(800)
        y = np.where(signal > 0, "yes", "no")
        model = SplineClassifier(m=100, n_jobs=2, max_interactions=0.2, spline_degrees_of_freedom=2.0)
        model.fit(X, y, monotonic_constraints=[0, 0, 1, 0, 0])
        interactions = [a for a in model.get_unique_term_affiliations() if " & " in a]
        self.assertEqual(interactions, ["X4 & X5"])
        X_new = np.tile(X[:20], (100, 1, 1))
        X_new[:, :, 2] = np.linspace(-1.2, 1.2, 100)[:, None]
        column = model.get_categories().index("yes")
        probabilities = model.predict_class_probabilities(X_new.reshape(-1, 5))[:, column].reshape(100, 20)
        self.assertGreaterEqual(np.diff(probabilities, axis=0).min(), -1e-9)
        model = APLRClassifier(**model.get_params())
        self.assertEqual((model.term_type, model.spline_degrees_of_freedom), ("spline", 2.0))


class TestSplinesDoNotAffectAPLR(unittest.TestCase):
    def test_terms_are_not_splines(self):
        X, signal, _ = _create_data(500)
        model = APLRRegressor(m=50, term_type="aplr").fit(X, signal)
        self.assertFalse(any(term.is_spline for term in model.APLRRegressor.terms))


if __name__ == "__main__":
    unittest.main()
