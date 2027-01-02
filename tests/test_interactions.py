import unittest

import numpy as np
import pandas as pd

from aplr import APLRClassifier, APLRRegressor

NAMES = list("abcd")


def _create_data(rows=2000, seed=0):
    generator = np.random.default_rng(seed)
    X = generator.uniform(-2, 2, (rows, 4))
    return X, generator


class TestInteractionsWithoutMainEffects(unittest.TestCase):
    configurations = (
        {"term_type": "spline"},
        {"term_type": "aplr"},
    )

    @staticmethod
    def _get_main_effects(model):
        return {
            predictors[0]
            for predictors in model.get_base_predictors_in_each_unique_term_affiliation()
            if len(predictors) == 1
        }

    def test_model_without_main_effects(self):
        X, generator = _create_data()
        X = X[:, :2]
        signal = np.exp(-((X[:, 0] - 0.5) ** 2) - (X[:, 1] + 0.5) ** 2) * 3 + 0.5 * X[:, 0]
        y = signal + generator.normal(0, 0.1, len(X))
        for parameters in self.configurations:
            model = APLRRegressor(n_jobs=2, **parameters).fit(X, y, interactions_without_main_effects=[[0, 1]])
            self.assertEqual(self._get_main_effects(model), set())
            error = np.sqrt(np.mean((model.predict(X) - signal) ** 2))
            self.assertLess(error, 0.25 * signal.std(), parameters)

    def test_other_predictors_can_have_main_effects(self):
        X, generator = _create_data()
        X = np.column_stack([X, X[:, 2] > 0.3])
        signal = np.sin(X[:, 0] + X[:, 1]) + X[:, 2] + X[:, 4] * X[:, 3]
        y = signal + generator.normal(0, 0.1, len(X))
        for parameters in self.configurations:
            model = APLRRegressor(n_jobs=2, m=500, **parameters).fit(
                X, y, interactions_without_main_effects=[[1, 0], [3, 4]], interaction_constraints=[[0, 1], [3, 4], [2]]
            )
            self.assertEqual(self._get_main_effects(model), {2})
            used = {tuple(sorted(p)) for p in model.get_base_predictors_in_each_unique_term_affiliation()}
            self.assertEqual(used, {(2,), (0, 1), (3, 4)})
            errors = model.predict(X) - signal
            self.assertLess(np.sqrt(np.mean(errors**2)), 0.35 * signal.std(), parameters)

    def test_three_predictors(self):
        X, _ = _create_data(1000)
        y = np.where((X[:, 0] > 0) & (X[:, 1] > 0) & (X[:, 2] > 0), 5.0, 0.0)
        for parameters in self.configurations:
            level = 1 if parameters["term_type"] == "spline" else 2
            model = APLRRegressor(m=200, max_interaction_level=level, **parameters).fit(
                X, y, interactions_without_main_effects=[[0, 1, 2]]
            )
            self.assertFalse(self._get_main_effects(model) & {0, 1, 2})
            self.assertEqual(model.get_term_interaction_levels().max(), level)

    def test_data_frame_and_classification(self):
        X, generator = _create_data()
        frame = pd.DataFrame(X, columns=NAMES)
        frame["category"] = generator.choice(["u", "v", "w"], len(X))
        frame.loc[::9, "a"] = np.nan
        frame["constant"] = 1.0
        y = np.where((frame["category"] == "u") == (X[:, 1] > 0), "yes", "no")
        interactions = [[1, 4], [0, 5]]
        for parameters in self.configurations:
            model = APLRClassifier(n_jobs=2, m=300, **parameters).fit(frame, y, interactions_without_main_effects=interactions)
            self.assertGreater(np.mean(np.array(model.predict(frame)) == y), 0.95)
            main_effects = {a for a in model.get_unique_term_affiliations() if " & " not in a}
            self.assertLessEqual(main_effects, {"c", "d"})

    def test_monotonic_constraints(self):
        X, generator = _create_data()
        y = X[:, 0] * (X[:, 1] > 0) + np.abs(X[:, 1]) + generator.normal(0, 0.1, len(X))
        for parameters in self.configurations:
            model = APLRRegressor(n_jobs=2, m=300, **parameters).fit(
                X, y, interactions_without_main_effects=[[0, 1]], monotonic_constraints=[1, 0, 0, 0]
            )
            self.assertIn([0, 1], [sorted(p) for p in model.get_base_predictors_in_each_unique_term_affiliation()])
            X_new = np.tile(X[:20], (100, 1, 1))
            X_new[:, :, 0] = np.linspace(-2.5, 2.5, 100)[:, None]
            predictions = np.array(model.predict(X_new.reshape(-1, 4))).reshape(100, 20)
            self.assertGreaterEqual(np.diff(predictions, axis=0).min(), -1e-9)

    def test_no_influence_when_not_used(self):
        X, _ = _create_data(500)
        y = X[:, 0] * X[:, 1] + X[:, 0] ** 2 + X[:, 1]
        for parameters in self.configurations:
            model = APLRRegressor(m=50, **parameters)
            with_argument = model.fit(X, y, interactions_without_main_effects=[[0, 1]]).predict(X)
            after = model.fit(X, y).predict(X)
            np.testing.assert_array_equal(after, APLRRegressor(m=50, **parameters).fit(X, y).predict(X))
            self.assertFalse(np.array_equal(after, with_argument))

    def test_errors(self):
        X, _ = _create_data(100)
        for preprocess in (True, False):
            for parameters, arguments in (
                ({}, {"interactions_without_main_effects": [[0]]}),
                ({}, {"interactions_without_main_effects": [[1, 1]]}),
                ({}, {"interactions_without_main_effects": [[]]}),
                ({}, {"interactions_without_main_effects": [[0, 4]]}),
                ({}, {"interactions_without_main_effects": [[0, 1]], "interaction_constraints": [[0, 2]]}),
                ({"max_interaction_level": 0}, {"interactions_without_main_effects": [[0, 1]]}),
                ({"max_interactions": 0}, {"interactions_without_main_effects": [[0, 1]]}),
            ):
                for model, y in ((APLRRegressor, X[:, 0]), (APLRClassifier, (X[:, 0] > 0).astype(str))):
                    with self.assertRaises(RuntimeError):
                        model(m=5, preprocess=preprocess, **parameters).fit(X, y, **arguments)


if __name__ == "__main__":
    unittest.main()
