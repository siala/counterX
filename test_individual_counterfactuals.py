"""Independent exact checks for the fixed-network input-counterfactual model.

Run: .venv/bin/python -m unittest -v test_individual_counterfactuals
"""

from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

from lib.individual_counterfactuals import IndividualCounterfactuals


def reference_prediction(network, x):
    """Evaluate fixed weights directly, without the implementation's evaluator."""
    values = tuple(x)
    low = network.get("low_activation", 0)
    for matrix, biases in zip(network["W"], network["b"]):
        values = tuple(
            1 if sum(weight * value for weight, value in zip(incoming, values)) + bias >= 0
            else low
            for incoming, bias in zip(zip(*matrix), biases)
        )
    return network.get("classes", [0, 1])[int(values[0] == 1)]


def exhaustive_minimum(network, x, domains):
    original = reference_prediction(network, x)
    return min(
        (sum(old != new for old, new in zip(x, candidate))
         for candidate in product(*domains)
         if reference_prediction(network, candidate) != original),
        default=None,
    )


class IndividualCounterfactualTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "solution.sol"

    def explainer(self, network, x, domains):
        self.path.write_text(json.dumps(network))
        return IndividualCounterfactuals(self.path, x, domains)

    def assert_valid_flip(self, network, x, domains, result):
        candidate = result["counterfactual_input"]
        self.assertEqual(len(candidate), len(x))
        for value, domain in zip(candidate, domains):
            self.assertIn(value, domain)
        self.assertEqual(result["original_input"], list(x))
        self.assertEqual(result["original_prediction"], reference_prediction(network, x))
        self.assertEqual(result["counterfactual_prediction"], reference_prediction(network, candidate))
        self.assertNotEqual(result["original_prediction"], result["counterfactual_prediction"])
        changes = [dict(feature=i, old=old, new=new)
                   for i, (old, new) in enumerate(zip(x, candidate)) if old != new]
        self.assertEqual(result["changes"], changes)
        self.assertEqual(result["changed_count"], len(changes))

    def test_paper_example_requires_two_changes_and_zero_score_still_fires(self):
        network = {"W": [[[1], [1]]], "b": [[-1]], "low_activation": -1}
        explainer = self.explainer(network, [1, 1], [(0, 1), (0, 1)])
        self.assertEqual(explainer.predict(), 1)
        self.assertEqual(explainer.predict([0, 1]), 1)
        self.assertEqual(explainer.predict([1, 0]), 1)
        result = explainer.solve(time_limit=300)
        self.assertEqual(result["status"], "Optimal")
        self.assertTrue(result["optimal"])
        self.assertEqual(result["counterfactual_input"], [0, 0])
        self.assertEqual(result["changed_count"], 2)
        self.assertEqual(result["objective_bound"], 2)
        self.assert_valid_flip(network, [1, 1], [(0, 1), (0, 1)], result)
        self.assertEqual(result["search_status"], "SearchCompleted")
        self.assertIsNotNone(result["solver_version"])
        self.assertGreater(result["solver_memory_bytes"], 0)
        self.assertGreater(result["solver_variables"], 0)
        self.assertGreater(result["solver_constraints"], 0)
        self.assertGreaterEqual(result["solver_seconds"], 0)
        self.assertGreaterEqual(result["runtime_seconds"], 0)

    def test_tiny_networks_match_exhaustive_oracle_and_preserve_network(self):
        cases = [
            ({"W": [[[1]]], "b": [[0]], "low_activation": -1}, [2], [(-3, 0, 2)]),
            ({"W": [[[-1], [0]]], "b": [[0]], "low_activation": -1},
             [0, 7], [(0, 1), (7, 9)]),
            ({"W": [[[1]], [[1]]], "b": [[-1], [0]], "low_activation": -1},
             [0], [(0, 1)]),
            ({"W": [[[1]], [[1]]], "b": [[-1], [0]], "low_activation": 0},
             [0], [(0, 1)]),
            ({"W": [[[1, -1], [0, 1]], [[1], [-1]]], "b": [[0, -1], [0]],
              "low_activation": -1, "classes": [7, 42]},
             [0, 1], [(-1, 0, 1), (0, 1, 2)]),
            ({"W": [[[1, -1], [-1, 1]], [[1], [1]]], "b": [[-1, 0], [-1]],
              "low_activation": 0}, [0, 0], [(0, 1), (0, 1)]),
            ({"W": [[[1]]], "b": [[-1]], "classes": [42, 7]},
             [0], [(0, 1)]),
        ]
        for network, x, domains in cases:
            with self.subTest(network=network, x=x):
                original_x = list(x)
                original_domains = deepcopy(domains)
                explainer = self.explainer(network, x, domains)
                before = self.path.read_bytes()
                original_network = deepcopy(explainer.original)
                result = explainer.solve(time_limit=300)
                expected = exhaustive_minimum(network, x, domains)
                if expected is None:
                    self.assertEqual(result["status"], "Infeasible")
                    self.assertIsNone(result["counterfactual_input"])
                    self.assertFalse(result["optimal"])
                else:
                    self.assertEqual(result["status"], "Optimal")
                    self.assertEqual(result["changed_count"], expected)
                    self.assertEqual(result["objective_bound"], expected)
                    self.assert_valid_flip(network, x, domains, result)
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(explainer.original, original_network)
                self.assertEqual(x, original_x)
                self.assertEqual(domains, original_domains)

    def test_objective_counts_features_not_change_magnitude(self):
        network = {"W": [[[1], [1], [1]]], "b": [[-2]], "low_activation": -1}
        domains = [(0, 100), (0, 1), (0, 1)]
        result = self.explainer(network, [0, 0, 0], domains).solve(time_limit=300)
        # A magnitude objective would choose (0, 1, 1), costing two features.
        self.assertEqual(result["counterfactual_input"], [100, 0, 0])
        self.assertEqual(result["changed_count"], 1)
        self.assertTrue(result["optimal"])
        self.assert_valid_flip(network, [0, 0, 0], domains, result)

    def test_noncontiguous_sets_and_immutable_coordinates(self):
        network = {"W": [[[1], [0]]], "b": [[0]], "low_activation": -1}
        domains = [{-7, 10}, {5}]
        result = self.explainer(network, [10, 5], domains).solve(time_limit=300)
        self.assertEqual(result["counterfactual_input"], [-7, 5])
        self.assertEqual(result["changes"], [dict(feature=0, old=10, new=-7)])
        self.assert_valid_flip(network, [10, 5], domains, result)

    def test_contiguous_ranges_are_not_expanded_and_strides_preserve_holes(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        # A billion admissible integers should use one interval, not a list.
        domain = range(-1_000_000_000, 1)
        result = self.explainer(network, [0], [domain]).solve(time_limit=300)
        self.assertEqual(result["changed_count"], 1)
        self.assert_valid_flip(network, [0], [domain], result)
        for domain in (range(-5, 6, 5), range(5, -6, -5), range(1, -2, -1)):
            with self.subTest(domain=domain):
                result = self.explainer(network, [0], [domain]).solve(time_limit=300)
                self.assert_valid_flip(network, [0], [domain], result)

    def test_impossible_flip_is_reported_without_solution_values(self):
        cases = [
            ({"W": [[[0]]], "b": [[0]], "low_activation": -1}, [0], [(0, 1)]),
            ({"W": [[[1]]], "b": [[0]], "low_activation": -1}, [1], [(1,)]),
            ({"W": [[[1]]], "b": [[2]], "low_activation": -1}, [0], [(-1, 0, 1)]),
        ]
        for network, x, domains in cases:
            with self.subTest(network=network, domains=domains):
                self.assertIsNone(exhaustive_minimum(network, x, domains))
                result = self.explainer(network, x, domains).solve(time_limit=300)
                self.assertEqual(result["status"], "Infeasible")
                self.assertFalse(result["optimal"])
                for field in ("counterfactual_input", "counterfactual_prediction", "changed_count", "changes"):
                    self.assertIsNone(result[field])

    def test_invalid_inputs_domains_and_networks(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        for x in ([], [0, 1], [[0]], [0.5], [True]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                self.explainer(network, x, [(0, 1)])
        invalid_domains = [
            [], [(0, 1), (0, 1)], [()], [(1, 2)], [(0, 0.5)], [(0, True)],
            [((0, 1),)], ["01"], [None], None,
        ]
        for domains in invalid_domains:
            with self.subTest(domains=domains), self.assertRaises(ValueError):
                self.explainer(network, [0], domains)
        for change in ({"W": [[[2]]]}, {"head": "max"}, {"low_activation": 1},
                       {"classes": [0, 0]}, {"input_decimals": 2}, {"n": [1, 2]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.explainer(network | change, [0], [(0, 1)])

    def test_out_of_range_domains_and_score_overflow_are_rejected(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        for domain in ((0, 1 << 60), (-(1 << 60), 0)):
            with self.subTest(domain=domain), self.assertRaises(ValueError):
                self.explainer(network, [0], [domain])
        network = {"W": [[[1], [1]]], "b": [[0]], "low_activation": -1}
        with self.assertRaises(ValueError):
            self.explainer(network, [0, 0], [(0, 1 << 52), (0, 1 << 52)])

    def test_invalid_solver_parameters_and_prediction_input(self):
        explainer = self.explainer({"W": [[[1]]], "b": [[0]]}, [0], [(-1, 0)])
        for time_limit in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(time_limit=time_limit), self.assertRaises(ValueError):
                explainer.solve(time_limit=time_limit)
        for seed in (-1, 2**31, True, 0.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                explainer.solve(seed=seed)
        for x in ([], [0, 1], [0.5], [True]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                explainer.predict(x)

    def test_interrupted_search_without_solution_is_not_infeasibility(self):
        explainer = self.explainer({"W": [[[1]]], "b": [[0]]}, [0], [(-1, 0)])
        solution = Mock()
        solution.is_solution.return_value = False
        solution.get_solve_status.return_value = "Unknown"
        solution.get_search_status.return_value = "SearchStopped"
        solution.get_stop_cause.return_value = "SearchStoppedByLimit"
        solution.get_objective_bounds.return_value = ()
        solution.get_solver_infos.return_value = {}
        solution.get_solve_time.return_value = 300.0
        solution.get_process_infos.return_value.get_solver_version.return_value = "test"
        with patch.object(explainer.model, "solve", return_value=solution):
            result = explainer.solve(time_limit=300)
        self.assertEqual(result["status"], "Unknown")
        self.assertFalse(result["optimal"])
        self.assertIsNone(result["objective_bound"])
        for field in ("counterfactual_input", "counterfactual_prediction", "changed_count", "changes"):
            self.assertIsNone(result[field])
        solution.get_objective_values.assert_not_called()

    def test_feasible_incumbent_is_returned_without_claiming_optimality(self):
        network = {"W": [[[1], [1]]], "b": [[-1]], "low_activation": -1}
        domains = [(0, 1), (0, 1)]
        explainer = self.explainer(network, [1, 1], domains)
        solution = MagicMock()
        solution.is_solution.return_value = True
        solution.get_solve_status.return_value = "Feasible"
        solution.get_search_status.return_value = "SearchStopped"
        solution.get_stop_cause.return_value = "SearchStoppedByLimit"
        solution.get_objective_bounds.return_value = (1,)
        solution.get_objective_values.return_value = (2,)
        solution.get_solver_infos.return_value = {}
        solution.get_solve_time.return_value = 300.0
        solution.get_process_infos.return_value.get_solver_version.return_value = "test"
        solution.__getitem__.return_value = 0
        with patch.object(explainer.model, "solve", return_value=solution):
            result = explainer.solve(time_limit=300)
        self.assertEqual(result["status"], "Feasible")
        self.assertFalse(result["optimal"])
        self.assertEqual(result["objective_bound"], 1)
        self.assertEqual(result["changed_count"], 2)
        self.assert_valid_flip(network, [1, 1], domains, result)

    def test_supplied_anneal_network_returns_verified_input_and_stays_fixed(self):
        root = Path(__file__).resolve().parent
        path = root / "examples" / "anneal" / "anneal.sol"
        data = root / "data" / "streed" / "anneal.csv"
        if not path.is_file() or not data.is_file():
            self.skipTest("The supplied Anneal network and dataset are needed")
        before = path.read_bytes()
        network = json.loads(before)
        with data.open() as source:
            x = [int(value) for value in next(source).split()][1:]
        domains = [(0, 1)] * len(x)
        explainer = IndividualCounterfactuals(path, x, domains)
        result = explainer.solve(time_limit=300)
        self.assertIn(result["status"], ("Feasible", "Optimal"))
        self.assert_valid_flip(network, x, domains, result)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(explainer.original, network)


if __name__ == "__main__":
    unittest.main()
