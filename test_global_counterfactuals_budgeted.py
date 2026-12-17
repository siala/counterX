"""Check the maximum number of shared-network flips under a weight budget.

Run: PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m unittest -v test_global_counterfactuals_budgeted
"""

from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from lib.global_counterfactuals_budgeted import GlobalCounterfactualsBudgeted
from test_global_counterfactuals_multiple_inputs import random_network, reference_predictions


def exhaustive_maximum(network, inputs, k, *, exact=False, domain=(-1, 0, 1)):
    """Enumerate actual weights from domain, applying the budget before evaluating rows."""
    original = tuple(w for matrix in network["W"] for row in matrix for w in row)
    predictions = reference_predictions(network, inputs)
    maximum = 0
    for candidate in product(domain, repeat=len(original)):
        changes = sum(old != new for old, new in zip(original, candidate))
        within_budget = changes == k if exact else changes <= k
        if not within_budget:
            continue
        flips = sum(old != new for old, new in zip(
            predictions, reference_predictions(network, inputs, candidate)))
        maximum = max(maximum, flips)
    return maximum


class BudgetedGlobalCounterfactualTests(unittest.TestCase):
    def assert_valid_result(self, network, inputs, result, k, *, exact=False,
                            domain=(-1, 0, 1)):
        candidate = result["network"]
        original = reference_predictions(network, inputs)
        predictions = reference_predictions(candidate, inputs)
        indices = [i for i, (old, new) in enumerate(zip(original, predictions)) if old != new]
        self.assertEqual(result["original_predictions"], original)
        self.assertEqual(result["counterfactual_predictions"], predictions)
        self.assertEqual(result["flipped_indices"], indices)
        self.assertEqual(result["flipped_count"], len(indices))
        self.assertEqual(result["weight_budget"], k)
        self.assertIs(result["exact_budget"], exact)
        self.assertEqual({key: value for key, value in candidate.items() if key != "W"},
                         {key: value for key, value in network.items() if key != "W"})
        changes = []
        for layer, matrix in enumerate(candidate["W"]):
            for source, row in enumerate(matrix):
                for destination, weight in enumerate(row):
                    self.assertIn(weight, domain)
                    old = network["W"][layer][source][destination]
                    if old != weight:
                        changes.append(dict(layer=layer, source=source, destination=destination,
                                            old=old, new=weight))
        self.assertEqual(result["changes"], changes)
        self.assertEqual(result["changed_count"], len(changes))
        if exact:
            self.assertEqual(len(changes), k)
        else:
            self.assertLessEqual(len(changes), k)

    def test_paper_example_has_one_then_three_flips(self):
        network = {"W": [[[1], [1]]], "b": [[0]], "low_activation": -1}
        inputs = [[1, 0], [0, 1], [1, 1]]
        for k, expected in ((1, 1), (2, 3)):
            with self.subTest(k=k):
                explainer = GlobalCounterfactualsBudgeted(network, inputs, k)
                result = explainer.solve(time_limit=10)
                self.assertEqual(result["status"], "Optimal")
                self.assertTrue(result["optimal"])
                self.assertEqual(result["flipped_count"], expected)
                self.assertEqual(result["objective_bound"], expected)
                self.assertEqual(explainer.predict(result["network"]["W"]),
                                 result["counterfactual_predictions"])
                self.assert_valid_result(network, inputs, result, k)

    def test_zero_budget_returns_original_network_and_no_flips(self):
        network = {"W": [[[1]], [[-1]]], "b": [[0], [-1]], "low_activation": -1}
        inputs = [[-1], [0], [1]]
        for exact in (False, True):
            with self.subTest(exact=exact):
                result = GlobalCounterfactualsBudgeted(network, inputs, 0, exact=exact).solve(10)
                self.assertEqual(result["status"], "Optimal")
                self.assertEqual(result["network"], network)
                self.assertEqual(result["changed_count"], 0)
                self.assertEqual(result["flipped_count"], 0)
                self.assertEqual(result["flipped_indices"], [])
                self.assert_valid_result(network, inputs, result, 0, exact=exact)

    def test_counts_duplicate_rows_separately_and_can_leave_unflippable_rows(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        inputs = [[-1], [0], [1], [-1]]
        result = GlobalCounterfactualsBudgeted(network, inputs, 1).solve(10)
        self.assertEqual(result["status"], "Optimal")
        self.assertEqual(result["changed_count"], 1)
        self.assertEqual(result["flipped_count"], 3)
        self.assertEqual(result["flipped_indices"], [0, 2, 3])
        self.assert_valid_result(network, inputs, result, 1)

    def test_zero_flips_is_a_feasible_optimum_even_with_exact_changes(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        for exact in (False, True):
            with self.subTest(exact=exact):
                result = GlobalCounterfactualsBudgeted(network, [[0]], 1, exact=exact).solve(10)
                self.assertEqual(result["status"], "Optimal")
                self.assertEqual(result["flipped_count"], 0)
                self.assertEqual(result["objective_bound"], 0)
                self.assert_valid_result(network, [[0]], result, 1, exact=exact)

    def test_exact_budget_can_have_fewer_flips_than_at_most_budget(self):
        network = {"W": [[[1], [0]]], "b": [[0]], "low_activation": -1}
        inputs = [[1, 2], [1, -2], [-1, 2], [-1, -2]]
        for exact, expected in ((False, 4), (True, 2)):
            with self.subTest(exact=exact):
                result = GlobalCounterfactualsBudgeted(network, inputs, 2, exact=exact).solve(10)
                self.assertEqual(result["status"], "Optimal")
                self.assertEqual(result["flipped_count"], expected)
                self.assertEqual(result["objective_bound"], expected)
                self.assert_valid_result(network, inputs, result, 2, exact=exact)

    def test_tiny_networks_match_exhaustive_maximum(self):
        cases = [
            ({"W": [[[0]]], "b": [[0]], "classes": [42, 7]}, [[1], [2], [-1]]),
            ({"W": [[[0]]], "b": [[-2]], "low_activation": -1}, [[-2], [2], [0]]),
            ({"W": [[[1]], [[1]]], "b": [[-1], [0]], "low_activation": -1},
             [[0], [1], [2]]),
            ({"W": [[[1]], [[1]]], "b": [[-1], [0]], "low_activation": 0},
             [[0], [1]]),
            ({"W": [[[1, -1], [0, 1]], [[1], [-1]]], "b": [[0, -1], [0]],
              "low_activation": -1, "classes": [-3, 8]}, [[0, 1], [1, 0], [-1, 2]]),
            ({"W": [[[1, -1], [-1, 1]], [[1], [1]]], "b": [[-1, 0], [-1]],
              "low_activation": 0}, [[0, 0], [1, 0], [0, 1]]),
        ]
        for network, inputs in cases:
            total_weights = sum(len(row) for matrix in network["W"] for row in matrix)
            for k, exact in product(sorted({0, 1, total_weights}), (False, True)):
                with self.subTest(network=network, k=k, exact=exact):
                    before_network, before_inputs = deepcopy(network), deepcopy(inputs)
                    explainer = GlobalCounterfactualsBudgeted(network, inputs, k, exact=exact)
                    self.assertEqual(explainer.predict(), reference_predictions(network, inputs))
                    result = explainer.solve(time_limit=10)
                    expected = exhaustive_maximum(network, inputs, k, exact=exact)
                    self.assertEqual(result["status"], "Optimal")
                    self.assertEqual(result["flipped_count"], expected)
                    self.assertEqual(result["objective_bound"], expected)
                    self.assert_valid_result(network, inputs, result, k, exact=exact)
                    self.assertEqual(network, before_network)
                    self.assertEqual(inputs, before_inputs)
                    self.assertEqual(explainer.original, before_network)

    def test_weight_domain_limits_flips(self):
        # Only w = [0, 1] flips both rows; without 0 one flip is the most.
        network = {"W": [[[-1], [-1]]], "b": [[-1]], "low_activation": -1}
        inputs = [[-1, 0], [-1, 1]]
        for domain, expected in (((-1, 0, 1), 2), ((-1, 1), 1), (range(-2, 3), 2)):
            with self.subTest(domain=domain):
                self.assertEqual(exhaustive_maximum(network, inputs, 2, domain=domain), expected)
                result = GlobalCounterfactualsBudgeted(network, inputs, 2,
                                                       weight_domain=domain).solve(10)
                self.assertEqual(result["status"], "Optimal")
                self.assertEqual(result["flipped_count"], expected)
                self.assert_valid_result(network, inputs, result, 2, domain=domain)
        with self.assertRaisesRegex(ValueError, "weight_domain"):
            GlobalCounterfactualsBudgeted(network, inputs, 2, weight_domain=(0, 1))

    def test_random_networks_match_exhaustive_maximum_for_each_weight_domain(self):
        rng = Random(2033)
        for domain in ((-1, 1), (-2, -1, 1, 2), range(-2, 3)):
            for case in range(6):
                width = rng.randint(1, 2)
                network = random_network(rng, width, domain)
                inputs = [[rng.randint(-2, 2) for _ in range(width)]
                          for _ in range(rng.randint(1, 3))]
                for k, exact in product((0, 1, 2), (False, True)):
                    total_weights = sum(len(row) for matrix in network["W"] for row in matrix)
                    if k > total_weights:
                        continue
                    with self.subTest(domain=domain, case=case, k=k, exact=exact):
                        result = GlobalCounterfactualsBudgeted(
                            network, inputs, k, exact=exact, weight_domain=domain).solve(10)
                        expected = exhaustive_maximum(network, inputs, k, exact=exact,
                                                      domain=domain)
                        self.assertEqual(result["status"], "Optimal")
                        self.assertEqual(result["flipped_count"], expected)
                        self.assert_valid_result(network, inputs, result, k, exact=exact,
                                                 domain=domain)

    def test_solution_paths_mappings_and_network_objects(self):
        network = {"L": 0, "d": 1, "n": [1, 1], "W": [[[1]]], "b": [[0]],
                   "classes": [7, 42], "low_activation": -1}
        trained = SimpleNamespace(L=0, d=1, n=[1, 1], N=[[0], [0]], W=[[[1]]],
                                  b=[[], [0]], classes=[7, 42], low_activation=-1,
                                  input_decimals=None, head="threshold")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "network.sol"
            saved = json.dumps(network)
            path.write_text(saved)
            for solution in (path, network, trained):
                with self.subTest(solution=type(solution)):
                    result = GlobalCounterfactualsBudgeted(solution, [[1], [-1]], 1).solve(10)
                    self.assertEqual(result["flipped_count"], 2)
                    self.assert_valid_result(network, [[1], [-1]], result, 1)
            self.assertEqual(path.read_text(), saved)
        self.assertEqual(trained.W, [[[1]]])

    def test_numpy_rows_and_budget_are_copied(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        inputs = np.array([[-1], [0], [1]], dtype=np.int64)
        explainer = GlobalCounterfactualsBudgeted(network, inputs, np.int64(1))
        inputs[:] = 0
        self.assertEqual(explainer.predict(), [0, 1, 1])
        result = explainer.solve(time_limit=10)
        self.assertEqual(result["flipped_indices"], [0, 2])
        self.assert_valid_result(network, [[-1], [0], [1]], result, 1)

    def test_invalid_budget_and_exact_mode(self):
        network = {"W": [[[1]]], "b": [[0]]}
        for k in (-1, 2, True, False, 0.5, 1.0, "1", None, float("nan"), float("inf")):
            with self.subTest(k=k), self.assertRaises(ValueError):
                GlobalCounterfactualsBudgeted(network, [[1]], k)
        for exact in (0, 1, "yes", None):
            with self.subTest(exact=exact), self.assertRaises(ValueError):
                GlobalCounterfactualsBudgeted(network, [[1]], 1, exact=exact)

    def test_invalid_batch_and_score_bounds(self):
        network = {"W": [[[1], [1]]], "b": [[0]]}
        cases = (None, [], [1, 2], [[1, 2], [1]], [[1, 2], [1, 0.5]],
                 [[1, 2], [True, 1]], "12", [[0, 0], [1 << 60, 0]])
        for inputs in cases:
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                GlobalCounterfactualsBudgeted(network, inputs, 1)

    def mock_solution(self, *, feasible=False, objective=0, bound=None):
        solution = MagicMock() if feasible else Mock()
        solution.is_solution.return_value = feasible
        solution.get_solve_status.return_value = "Feasible" if feasible else "Unknown"
        solution.get_search_status.return_value = "SearchStopped"
        solution.get_stop_cause.return_value = "SearchStoppedByLimit"
        solution.get_objective_bounds.return_value = () if bound is None else (bound,)
        solution.get_objective_values.return_value = (objective,)
        solution.get_solver_infos.return_value = {}
        solution.get_solve_time.return_value = 10.0
        solution.get_process_infos.return_value.get_solver_version.return_value = "test"
        return solution

    def test_interrupted_search_without_solution_is_not_infeasibility(self):
        explainer = GlobalCounterfactualsBudgeted({"W": [[[1]]], "b": [[0]]}, [[-1], [1]], 1)
        solution = self.mock_solution(bound=2)
        with patch.object(explainer.model, "solve", return_value=solution):
            result = explainer.solve(time_limit=10)
        self.assertEqual(result["status"], "Unknown")
        self.assertFalse(result["optimal"])
        self.assertEqual(result["objective_bound"], 2)
        self.assertEqual(result["original_predictions"], [0, 1])
        for field in ("network", "changes", "changed_count", "counterfactual_predictions",
                      "flipped_count", "flipped_indices"):
            self.assertIsNone(result[field])
        solution.get_objective_values.assert_not_called()

    def test_feasible_incumbent_reports_flip_objective_and_upper_bound(self):
        network = {"W": [[[1], [1]]], "b": [[0]], "low_activation": -1}
        inputs = [[1, 0], [0, 1], [1, 1]]
        explainer = GlobalCounterfactualsBudgeted(network, inputs, 2)
        solution = self.mock_solution(feasible=True, objective=1, bound=3)
        solution.__getitem__.side_effect = lambda variable: -1 if variable.get_name() == "w_0_0_0" else 1
        with patch.object(explainer.model, "solve", return_value=solution):
            result = explainer.solve(time_limit=10)
        self.assertEqual(result["status"], "Feasible")
        self.assertFalse(result["optimal"])
        self.assertEqual(result["changed_count"], 1)
        self.assertEqual(result["flipped_count"], 1)
        self.assertEqual(result["objective_bound"], 3)
        self.assert_valid_result(network, inputs, result, 2)

    def test_rejects_candidate_outside_weight_budget(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        for k, exact, returned_weight, claimed_flips in ((0, False, -1, 1), (1, True, 1, 0)):
            with self.subTest(k=k, exact=exact):
                explainer = GlobalCounterfactualsBudgeted(network, [[1]], k, exact=exact)
                solution = self.mock_solution(feasible=True, objective=claimed_flips)
                solution.__getitem__.return_value = returned_weight
                with patch.object(explainer.model, "solve", return_value=solution):
                    with self.assertRaises(AssertionError):
                        explainer.solve(time_limit=10)

    def test_rejects_wrong_solver_flip_objective(self):
        explainer = GlobalCounterfactualsBudgeted(
            {"W": [[[1]]], "b": [[0]], "low_activation": -1}, [[1], [-1]], 1)
        solution = self.mock_solution(feasible=True, objective=1)
        solution.__getitem__.return_value = -1
        with patch.object(explainer.model, "solve", return_value=solution):
            with self.assertRaises(AssertionError):
                explainer.solve(time_limit=10)


if __name__ == "__main__":
    unittest.main()
