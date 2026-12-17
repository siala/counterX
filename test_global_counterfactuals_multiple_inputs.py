"""Exact checks for one weight counterfactual shared by several fixed inputs.

Run: PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m unittest -v test_global_counterfactuals_multiple_inputs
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

from lib.global_counterfactuals_single_input import GlobalCounterfactualsSingleInput
from lib.global_counterfactuals_multiple_inputs import GlobalCounterfactualsMultipleInputs


def reference_predictions(network, inputs, flat_weights=None):
    """Evaluate every row independently with exact Python integer arithmetic."""
    if flat_weights is None:
        matrices = network["W"]
    else:
        values = iter(flat_weights)
        matrices = [[[next(values) for _ in row] for row in matrix]
                    for matrix in network["W"]]
    predictions = []
    for row in inputs:
        activations = tuple(row)
        for matrix, biases in zip(matrices, network["b"]):
            activations = tuple(
                1 if sum(weight * value for weight, value in zip(incoming, activations)) + bias >= 0
                else network.get("low_activation", 0)
                for incoming, bias in zip(zip(*matrix), biases)
            )
        predictions.append(network.get("classes", [0, 1])[int(activations[0] == 1)])
    return predictions


def random_network(rng, inputs, weights):
    """A small random single-output threshold network with weights from weights."""
    widths = [inputs] + [rng.randint(1, 2)] * rng.randint(0, 1) + [1]
    return {
        "W": [[[rng.choice(weights) for _ in range(width)] for _ in range(previous)]
              for previous, width in zip(widths, widths[1:])],
        "b": [[rng.randint(-2, 2) for _ in range(width)] for width in widths[1:]],
        "low_activation": rng.choice((-1, 0)),
    }


def exhaustive_minimum(network, inputs, domain=(-1, 0, 1)):
    """Enumerate shared networks, accepting only those that flip every row."""
    original = tuple(w for matrix in network["W"] for row in matrix for w in row)
    predictions = reference_predictions(network, inputs)
    return min(
        (sum(old != new for old, new in zip(original, candidate))
         for candidate in product(domain, repeat=len(original))
         if all(old != new for old, new in zip(
             predictions, reference_predictions(network, inputs, candidate)))),
        default=None,
    )


class GlobalCounterfactualTests(unittest.TestCase):
    def assert_valid_flip(self, network, inputs, result, domain=(-1, 0, 1)):
        candidate = result["network"]
        original = reference_predictions(network, inputs)
        predictions = reference_predictions(candidate, inputs)
        self.assertEqual(result["original_predictions"], original)
        self.assertEqual(result["counterfactual_predictions"], predictions)
        self.assertTrue(all(old != new for old, new in zip(original, predictions)))
        self.assertEqual({k: v for k, v in candidate.items() if k != "W"},
                         {k: v for k, v in network.items() if k != "W"})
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

    def test_paper_example_counts_one_shared_change_and_keeps_input_order(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        inputs = [[-1], [1], [-1]]
        explainer = GlobalCounterfactualsMultipleInputs(network, inputs)
        self.assertEqual(explainer.predict(), [0, 1, 0])
        result = explainer.solve(time_limit=10)
        self.assertEqual(result["status"], "Optimal")
        self.assertTrue(result["optimal"])
        self.assertEqual(result["changed_count"], 1)
        self.assertEqual(result["objective_bound"], 1)
        self.assertEqual(result["network"]["W"], [[[-1]]])
        self.assertEqual(explainer.predict(result["network"]["W"]), [1, 0, 1])
        self.assert_valid_flip(network, inputs, result)
        self.assertEqual(result["search_status"], "SearchCompleted")
        self.assertIsNotNone(result["solver_version"])
        self.assertGreater(result["solver_variables"], 0)
        self.assertGreater(result["solver_constraints"], 0)
        self.assertGreater(result["solver_memory_bytes"], 0)

    def test_tiny_networks_match_exhaustive_joint_minimum(self):
        cases = [
            ({"W": [[[0]]], "b": [[0]], "classes": [42, 7]}, [[1], [2]]),
            ({"W": [[[0]]], "b": [[-2]], "low_activation": -1}, [[-2], [2]]),
            ({"W": [[[1], [1], [1]]], "b": [[0]], "low_activation": -1},
             [[1, 1, 1], [2, 1, 1]]),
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
            with self.subTest(network=network, inputs=inputs):
                before_network, before_inputs = deepcopy(network), deepcopy(inputs)
                explainer = GlobalCounterfactualsMultipleInputs(network, inputs)
                self.assertEqual(explainer.predict(), reference_predictions(network, inputs))
                result = explainer.solve(time_limit=10)
                expected = exhaustive_minimum(network, inputs)
                if expected is None:
                    self.assertEqual(result["status"], "Infeasible")
                    self.assertFalse(result["optimal"])
                    for field in ("network", "changes", "changed_count", "counterfactual_predictions"):
                        self.assertIsNone(result[field])
                else:
                    self.assertEqual(result["status"], "Optimal")
                    self.assertEqual(result["changed_count"], expected)
                    self.assertEqual(result["objective_bound"], expected)
                    self.assert_valid_flip(network, inputs, result)
                self.assertEqual(network, before_network)
                self.assertEqual(inputs, before_inputs)
                self.assertEqual(explainer.original, before_network)

    def test_individually_feasible_flips_can_be_jointly_infeasible(self):
        network = {"W": [[[0]]], "b": [[0]], "low_activation": -1}
        inputs = [[-1], [1]]
        for row in inputs:
            self.assertEqual(exhaustive_minimum(network, [row]), 1)
        self.assertIsNone(exhaustive_minimum(network, inputs))
        result = GlobalCounterfactualsMultipleInputs(network, inputs).solve(time_limit=10)
        self.assertEqual(result["status"], "Infeasible")
        self.assertFalse(result["optimal"])
        self.assertEqual(result["original_predictions"], [1, 1])
        for field in ("counterfactual_predictions", "changed_count", "network", "changes"):
            self.assertIsNone(result[field])

    def test_binary_weights_cannot_zero_a_weight(self):
        # Only w = [0, 1] flips both rows, and nn2's binary_weights=1 excludes 0.
        network = {"W": [[[-1], [-1]]], "b": [[-1]], "low_activation": -1}
        inputs = [[-1, 0], [-1, 1]]
        self.assertEqual(exhaustive_minimum(network, inputs), 2)
        self.assertIsNone(exhaustive_minimum(network, inputs, (-1, 1)))
        result = GlobalCounterfactualsMultipleInputs(network, inputs).solve(time_limit=10)
        self.assertEqual(result["status"], "Optimal")
        self.assertEqual(result["network"]["W"], [[[0], [1]]])
        self.assert_valid_flip(network, inputs, result)
        explainer = GlobalCounterfactualsMultipleInputs(network, inputs, weight_domain=(-1, 1))
        result = explainer.solve(time_limit=10)
        self.assertEqual(result["status"], "Infeasible")
        for field in ("network", "changes", "changed_count", "counterfactual_predictions"):
            self.assertIsNone(result[field])
        with self.assertRaisesRegex(ValueError, "weight_domain"):
            GlobalCounterfactualsMultipleInputs(network, inputs, weight_domain=(0, 1))

    def test_random_networks_match_exhaustive_minimum_for_each_weight_domain(self):
        rng = Random(2031)
        for domain in ((-1, 1), (-2, -1, 1, 2), range(-2, 3)):
            for case in range(10):
                width = rng.randint(1, 2)
                network = random_network(rng, width, domain)
                inputs = [[rng.randint(-2, 2) for _ in range(width)]
                          for _ in range(rng.randint(1, 3))]
                with self.subTest(domain=domain, case=case, network=network, inputs=inputs):
                    explainer = GlobalCounterfactualsMultipleInputs(network, inputs,
                                                                    weight_domain=domain)
                    result = explainer.solve(time_limit=10)
                    expected = exhaustive_minimum(network, inputs, domain)
                    if expected is None:
                        self.assertEqual(result["status"], "Infeasible")
                    else:
                        self.assertEqual(result["status"], "Optimal")
                        self.assertEqual(result["changed_count"], expected)
                        self.assert_valid_flip(network, inputs, result, domain)

    def test_singleton_matches_single_input_explainer(self):
        network = {"W": [[[1], [1], [1]]], "b": [[0]], "low_activation": -1}
        for row in ([1, 1, 1], [0, 0, 0]):
            with self.subTest(row=row):
                single = GlobalCounterfactualsSingleInput(network, row).solve(time_limit=10)
                batch = GlobalCounterfactualsMultipleInputs(network, [row]).solve(time_limit=10)
                for field in ("status", "optimal", "changed_count", "objective_bound"):
                    self.assertEqual(batch[field], single[field])
                self.assertEqual(batch["original_predictions"], [single["original_prediction"]])
                if batch["network"] is not None:
                    self.assert_valid_flip(network, [row], batch)

    def test_path_mapping_and_network_object_preserve_data(self):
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
                    result = GlobalCounterfactualsMultipleInputs(solution, [[1], [-1]]).solve(time_limit=10)
                    self.assert_valid_flip(network, [[1], [-1]], result)
            self.assertEqual(path.read_text(), saved)
        self.assertEqual(trained.W, [[[1]]])
        self.assertEqual(network["W"], [[[1]]])

    def test_numpy_inputs_are_copied(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        inputs = np.array([[-1], [1]], dtype=np.int64)
        explainer = GlobalCounterfactualsMultipleInputs(network, inputs)
        inputs[:] = 0
        self.assertEqual(explainer.predict(), [0, 1])
        result = explainer.solve(time_limit=10)
        self.assert_valid_flip(network, [[-1], [1]], result)

    def test_rejects_empty_flat_ragged_or_noninteger_inputs(self):
        network = {"W": [[[1], [1]]], "b": [[0]]}
        cases = (None, [], [1, 2], [[], []], [[1, 2], [1]], [[1, 2], [1, 2, 3]],
                 [[1, 2], [1, 0.5]], [[1, 2], [True, 1]], [[[1], [2]]], "12")
        for inputs in cases:
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                GlobalCounterfactualsMultipleInputs(network, inputs)

    def test_every_rows_score_bounds_are_validated(self):
        network = {"W": [[[1], [1]]], "b": [[0]]}
        for row in ([1 << 60, 0], [-(1 << 60), 0], [1 << 52, 1 << 52]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                GlobalCounterfactualsMultipleInputs(network, [[0, 0], row])
        with self.assertRaises(ValueError):
            GlobalCounterfactualsMultipleInputs({"W": [[[1]], [[1]]], "b": [[0], [1 << 53]]}, [[0]])

    def test_invalid_solver_parameters(self):
        explainer = GlobalCounterfactualsMultipleInputs({"W": [[[1]]], "b": [[0]]}, [[1]])
        for time_limit in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(time_limit=time_limit), self.assertRaises(ValueError):
                explainer.solve(time_limit=time_limit)
        for seed in (-1, 2**31, True, 0.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                explainer.solve(seed=seed)

    def mock_solution(self, *, feasible=False):
        solution = MagicMock() if feasible else Mock()
        solution.is_solution.return_value = feasible
        solution.get_solve_status.return_value = "Feasible" if feasible else "Unknown"
        solution.get_search_status.return_value = "SearchStopped"
        solution.get_stop_cause.return_value = "SearchStoppedByLimit"
        solution.get_objective_bounds.return_value = (1,) if feasible else ()
        solution.get_solver_infos.return_value = {}
        solution.get_solve_time.return_value = 10.0
        solution.get_process_infos.return_value.get_solver_version.return_value = "test"
        return solution

    def test_interrupted_search_without_solution_is_not_infeasibility(self):
        explainer = GlobalCounterfactualsMultipleInputs({"W": [[[1]]], "b": [[0]]}, [[-1], [1]])
        solution = self.mock_solution()
        with patch.object(explainer.model, "solve", return_value=solution):
            result = explainer.solve(time_limit=10)
        self.assertEqual(result["status"], "Unknown")
        self.assertFalse(result["optimal"])
        self.assertIsNone(result["objective_bound"])
        self.assertEqual(result["original_predictions"], [0, 1])
        for field in ("network", "changes", "changed_count", "counterfactual_predictions"):
            self.assertIsNone(result[field])
        solution.get_objective_values.assert_not_called()

    def test_feasible_incumbent_is_returned_without_claiming_optimality(self):
        network = {"W": [[[1], [1], [1]]], "b": [[0]], "low_activation": -1}
        inputs = [[1, 1, 1], [2, 2, 2]]
        explainer = GlobalCounterfactualsMultipleInputs(network, inputs)
        solution = self.mock_solution(feasible=True)
        solution.__getitem__.return_value = -1
        solution.get_objective_values.return_value = (3,)
        with patch.object(explainer.model, "solve", return_value=solution):
            result = explainer.solve(time_limit=10)
        self.assertEqual(result["status"], "Feasible")
        self.assertFalse(result["optimal"])
        self.assertEqual(result["changed_count"], 3)
        self.assertEqual(result["objective_bound"], 1)
        self.assertEqual(exhaustive_minimum(network, inputs), 2)
        self.assert_valid_flip(network, inputs, result)

    def test_returned_weight_must_belong_to_weight_domain(self):
        explainer = GlobalCounterfactualsMultipleInputs({"W": [[[1]]], "b": [[0]]}, [[1]],
                                                        weight_domain=(-1, 1))
        solution = self.mock_solution(feasible=True)
        solution.__getitem__.return_value = 0
        solution.get_objective_values.return_value = (1,)
        with patch.object(explainer.model, "solve", return_value=solution):
            with self.assertRaisesRegex(AssertionError, "weight_domain"):
                explainer.solve(time_limit=10)

    def test_returned_network_must_flip_every_input(self):
        explainer = GlobalCounterfactualsMultipleInputs({"W": [[[1]]], "b": [[0]]}, [[1], [0]])
        solution = self.mock_solution(feasible=True)
        solution.__getitem__.return_value = -1
        solution.get_objective_values.return_value = (1,)
        with patch.object(explainer.model, "solve", return_value=solution):
            with self.assertRaises(AssertionError):
                explainer.solve(time_limit=10)


if __name__ == "__main__":
    unittest.main()
