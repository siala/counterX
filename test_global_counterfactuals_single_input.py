"""Small exact oracles for the weight-counterfactual CP model.

Run: .venv/bin/python -m unittest -v test_global_counterfactuals_single_input
"""

from copy import deepcopy
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lib._counterfactuals_base import read_network
from lib.global_counterfactuals_single_input import GlobalCounterfactualsSingleInput


def reference_prediction(network, x, flat_weights=None):
    """Scalar mathematical evaluation, independent of GlobalCounterfactualsSingleInput.predict()."""
    weights = iter(flat_weights) if flat_weights is not None else iter(
        value for matrix in network["W"] for row in matrix for value in row
    )
    values = list(x)
    low = network.get("low_activation", 0)
    for biases in network["b"]:
        matrix = [[next(weights) for _ in biases] for _ in values]
        scores = [bias + sum(values[k] * matrix[k][j] for k in range(len(values)))
                  for j, bias in enumerate(biases)]
        values = [1 if score >= 0 else low for score in scores]
    return network.get("classes", [0, 1])[int(values[0] == 1)]


def exhaustive_minimum(network, x, domain=(-1, 0, 1)):
    """Enumerate all weights from domain; return None if a flip is impossible."""
    original = tuple(value for matrix in network["W"] for row in matrix for value in row)
    prediction = reference_prediction(network, x, original)
    costs = [sum(a != b for a, b in zip(original, candidate))
             for candidate in product(domain, repeat=len(original))
             if reference_prediction(network, x, candidate) != prediction]
    return min(costs, default=None)


def toy_examole():
    """A +1 to -1 jump counts as one changed weight, not two."""
    network = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "toy.sol"
        path.write_text(json.dumps(network))
        result = GlobalCounterfactualsSingleInput(path, [1]).solve(time_limit=300)
    assert result["optimal"] and result["changed_count"] == 1
    assert result["network"]["W"] == [[[-1]]]
    return result


class CounterfactualTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "solution.sol"

    def explainer(self, network, x, **options):
        self.path.write_text(json.dumps(network))
        return GlobalCounterfactualsSingleInput(self.path, x, **options)

    def test_tiny_networks_match_exhaustive_minimum(self):
        cases = [
            ({"W": [[[1]]], "b": [[0]], "low_activation": -1}, [1]),
            ({"W": [[[1], [1], [1]]], "b": [[0]], "low_activation": -1}, [1, 1, 1]),
            ({"W": [[[1]], [[1]]], "b": [[-1], [0]], "low_activation": -1}, [0]),
            ({"W": [[[1, 0]], [[1], [1]]], "b": [[0, -1], [0]],
              "low_activation": -1}, [1]),
            ({"W": [[[0]]], "b": [[0]], "low_activation": -1,
              "classes": [7, 42]}, [1]),
        ]
        for network, x in cases:
            with self.subTest(network=network, x=x):
                original_bytes = json.dumps(network)
                result = self.explainer(network, x).solve(time_limit=300)
                expected = exhaustive_minimum(network, x)
                self.assertEqual(result["status"], "Optimal")
                self.assertEqual(result["changed_count"], expected)
                self.assertEqual(result["objective_bound"], expected)
                self.assertEqual(result["original_prediction"], reference_prediction(network, x))
                self.assertEqual(result["counterfactual_prediction"],
                                 reference_prediction(result["network"], x))
                self.assertNotEqual(result["original_prediction"], result["counterfactual_prediction"])
                self.assertEqual(result["network"]["b"], network["b"])
                self.assertEqual(self.path.read_text(), original_bytes)
                changed = sum(a != b for old_layer, new_layer in zip(network["W"], result["network"]["W"])
                              for old_row, new_row in zip(old_layer, new_layer)
                              for a, b in zip(old_row, new_row))
                self.assertEqual(changed, len(result["changes"]))
                self.assertEqual(changed, result["changed_count"])

    def test_score_zero_fires_and_bipolar_hidden_neuron_sends_minus_one(self):
        network = {"W": [[[1]], [[1]]], "b": [[-1], [0]], "low_activation": -1}
        explainer = self.explainer(network, [0])
        self.assertEqual(explainer.original_prediction, 0)
        result = explainer.solve(time_limit=300)
        self.assertEqual(result["changed_count"], 1)
        self.assertEqual(result["counterfactual_prediction"], 1)
        self.assertEqual(GlobalCounterfactualsSingleInput(self.path, [1]).original_prediction, 1)

    def test_exact_head_preserves_network_metadata(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1, "head": "exact"}
        original = deepcopy(network)
        explainer = GlobalCounterfactualsSingleInput(network, [1])
        result = explainer.solve(time_limit=10)
        self.assertEqual(result["status"], "Optimal")
        self.assertEqual(result["changed_count"], exhaustive_minimum(network, [1]))
        self.assertEqual(result["original_prediction"], 1)
        self.assertEqual(result["counterfactual_prediction"], 0)
        self.assertEqual(result["network"]["head"], "exact")
        self.assertEqual(reference_prediction(result["network"], [1]), 0)
        self.assertEqual(explainer.original, original)
        self.assertEqual(network, original)

    def test_minimum_two_changes(self):
        network = {"W": [[[1], [1], [1]]], "b": [[0]], "low_activation": -1}
        result = self.explainer(network, [1, 1, 1]).solve(time_limit=300)
        self.assertTrue(result["optimal"])
        self.assertEqual(result["changed_count"], 2)

    def test_fixed_bias_or_zero_input_can_make_flip_impossible(self):
        cases = [
            ({"W": [[[1]]], "b": [[0]], "low_activation": -1}, [0]),
            ({"W": [[[1]]], "b": [[1]], "low_activation": -1}, [1]),
            ({"W": [[[1]], [[1]]], "b": [[-1], [0]], "low_activation": 0}, [0]),
        ]
        for network, x in cases:
            with self.subTest(network=network, x=x):
                self.assertIsNone(exhaustive_minimum(network, x))
                result = self.explainer(network, x).solve(time_limit=300)
                self.assertEqual(result["status"], "Infeasible")
                self.assertEqual(result["search_status"], "SearchCompleted")
                self.assertGreater(result["solver_memory_bytes"], 0)
                self.assertFalse(result["optimal"])
                for field in ("changed_count", "counterfactual_prediction", "network", "changes"):
                    self.assertIsNone(result[field])

    def test_invalid_input_and_network(self):
        valid = {"W": [[[1]]], "b": [[0]], "low_activation": -1}
        for x in ([], [1, 0], [[1]], [0.5], [True]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                self.explainer(valid, x)
        variants = [
            {"W": [[[2]]]}, {"W": [[[0.5]]]}, {"W": [[[1, 0]]]}, {"b": [[0.5]]},
            {"head": "max"}, {"low_activation": 1}, {"classes": [1, 1]},
            {"input_decimals": 2}, {"n": [1, 2]}, {"d": 2}, {"L": 2},
            # Only the individual explainer handles multiclass networks.
            {"W": [[[1, 0, -1]]], "b": [[0, 0, 0]], "classes": [0, 1, 2], "head": "max"},
        ]
        for changes in variants:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.explainer(valid | changes, [1])
        explainer = self.explainer(valid, [1])
        for time_limit in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(time_limit=time_limit), self.assertRaises(ValueError):
                explainer.solve(time_limit=time_limit)
        for seed in (-1, 2**31, True, 0.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                explainer.solve(seed=seed)

    def test_weight_domain_bounds_the_search(self):
        three = {"W": [[[1], [1], [1]]], "b": [[0]], "low_activation": -1}
        cases = [
            (three, [1, 1, 1], (-1, 0, 1), 2),
            # A weight of -3 outweighs the other two inputs alone.
            (three, [1, 1, 1], range(-3, 4), 1),
            (three, [1, 1, 1], (-1, 1), 2),
            # nn2's binary_weights=1 with weight_bound=2: a domain with a gap at 0.
            ({"W": [[[2, -1]], [[1], [-2]]], "b": [[0, 1], [0]], "low_activation": -1},
             [1], (-2, -1, 1, 2), 1),
            # Original weights from nn2's weight_bound=3, beyond {-1, 0, 1}.
            ({"W": [[[3], [-2]]], "b": [[1]], "low_activation": -1}, [1, 2], range(-3, 4), 1),
        ]
        for network, x, domain, expected in cases:
            with self.subTest(network=network, domain=domain):
                self.assertEqual(exhaustive_minimum(network, x, domain), expected)
                result = self.explainer(network, x, weight_domain=domain).solve(time_limit=300)
                self.assertEqual(result["status"], "Optimal")
                self.assertEqual(result["changed_count"], expected)
                self.assertEqual(result["counterfactual_prediction"],
                                 reference_prediction(result["network"], x))
                self.assertNotEqual(result["original_prediction"], result["counterfactual_prediction"])
                for matrix in result["network"]["W"]:
                    for row in matrix:
                        for weight in row:
                            self.assertIn(weight, domain)

    def test_weight_domain_accepts_any_finite_integer_collection(self):
        network = {"W": [[[1], [-1]]], "b": [[0]], "low_activation": -1}
        for domain in ({-1, 1}, frozenset({-1, 0, 1}), [1, -1, 1], range(1, -2, -1), (-1, 1, 7)):
            with self.subTest(domain=domain):
                explainer = self.explainer(network, [1, 1], weight_domain=domain)
                self.assertEqual(explainer.weight_domain, tuple(sorted(set(domain))))
                result = explainer.solve(time_limit=300)
                self.assertEqual(result["changed_count"], exhaustive_minimum(network, [1, 1], domain))

    def test_invalid_weight_domain(self):
        network = {"W": [[[1], [-1]]], "b": [[0]], "low_activation": -1}
        for domain in (None, 3, (), [], "01", b"01", {1: 1, -1: 1}, (1, -1, 0.5),
                       (1, -1, True), (1,), (0, 1), (-1, 1, 1 << 60)):
            with self.subTest(domain=domain), self.assertRaises(ValueError):
                self.explainer(network, [1, 1], weight_domain=domain)
        # The ternary default rejects a weight_bound=2 network until its domain is given.
        with self.assertRaisesRegex(ValueError, "lacks \\[2\\]"):
            self.explainer({"W": [[[2]]], "b": [[0]]}, [1])
        self.assertEqual(self.explainer({"W": [[[2]]], "b": [[0]]}, [1],
                                        weight_domain=range(-2, 3)).original_prediction, 1)
        # A larger weight magnitude enlarges the scores CP Optimizer must represent.
        self.explainer({"W": [[[1]]], "b": [[0]]}, [1 << 30])
        with self.assertRaisesRegex(ValueError, "exact integer range"):
            self.explainer({"W": [[[1]]], "b": [[0]]}, [1 << 30], weight_domain=(1, 1 << 30))

    def test_supplied_anneal_example_has_exactly_one_edit(self):
        root = Path(__file__).resolve().parent
        solution_path = root / "examples" / "anneal" / "anneal.sol"
        dataset_path = root / "data" / "streed" / "anneal.csv"
        if not solution_path.is_file() or not dataset_path.is_file():
            self.skipTest("Local Anneal data and supplied solution are needed for this integration check")
        before = solution_path.read_bytes()
        with dataset_path.open() as source:
            x = [int(value) for value in next(source).split()][1:]
        explainer = GlobalCounterfactualsSingleInput(solution_path, x)
        original = deepcopy(explainer.original)
        self.assertEqual(explainer.original_prediction, 1)
        result = explainer.solve(time_limit=300)
        self.assertEqual(result["status"], "Optimal")
        self.assertEqual(result["changed_count"], 1)
        self.assertEqual(result["counterfactual_prediction"], 0)
        self.assertEqual(reference_prediction(result["network"], x), 0)
        self.assertEqual(result["network"]["b"], original["b"])
        self.assertEqual(explainer.original, original)
        self.assertEqual(solution_path.read_bytes(), before)

    def test_network_object_and_data_give_what_the_saved_file_gives(self):
        """A trained nn2 network or its JSON data needs no .sol file and changes nothing."""
        nn2_module = Path(os.environ.get("NN2_ROOT", Path.home() / "git" / "nn2")).expanduser() \
            / "lib" / "fixed_neural_networks.py"
        if not nn2_module.is_file():
            self.skipTest("nn2 is needed to build a trained network object")
        spec = importlib.util.spec_from_file_location("nn2_fixed_neural_networks", nn2_module)
        nn2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nn2)
        x = [1, 1]
        for options in ({"low_activation": -1}, {"low_activation": -1, "classes": [3, 7]}, {}):
            with self.subTest(options=options):
                network = nn2.FixedNeuralNetworks([[[1, -1], [1, 1]], [[1], [1]]], [[0, 0], [-1]],
                                                  **options)
                network.to_json(self.path)
                saved = json.loads(self.path.read_text())
                self.assertEqual(read_network(network), saved)
                expected = GlobalCounterfactualsSingleInput(self.path, x).solve(time_limit=300)
                for solution in (network, saved):
                    result = GlobalCounterfactualsSingleInput(solution, x).solve(time_limit=300)
                    for field in ("status", "changed_count", "changes", "counterfactual_prediction",
                                  "network"):
                        self.assertEqual(result[field], expected[field], field)
                self.assertEqual(json.loads(self.path.read_text()), saved)
        with self.assertRaises(TypeError):
            GlobalCounterfactualsSingleInput(42, [1])

    def test_toy_examole(self):
        result = toy_examole()
        self.assertEqual(result["changed_count"], 1)
        self.assertEqual(result["search_status"], "SearchCompleted")
        # One weight, its change indicator, and one activation; the objective
        # is not included in CP Optimizer's three-constraint count.
        self.assertEqual(result["solver_variables"], 3)
        self.assertEqual(result["solver_constraints"], 3)
        self.assertGreater(result["solver_memory_bytes"], 0)
        self.assertGreaterEqual(result["solver_seconds"], 0)
        self.assertGreater(result["runtime_seconds"], 0)
        self.assertIsNotNone(result["solver_version"])


if __name__ == "__main__":
    unittest.main()
