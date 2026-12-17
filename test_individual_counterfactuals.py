"""Independent exact checks for the fixed-network input-counterfactual model.

Run: .venv/bin/python -m unittest -v test_individual_counterfactuals
"""

from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

from lib.individual_counterfactuals import IndividualCounterfactuals


def reference_prediction(network, x, *, unique=False):
    """Evaluate fixed weights directly, without the implementation's evaluator.

    Several outputs decode as in nn2: the first active class, else the first class;
    the 'max' head activates every output with the largest score. unique=True
    returns None unless exactly one output fires.
    """
    values = tuple(x)
    low = network.get("low_activation", 0)
    for layer, (matrix, biases) in enumerate(zip(network["W"], network["b"]), 1):
        scores = [sum(weight * value for weight, value in zip(incoming, values)) + bias
                  for incoming, bias in zip(zip(*matrix), biases)]
        if layer == len(network["W"]) and network.get("head") == "max":
            values = tuple(int(score == max(scores)) for score in scores)
        else:
            values = tuple(1 if score >= 0 else low for score in scores)
    if len(values) == 1:
        return network.get("classes", [0, 1])[int(values[0] == 1)]
    active = [label for label, value in zip(network["classes"], values) if value == 1]
    if unique:
        return active[0] if len(active) == 1 else None
    return (active or network["classes"])[0]


def changed_features(x, candidate, groups=()):
    """Changed columns, counting all the columns of a one-hot group as one feature."""
    group_of = {column: g for g, group in enumerate(groups) for column in group}
    return len({("group", group_of[i]) if i in group_of else ("column", i)
                for i, (old, new) in enumerate(zip(x, candidate)) if old != new})


def exhaustive_minimum(network, x, domains, groups=(), *, target_class=None):
    """Fewest changed features to single out another class, or target_class."""
    original = reference_prediction(network, x)

    def reached(candidate):
        label = reference_prediction(network, candidate, unique=True)
        return label is not None and (label != original if target_class is None
                                      else label == target_class)

    return min(
        (changed_features(x, candidate, groups)
         for candidate in product(*domains)
         if all(sum(candidate[column] for column in group) == 1 for group in groups)
         and reached(candidate)),
        default=None,
    )


def random_network(rng, inputs, *, classes, head="threshold", weights=(-1, 0, 1)):
    """A small random network with zero or one hidden layer and weights from weights."""
    widths = [inputs] + [rng.randint(1, 3)] * rng.randint(0, 1) + [1 if classes == 2 else classes]
    network = {
        "W": [[[rng.choice(weights) for _ in range(width)] for _ in range(previous)]
              for previous, width in zip(widths, widths[1:])],
        "b": [[rng.randint(-2, 2) for _ in range(width)] for width in widths[1:]],
        "low_activation": rng.choice((-1, 0)),
    }
    if classes > 2:
        network |= {"classes": rng.sample(range(10, 20), classes), "head": head}
    return network


class IndividualCounterfactualTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "solution.sol"

    def explainer(self, network, x, domains, **options):
        self.path.write_text(json.dumps(network))
        return IndividualCounterfactuals(self.path, x, domains, **options)

    def assert_valid_flip(self, network, x, domains, result, groups=(), *, target_class=None):
        candidate = result["counterfactual_input"]
        self.assertEqual(len(candidate), len(x))
        for value, domain in zip(candidate, domains):
            self.assertIn(value, domain)
        for group in groups:
            self.assertEqual(sum(candidate[column] for column in group), 1)
        self.assertEqual(result["original_input"], list(x))
        self.assertEqual(result["original_prediction"], reference_prediction(network, x))
        self.assertEqual(result["counterfactual_prediction"], reference_prediction(network, candidate))
        # No tie and no silent output layer: the prediction is singled out.
        self.assertEqual(result["counterfactual_prediction"],
                         reference_prediction(network, candidate, unique=True))
        if target_class is None:
            self.assertNotEqual(result["original_prediction"], result["counterfactual_prediction"])
        else:
            self.assertEqual(result["counterfactual_prediction"], target_class)
        changes = [dict(feature=i, old=old, new=new)
                   for i, (old, new) in enumerate(zip(x, candidate)) if old != new]
        self.assertEqual(result["changes"], changes)
        self.assertEqual(result["changed_count"], changed_features(x, candidate, groups))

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

    def assert_matches_oracle(self, network, x, domains, groups=(), *, target_class=None):
        explainer = self.explainer(network, x, domains, one_hot_groups=groups or None,
                                  target_class=target_class)
        self.assertEqual(explainer.predict(), reference_prediction(network, x))
        result = explainer.solve(time_limit=300)
        expected = exhaustive_minimum(network, x, domains, groups, target_class=target_class)
        self.assertEqual(result["target_class"], target_class)
        if expected is None:
            self.assertEqual(result["status"], "Infeasible")
            self.assertIsNone(result["counterfactual_input"])
        else:
            self.assertEqual(result["status"], "Optimal")
            self.assertEqual(result["changed_count"], expected)
            self.assert_valid_flip(network, x, domains, result, groups, target_class=target_class)
        return result

    def test_binary_targets_and_already_at_target(self):
        network = {"W": [[[1]]], "b": [[0]], "low_activation": -1, "classes": [42, -7]}
        for x in ([-1], [0]):
            for target in network["classes"]:
                with self.subTest(x=x, target=target):
                    result = self.assert_matches_oracle(network, x, [(-1, 0)], target_class=target)
                    if reference_prediction(network, x) == target:
                        self.assertEqual(result["changed_count"], 0)
                        self.assertEqual(result["counterfactual_input"], x)
                        self.assertEqual(result["changes"], [])
        # A known label can still be unreachable within the feature domains.
        result = self.assert_matches_oracle(network, [0], [{0}], target_class=42)
        self.assertEqual(result["status"], "Infeasible")

    def test_max_targets_need_a_strictly_largest_score(self):
        # Scores (x0, x1, 0): a target's score must beat every other score.
        network = {"W": [[[1, 0, 0], [0, 1, 0]]], "b": [[0, 0, 0]],
                   "classes": [7, 3, 5], "head": "max"}
        for target in network["classes"]:
            with self.subTest(target=target):
                result = self.assert_matches_oracle(network, [1, 0], [(0, 1)] * 2,
                                                    target_class=target)
                self.assertEqual(result["changed_count"], {7: 0, 3: 2, 5: None}[target])
        # (0, 0) ties all three scores: nn2 predicts 7 there, but a tie does not count.
        result = self.assert_matches_oracle(network, [-1, 0], [(-1, 0), {0}], target_class=7)
        self.assertEqual(result["status"], "Infeasible")
        result = self.assert_matches_oracle(network, [0, 0], [(-1, 0)] * 2, target_class=5)
        self.assertEqual(result["counterfactual_input"], [-1, -1])

    def test_threshold_target_rejects_no_output_fallback(self):
        # Scores (x - 1, -x - 1, -1). With x in {-1, 0}, class 4 only arises
        # through all outputs being inactive, which does not count; class 8 never fires.
        for low in (-1, 0):
            network = {"W": [[[1, -1, 0]]], "b": [[-1, -1, -1]], "low_activation": low,
                       "classes": [4, 6, 8]}
            for target in network["classes"]:
                with self.subTest(low=low, target=target):
                    result = self.assert_matches_oracle(network, [-1], [(-1, 0)],
                                                        target_class=target)
                    self.assertEqual(result["changed_count"], {4: None, 6: 0, 8: None}[target])

    def test_threshold_targets_must_fire_alone(self):
        # All three outputs fire at (0, 0), where nn2 predicts 7. Output 5's score
        # is always 0, so it always fires: only class 5 can fire alone, and only
        # once both other outputs are disabled.
        network = {"W": [[[1, 0, 0], [0, 1, 0]]], "b": [[0, 0, 0]], "classes": [7, 3, 5]}
        for target, expected in ((7, None), (3, None), (5, 2)):
            with self.subTest(target=target):
                result = self.assert_matches_oracle(network, [0, 0], [(-1, 0)] * 2,
                                                    target_class=target)
                self.assertEqual(result["changed_count"], expected)

    def test_one_hot_targets_count_original_features(self):
        x, groups = [1, 0, 0], [(0, 1, 2)]
        for head in ("exact", "threshold", "max"):
            network = {"W": [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]], "b": [[-1, -1, -1]],
                       "classes": [10, -7, 42], "head": head}
            for target in network["classes"]:
                with self.subTest(head=head, target=target):
                    result = self.assert_matches_oracle(network, x, [(0, 1)] * 3, groups,
                                                        target_class=target)
                    expected = int(target != 10)
                    self.assertEqual(result["changed_count"], expected)
                    self.assertEqual(len(result["changes"]), 2 * expected)

    def test_random_targeted_networks_match_exhaustive_oracle(self):
        rng = Random(2029)
        for head in ("threshold", "max"):
            for case in range(12):
                network = random_network(rng, 2, classes=3, head=head)
                domains = [(-1, 0, 1)] * 2
                x = [rng.choice(domain) for domain in domains]
                for target in network["classes"]:
                    with self.subTest(head=head, case=case, target=target):
                        self.assert_matches_oracle(network, x, domains, target_class=target)

    def test_invalid_target_labels_are_rejected(self):
        network = {"W": [[[1, 0, -1]]], "b": [[0, 0, 0]], "classes": [0, 1, 2]}
        for target in (True, False, 1.0, "1", -1, 3, [], {}, float("nan")):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "target_class"):
                self.explainer(network, [0], [(-1, 0, 1)], target_class=target)

    def test_returned_prediction_must_match_requested_target(self):
        network = {"W": [[[1, 0, 0], [0, 1, 0]]], "b": [[0, 0, 0]],
                   "classes": [7, 3, 5], "head": "max"}
        explainer = self.explainer(network, [0, 0], [(-1, 0)] * 2, target_class=5)
        # Another class is a flip, but is not a valid targeted explanation.
        with patch.object(explainer, "predict", return_value=3):
            with self.assertRaisesRegex(AssertionError, "requested target_class"):
                explainer.solve(time_limit=300)
        # The requested class reached only through a tie is not singled out.
        tie = lambda x, weights=None, *, unique=False: None if unique else 5
        with patch.object(explainer, "_predict", side_effect=tie):
            with self.assertRaisesRegex(AssertionError, "single out"):
                explainer.solve(time_limit=300)

    def test_random_multiclass_networks_match_exhaustive_oracle(self):
        rng = Random(2027)
        for head in ("max", "threshold"):
            for case in range(40):
                inputs = rng.randint(1, 3)
                network = random_network(rng, inputs, classes=rng.randint(3, 4), head=head)
                domains = [tuple(sorted(rng.sample(range(-2, 3), rng.randint(1, 3))))
                           for _ in range(inputs)]
                x = [rng.choice(domain) for domain in domains]
                with self.subTest(head=head, case=case):
                    self.assert_matches_oracle(network, x, domains)

    def test_weights_beyond_ternary_match_exhaustive_oracle(self):
        """nn2's weight_bound=8 trains weights in -8..8; the explainer keeps them fixed."""
        rng = Random(2035)
        for classes, head in ((2, "threshold"), (3, "threshold"), (3, "max")):
            for case in range(10):
                inputs = rng.randint(1, 3)
                network = random_network(rng, inputs, classes=classes, head=head,
                                         weights=range(-8, 9))
                domains = [tuple(sorted(rng.sample(range(-2, 3), rng.randint(1, 3))))
                           for _ in range(inputs)]
                x = [rng.choice(domain) for domain in domains]
                with self.subTest(classes=classes, head=head, case=case):
                    self.assert_matches_oracle(network, x, domains)

    def test_max_head_ties_predict_the_first_class_but_are_not_counterfactuals(self):
        # Output scores are (x0, x1, 0).
        network = {"W": [[[1, 0, 0], [0, 1, 0]]], "b": [[0, 0, 0]],
                   "classes": [7, 3, 5], "head": "max"}
        explainer = self.explainer(network, [1, 0], [(0, 1), (0, 1)])
        self.assertEqual(explainer.predict(), 7)
        self.assertEqual([explainer.predict(x) for x in ([0, 0], [1, 1], [0, 1], [-1, 0], [-1, -1])],
                         [7, 7, 3, 3, 5])
        # Each single change only ties class 7, which keeps the prediction.
        result = explainer.solve(time_limit=300)
        self.assertEqual((result["counterfactual_input"], result["changed_count"]), ([0, 1], 2))
        self.assert_valid_flip(network, [1, 0], [(0, 1), (0, 1)], result)
        # (-1, 0) ties 3 and 5, so nn2 predicts 3. (0, 0) predicts 7 only through a
        # three-way tie, and no input singles out 7 or 5, so there is no counterfactual.
        result = self.explainer(network, [-1, 0], [(-1, 0), {0}]).solve(time_limit=300)
        self.assertEqual((result["status"], result["counterfactual_input"]), ("Infeasible", None))

    def test_threshold_head_without_firing_output_predicts_the_first_class(self):
        # Output scores are (x - 1, -x - 1, -1).
        network = {"W": [[[1, -1, 0]]], "b": [[-1, -1, -1]], "low_activation": -1,
                   "classes": [4, 6, 8]}
        explainer = self.explainer(network, [0], [range(-1, 2)])
        self.assertEqual([explainer.predict([value]) for value in (-1, 0, 1)], [6, 4, 4])
        result = explainer.solve(time_limit=300)
        self.assertEqual(result["counterfactual_input"], [-1])
        self.assertEqual(result["counterfactual_prediction"], 6)

    def test_one_hot_group_moves_its_one_and_counts_once(self):
        # Groups (0, 1, 2) and (3, 4); the output fires only when columns 2 and 4 are 1.
        network = {"W": [[[0], [0], [1], [0], [1]]], "b": [[-2]], "low_activation": -1}
        x, groups = [0, 0, 1, 0, 1], [(0, 1, 2), (3, 4)]
        # Clearing column 2 alone would flip the prediction but leave group 0 without a 1.
        result = self.explainer(network, x, [(0, 1)] * 5, one_hot_groups=groups).solve(time_limit=300)
        self.assertEqual(result["changed_count"], 1)
        self.assertEqual(len(result["changes"]), 2)
        self.assert_valid_flip(network, x, [(0, 1)] * 5, result, groups)
        # With group 0 fixed by its domains, only group 1 can change: its 1 moves to column 3.
        domains = [{0}, {0}, {1}, (0, 1), (0, 1)]
        result = self.explainer(network, x, domains, one_hot_groups=groups).solve(time_limit=300)
        self.assertEqual(result["counterfactual_input"], [0, 0, 1, 1, 0])
        self.assertEqual(result["changes"], [dict(feature=3, old=0, new=1), dict(feature=4, old=1, new=0)])
        self.assertEqual(result["changed_count"], 1)

    def test_random_one_hot_groups_match_exhaustive_oracle(self):
        rng = Random(2028)
        for case in range(80):
            width = rng.randint(2, 6)
            columns = rng.sample(range(width), width)
            groups, start = [], 0
            while start < width:  # Split the shuffled columns into blocks; most become groups.
                block = sorted(columns[start:start + rng.randint(1, 3)])
                start += len(block)
                if len(block) > 1 and rng.random() < 0.8:
                    groups.append(tuple(block))
            x = [rng.randint(0, 1) for _ in range(width)]
            for group in groups:
                active = rng.choice(group)
                for column in group:
                    x[column] = int(column == active)
            # Some columns are fixed: an ungrouped column, or a grouped column that stays 0.
            domains = [(0, 1) if rng.random() < 0.8 or (x[i] == 1 and any(i in g for g in groups))
                       else (x[i],) for i in range(width)]
            network = random_network(rng, width, classes=rng.randint(2, 3),
                                     head=rng.choice(("max", "threshold")))
            with self.subTest(case=case, groups=groups):
                self.assert_matches_oracle(network, x, domains, groups)

    def test_invalid_one_hot_groups_and_multiclass_networks(self):
        network = {"W": [[[1], [0], [-1]]], "b": [[0]], "low_activation": -1}
        x, domains = [1, 0, 0], [(0, 1)] * 3
        invalid_groups = [
            [(0, 1), (1, 2)],      # a column in two groups
            [(0, 0, 1)],           # a repeated column
            [(0, 3)], [(-1, 0)],   # outside the columns
            [(0, True)], [(0, 1.0)], [()], ["01"], [0], "01", 3, {0: 1},
            [(1, 2)],              # no 1 in X
        ]
        for groups in invalid_groups:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                self.explainer(network, x, domains, one_hot_groups=groups)
        with self.assertRaises(ValueError):  # two 1s in X
            self.explainer(network, [1, 1, 0], domains, one_hot_groups=[(0, 1)])
        with self.assertRaises(ValueError):  # a domain outside {0, 1}
            self.explainer(network, x, [(0, 1), (0, 2), (0, 1)], one_hot_groups=[(0, 1)])
        self.explainer(network, x, [(0, 1), (0, 2), (0, 1)], one_hot_groups=[(0, 2)])
        multiclass = {"W": [[[1, 0, -1]]], "b": [[0, 0, 0]], "classes": [0, 1, 2]}
        for change in ({"classes": None}, {"classes": [0, 1]}, {"classes": [0, 1, 1]},
                       {"head": "softmax"}, {"W": [[[1, 0]]], "b": [[0, 0]], "classes": [0, 1]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.explainer(multiclass | change, [0], [(0, 1)])
        for head in ("threshold", "max"):
            self.explainer(multiclass | {"head": head}, [0], [(0, 1)])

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
        for change in ({"W": [[[0.5]]]}, {"W": [[[True]]]}, {"head": "max"}, {"low_activation": 1},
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
        # Large weights scale the scores as large inputs do.
        self.explainer({"W": [[[1 << 22]]], "b": [[0]]}, [0], [(0, 1 << 30)])
        with self.assertRaises(ValueError):
            self.explainer({"W": [[[1 << 23]]], "b": [[0]]}, [0], [(0, 1 << 30)])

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
