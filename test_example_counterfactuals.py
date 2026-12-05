"""Check that one experiment run includes both per-input methods and the shared model.

Run: .venv/bin/python -B -m unittest -v test_example_counterfactuals
"""

from contextlib import ExitStack, redirect_stdout
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import lib


ROOT = Path(__file__).resolve().parent
NN2_ROOT = Path(os.environ.get("NN2_ROOT", Path.home() / "git" / "nn2")).expanduser()
# Other tests may already have loaded counterX's shared lib namespace.
if str(NN2_ROOT / "lib") not in lib.__path__:
    lib.__path__.append(str(NN2_ROOT / "lib"))
spec = importlib.util.spec_from_file_location(
    "example_counterfactuals", ROOT / "examples" / "to_counterX" / "example_counterfactuals.py"
)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


class ExampleSettingsTests(unittest.TestCase):
    def settings(self, key=None, **cli):
        args = SimpleNamespace(verbosity=None, individual_time_limit=None,
                               global_time_limit=None, global_multiple_time_limit=None)
        vars(args).update(cli)
        return example.example_settings(args, key or {})

    def test_multiple_limit_defaults_to_ten_independently_of_global_limit(self):
        for key, cli, expected in (
            ({}, {}, 10.0),
            ({"global_time_limit": 11}, {}, 10.0),
            ({"global_time_limit": 11}, {"global_time_limit": 5}, 10.0),
            ({"global_time_limit": 11, "global_multiple_time_limit": 19}, {}, 19.0),
            ({"global_multiple_time_limit": 19}, {"global_multiple_time_limit": 7}, 7.0),
        ):
            with self.subTest(key=key, cli=cli):
                self.assertEqual(self.settings(key, **cli)["global_multiple_time_limit"], expected)

    def test_invalid_multiple_limits_fail_before_training(self):
        for value in (None, 0, -1, True, "3", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.settings({"global_multiple_time_limit": value})

    def test_key_stripping_preserves_training_parameters_and_original_file(self):
        settings = {
            "runner": "solver", "instance": "../data.csv", "verbosity": 1,
            "individual_time_limit": 2, "global_time_limit": 4,
            "global_multiple_time_limit": 7, "parameters": {"verbosity": 0},
        }
        with TemporaryDirectory() as directory:
            key = Path(directory) / "fixture.key"
            text = json.dumps(settings)
            key.write_text(text)
            with example.key_without_example_settings(key) as (stripped, extracted):
                self.assertEqual(stripped.parent, key.parent)
                self.assertEqual(extracted["global_multiple_time_limit"], 7)
                self.assertEqual(json.loads(stripped.read_text()), {
                    "runner": "solver", "instance": "../data.csv", "parameters": {"verbosity": 0},
                })
                self.assertEqual(key.read_text(), text)
            self.assertFalse(stripped.exists())
            self.assertEqual(key.read_text(), text)


class CombinedExperimentTests(unittest.TestCase):
    def run_example(self, *, status="Optimal", extra_args=(), disagree=False):
        X = np.array([[0, 0], [1, 1], [0, 2], [1, 3]], dtype=int)
        # Deliberately disagree with the network: flips concern predictions, not true labels.
        y = np.array([8, -3, 8, -3])
        classes = np.array([-3, 8])
        encoded = X.copy()
        encoded[:, 0] = 2 * encoded[:, 0] - 1
        seed = 17
        rows = example.sample_rows(y, 1, seed)
        original_codes = X[rows, 0].tolist()
        # Six weight entries (four zero), plus three biases that must not be counted.
        network = {"W": [[[1, 0], [0, 0]], [[1], [0]]],
                   "b": [[0, 0], [0]], "low_activation": -1}
        classifier = SimpleNamespace(
            network_=network, classes_=classes, binary_features_=np.array([0]),
            _prediction_input=Mock(return_value=encoded),
            predict=Mock(side_effect=lambda inputs: classes[inputs[:, 0]]),
        )
        config = {"runner": "solver", "seed": seed, "data": {"instance": "unused.csv"}}

        def train(key, *, on_parameters):
            on_parameters(config)
            return {"classifier": classifier, "config": config,
                    "statistics": SimpleNamespace(records=lambda: {})}

        single_solvers = []

        def single_explainer(solution, x, feature_domains=None):
            self.assertIs(solution, network)
            original = int(x[0] == 1)
            solver = Mock(return_value={
                "status": "Optimal", "original_prediction": original,
                "counterfactual_prediction": 1 - original, "changed_count": 1,
                "changes": [], "solver_seconds": 0.1,
            })
            single_solvers.append(solver)
            return SimpleNamespace(original_prediction=original, solve=solver)

        feasible = status in ("Optimal", "Feasible")
        outcome = {
            "status": status, "optimal": status == "Optimal",
            "original_predictions": original_codes,
            "counterfactual_predictions": [1 - value for value in original_codes] if feasible else None,
            "changed_count": 1 if feasible else None,
            "changes": [{"layer": 0, "source": 0, "destination": 0, "old": 1, "new": -1}]
                       if feasible else None,
            "network": {} if feasible else None,
            "objective_bound": 1 if feasible else None,
            "solver_seconds": 0.2, "runtime_seconds": 0.3,
            "search_status": "SearchCompleted" if status in ("Optimal", "Infeasible") else "SearchStopped",
            "stop_cause": "SearchHasNotBeenStopped" if status in ("Optimal", "Infeasible") else "SearchStoppedByLimit",
            "solver_variables": 8, "solver_constraints": 10,
            "solver_memory_bytes": 1024, "solver_version": "test", "solver_statistics": {},
        }
        codes = list(original_codes)
        if disagree:
            codes[-1] = 1 - codes[-1]
        batch = SimpleNamespace(original_predictions=codes, solve=Mock(return_value=outcome))
        output = StringIO()
        with TemporaryDirectory() as directory, ExitStack() as stack:
            key = Path(directory) / "fixture.key"
            key.write_text(json.dumps({"runner": "solver", "global_time_limit": 11}))
            stack.enter_context(patch.object(example, "run_experiment", side_effect=train))
            stack.enter_context(patch.object(example, "_print_parameters"))
            stack.enter_context(patch.object(example, "read_full_dataset", return_value=(X, y)))
            stack.enter_context(patch.object(example, "use_cpoptimizer_beside_python"))
            individual = stack.enter_context(patch.object(example, "IndividualCounterfactuals",
                                                          side_effect=single_explainer))
            single = stack.enter_context(patch.object(example, "Explainer", side_effect=single_explainer))
            multiple = stack.enter_context(patch.object(example, "GlobalCounterfactuals", return_value=batch))
            stack.enter_context(redirect_stdout(output))
            result = example.main(["--key", str(key), "--examples-per-class", "1",
                                   "--global-time-limit", "5", *extra_args])

        self.assertEqual(result, 0)
        self.assertEqual(individual.call_count, len(rows))
        self.assertEqual(single.call_count, len(rows))
        self.assertEqual(multiple.call_count, 1)
        self.assertIs(multiple.call_args.args[0], network)
        np.testing.assert_array_equal(multiple.call_args.args[1], encoded[rows])
        for solver in single_solvers[:len(rows)]:
            solver.assert_called_once_with(time_limit=3.0, seed=seed)
        for solver in single_solvers[len(rows):]:
            solver.assert_called_once_with(time_limit=5.0, seed=seed)
        records = {}
        for line in output.getvalue().splitlines():
            fields = line.split(maxsplit=2)
            if len(fields) == 3 and fields[0] in ("P", "S"):
                records[(fields[0], fields[1])] = fields[2]
        return records, rows, classes[original_codes].tolist(), batch

    def test_all_methods_share_one_run_and_multiple_results_preserve_sample_order(self):
        records, rows, predictions, batch = self.run_example()
        batch.solve.assert_called_once_with(time_limit=10.0, seed=17)
        self.assertEqual(records[("P", "global_multiple_time_limit")], "10.0")
        self.assertEqual(records[("S", "NetworkWeights")], "6")
        self.assertEqual(records[("S", "IndividualExamples")], "2")
        self.assertEqual(records[("S", "GlobalExamples")], "2")
        self.assertEqual(records[("S", "GlobalMultipleInputs")], "2")
        self.assertEqual(records[("S", "GlobalMultipleStatus")], "Optimal")
        self.assertEqual(records[("S", "GlobalMultipleChangedWeights")], "1")
        record = json.loads(records[("S", "GlobalMultipleCounterfactual")])
        self.assertEqual(record["rows"], rows)
        self.assertEqual(record["classes"], [8 if p == -3 else -3 for p in predictions])
        self.assertEqual(record["predictions"], predictions)
        self.assertEqual(record["new_predictions"], [8 if p == -3 else -3 for p in predictions])
        self.assertEqual(record["changed_weights"], 1)
        self.assertEqual(len(record["changes"]), 1)

    def test_multiple_time_limit_override_is_used_once(self):
        _, _, _, batch = self.run_example(extra_args=("--global-multiple-time-limit", "7"))
        batch.solve.assert_called_once_with(time_limit=7.0, seed=17)

    def test_joint_failure_is_reported_as_one_outcome_with_missing_solution(self):
        for status in ("Infeasible", "Unknown"):
            with self.subTest(status=status):
                records, rows, _, batch = self.run_example(status=status)
                batch.solve.assert_called_once()
                self.assertEqual(records[("S", "GlobalMultipleInputs")], str(len(rows)))
                self.assertEqual(records[("S", "GlobalMultipleStatus")], status)
                self.assertEqual(records[("S", "GlobalMultipleChangedWeights")], "NA")
                record = json.loads(records[("S", "GlobalMultipleCounterfactual")])
                self.assertEqual(record["status"], status)
                self.assertFalse(record["optimal"])
                for field in ("new_predictions", "changed_weights", "changes"):
                    self.assertIsNone(record[field])
                self.assertNotIn(("S", "GlobalMultipleExamples"), records)
                self.assertFalse(any(name.startswith("GlobalMultipleClass") for _, name in records))

    def test_batch_prediction_disagreement_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            self.run_example(disagree=True)


if __name__ == "__main__":
    unittest.main()
