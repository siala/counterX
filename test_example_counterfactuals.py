"""Check that one experiment run includes both per-input and both shared models.

Run: .venv/bin/python -B -m unittest -v test_example_counterfactuals
"""

from contextlib import ExitStack, redirect_stdout
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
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
                               global_time_limit=None, global_multiple_time_limit=None,
                               global_budgeted_k=None, global_budgeted_exact=None,
                               global_budgeted_time_limit=None)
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

    def test_budgeted_settings_use_cli_then_key_then_independent_defaults(self):
        defaults = self.settings({"global_multiple_time_limit": 99, "global_time_limit": 77})
        self.assertEqual(defaults["global_budgeted_k"], 3)
        self.assertIs(defaults["global_budgeted_exact"], False)
        self.assertEqual(defaults["global_budgeted_time_limit"], 10.0)
        keyed = self.settings({"global_budgeted_k": 2, "global_budgeted_exact": True,
                               "global_budgeted_time_limit": 7})
        self.assertEqual(keyed["global_budgeted_k"], 2)
        self.assertIs(keyed["global_budgeted_exact"], True)
        self.assertEqual(keyed["global_budgeted_time_limit"], 7.0)
        overridden = self.settings(
            {"global_budgeted_k": 2, "global_budgeted_exact": True, "global_budgeted_time_limit": 7},
            global_budgeted_k=0, global_budgeted_exact=False, global_budgeted_time_limit=4)
        self.assertEqual(overridden["global_budgeted_k"], 0)
        self.assertIs(overridden["global_budgeted_exact"], False)
        self.assertEqual(overridden["global_budgeted_time_limit"], 4.0)

    def test_invalid_budgeted_settings_fail_before_training(self):
        invalid = {
            "global_budgeted_k": (None, -1, True, False, 1.0, "3", float("nan"), float("inf")),
            "global_budgeted_exact": (None, 0, 1, "true"),
            "global_budgeted_time_limit": (None, 0, -1, True, "3", float("nan"), float("inf")),
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(SystemExit):
                    self.settings({field: value})

    def test_key_stripping_preserves_training_parameters_and_original_file(self):
        settings = {
            "runner": "solver", "instance": "../data.csv", "verbosity": 1,
            "individual_time_limit": 2, "global_time_limit": 4,
            "global_multiple_time_limit": 7, "global_budgeted_k": 2,
            "global_budgeted_exact": True, "global_budgeted_time_limit": 9,
            "parameters": {"verbosity": 0},
        }
        with TemporaryDirectory() as directory:
            key = Path(directory) / "fixture.key"
            text = json.dumps(settings)
            key.write_text(text)
            with example.key_without_example_settings(key) as (stripped, extracted):
                self.assertEqual(stripped.parent, key.parent)
                self.assertEqual(extracted["global_multiple_time_limit"], 7)
                self.assertEqual(extracted["global_budgeted_k"], 2)
                self.assertIs(extracted["global_budgeted_exact"], True)
                self.assertEqual(extracted["global_budgeted_time_limit"], 9)
                self.assertEqual(json.loads(stripped.read_text()), {
                    "runner": "solver", "instance": "../data.csv", "parameters": {"verbosity": 0},
                })
                self.assertEqual(key.read_text(), text)
            self.assertFalse(stripped.exists())
            self.assertEqual(key.read_text(), text)


class CombinedExperimentTests(unittest.TestCase):
    def run_example(self, *, status="Optimal", extra_args=(), disagree=False,
                    budgeted_status="Optimal", flipped_indices=(1,), budgeted_disagree=False,
                    key_settings=None, expect_budget_error=False):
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
        budgeted_codes = list(original_codes)
        if budgeted_disagree:
            budgeted_codes[-1] = 1 - budgeted_codes[-1]
        budgeted = SimpleNamespace(original_predictions=budgeted_codes, solve=Mock())

        def budgeted_explainer(solution, inputs, *, k, exact):
            feasible = budgeted_status in ("Optimal", "Feasible")
            indices = list(flipped_indices) if feasible else None
            predictions = [1 - old if i in flipped_indices else old
                           for i, old in enumerate(original_codes)] if feasible else None
            budgeted.solve.return_value = {
                **outcome, "status": budgeted_status, "optimal": budgeted_status == "Optimal",
                "counterfactual_predictions": predictions, "weight_budget": k,
                "exact_budget": exact, "flipped_count": len(indices) if feasible else None,
                "flipped_indices": indices,
                "objective_bound": len(indices) if budgeted_status == "Optimal" else len(rows),
                "changed_count": (k if exact else int(bool(indices))) if feasible else None,
                "changes": [] if feasible else None, "network": {} if feasible else None,
                "search_status": "SearchCompleted" if budgeted_status in ("Optimal", "Infeasible") else "SearchStopped",
                "stop_cause": "SearchHasNotBeenStopped" if budgeted_status in ("Optimal", "Infeasible") else "SearchStoppedByLimit",
            }
            return budgeted

        output = StringIO()
        with TemporaryDirectory() as directory, ExitStack() as stack:
            key = Path(directory) / "fixture.key"
            key.write_text(json.dumps({"runner": "solver", "global_time_limit": 11,
                                       **(key_settings or {})}))
            training = stack.enter_context(patch.object(example, "run_experiment", side_effect=train))
            stack.enter_context(patch.object(example, "_print_parameters"))
            stack.enter_context(patch.object(example, "read_full_dataset", return_value=(X, y)))
            stack.enter_context(patch.object(example, "use_cpoptimizer_beside_python"))
            individual = stack.enter_context(patch.object(example, "IndividualCounterfactuals",
                                                          side_effect=single_explainer))
            single = stack.enter_context(patch.object(example, "Explainer", side_effect=single_explainer))
            multiple = stack.enter_context(patch.object(example, "GlobalCounterfactuals", return_value=batch))
            budget = stack.enter_context(patch.object(example, "BudgetedGlobalCounterfactuals",
                                                      side_effect=budgeted_explainer))
            stack.enter_context(redirect_stdout(output))
            argv = ["--key", str(key), "--examples-per-class", "1",
                    "--global-time-limit", "5", *extra_args]
            if expect_budget_error:
                with self.assertRaises((ValueError, SystemExit)):
                    example.main(argv)
                training.assert_called_once()
                for factory in (individual, single, multiple, budget):
                    factory.assert_not_called()
                return
            result = example.main(argv)

        self.assertEqual(result, 0)
        training.assert_called_once()
        self.assertEqual(individual.call_count, len(rows))
        self.assertEqual(single.call_count, len(rows))
        self.assertEqual(multiple.call_count, 1)
        self.assertIs(multiple.call_args.args[0], network)
        np.testing.assert_array_equal(multiple.call_args.args[1], encoded[rows])
        budget.assert_called_once()
        self.assertIs(budget.call_args.args[0], network)
        np.testing.assert_array_equal(budget.call_args.args[1], encoded[rows])
        for solver in single_solvers[:len(rows)]:
            solver.assert_called_once_with(time_limit=3.0, seed=seed)
        for solver in single_solvers[len(rows):]:
            solver.assert_called_once_with(time_limit=5.0, seed=seed)
        records = {}
        for line in output.getvalue().splitlines():
            fields = line.split(maxsplit=2)
            if len(fields) == 3 and fields[0] in ("P", "S"):
                records[(fields[0], fields[1])] = fields[2]
        return records, rows, classes[original_codes].tolist(), batch, budgeted, budget.call_args.kwargs

    def test_all_methods_share_one_run_and_multiple_results_preserve_sample_order(self):
        records, rows, predictions, batch, budgeted, budget_options = self.run_example()
        batch.solve.assert_called_once_with(time_limit=10.0, seed=17)
        budgeted.solve.assert_called_once_with(time_limit=10.0, seed=17)
        self.assertEqual(budget_options, {"k": 3, "exact": False})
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
        _, _, _, batch, _, _ = self.run_example(extra_args=("--global-multiple-time-limit", "7"))
        batch.solve.assert_called_once_with(time_limit=7.0, seed=17)

    def test_joint_failure_is_reported_as_one_outcome_with_missing_solution(self):
        for status in ("Infeasible", "Unknown"):
            with self.subTest(status=status):
                records, rows, _, batch, budgeted, _ = self.run_example(status=status)
                batch.solve.assert_called_once()
                budgeted.solve.assert_called_once()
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

    def test_budgeted_results_preserve_predictions_and_map_flipped_dataset_rows(self):
        records, rows, predictions, _, _, _ = self.run_example()
        self.assertEqual(records[("P", "global_budgeted_k")], "3")
        self.assertEqual(records[("P", "global_budgeted_exact")], "0")
        self.assertEqual(records[("P", "global_budgeted_time_limit")], "10.0")
        expected = {"Inputs": "2", "Status": "Optimal", "Optimal": "1",
                    "WeightBudget": "3", "BudgetMode": "at_most", "FlippedInputs": "1",
                    "FlipRate": "0.5", "ChangedWeights": "1", "ObjectiveBound": "1"}
        for field, value in expected.items():
            self.assertEqual(records[("S", "GlobalBudgeted" + field)], value)
        record = json.loads(records[("S", "GlobalBudgetedCounterfactual")])
        self.assertEqual(record["rows"], rows)
        self.assertEqual(record["classes"], [8 if p == -3 else -3 for p in predictions])
        self.assertEqual(record["predictions"], predictions)
        self.assertEqual(record["new_predictions"], [predictions[0], 8 if predictions[1] == -3 else -3])
        self.assertEqual(record["flipped_count"], 1)
        self.assertEqual(record["flipped_indices"], [1])
        self.assertEqual(record["flipped_rows"], [rows[1]])
        self.assertEqual(record["weight_budget"], 3)
        self.assertFalse(record["exact_budget"])
        self.assertEqual(record["runtime_seconds"], 0.3)
        self.assertNotIn(("S", "GlobalBudgetedExamples"), records)
        self.assertFalse(any(name.startswith("GlobalBudgetedClass") for _, name in records))

    def test_budgeted_cli_overrides_key_in_both_exact_directions(self):
        for exact, flag in ((True, "--global-budgeted-exact"),
                            (False, "--no-global-budgeted-exact")):
            with self.subTest(exact=exact):
                records, _, _, _, solver, options = self.run_example(
                    key_settings={"global_budgeted_k": 4, "global_budgeted_exact": not exact,
                                  "global_budgeted_time_limit": 9},
                    extra_args=("--global-budgeted-k", "2", "--global-budgeted-time-limit", "7", flag))
                self.assertEqual(options, {"k": 2, "exact": exact})
                solver.solve.assert_called_once_with(time_limit=7.0, seed=17)
                self.assertEqual(records[("S", "GlobalBudgetedWeightBudget")], "2")
                self.assertEqual(records[("S", "GlobalBudgetedBudgetMode")], "exact" if exact else "at_most")

    def test_budgeted_missing_incumbent_preserves_upper_bound_and_missing_fields(self):
        for status in ("Infeasible", "Unknown"):
            with self.subTest(status=status):
                records, rows, _, _, solver, _ = self.run_example(budgeted_status=status)
                solver.solve.assert_called_once()
                self.assertEqual(records[("S", "GlobalBudgetedStatus")], status)
                self.assertEqual(records[("S", "GlobalBudgetedInputs")], str(len(rows)))
                self.assertEqual(records[("S", "GlobalBudgetedObjectiveBound")], "2")
                for field in ("FlippedInputs", "FlipRate", "ChangedWeights"):
                    self.assertEqual(records[("S", "GlobalBudgeted" + field)], "NA")
                record = json.loads(records[("S", "GlobalBudgetedCounterfactual")])
                self.assertFalse(record["optimal"])
                for field in ("new_predictions", "changed_weights", "changes", "flipped_count",
                              "flipped_indices", "flipped_rows"):
                    self.assertIsNone(record[field])

    def test_budgeted_feasible_and_zero_flip_outcomes_are_not_treated_as_missing(self):
        for status, indices in (("Feasible", (1,)), ("Optimal", ())):
            with self.subTest(status=status, indices=indices):
                records, rows, predictions, _, _, _ = self.run_example(
                    budgeted_status=status, flipped_indices=indices,
                    extra_args=("--global-budgeted-k", "0") if not indices else ())
                record = json.loads(records[("S", "GlobalBudgetedCounterfactual")])
                self.assertEqual(record["status"], status)
                self.assertEqual(bool(record["optimal"]), status == "Optimal")
                self.assertEqual(record["flipped_count"], len(indices))
                self.assertEqual(record["flipped_rows"], [rows[i] for i in indices])
                self.assertEqual(records[("S", "GlobalBudgetedFlipRate")], str(len(indices) / len(rows)))
                if not indices:
                    self.assertEqual(record["new_predictions"], predictions)
                    self.assertEqual(record["changed_weights"], 0)
                    self.assertEqual(record["flipped_indices"], [])
                else:
                    self.assertEqual(record["objective_bound"], 2)

    def test_budget_larger_than_network_is_rejected_before_counterfactual_solves(self):
        self.run_example(extra_args=("--global-budgeted-k", "7"), expect_budget_error=True)

    def test_budgeted_prediction_disagreement_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            self.run_example(budgeted_disagree=True)


class BatchRunnerTests(unittest.TestCase):
    def test_batch_runner_forwards_budget_arguments_to_each_dataset(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "examples" / "to_counterX"
            (folder / "keys").mkdir(parents=True)
            python = root / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@"\n')
            python.chmod(0o755)
            runner = folder / "run.sh"
            runner.write_text((ROOT / "examples" / "to_counterX" / "run.sh").read_text())
            for name in ("first", "second"):
                (folder / "keys" / f"{name}.key").write_text("{}")
            forwarded = ["--global-budgeted-k", "2", "--global-budgeted-exact",
                         "--global-budgeted-time-limit", "7", "--solution", "path with spaces.sol"]
            subprocess.run(["bash", str(runner), *forwarded], check=True, capture_output=True,
                           text=True, timeout=10, env={**os.environ, "RUN_DETACHED": "1"})
            for name in ("first", "second"):
                arguments = (folder / "out" / f"{name}.stats").read_text().splitlines()
                self.assertEqual(arguments, ["-B", "example_counterfactuals.py", "--key",
                                              f"keys/{name}.key", *forwarded])


if __name__ == "__main__":
    unittest.main()
