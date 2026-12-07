"""Check that one experiment run includes both per-input and both shared models.

Run: .venv/bin/python -B -m unittest -v test_full_pipeline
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
    "full_pipeline", ROOT / "examples" / "to_counterX" / "full_pipeline.py"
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
        for value in (None, -1, True, "3", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.settings({"global_multiple_time_limit": value})

    def test_zero_time_limits_are_accepted_from_key_and_command_line(self):
        for name in ("individual_time_limit", "global_time_limit",
                     "global_multiple_time_limit", "global_budgeted_time_limit"):
            with self.subTest(name=name):
                self.assertEqual(self.settings({name: 0})[name], 0.0)
                self.assertEqual(self.settings({name: 5}, **{name: 0.0})[name], 0.0)
                self.assertEqual(self.settings({name: 0}, **{name: 5.0})[name], 5.0)

    def test_budgeted_settings_use_cli_then_key_then_independent_defaults(self):
        defaults = self.settings({"global_multiple_time_limit": 99, "global_time_limit": 77})
        self.assertEqual(defaults["global_budgeted_k"], 2)
        self.assertIs(defaults["global_budgeted_exact"], False)
        self.assertEqual(defaults["global_budgeted_time_limit"], 10.0)
        keyed = self.settings({"global_budgeted_k": 1, "global_budgeted_exact": True,
                               "global_budgeted_time_limit": 7})
        self.assertEqual(keyed["global_budgeted_k"], 1)
        self.assertIs(keyed["global_budgeted_exact"], True)
        self.assertEqual(keyed["global_budgeted_time_limit"], 7.0)
        overridden = self.settings(
            {"global_budgeted_k": 1, "global_budgeted_exact": True, "global_budgeted_time_limit": 7},
            global_budgeted_k=0, global_budgeted_exact=False, global_budgeted_time_limit=4)
        self.assertEqual(overridden["global_budgeted_k"], 0)
        self.assertIs(overridden["global_budgeted_exact"], False)
        self.assertEqual(overridden["global_budgeted_time_limit"], 4.0)

    def test_invalid_budgeted_settings_fail_before_training(self):
        invalid = {
            "global_budgeted_k": (None, -1, True, False, 1.0, "3", float("nan"), float("inf")),
            "global_budgeted_exact": (None, 0, 1, "true"),
            "global_budgeted_time_limit": (None, -1, True, "3", float("nan"), float("inf")),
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
                self.assertNotEqual(stripped.parent, key.parent)  # the keys folder stays clean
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
                    key_settings=None, expect_budget_error=False, skipped=()):
        """skipped names the methods whose time limit the arguments set to 0."""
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

        def train(key, *, overrides, base_dir, on_parameters):
            self.assertEqual(base_dir, Path(directory).resolve())  # the original key's folder
            self.overrides = overrides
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
            single = stack.enter_context(patch.object(example, "GlobalCounterfactualsSingleInput", side_effect=single_explainer))
            multiple = stack.enter_context(patch.object(example, "GlobalCounterfactualsMultipleInputs", return_value=batch))
            budget = stack.enter_context(patch.object(example, "GlobalCounterfactualsBudgeted",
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
        self.assertEqual(individual.call_count, 0 if "individual" in skipped else len(rows))
        self.assertEqual(single.call_count, 0 if "global" in skipped else len(rows))
        for method, factory in (("global_multiple", multiple), ("global_budgeted", budget)):
            if method in skipped:
                factory.assert_not_called()
                continue
            factory.assert_called_once()
            self.assertIs(factory.call_args.args[0], network)
            np.testing.assert_array_equal(factory.call_args.args[1], encoded[rows])
        # Individual solvers come first (3 s by default), then global ones (--global-time-limit 5).
        limits = ([] if "individual" in skipped else [3.0] * len(rows)) + \
                 ([] if "global" in skipped else [5.0] * len(rows))
        self.assertEqual(len(single_solvers), len(limits))
        for solver, limit in zip(single_solvers, limits):
            solver.assert_called_once_with(time_limit=limit, seed=seed)
        records = {}
        for line in output.getvalue().splitlines():
            fields = line.split(maxsplit=2)
            if len(fields) == 3 and fields[0] in ("P", "S"):
                records[(fields[0], fields[1])] = fields[2]
        self.output = output.getvalue()
        return (records, rows, classes[original_codes].tolist(), batch, budgeted,
                budget.call_args.kwargs if budget.called else None)

    def test_all_methods_share_one_run_and_multiple_results_preserve_sample_order(self):
        records, rows, predictions, batch, budgeted, budget_options = self.run_example()
        batch.solve.assert_called_once_with(time_limit=10.0, seed=17)
        budgeted.solve.assert_called_once_with(time_limit=10.0, seed=17)
        self.assertEqual(budget_options, {"k": 2, "exact": False})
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

    def test_instance_and_seed_options_reach_nn2_as_overrides(self):
        self.run_example()
        self.assertEqual(self.overrides, {})  # the key's own instance and seed
        self.run_example(extra_args=("--instance", "data/one.csv", "--seed", "3"))
        # The instance is relative to the current folder, so it is passed as an absolute path.
        self.assertEqual(self.overrides, {"instance": str(Path("data/one.csv").resolve()), "seed": 3})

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
        self.assertEqual(records[("P", "global_budgeted_k")], "2")
        self.assertEqual(records[("P", "global_budgeted_exact")], "0")
        self.assertEqual(records[("P", "global_budgeted_time_limit")], "10.0")
        expected = {"Inputs": "2", "Status": "Optimal", "Optimal": "1",
                    "WeightBudget": "2", "BudgetMode": "at_most", "FlippedInputs": "1",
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
        self.assertEqual(record["weight_budget"], 2)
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

    def test_zero_time_limit_skips_only_that_method(self):
        prefixes = {"individual": "Individual", "global": "Global",
                    "global_multiple": "GlobalMultiple", "global_budgeted": "GlobalBudgeted"}
        for method, prefix in prefixes.items():
            with self.subTest(method=method):
                option = f"--{method.replace('_', '-')}-time-limit"
                records, *_ = self.run_example(extra_args=(option, "0"), skipped=(method,))
                self.assertEqual(records[("P", f"{method}_time_limit")], "0.0")
                self.assertIn(f"C Skipping {method} counterfactuals: {method}_time_limit is 0",
                              self.output.splitlines())
                # The skipped method reports no statistics; every other method still does.
                for other, other_prefix in prefixes.items():
                    count = "Examples" if other in ("individual", "global") else "Inputs"
                    self.assertEqual(("S", other_prefix + count) in records, other != method)

    def test_each_method_ends_with_a_dashed_line_after_its_statistics(self):
        # Longer prefixes first: GlobalMultiple and GlobalBudgeted records also start with Global.
        sections = (("GlobalMultiple", 2), ("GlobalBudgeted", 3), ("Individual", 0), ("Global", 1))
        separator = "C " + "-" * 80
        for skipped in ((), ("individual",), ("global_multiple",)):
            with self.subTest(skipped=skipped):
                extra = tuple(arg for method in skipped
                              for arg in (f"--{method.replace('_', '-')}-time-limit", "0"))
                self.run_example(extra_args=extra, skipped=skipped)
                lines = self.output.splitlines()
                self.assertEqual(lines.count(separator), 4)
                self.assertEqual(lines[-1], separator)
                ended = 0
                for line in lines:
                    if line == separator:
                        ended += 1
                    elif line.startswith("S "):
                        name = line.split()[1]
                        section = next((i for prefix, i in sections if name.startswith(prefix)), None)
                        if section is not None:
                            self.assertEqual(section, ended, name)

    def test_zero_time_limits_in_the_key_skip_every_method(self):
        limits = {f"{method}_time_limit": 0 for method in
                  ("individual", "global", "global_multiple", "global_budgeted")}
        # run_example always passes --global-time-limit 5, which overrides the key; reset it to 0.
        records, *_ = self.run_example(
            key_settings=limits, extra_args=("--global-time-limit", "0"),
            skipped=("individual", "global", "global_multiple", "global_budgeted"))
        self.assertEqual(records[("S", "NetworkWeights")], "6")
        self.assertFalse(any(name.startswith(("Individual", "Global")) for tag, name in records if tag == "S"))

    def test_budget_larger_than_network_is_allowed_when_budgeted_method_is_skipped(self):
        records, *_ = self.run_example(
            extra_args=("--global-budgeted-k", "7", "--global-budgeted-time-limit", "0"),
            skipped=("global_budgeted",))
        self.assertEqual(records[("P", "global_budgeted_k")], "7")
        self.assertNotIn(("S", "GlobalBudgetedStatus"), records)

    def test_budgeted_prediction_disagreement_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            self.run_example(budgeted_disagree=True)


class BatchRunnerTests(unittest.TestCase):
    """run.sh in a copy of the project whose python prints its arguments instead of running."""

    def make_project(self, root, instances):
        folder = root / "examples" / "to_counterX"
        (folder / "keys").mkdir(parents=True)
        python = root / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@"\n')
        python.chmod(0o755)
        (folder / "run.sh").write_text((ROOT / "examples" / "to_counterX" / "run.sh").read_text())
        for name in ("first", "second"):
            (folder / "keys" / f"{name}.key").write_text("{}")
        (root / "data").mkdir()
        for name in ("one", "two"):
            (root / "data" / f"{name}.csv").write_text("")
        (root / "lists").mkdir()
        (root / "lists" / "instances.txt").write_text(instances)
        return folder

    def run_batch(self, root, folder, *arguments):
        # Every value is given, so editing the defaults at the top of run.sh changes nothing here.
        # Paths given as options are relative to the current folder, not to the script's folder.
        return subprocess.run(["bash", str(folder / "run.sh"), "--keys", "examples/to_counterX/keys",
                               "--instances=lists/instances.txt", *arguments],
                              cwd=root, capture_output=True, text=True, timeout=10,
                              env={**os.environ, "RUN_DETACHED": "1"})

    def test_batch_runner_runs_every_key_dataset_and_seed_with_forwarded_options(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            # Datasets are relative to the instances file; blank lines and # lines are skipped.
            folder = self.make_project(root, "# a comment\n../data/one.csv\n\n  ../data/two.csv \r\n")
            forwarded = ["--global-budgeted-k", "2", "--global-budgeted-exact",
                         "--global-budgeted-time-limit", "7", "--solution", "path with spaces.sol"]
            result = self.run_batch(root, folder, "--seed-start", "7", "--seeds", "2", *forwarded)
            self.assertEqual(result.returncode, 0, result.stderr)
            runs = [(dataset, key, seed) for dataset in ("one", "two") for key in ("first", "second")
                    for seed in (7, 8)]
            self.assertEqual(sorted(path.name for path in (folder / "out").iterdir()),
                             sorted(f"{dataset}.{key}.seed{seed}.stats" for dataset, key, seed in runs))
            for dataset, key, seed in runs:
                arguments = (folder / "out" / f"{dataset}.{key}.seed{seed}.stats").read_text().splitlines()
                self.assertEqual(arguments, ["-B", "full_pipeline.py",
                                             "--key", str(folder / "keys" / f"{key}.key"),
                                             "--instance", str(root / "data" / f"{dataset}.csv"),
                                             "--seed", str(seed), *forwarded])

    def test_batch_runner_rejects_bad_options_and_datasets_before_running(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            folder = self.make_project(root, "../data/one.csv\n../data/missing.csv\n")
            for arguments, message in ((["--seed", "3"], "--seed is set for each run"),
                                       (["--instance=x.csv"], "--instance=x.csv is set for each run"),
                                       (["--seeds", "0"], "--seeds must be a positive integer"),
                                       (["--seed-start", "-1"], "--seed-start must be a nonnegative"),
                                       ([], "does not exist: ../data/missing.csv")):
                with self.subTest(arguments=arguments):
                    result = self.run_batch(root, folder, *arguments)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(message, result.stderr)
                    self.assertFalse((folder / "out").exists())


if __name__ == "__main__":
    unittest.main()
