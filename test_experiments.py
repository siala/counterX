"""C Check experiment sampling, statistics, and the line-oriented output contract."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings

import numpy as np

from experiments import records
from experiments import run_experiment as runner


class SamplingTests(unittest.TestCase):
    def assert_balanced_sample(self, y, test_idx, limit, expected):
        original_y, original_test = y.copy(), test_idx.copy()
        selected, per_class = runner.sample_test_rows(y, test_idx, limit=limit, seed=2027)
        self.assertEqual(per_class, expected)
        self.assertEqual(len(selected), expected * len(np.unique(y)))
        self.assertEqual(len(selected), len(np.unique(selected)))
        self.assertTrue(set(selected).issubset(set(test_idx)))
        labels, counts = np.unique(y[selected], return_counts=True)
        np.testing.assert_array_equal(labels, np.unique(y))
        np.testing.assert_array_equal(counts, np.full(len(labels), expected))
        repeated, repeated_count = runner.sample_test_rows(y, test_idx, limit=limit, seed=2027)
        np.testing.assert_array_equal(selected, repeated)
        self.assertEqual(repeated_count, per_class)
        np.testing.assert_array_equal(y, original_y)
        np.testing.assert_array_equal(test_idx, original_test)

    def test_caps_each_class_at_100_without_training_rows(self):
        y = np.repeat([7, 42], [190, 260])
        test_idx = np.r_[np.arange(150), np.arange(190, 390)]
        self.assert_balanced_sample(y, test_idx, 100, 100)

    def test_rare_test_class_sets_count_for_every_class(self):
        y = np.repeat([3, 8], [60, 300])
        test_idx = np.r_[np.arange(40), np.arange(60, 210)]
        np.random.default_rng(9).shuffle(test_idx)
        self.assert_balanced_sample(y, test_idx, 100, 40)

    def test_multiclass_sample_uses_smallest_test_class(self):
        y = np.repeat([-3, 12, 75], [10, 30, 50])
        test_idx = np.r_[np.arange(3), np.arange(10, 17), np.arange(40, 51)]
        self.assert_balanced_sample(y, test_idx, 100, 3)

    def test_custom_limit_and_single_example_class(self):
        self.assert_balanced_sample(np.repeat([0, 1], 10), np.arange(20), 3, 3)
        self.assert_balanced_sample(np.array([0, 1, 1, 1]), np.arange(4), 100, 1)

    def test_rejects_empty_test_set_and_absent_dataset_class(self):
        y = np.array([0, 0, 1, 1])
        for test_idx in (np.array([], dtype=int), np.array([0, 1])):
            with self.subTest(test_idx=test_idx), self.assertRaises(ValueError):
                runner.sample_test_rows(y, test_idx)


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {
                "true_class": 0, "status": "Optimal", "optimal": True,
                "changed_count": 0, "solver_seconds": 0.0, "runtime_seconds": 0.1,
                "total_seconds": 0.2, "solver_memory_mib": 0.0, "objective_bound": 0,
                "solver_statistics": {"NumberOfBranches": 0, "SearchStatus": "Completed"},
            },
            {
                "true_class": 1, "status": "Feasible", "optimal": False,
                "changed_count": 3, "solver_seconds": 2.0, "runtime_seconds": 2.1,
                "total_seconds": 2.2, "solver_memory_mib": 4.0, "objective_bound": 1,
                "solver_statistics": {"NumberOfBranches": 10, "SearchStatus": "Stopped"},
            },
            {
                "true_class": 0, "status": "Infeasible", "optimal": False,
                "changed_count": None, "solver_seconds": None, "runtime_seconds": 0.3,
                "total_seconds": 0.4, "solver_memory_mib": None, "objective_bound": None,
                "solver_statistics": {"NumberOfBranches": None},
            },
            {
                "true_class": 1, "status": "Unknown", "optimal": False,
                "changed_count": None, "solver_seconds": float("inf"), "runtime_seconds": 0.5,
                "total_seconds": 0.6, "solver_memory_mib": float("nan"), "objective_bound": float("inf"),
                "solver_statistics": {"NumberOfBranches": float("inf")},
            },
        ]

    def test_counts_outcomes_and_keeps_feasible_distinct_from_optimal(self):
        summary = runner.summarize_counterfactuals(self.records)
        self.assertEqual(summary["examples"], 4)
        self.assertEqual(summary["examples_per_class"], {"0": 2, "1": 2})
        self.assertEqual(summary["status_counts"], {"Optimal": 1, "Feasible": 1, "Infeasible": 1, "Unknown": 1})
        self.assertEqual(summary["solution_examples"], 2)
        self.assertEqual(summary["optimal_examples"], 1)
        self.assertEqual(summary["no_solution_examples"], 2)
        self.assertEqual(summary["metrics"]["changed_count"]["count"], 2)
        self.assertEqual(summary["metrics"]["changed_count"]["mean"], 1.5)
        self.assertEqual(summary["metrics"]["optimal_changed_count"]["count"], 1)
        self.assertEqual(summary["metrics"]["optimal_changed_count"]["mean"], 0)

    def test_means_include_zero_and_exclude_missing_or_nonfinite_values(self):
        summary = runner.summarize_counterfactuals(self.records)
        solver_time = summary["metrics"]["solver_seconds"]
        self.assertEqual(solver_time, {"count": 2, "mean": 1.0, "min": 0.0, "max": 2.0, "sum": 2.0})
        self.assertEqual(summary["metrics"]["solver_memory_mib"]["mean"], 2.0)
        self.assertEqual(summary["metrics"]["objective_bound"]["count"], 2)
        self.assertEqual(summary["metrics"]["solver_constraints"]["count"], 0)
        self.assertIsNone(summary["metrics"]["solver_constraints"]["mean"])
        self.assertEqual(summary["solver_statistics"]["NumberOfBranches"],
                         {"count": 2, "mean": 5.0, "min": 0, "max": 10, "sum": 10})
        self.assertNotIn("SearchStatus", summary["solver_statistics"])


class OutputAndCliTests(unittest.TestCase):
    def test_records_are_single_prefixed_lines_with_valid_json(self):
        value = {"zero": np.int64(0), "fraction": np.float64(0.25),
                 "infinity": float("inf"), "nan": np.float64("nan"), "text": "first\nsecond"}
        for prefix in ("C", "P", "S"):
            with self.subTest(prefix=prefix), redirect_stdout(StringIO()) as output:
                runner.emit_record(prefix, "example", value)
            lines = output.getvalue().splitlines()
            self.assertEqual(len(lines), 1)
            actual_prefix, name, payload = lines[0].split(" ", 2)
            self.assertEqual((actual_prefix, name), (prefix, "example"))
            self.assertEqual(json.loads(payload), {
                "zero": 0, "fraction": 0.25, "infinity": None, "nan": None, "text": "first\nsecond",
            })
        for prefix, name in (("X", "example"), ("S", "two words"), ("P", "")):
            with self.subTest(prefix=prefix, name=name), redirect_stdout(StringIO()) as output, \
                    self.assertRaises(ValueError):
                runner.emit_record(prefix, name, 1)
            self.assertEqual(output.getvalue(), "")

    def test_library_output_is_forwarded_immediately_as_comments(self):
        with redirect_stdout(StringIO()) as output:
            def chatty():
                print("C nn2 progress", flush=True)
                print("S nn2.statistic 1")
                sys.stderr.write("a warning\n\n")
                seen = output.getvalue()
                sys.stdout.write("partial")
                return seen

            seen = runner.library_call(chatty)
        self.assertEqual(seen, "C nn2 progress\nC S nn2.statistic 1\nC a warning\nC \n")
        self.assertEqual(output.getvalue(), seen + "C partial\n")

        def failing():
            print("before the failure")
            raise RuntimeError("library failed")

        with redirect_stdout(StringIO()) as output, self.assertRaises(RuntimeError):
            runner.library_call(failing)
        self.assertEqual(output.getvalue(), "C before the failure\n")

    def test_warnings_become_comments_on_stdout(self):
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as errors, \
                records.command_output():
            warnings.simplefilter("always")
            warnings.warn("careful\nsecond line")
        self.assertEqual(errors.getvalue(), "")
        lines = output.getvalue().splitlines()
        self.assertTrue(lines)
        self.assertTrue(all(line.startswith("C ") for line in lines))
        self.assertIn("UserWarning: careful", output.getvalue())

    def test_cli_uses_20_percent_test_split_without_training_overrides(self):
        args = runner.build_parser().parse_args(["anneal"])
        self.assertEqual(args.dataset, "anneal")
        self.assertEqual(args.test_size, 0.2)
        self.assertEqual(args.cf_samples_per_class, 100)
        self.assertEqual(args.cf_time_limit, 300)
        self.assertFalse(hasattr(args, "seed"))
        self.assertFalse(hasattr(args, "train_time_limit"))
        for option in ("--train-time-limit", "--seed"):
            with self.subTest(option=option), redirect_stdout(StringIO()), \
                    self.assertRaises(SystemExit) as result:
                runner.build_parser().parse_args(["anneal", option, "2"])
            self.assertEqual(result.exception.code, 2)

    def test_dataset_choices_come_from_data_without_a_key_file(self):
        with TemporaryDirectory() as directory:
            data_dir = Path(directory)
            (data_dir / "new-dataset.csv").touch()
            with patch.object(runner, "DATA_DIR", data_dir):
                args = runner.build_parser().parse_args(["new-dataset"])
        self.assertEqual(args.dataset, "new-dataset")

    def test_help_and_argument_errors_follow_comment_prefix(self):
        with redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as result:
            runner.build_parser().parse_args(["--help"])
        self.assertEqual(result.exception.code, 0)
        self.assertTrue(output.getvalue())
        self.assertTrue(all(line.startswith("C ") for line in output.getvalue().splitlines()))
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as errors, \
                self.assertRaises(SystemExit) as result:
            runner.build_parser().parse_args(["not-a-dataset"])
        self.assertEqual(result.exception.code, 2)
        self.assertEqual(errors.getvalue(), "")
        self.assertIn("invalid choice", output.getvalue())
        self.assertTrue(all(line.startswith("C ") for line in output.getvalue().splitlines()))


class TrainingImportTests(unittest.TestCase):
    def test_training_and_explainers_coexist_in_either_import_order(self):
        script = dedent("""
            from pathlib import Path
            import sys

            project_root, nn2_root = map(Path, sys.argv[1:3])
            sys.path.insert(0, str(project_root))
            if sys.argv[3] == "local_first":
                import lib.global_counterfactuals_single_input
                import lib.individual_counterfactuals
            elif sys.argv[3] == "external_first":
                sys.path.insert(0, str(nn2_root))
                import lib.solver

            from experiments.run_experiment import load_training_api
            solve_instance = load_training_api(nn2_root)
            assert solve_instance("train", "test") == "fake nn2"

            import lib._counterfactuals_base as base_module
            import lib.global_counterfactuals_single_input as weight_module
            import lib.individual_counterfactuals as input_module
            assert Path(weight_module.__file__).resolve() == project_root / "lib" / "global_counterfactuals_single_input.py"
            assert Path(input_module.__file__).resolve() == project_root / "lib" / "individual_counterfactuals.py"
            assert issubclass(input_module.IndividualCounterfactuals, base_module._CounterfactualBase)
        """)
        with TemporaryDirectory() as directory:
            nn2_root = Path(directory) / "nn2"
            package = nn2_root / "lib"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text('"""A regular external lib package."""\n')
            (package / "training_support.py").write_text('SOURCE = "fake nn2"\n')
            (package / "solver.py").write_text(dedent("""
                from lib.training_support import SOURCE

                def solve_instance(train, test):
                    return SOURCE
            """))
            for order in ("fresh", "local_first", "external_first"):
                with self.subTest(import_order=order):
                    result = subprocess.run(
                        [sys.executable, "-B", "-c", script, str(runner.PROJECT_ROOT), str(nn2_root), order],
                        cwd=directory, capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class ExperimentFlowTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.data_dir = self.directory / "data"
        self.data_dir.mkdir()
        self.y = np.repeat([0, 1], 20)
        self.X = (np.arange(len(self.y))[:, None] >> np.arange(6)) & 1
        np.savetxt(self.data_dir / "toy.csv", np.column_stack((self.y, self.X)), fmt="%d")
        self.args = SimpleNamespace(
            dataset="toy", test_size=0.2,
            cf_samples_per_class=100, cf_time_limit=300.0,
            output_dir=self.directory / "solutions", nn2_root=self.directory / "nn2",
        )
        self.parameters = {"architecture": [5], "timelimit_solver": 60.0, "seed": 2027,
                           "zero_to_minus_one": 1}
        self.solution = self.args.output_dir / "toy.sol"

    def training_api(self, result):
        def solve_instance(train, test):
            return result

        return Mock(side_effect=solve_instance)

    def test_no_model_does_not_evaluate_or_replace_an_existing_solution(self):
        self.solution.parent.mkdir()
        self.solution.write_bytes(b"previous model must not be used")
        result = {"network": None, "solver_status": "UNKNOWN", "parameters": self.parameters}
        with patch.object(runner, "DATA_DIR", self.data_dir), \
                patch.object(runner, "load_training_api", return_value=self.training_api(result)), \
                patch.object(runner, "evaluate_counterfactuals") as evaluate, \
                redirect_stdout(StringIO()) as output:
            status = runner.run_experiment(self.args)
        self.assertNotEqual(status, 0)
        evaluate.assert_not_called()
        self.assertEqual(self.solution.read_bytes(), b"previous model must not be used")
        self.assertIn('S experiment.status "no_model"', output.getvalue())
        self.assertIn("S training.solution_saved false", output.getvalue())

    def test_training_saves_dataset_solution_and_both_methods_use_same_test_rows(self):
        for conversion in (1, 0):
            with self.subTest(zero_to_minus_one=conversion):
                self.check_training_flow(conversion)

    def check_training_flow(self, conversion):
        saved_model = {"fixture": "trained model"}
        network = SimpleNamespace(to_json=lambda path: Path(path).write_text(json.dumps(saved_model)))
        statistics = MappingProxyType({"branches": np.int64(12), "log": "raw solver log",
                                       "detail": MappingProxyType({"seconds": np.float64(0.5)})})
        result = {"network": network, "solver_status": "FEASIBLE",
                  "parameters": {**self.parameters, "zero_to_minus_one": conversion},
                  "train_accuracy": 0.9, "test_accuracy": 0.8,
                  "statistics": statistics, "solver_stats": statistics}
        train = self.training_api(result)
        feature_values = {-1, 1} if conversion else {0, 1}
        expected_X = np.where(self.X == 0, -1, self.X) if conversion else self.X
        calls = {"model": [], "individual": []}

        def factory(method):
            def create(path, row, **options):
                self.assertEqual(path, self.solution.resolve())
                if method == "individual":
                    self.assertEqual(options, {"feature_domains": [feature_values] * self.X.shape[1]})
                else:
                    self.assertEqual(options, {})

                def solve(**solver_options):
                    self.assertEqual(solver_options, {"time_limit": 300.0, "seed": 2027})
                    calls[method].append(row.tolist())
                    return {
                        "status": "Optimal", "optimal": True, "changed_count": 1,
                        "solver_seconds": 0.0, "runtime_seconds": 0.01,
                        "solver_memory_bytes": 1024, "solver_statistics": {},
                        "original_prediction": 0, "counterfactual_prediction": 1,
                        "network": {"fixture": "changed model"},
                    }

                return SimpleNamespace(solve=solve)

            return create

        with patch.object(runner, "DATA_DIR", self.data_dir), \
                patch.object(runner, "load_training_api", return_value=train), \
                patch("lib.global_counterfactuals_single_input.GlobalCounterfactualsSingleInput", side_effect=factory("model")), \
                patch("lib.individual_counterfactuals.IndividualCounterfactuals", side_effect=factory("individual")), \
                redirect_stdout(StringIO()) as output:
            status = runner.run_experiment(self.args)

        self.assertEqual(status, 0)
        self.assertEqual(json.loads(self.solution.read_text()), saved_model)
        train.assert_called_once()
        self.assertEqual(train.call_args.kwargs, {})
        self.assertEqual(len(train.call_args.args), 2)
        (X_train, y_train), (X_test, y_test) = train.call_args.args
        self.assertEqual(len(y_train), 32)
        self.assertEqual(len(y_test), 8)
        train_rows = {tuple(row) for row in X_train}
        test_rows = {tuple(row) for row in X_test}
        self.assertFalse(train_rows & test_rows)
        self.assertEqual(train_rows | test_rows, {tuple(row) for row in self.X})
        for X_split, y_split in ((X_train, y_train), (X_test, y_test)):
            self.assertTrue(np.isin(X_split, [0, 1]).all())
            for row, label in zip(X_split, y_split):
                row_id = int(np.flatnonzero(np.all(self.X == row, axis=1))[0])
                self.assertEqual(label, self.y[row_id])
        self.assertEqual(calls["model"], calls["individual"])
        self.assertEqual(len(calls["model"]), 8)
        records, parameters = {}, {}
        for line in output.getvalue().splitlines():
            self.assertTrue(line.startswith(("C ", "P ", "S ")))
            if line.startswith("S "):
                _, name, value = line.split(" ", 2)
                records.setdefault(name, []).append(json.loads(value))
            elif line.startswith("P "):
                _, name, value = line.split(" ", 2)
                parameters[name] = json.loads(value)
        model = records["model_counterfactual.example"]
        individual = records["individual_counterfactual.example"]
        model_ids = [record["row_id"] for record in model]
        self.assertEqual(model_ids, [record["row_id"] for record in individual])
        self.assertEqual(len(set(model_ids)), len(model_ids))
        self.assertEqual({tuple(self.X[row_id]) for row_id in model_ids}, test_rows)
        self.assertEqual(calls["model"], expected_X[model_ids].tolist())
        self.assertEqual(parameters["counterfactual.feature_values"], sorted(feature_values))
        for method in (model, individual):
            self.assertEqual([row["true_class"] for row in method].count(0), 4)
            self.assertEqual([row["true_class"] for row in method].count(1), 4)
            self.assertTrue(all(row["split"] == "Test" for row in method))
            self.assertTrue(all("network" not in row for row in method))
        self.assertEqual(records["counterfactual.examples_from_each_class"], [4])
        self.assertEqual(records["training.train_accuracy"], [0.9])
        self.assertEqual(records["training.test_accuracy"], [0.8])
        for name in ("statistics", "solver_stats"):
            self.assertEqual(records[f"training.{name}"],
                             [{"branches": 12, "detail": {"seconds": 0.5}}])
        self.assertNotIn("raw solver log", output.getvalue())
        self.assertEqual(records["experiment.status"], ["complete"])


if __name__ == "__main__":
    unittest.main()
