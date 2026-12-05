"""Check log recovery and the statistical denominators used in PDF reports."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments import log_statistics as reports
from experiments import report_logs as cli


MODEL = "model_counterfactual"
INDIVIDUAL = "individual_counterfactual"


def record(prefix, name, value):
    return f"{prefix} {name} {json.dumps(value)}\n"


def example(row_id, status="Optimal", changed_count=1, **values):
    return {
        "row_id": row_id,
        "true_class": row_id % 2,
        "original_prediction": row_id % 2,
        "status": status,
        "optimal": status == "Optimal",
        "changed_count": changed_count,
        "stop_cause": "SearchHasNotBeenStopped",
        **values,
    }


class LogFixture(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "fixture.log"

    def read(self, text):
        self.path.write_text(text, encoding="utf-8")
        return reports.read_log(self.path)

    def analyze(self, *rows, method=MODEL, status=None, statistics=None):
        text = record("P", "dataset", "fixture")
        text += record("S", "counterfactual.test_row_ids", [0, 1, 2, 3])
        text += record("S", "dataset.class_counts", {"0": 8, "1": 2})
        for key, value in (statistics or {}).items():
            text += record("S", key, value)
        text += "".join(record("S", f"{method}.example", row) for row in rows)
        if status is not None:
            text += record("S", "experiment.status", status)
        return reports.analyze_log(self.read(text))


class LogParsingTests(LogFixture):
    def test_partial_final_record_preserves_valid_results(self):
        log = self.read(
            record("P", "dataset", "partial")
            + record("S", f"{MODEL}.example", example(0))
            + f'S {MODEL}.example {{"row_id":1'
        )
        self.assertEqual(log["dataset"], "partial")
        self.assertEqual(len(log["examples"][MODEL]), 1)
        self.assertTrue(log["warnings"])
        self.assertEqual(reports.analyze_log(log)["context"]["status"], "incomplete")

    def test_duplicate_row_id_uses_latest_without_double_counting(self):
        log = self.read(
            record("P", "dataset", "duplicate")
            + record("S", f"{MODEL}.example", example(8, "Feasible", 5))
            + record("S", f"{MODEL}.example", example(8, "Optimal", 2))
        )
        self.assertEqual(len(log["examples"][MODEL]), 1)
        self.assertEqual(log["examples"][MODEL][0]["changed_count"], 2)
        self.assertTrue(log["warnings"])

    def test_appended_run_does_not_inherit_results_or_completion(self):
        text = (
            record("P", "dataset", "old")
            + record("S", "training.test_accuracy", 0.9)
            + record("S", f"{MODEL}.example", example(0))
            + record("S", "experiment.status", "complete")
            + record("P", "dataset", "new")
            + record("S", f"{MODEL}.example", example(1))
        )
        log = self.read(text)
        result = reports.analyze_log(log)
        self.assertEqual(log["dataset"], "new")
        self.assertNotIn("training.test_accuracy", log["statistics"])
        self.assertEqual([r["row_id"] for r in log["examples"][MODEL]], [1])
        self.assertEqual(result["context"]["status"], "incomplete")
        self.assertTrue(log["warnings"])

    def test_comments_are_not_parsed_as_nested_statistics(self):
        log = self.read(
            record("P", "dataset", "error")
            + "C S training.test_accuracy 1.0\n"
            + "C RuntimeError: solver stopped\n"
            + record("S", "experiment.status", "error")
        )
        self.assertNotIn("training.test_accuracy", log["statistics"])
        self.assertEqual(len(log["comments"]), 2)
        self.assertEqual(reports.analyze_log(log)["context"]["status"], "error")

    def test_empty_and_unrelated_files_are_rejected(self):
        for text in ("", "This is not an experiment log.\n", "C LaTeX compilation log\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.read(text)


class StatisticalMeaningTests(LogFixture):
    def test_optimal_feasible_infeasible_and_unknown_have_separate_denominators(self):
        result = self.analyze(
            example(0, "Optimal", 1, total_seconds=0, objective_bound=1),
            example(1, "Feasible", 4, total_seconds=4, objective_bound=2,
                    stop_cause="TimeLimit"),
            example(2, "Infeasible", None, total_seconds=2),
            example(3, "Unknown", None, total_seconds=6,
                    stop_cause="SearchStoppedByUser"),
        )["methods"][MODEL]
        self.assertEqual(result["counts"]["solution"], 2)
        self.assertEqual(result["counts"]["optimal"], 1)
        self.assertEqual(result["counts"]["feasible"], 1)
        self.assertEqual(result["counts"]["infeasible"], 1)
        self.assertEqual(result["counts"]["unresolved"], 1)
        self.assertEqual(result["counts"]["timeout"], 1)
        self.assertEqual(result["rates"]["solution"], 0.5)
        self.assertEqual(result["rates"]["optimal"], 0.25)
        self.assertEqual(result["changes"]["optimal"]["mean"], 1)
        self.assertEqual(result["changes"]["feasible"]["mean"], 4)
        self.assertEqual(result["changes"]["all"]["mean"], 2.5)
        self.assertEqual(result["changes"]["optimal_le1_rate"], 1)
        self.assertEqual(result["gaps"]["mean"], 2)
        self.assertEqual(result["timing"]["total_seconds"]["count"], 4)
        self.assertEqual(result["timing"]["total_seconds"]["sum"], 12)

    def test_zero_is_valid_but_missing_nonfinite_and_boolean_values_are_not(self):
        result = self.analyze(
            example(0, total_seconds=0, solver_memory_mib=0),
            example(1, total_seconds=None, solver_memory_mib=float("nan")),
            example(2, total_seconds=float("inf"), solver_memory_mib=None),
            example(3, total_seconds=True, solver_memory_mib=False),
        )["methods"][MODEL]
        for summary in (result["timing"]["total_seconds"],
                        result["memory"]["solver_memory_mib"]):
            self.assertEqual(summary["count"], 1)
            for name in ("mean", "median", "q1", "q3", "p95", "min", "max", "sum"):
                self.assertEqual(summary[name], 0, name)

    def test_quantiles_use_linear_interpolation(self):
        result = self.analyze(
            *[example(i, total_seconds=value) for i, value in enumerate([0, 10, 20, 30])]
        )["methods"][MODEL]["timing"]["total_seconds"]
        self.assertEqual(result["median"], 15)
        self.assertEqual(result["q1"], 7.5)
        self.assertEqual(result["q3"], 22.5)
        self.assertAlmostEqual(result["p95"], 28.5)

    def test_missing_rows_are_not_solver_failures(self):
        report = self.analyze(example(0), status="error")
        method = report["methods"][MODEL]
        self.assertEqual(method["planned"], 4)
        self.assertEqual(method["recorded"], 1)
        self.assertEqual(method["counts"]["solution"], 1)
        self.assertEqual(method["counts"]["unresolved"], 0)
        self.assertEqual(method["rates"]["solution"], 1)
        self.assertEqual(report["methods"][INDIVIDUAL]["recorded"], 0)
        self.assertIsNone(report["methods"][INDIVIDUAL]["rates"]["solution"])

    def test_invalid_change_counts_or_infeasible_status_cannot_create_solutions(self):
        result = self.analyze(
            example(0, changed_count=-1),
            example(1, changed_count=1.5),
            example(2, "Infeasible", 2),
            example(3, "Unknown", 3),
        )["methods"][MODEL]
        self.assertEqual(result["counts"]["solution"], 0)
        self.assertEqual(result["changes"]["all"]["count"], 0)

    def test_negative_cost_measurements_are_missing_with_a_warning(self):
        report = self.analyze(example(0, total_seconds=-1, solver_seconds=-2,
                                      solver_memory_mib=-3))
        method = report["methods"][MODEL]
        self.assertEqual(method["timing"]["total_seconds"]["count"], 0)
        self.assertEqual(method["timing"]["solver_seconds"]["count"], 0)
        self.assertEqual(method["memory"]["solver_memory_mib"]["count"], 0)
        self.assertTrue(report["warnings"])

    def test_rows_outside_the_planned_sample_are_reported(self):
        report = self.analyze(example(100))
        self.assertTrue(any("planned" in warning.casefold() and "outside" in warning.casefold()
                            for warning in report["warnings"]))

    def test_explicit_solver_status_overrides_conflicting_optimal_flag(self):
        result = self.analyze(
            example(0, "Feasible", 3, optimal=True),
            example(1, "Optimal", 1, optimal=False),
        )["methods"][MODEL]
        self.assertEqual(result["counts"]["optimal"], 1)
        self.assertEqual(result["changes"]["optimal"]["mean"], 1)
        self.assertEqual(result["changes"]["feasible"]["mean"], 3)

    def test_balanced_accuracy_and_gap_do_not_hide_minority_class_failure(self):
        predictive = self.analyze(statistics={
            "training.train_accuracy": 0.9,
            "training.test_accuracy": 0.8,
            "training.test_class_accuracy": [1.0, 0.0],
        })["predictive"]
        self.assertEqual(predictive["test_balanced_accuracy"], 0.5)
        self.assertEqual(predictive["test_worst_class_accuracy"], 0)
        self.assertAlmostEqual(predictive["generalization_gap"], 0.1)

    def test_incomplete_class_accuracy_cannot_be_reported_as_balanced_accuracy(self):
        for values in ([1.0, None], [1.0], {"0": 1.0}):
            with self.subTest(values=values):
                result = self.analyze(statistics={"training.test_class_accuracy": values})
                self.assertIsNone(result["predictive"]["test_balanced_accuracy"])

    def test_true_class_and_correctness_breakdowns_use_their_own_rows(self):
        result = self.analyze(
            example(0, changed_count=1),
            example(1, changed_count=3, original_prediction=0),
        )["methods"][MODEL]
        self.assertEqual(result["by_class"]["0"]["changes"]["optimal"]["mean"], 1)
        self.assertEqual(result["by_class"]["1"]["changes"]["optimal"]["mean"], 3)
        self.assertEqual(result["by_correctness"]["correct"]["recorded"], 1)
        self.assertEqual(result["by_correctness"]["incorrect"]["recorded"], 1)

    def test_peak_memory_is_maximum_and_bytes_are_converted_to_mib(self):
        method = self.analyze(
            example(0, solver_statistics={"PeakMemoryUsage": 2 * 2**20}),
            example(1, solver_statistics={"PeakMemoryUsage": 3 * 2**20}),
        )["methods"][MODEL]
        self.assertEqual(method["memory"]["peak_memory_mib"]["max"], 3)

    def test_summary_only_logs_never_invent_medians_or_percentiles(self):
        summary = {
            "examples": 4,
            "solution_examples": 3,
            "optimal_examples": 2,
            "status_counts": {"Optimal": 2, "Feasible": 1, "Unknown": 1},
            "metrics": {
                "optimal_changed_count": {"count": 2, "mean": 2, "min": 1,
                                          "max": 3, "sum": 4},
                "total_seconds": {"count": 4, "mean": 5, "min": 0,
                                  "max": 12, "sum": 20},
            },
        }
        report = self.analyze(statistics={f"{MODEL}.summary": summary})
        result = report["methods"][MODEL]
        self.assertEqual(result["source"], "summary")
        self.assertEqual(result["recorded"], 4)
        self.assertEqual(result["counts"]["solution"], 3)
        self.assertEqual(result["changes"]["optimal"]["mean"], 2)
        for metric in (result["changes"]["optimal"], result["timing"]["total_seconds"]):
            for name in ("median", "q1", "q3", "p95"):
                self.assertIsNone(metric[name], name)
        self.assertTrue(all(value is None for value in report["pairing"].values()))

    def test_paired_rows_intersect_ids_not_positions(self):
        text = record("P", "dataset", "paired")
        for method, ids in ((MODEL, [1, 2, 3]), (INDIVIDUAL, [4, 3, 2])):
            text += "".join(record("S", f"{method}.example", example(i)) for i in ids)
        pairing = reports.analyze_log(self.read(text))["pairing"]
        self.assertEqual(pairing["paired_rows"], 2)
        self.assertEqual(pairing["model_only_rows"], 1)
        self.assertEqual(pairing["individual_only_rows"], 1)


class CommandLineTests(LogFixture):
    def make_log(self, filename, dataset="fixture"):
        path = Path(self.directory.name) / filename
        path.write_text(record("P", "dataset", dataset), encoding="utf-8")
        return path

    def assert_comments(self, text):
        self.assertTrue(text)
        self.assertTrue(all(line.startswith("C ") for line in text.splitlines()), text)

    def test_help_does_not_require_pdf_dependencies(self):
        with patch.object(cli, "load_pdf_tools", side_effect=AssertionError("must not import")), \
                redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as result:
            cli.main(["--help"])
        self.assertEqual(result.exception.code, 0)
        self.assertIn("--output-dir", output.getvalue())
        self.assert_comments(output.getvalue())

    def test_missing_logs_are_an_argument_error(self):
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as errors, \
                self.assertRaises(SystemExit) as result:
            cli.main([str(Path(self.directory.name) / "absent*.log")])
        self.assertEqual(result.exception.code, 2)
        self.assertEqual(errors.getvalue(), "")
        self.assertIn("No log files found", output.getvalue())
        self.assert_comments(output.getvalue())

    def test_discovery_accepts_directory_glob_and_file_without_duplicates(self):
        first = self.make_log("a.log")
        second = self.make_log("b.log")
        self.make_log("unrelated.txt")
        result = cli.discover_logs([
            self.directory.name, str(first), str(Path(self.directory.name) / "*.log")
        ])
        self.assertEqual(result, [first.resolve(), second.resolve()])

    def test_batch_continues_after_an_unreadable_log(self):
        bad = self.make_log("bad.log")
        bad.write_text("unrelated text", encoding="utf-8")
        good = self.make_log("good.log")
        with patch.object(cli, "load_pdf_tools"), patch.object(cli, "write_pdf") as write, \
                redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as errors:
            result = cli.main([str(bad), str(good), "--output-dir", self.directory.name])
        self.assertEqual(result, 1)
        self.assertEqual(write.call_count, 1)
        self.assertEqual(write.call_args.args[0]["source"], str(good.resolve()))
        self.assertEqual(errors.getvalue(), "")
        self.assertIn("C Could not report", output.getvalue())
        self.assertIn("C Created", output.getvalue())
        self.assert_comments(output.getvalue())

    def test_batch_continues_after_a_pdf_write_failure(self):
        first = self.make_log("a.log", "first")
        second = self.make_log("b.log", "second")
        with patch.object(cli, "load_pdf_tools"), \
                patch.object(cli, "write_pdf", side_effect=[OSError("disk error"), None]) as write, \
                redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as errors:
            result = cli.main([str(first), str(second), "--output-dir", self.directory.name])
        self.assertEqual(result, 1)
        self.assertEqual(write.call_count, 2)
        self.assertEqual(errors.getvalue(), "")
        self.assertIn("second.pdf", output.getvalue())
        self.assertIn("disk error", output.getvalue())
        self.assert_comments(output.getvalue())

    def test_same_dataset_names_get_distinct_safe_pdf_destinations(self):
        first = self.make_log("a.log", "../Same dataset")
        second = self.make_log("b.log", "../Same dataset")
        third = self.make_log("c.log", "../same dataset")
        destination = Path(self.directory.name) / "reports"
        with patch.object(cli, "load_pdf_tools"), patch.object(cli, "write_pdf") as write, \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            result = cli.main([str(first), str(second), str(third), "--output-dir", str(destination)])
        self.assertEqual(result, 0)
        paths = [call.args[2] for call in write.call_args_list]
        self.assertEqual(len({path.name.casefold() for path in paths}), 3)
        self.assertTrue(all(path.parent == destination for path in paths))
        self.assertTrue(all(path.suffix == ".pdf" for path in paths))

    @unittest.skipUnless(find_spec("reportlab") and find_spec("pypdf"),
                         "PDF smoke check requires reportlab and pypdf")
    def test_pdf_generation_covers_error_and_partial_results(self):
        from pypdf import PdfReader

        for with_results in (False, True):
            with self.subTest(with_results=with_results):
                text = record("P", "dataset", "fixture")
                text += record("S", "counterfactual.test_row_ids", [0, 1])
                if with_results:
                    text += record("S", f"{MODEL}.example",
                                   example(0, total_seconds=0.25, solver_seconds=0.1))
                text += record("S", "experiment.status", "error")
                log = self.read(text)
                output = Path(self.directory.name) / f"report-{with_results}.pdf"
                cli.write_pdf(log, reports.analyze_log(log), output)
                reader = PdfReader(output)
                content = "\n".join(page.extract_text() for page in reader.pages)
                self.assertIn("fixture", content)
                self.assertIn("Run: error", content)
                self.assertIn("N/A", content)
                if with_results:
                    self.assertIn("Changes and computational cost", content)
                else:
                    self.assertIn("No counterfactual results", content)


if __name__ == "__main__":
    unittest.main()
