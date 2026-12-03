"""C Train one dataset and evaluate model and individual counterfactuals."""

import argparse
from collections import Counter
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from math import isfinite
from numbers import Real
import os
from pathlib import Path
from pkgutil import extend_path
from statistics import fmean
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "streed"


def json_value(value):
    """C Keep structured records valid JSON, with unavailable measurements null."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def emit_record(prefix, name, value):
    """C Emit one named parameter or statistic per line."""
    payload = json.dumps(json_value(value), allow_nan=False, separators=(",", ":"))
    print(f"{prefix} {name} {payload}", flush=True)


def comment(message):
    for line in str(message).splitlines():
        print(f"C {line}", flush=True)


class RecordArgumentParser(argparse.ArgumentParser):
    """C Prefix CLI help and diagnostics just like other comments."""

    def _print_message(self, message, file=None):
        if message:
            for line in message.rstrip().splitlines():
                print(f"C {line}", file=file or sys.stdout)


def positive_float(text):
    value = float(text)
    if not isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return value


def test_fraction(text):
    value = positive_float(text)
    if value >= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def build_parser():
    parser = RecordArgumentParser(description=__doc__[2:].strip())
    parser.add_argument("dataset", choices=sorted(path.stem for path in DATA_DIR.glob("*.csv")))
    parser.add_argument("--test-size", type=test_fraction, default=0.2,
                        help="stratified test fraction (default: 0.2)")
    parser.add_argument("--cf-time-limit", type=positive_float, default=300.0,
                        help="elapsed solver seconds per counterfactual (default: 300)")
    parser.add_argument("--cf-samples-per-class", type=positive_int, default=100,
                        help="cap per class, reduced to the smallest test class (default: 100)")
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENTS_DIR / "solutions",
                        help="directory for <dataset>.sol (default: experiments/solutions)")
    parser.add_argument("--nn2-root", type=Path,
                        default=Path(os.environ.get("NN2_ROOT", PROJECT_ROOT.parent / "nn2")),
                        help="nn2 checkout (default: NN2_ROOT or ../nn2)")
    return parser


def library_call(function, *args, **kwargs):
    """C Capture library chatter; results below supply the P and S records."""
    output = StringIO()
    try:
        with redirect_stdout(output), redirect_stderr(output):
            return function(*args, **kwargs)
    except Exception:
        if output.getvalue():
            comment(output.getvalue())
        raise


def load_training_api(nn2_root):
    nn2_root = nn2_root.expanduser().resolve()
    if not (nn2_root / "lib" / "solver.py").is_file():
        raise FileNotFoundError(f"nn2/lib/solver.py not found under {nn2_root}; set --nn2-root")
    sys.path.insert(0, str(nn2_root))
    sys.path.insert(0, str(PROJECT_ROOT))
    # nn2 and counterX both contribute modules to lib, in either import order.
    import lib
    lib.__path__ = extend_path(lib.__path__, lib.__name__)
    from lib.solver import solve_instance
    return solve_instance


def sample_test_rows(y, test_idx, limit=100, seed=2027):
    """C Sample equally from every class using only test indices, without replacement."""
    if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit <= 0:
        raise ValueError("The per-class sample limit must be a positive integer")
    classes = np.unique(y)
    if not len(classes) or not len(test_idx):
        raise ValueError("The dataset and test set must be nonempty")
    candidates = [test_idx[y[test_idx] == label] for label in classes]
    per_class = min(limit, min(map(len, candidates)))
    if per_class == 0:
        raise ValueError("Every dataset class must occur in the test split; increase --test-size")
    rng = np.random.default_rng(seed)
    selected = np.concatenate([
        rng.choice(rows, size=per_class, replace=False) for rows in candidates
    ])
    rng.shuffle(selected)
    return selected, int(per_class)


def numeric_summary(values):
    values = [float(value) for value in values
              if isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
              and isfinite(value)]
    return {
        "count": len(values),
        "mean": fmean(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "sum": sum(values) if values else None,
    }


def summarize_counterfactuals(records):
    """C Retain measurement denominators and separate solver-reported optima from incumbents."""
    metric_names = (
        "solver_seconds", "runtime_seconds", "total_seconds", "solver_memory_mib",
        "changed_count", "objective_bound", "solver_variables", "solver_constraints",
    )
    metrics = {name: numeric_summary(row.get(name) for row in records) for name in metric_names}
    metrics["optimal_changed_count"] = numeric_summary(
        row.get("changed_count") for row in records if row.get("optimal")
    )
    statistic_names = sorted({name for row in records for name in row.get("solver_statistics", {})})
    solver_statistics = {
        name: numeric_summary(row.get("solver_statistics", {}).get(name) for row in records)
        for name in statistic_names
        if any(isinstance(row.get("solver_statistics", {}).get(name), Real)
               and not isinstance(row["solver_statistics"][name], (bool, np.bool_))
               for row in records)
    }
    solution_examples = sum(row.get("changed_count") is not None for row in records)
    return {
        "examples": len(records),
        "examples_per_class": dict(sorted(Counter(str(row["true_class"]) for row in records).items())),
        "status_counts": dict(sorted(Counter(row["status"] for row in records).items())),
        "search_status_counts": dict(Counter(row.get("search_status") for row in records)),
        "stop_cause_counts": dict(Counter(row.get("stop_cause") for row in records)),
        "solution_examples": solution_examples,
        "optimal_examples": sum(bool(row.get("optimal")) for row in records),
        "no_solution_examples": len(records) - solution_examples,
        "metrics": metrics,
        "solver_statistics": solver_statistics,
    }


def evaluate_counterfactuals(solution_path, X, y, row_ids, time_limit, seed, *, feature_domains=None):
    from lib.counterfactual_explanation import Explainer
    from lib.individual_counterfactuals import IndividualCounterfactuals

    original_digest = hashlib.sha256(solution_path.read_bytes()).digest()
    domains = feature_domains if feature_domains is not None else [{0, 1} for _ in range(X.shape[1])]
    for name, explainer_class in (("model_counterfactual", Explainer),
                                   ("individual_counterfactual", IndividualCounterfactuals)):
        records = []
        comment(f"Starting {name} evaluation on the shared balanced test sample")
        for row_id in row_ids:
            started = perf_counter()
            options = {"feature_domains": domains} if name == "individual_counterfactual" else {}
            explainer = library_call(explainer_class, solution_path, X[row_id], **options)
            result = library_call(explainer.solve, time_limit=time_limit, seed=seed)
            record = {key: value for key, value in result.items() if key != "network"}
            memory = result.get("solver_memory_bytes")
            record.update(
                row_id=int(row_id), true_class=int(y[row_id]), split="Test",
                total_seconds=perf_counter() - started,
                solver_memory_mib=None if memory is None else memory / 2**20,
            )
            records.append(record)
            emit_record("S", f"{name}.example", record)
        emit_record("S", f"{name}.summary", summarize_counterfactuals(records))
        for label in np.unique(y[row_ids]):
            class_rows = [row for row in records if row["true_class"] == label]
            emit_record("S", f"{name}.class_{label}.summary", summarize_counterfactuals(class_rows))
        if hashlib.sha256(solution_path.read_bytes()).digest() != original_digest:
            raise RuntimeError(f"{name} modified the saved solution")


def run_experiment(args):
    solve_instance = library_call(load_training_api, args.nn2_root)
    from sklearn.model_selection import train_test_split

    data_path = DATA_DIR / f"{args.dataset}.csv"
    solution_path = args.output_dir.expanduser().resolve() / f"{args.dataset}.sol"
    seed = 2027  # Reproducible splitting and counterfactual sampling; never overrides NN2.

    for name, value in {
        "dataset": args.dataset, "data_path": data_path,
        "solution_path": solution_path, "nn2_root": args.nn2_root.expanduser().resolve(),
        "test_size": args.test_size, "split_seed": seed, "counterfactual_seed": seed,
        "cf_samples_per_class": args.cf_samples_per_class, "cf_time_limit": args.cf_time_limit,
        "training_time_mode": "CPUTime", "counterfactual_time_mode": "ElapsedTime",
    }.items():
        emit_record("P", name, value)

    data = np.loadtxt(data_path, ndmin=2)
    if data.shape[1] < 2 or not np.isin(data, [0, 1]).all():
        raise ValueError("Expected a binary class column followed by binary input features")
    data = data.astype(np.int64)
    X, y = data[:, 1:], data[:, 0]
    if len(np.unique(y)) != 2:
        raise ValueError("Expected exactly two classes in the dataset")
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=args.test_size, stratify=y, random_state=seed,
    )
    cf_rows, per_class = sample_test_rows(y, test_idx, args.cf_samples_per_class, seed)
    for split, indices in (("dataset", np.arange(len(y))), ("train", train_idx), ("test", test_idx)):
        emit_record("S", f"{split}.examples", len(indices))
        emit_record("S", f"{split}.class_counts", dict(Counter(y[indices].tolist())))
    emit_record("S", "dataset.features", X.shape[1])
    emit_record("S", "counterfactual.examples_from_each_class", per_class)
    emit_record("S", "counterfactual.test_row_ids", cf_rows)

    comment("Training the model")
    started = perf_counter()
    result = library_call(solve_instance, (X[train_idx], y[train_idx]),
                          (X[test_idx], y[test_idx]))
    total_seconds = perf_counter() - started
    for name, value in result.items():
        if name in {"network", "hint_network", "parameters", "seed", "timelimit_solver", "solution_file"}:
            continue
        if name in {"statistics", "solver_stats"}:
            value = {key: item for key, item in value.items() if key != "log"}
        emit_record("S", f"training.{name}", value)
    emit_record("S", "training.total_seconds", total_seconds)
    emit_record("P", "training.resolved_parameters", result.get("parameters"))
    network = result["network"]
    if network is None:
        comment("Training returned no feasible network; counterfactual evaluation cannot run")
        emit_record("S", "training.solution_saved", False)
        emit_record("S", "experiment.status", "no_model")
        return 2

    solution_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=solution_path.parent, suffix=".sol", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        network.to_json(temporary_path)
        temporary_path.replace(solution_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    emit_record("S", "training.solution_saved", True)
    comment(f"Saved the trained model to {solution_path}")
    # NN2 exports weights/biases without its binary feature preprocessing.
    # Match the resolved training encoding when explaining the saved network.
    converted = bool(result["parameters"]["zero_to_minus_one"])
    feature_values = {-1, 1} if converted else {0, 1}
    cf_X = np.where(X == 0, -1, X) if converted else X
    domains = [feature_values.copy() for _ in range(X.shape[1])]
    emit_record("P", "counterfactual.feature_values", sorted(feature_values))
    comment(f"Counterfactual evaluation: {per_class} examples from each class")
    evaluate_counterfactuals(solution_path, cf_X, y, cf_rows, args.cf_time_limit, seed,
                            feature_domains=domains)
    emit_record("S", "experiment.status", "complete")
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return run_experiment(args)
    except KeyboardInterrupt:
        comment("Experiment interrupted")
        emit_record("S", "experiment.status", "interrupted")
        return 130
    except Exception as error:
        comment(f"{type(error).__name__}: {error}")
        emit_record("S", "experiment.status", "error")
        return 1


if __name__ == "__main__":
    sys.exit(main())
