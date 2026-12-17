"""Train the network described by a key and explain it.

--key is required and has no default. The dataset and seed come from --instance and --seed, or
else from the key's "instance" and "seed"; nn2 rejects a value given both ways. keys/ holds
settings shared by every dataset, with neither field: run.sh gives each key every dataset listed
in instances.txt and every seed. The explainers use the trained network in memory; --solution
also saves it to a file.

For a balanced sample of the full dataset (20 examples per class by default; the
run stops with an error, before training, if any class has fewer), it reports four
kinds of counterfactual explanations:
  individual:      minimize changed features for each input (Paper, Section 4).
  global:          change weights for each input separately (Paper, Section 1).
  global_multiple: one shared weight change set flips all sampled inputs together
                   in a single solver call (Paper, Section 2).
  global_budgeted: maximize the number of flipped sampled inputs using at most k
                   shared weight changes, or exactly k when requested (Section 3).
The first two methods make one solver call per example, limited by the key's
top-level "individual_time_limit" or "global_time_limit" (seconds; default 3 each).
The shared solves use "global_multiple_time_limit" and "global_budgeted_time_limit",
each defaulting to 10 seconds. "global_budgeted_k" defaults to 2, and
"global_budgeted_exact" defaults to false (at most k changes).
The corresponding --individual-time-limit, --global-time-limit,
--global-multiple-time-limit, --global-budgeted-time-limit, --global-budgeted-k,
and --[no-]global-budgeted-exact options override the key. A time limit of 0
skips its method: it is not solved and reports no S records, only a C comment
(its P record shows the 0). For N examples the
counterfactual solver budget is N x (individual limit + global limit) + both
shared solve limits, plus model building. Optimality must be proved to certify
a minimum change count or a maximum flip count.
All four methods write to the same output stream. GlobalMultiple* and
GlobalBudgeted* statistics each describe one shared solve. Their Counterfactual
records contain sampled rows, predictions, and shared weight changes. The
budgeted record also identifies flipped dataset rows; its objective bound is
an upper bound on the maximum flip count.
NetworkWeights reports the number of weight entries in the trained network,
including zero-valued weights and excluding biases; it is common to all methods.
Two independent verbosities, both 0 or 1:
  example counterfactuals: the key's top-level "verbosity" (default 0), or --verbosity,
                           which overrides it; 1 prints each example as a C comment.
  solver:                  "verbosity" inside the key's "parameters", read by nn2 only.

Run with counterX's .venv; nn2 is used in place from NN2_ROOT (default ~/git/nn2).
"""

from argparse import BooleanOptionalAction
from collections import Counter
from contextlib import contextmanager
import json
from math import inf
import os
from pathlib import Path
from statistics import fmean
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
NN2_ROOT = Path(os.environ.get("NN2_ROOT", Path.home() / "git" / "nn2")).expanduser().resolve()
if not (NN2_ROOT / "lib" / "experiment.py").is_file():
    sys.exit(f"nn2 not found: {NN2_ROOT / 'lib' / 'experiment.py'} (set NN2_ROOT)")

# Import nn2's lib package, then add counterX's explainers to the same package.
sys.path.insert(0, str(NN2_ROOT))
import lib  # noqa: E402

lib.__path__.append(str(PROJECT_ROOT / "lib"))

from lib._counterfactuals_base import read_network  # noqa: E402
from lib.experiment import _print_parameters, _unique_fields, read_dataset, run_experiment  # noqa: E402
from lib.individual_counterfactuals import IndividualCounterfactuals  # noqa: E402
from lib.global_counterfactuals_single_input import GlobalCounterfactualsSingleInput  # noqa: E402
from lib.global_counterfactuals_multiple_inputs import GlobalCounterfactualsMultipleInputs  # noqa: E402
from lib.global_counterfactuals_budgeted import GlobalCounterfactualsBudgeted  # noqa: E402
from lib.output import ProtocolArgumentParser, comment, emit_record, format_value, run_cli  # noqa: E402

# Per-input methods; each shared global model runs once over all rows below.
METHODS = (
    ("individual", "features",
     lambda solution, x, domains: IndividualCounterfactuals(solution, x, domains)),
    ("global", "weights", lambda solution, x, domains: GlobalCounterfactualsSingleInput(solution, x)),
)

# Printed as a C line at the end of each method's output, after its statistics (or its
# "Skipping" line), so the four methods are easy to tell apart in a log.
SECTION_END = "-" * 80


def use_cpoptimizer_beside_python():
    """docplex finds cpoptimizer through PATH; prefer the one in this Python's venv."""
    bin_dir = Path(sys.executable).parent
    if (bin_dir / "cpoptimizer").is_file():
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


# Top-level key fields read here, not by nn2, with the defaults used when neither the
# command line nor the key sets them.
# Each command-line option has the same name.
EXAMPLE_SETTINGS = {"verbosity": 0, "individual_time_limit": 3.0, "global_time_limit": 3.0,
                    "global_multiple_time_limit": 10.0, "global_budgeted_time_limit": 10.0,
                    "global_budgeted_k": 2, "global_budgeted_exact": False}


@contextmanager
def key_without_example_settings(key):
    """Yield (key nn2 can read, the EXAMPLE_SETTINGS fields the key sets).

    nn2 rejects top-level fields it does not know, so a key with any of these is
    rewritten without them to the system's temporary folder, never beside the original,
    and deleted afterwards. The caller passes nn2 the original key's folder as base_dir
    so relative paths resolve the same way. parameters.verbosity, nn2's solver verbosity,
    is kept.
    """
    settings = json.loads(key.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_fields)
    found = {name: settings.pop(name) for name in EXAMPLE_SETTINGS
             if isinstance(settings, dict) and name in settings}
    if not found:
        yield key, {}
        return
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix=f"{key.stem}.",
                                     suffix=".key", delete=False) as stripped:
        json.dump(settings, stripped)
    try:
        yield Path(stripped.name), found
    finally:
        os.unlink(stripped.name)


def example_settings(args, key_settings):
    """Each EXAMPLE_SETTINGS value from the command line, else the key, else its default."""
    settings = {}
    for name, default in EXAMPLE_SETTINGS.items():
        if getattr(args, name, None) is not None:
            value, source = getattr(args, name), f"--{name.replace('_', '-')}"
        else:
            value, source = key_settings.get(name, default), f"the key's {name}"
        if name == "verbosity":
            if type(value) is not int or value not in (0, 1):
                sys.exit(f"Error: {source} must be 0 or 1, not {value!r}")
        elif name == "global_budgeted_k":
            if type(value) is not int or value < 0:
                sys.exit(f"Error: {source} must be a nonnegative integer, not {value!r}")
        elif name == "global_budgeted_exact":
            if type(value) is not bool:
                sys.exit(f"Error: {source} must be true or false, not {value!r}")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < inf:
            sys.exit(f"Error: {source} must be a positive number of seconds, or 0 to skip "
                     f"that method, not {value!r}")
        else:
            value = float(value)
        settings[name] = value
    return settings


def read_full_dataset(data):
    paths = [data["instance"]] if data.get("instance") else [data["train"], data["test"]]
    parts = [read_dataset(path, data.get("label_column"))[1:] for path in paths]
    return np.concatenate([X for X, _ in parts]), np.concatenate([y for _, y in parts])


def require_examples_per_class(y, per_class):
    """Stop with an error unless every class has at least per_class examples."""
    sizes = {label: int(np.sum(y == label)) for label in np.unique(y).tolist()}
    short = [f"class {label} has {size}" for label, size in sizes.items() if size < per_class]
    if short:
        sys.exit(f"Error: {per_class} examples are needed from each class, but {', '.join(short)}")


def sample_rows(y, per_class, seed):
    """Draw per_class rows from every class, without replacement."""
    rng = np.random.default_rng(seed)
    rows = [np.sort(rng.choice(np.flatnonzero(y == label), per_class, replace=False)) for label in np.unique(y)]
    return [int(row) for row in np.concatenate(rows)]


def feature_domains(encoded, binary_columns):
    """Binary features may take either value; other features keep their observed values."""
    domains = []
    for column, values in enumerate(encoded.T):
        domain = set(values.tolist())
        if column in binary_columns:
            domain |= {-1, 1}
        elif domain <= {0, 1}:
            domain = {0, 1}
        domains.append(domain)
    return domains


def emit_statistics(prefix, records, unit):
    """Emit one S record per statistic, named prefix + statistic, e.g. IndividualOptimal.

    Solved examples have a counterfactual: its change count is minimal when Optimal
    and an upper bound when only Feasible. Unknown examples have no counterfactual
    and no infeasibility proof (e.g. the time limit ran out). SolverTime is CP
    Optimizer's solve time in seconds (one worker). A statistic over no values is NA.
    """
    changed = [record[f"changed_{unit}"] for record in records if record[f"changed_{unit}"] is not None]
    seconds = [float(record["solver_seconds"]) for record in records if record["solver_seconds"] is not None]
    statuses = Counter(record["status"] for record in records)
    unit = unit.capitalize()
    statistics = {
        "Examples": len(records),
        "Solved": len(changed),
        "Optimal": statuses["Optimal"],
        "Infeasible": statuses["Infeasible"],
        "Unknown": len(records) - len(changed) - statuses["Infeasible"],
        f"MeanChanged{unit}": fmean(changed) if changed else None,
        f"MinChanged{unit}": min(changed, default=None),
        f"MaxChanged{unit}": max(changed, default=None),
        "MeanSolverTime": fmean(seconds) if seconds else None,
        "MaxSolverTime": max(seconds, default=None),
        "TotalSolverTime": sum(seconds) if seconds else None,
    }
    for name, value in statistics.items():
        emit_record("S", f"{prefix}{name}", value)


def main(argv=None):
    parser = ProtocolArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--key", type=Path, required=True,
                        help="the experiment's key, e.g. keys/default.key (required)")
    parser.add_argument("--instance", type=Path,
                        help="the dataset, relative to the current folder; the key must then have "
                             "no instance (default: the key's instance)")
    parser.add_argument("--seed", type=int,
                        help="seed for the train/test split, training, the sampled examples and the "
                             "counterfactual solvers; the key must then have no seed "
                             "(default: the key's seed, else nn2's)")
    parser.add_argument("--solution", type=Path,
                        help="also save the trained network to this nn2 JSON file "
                             "(default: none; the explainers use the network in memory)")
    parser.add_argument("--examples-per-class", type=int, default=20,
                        help="examples sampled from each class; every class must have this many "
                             "(default: 20)")
    parser.add_argument("--individual-time-limit", type=float,
                        help="solver seconds for each individual counterfactual, i.e. each example; "
                             "0 skips them; overrides the key's individual_time_limit "
                             "(default: the key's, else 3)")
    parser.add_argument("--global-time-limit", type=float,
                        help="solver seconds for each global counterfactual, i.e. each example; "
                             "0 skips them; overrides the key's global_time_limit "
                             "(default: the key's, else 3)")
    parser.add_argument("--global-multiple-time-limit", type=float,
                        help="solver seconds for one shared global counterfactual over all sampled "
                             "inputs; 0 skips it; overrides the key's global_multiple_time_limit "
                             "(default: 10 seconds)")
    parser.add_argument("--global-budgeted-time-limit", type=float,
                        help="solver seconds for maximizing flips under a shared weight budget; "
                             "0 skips it; overrides global_budgeted_time_limit (default: 10 seconds)")
    parser.add_argument("--global-budgeted-k", type=int,
                        help="number of shared weight changes allowed by the budgeted model; "
                             "overrides global_budgeted_k (default: 2)")
    parser.add_argument("--global-budgeted-exact", action=BooleanOptionalAction, default=None,
                        help="require exactly k shared weight changes; --no-global-budgeted-exact "
                             "uses at most k; overrides global_budgeted_exact (default: false)")
    parser.add_argument("--verbosity", type=int, choices=(0, 1),
                        help="example counterfactuals: 1 prints each one as a comment; overrides the "
                             "key's top-level verbosity (default: the key's, else 0). "
                             "The solver's verbosity stays in the key's parameters")
    args = parser.parse_args(argv)
    if args.examples_per_class <= 0:
        parser.error("--examples-per-class must be positive")
    use_cpoptimizer_beside_python()

    full_dataset = []  # (X, y), read by print_parameters before training

    def print_parameters(config):
        config["key"] = str(args.key.expanduser().resolve())  # not the stripped copy
        _print_parameters(config)
        # nn2 calls this before training, so a class that is too small stops the run early.
        X, y = read_full_dataset(config["data"])
        require_examples_per_class(y, args.examples_per_class)
        full_dataset[:] = X, y

    # --instance is made absolute here, because nn2 resolves relative paths from base_dir.
    overrides = {}
    if args.instance is not None:
        overrides["instance"] = str(args.instance.expanduser().resolve())
    if args.seed is not None:
        overrides["seed"] = args.seed

    # Train exactly as nn2's experiment.py does with this key.
    with key_without_example_settings(args.key) as (key, key_settings):
        settings = example_settings(args, key_settings)
        # Relative paths in the key resolve from its own folder, as nn2 resolves them.
        result = run_experiment(key, overrides=overrides,
                                base_dir=args.key.expanduser().resolve().parent,
                                on_parameters=print_parameters)
    verbosity = settings["verbosity"]
    time_limits = {"individual": settings["individual_time_limit"],
                   "global": settings["global_time_limit"]}
    for name, value in result["statistics"].records().items():
        if value is not None:
            emit_record("S", name, value, json_quotes=True)
    classifier, config = result["classifier"], result["config"]
    if config["runner"] != "solver" or len(classifier.classes_) != 2:
        raise ValueError("The explainers need a binary network trained by the solver runner")

    # The explainers take the trained network object itself; a file is written only on request.
    network = classifier.network_
    weight_count = sum(len(row) for matrix in read_network(network)["W"] for row in matrix)
    emit_record("S", "NetworkWeights", weight_count)
    # The budget only matters when the budgeted method runs (time limit above 0).
    if settings["global_budgeted_time_limit"] and settings["global_budgeted_k"] > weight_count:
        raise ValueError(f"global_budgeted_k={settings['global_budgeted_k']} exceeds the network's "
                         f"{weight_count} weight entries")
    if args.solution is not None:
        network.to_json(args.solution)
        emit_record("P", "solution_file", str(args.solution.resolve()))
        comment(f"Saved the trained network to {args.solution}")

    X, y = full_dataset
    if X.dtype.kind not in "iu":
        raise ValueError("The explainers need integer features")
    # The network was trained on recoded inputs (binary 0 becomes -1); explain those.
    encoded = classifier._prediction_input(X)
    binary_columns = set(classifier.binary_features_.tolist())
    domains = feature_domains(encoded, binary_columns)
    rows = sample_rows(y, args.examples_per_class, config["seed"])
    predicted = classifier.predict(X[rows])
    emit_record("P", "examples_per_class", args.examples_per_class)
    emit_record("P", "individual_time_limit", time_limits["individual"])
    emit_record("P", "global_time_limit", time_limits["global"])
    emit_record("P", "global_multiple_time_limit", settings["global_multiple_time_limit"])
    for name in ("global_budgeted_time_limit", "global_budgeted_k", "global_budgeted_exact"):
        emit_record("P", name, settings[name])
    emit_record("P", "counterfactual_verbosity", verbosity)
    emit_record("S", "counterfactual_rows", rows)

    def dataset_value(column, value):
        return 0 if column in binary_columns and value == -1 else value

    def skipped(method):
        """A method whose time limit is 0 is not run; say so, and end its section, instead."""
        if settings[f"{method}_time_limit"]:
            return False
        comment(f"Skipping {method} counterfactuals: {method}_time_limit is 0")
        comment(SECTION_END)
        return True

    for method, unit, make_explainer in METHODS:
        if skipped(method):
            continue
        comment(f"Computing {method} counterfactuals: fewest changed {unit} that flip the prediction")
        records = []
        for row, label, prediction in zip(rows, y[rows], predicted):
            explainer = make_explainer(network, encoded[row].tolist(), domains)
            if classifier.classes_[explainer.original_prediction] != prediction:
                raise RuntimeError(f"Row {row}: the explained network disagrees with the trained classifier")
            outcome = explainer.solve(time_limit=time_limits[method], seed=config["seed"])
            changes = outcome["changes"]
            if changes is not None and method == "individual":
                changes = [{"feature": change["feature"],
                            "old": dataset_value(change["feature"], change["old"]),
                            "new": dataset_value(change["feature"], change["new"])} for change in changes]
            new_prediction = outcome["counterfactual_prediction"]
            record = {
                "row": row, "class": label, "prediction": prediction,
                "new_prediction": None if new_prediction is None else classifier.classes_[new_prediction],
                "status": outcome["status"], f"changed_{unit}": outcome["changed_count"],
                "changes": changes, "solver_seconds": outcome["solver_seconds"],
            }
            records.append(record)
            if verbosity == 1:
                comment(f"{method}_counterfactual.example {format_value(record, json_quotes=True)}")
        # Statistics over all sampled examples, then per class, e.g. IndividualOptimal, GlobalClass0Optimal.
        emit_statistics(method.capitalize(), records, unit)
        for label in np.unique(y[rows]):
            emit_statistics(f"{method.capitalize()}Class{label}",
                            [record for record in records if record["class"] == label], unit)
        comment(SECTION_END)

    # One shared network must flip every selected input. These are batch statistics,
    # not per-example averages or separate optimization problems for each class.
    if not skipped("global_multiple"):
        comment("Computing global_multiple counterfactual: fewest shared weight changes "
                "that flip every sampled prediction")
        explainer = GlobalCounterfactualsMultipleInputs(network, encoded[rows].tolist())
        original_predictions = classifier.classes_[np.asarray(explainer.original_predictions, dtype=int)]
        if not np.array_equal(original_predictions, predicted):
            raise RuntimeError("The explained batch network disagrees with the trained classifier")
        outcome = explainer.solve(time_limit=settings["global_multiple_time_limit"], seed=config["seed"])
        new_predictions = outcome["counterfactual_predictions"]
        if new_predictions is not None:
            new_predictions = classifier.classes_[np.asarray(new_predictions, dtype=int)].tolist()
        record = {
            "rows": rows, "classes": y[rows].tolist(), "predictions": original_predictions.tolist(),
            "new_predictions": new_predictions, "status": outcome["status"],
            "optimal": outcome["optimal"], "changed_weights": outcome["changed_count"],
            "changes": outcome["changes"], "solver_seconds": outcome["solver_seconds"],
            "objective_bound": outcome["objective_bound"],
        }
        emit_record("S", "GlobalMultipleCounterfactual", record, json_quotes=True)
        statistics = {
            "Inputs": len(rows), "Status": outcome["status"], "Optimal": outcome["optimal"],
            "ChangedWeights": outcome["changed_count"], "ObjectiveBound": outcome["objective_bound"],
            "SolverTime": outcome["solver_seconds"], "Runtime": outcome["runtime_seconds"],
            "SearchStatus": outcome["search_status"], "StopCause": outcome["stop_cause"],
        }
        for name, value in statistics.items():
            emit_record("S", f"GlobalMultiple{name}", value)
        comment(SECTION_END)

    # Reverse the shared problem: fix the change budget and maximize flipped rows.
    if not skipped("global_budgeted"):
        budget_mode = "exact" if settings["global_budgeted_exact"] else "at_most"
        comment("Computing global_budgeted counterfactual: most flipped sampled predictions "
                f"with {budget_mode} {settings['global_budgeted_k']} shared weight changes")
        explainer = GlobalCounterfactualsBudgeted(
            network, encoded[rows].tolist(), k=settings["global_budgeted_k"],
            exact=settings["global_budgeted_exact"])
        original_predictions = classifier.classes_[np.asarray(explainer.original_predictions, dtype=int)]
        if not np.array_equal(original_predictions, predicted):
            raise RuntimeError("The explained budgeted network disagrees with the trained classifier")
        outcome = explainer.solve(time_limit=settings["global_budgeted_time_limit"], seed=config["seed"])
        new_predictions = outcome["counterfactual_predictions"]
        if new_predictions is not None:
            new_predictions = classifier.classes_[np.asarray(new_predictions, dtype=int)].tolist()
        flipped_indices = outcome["flipped_indices"]
        flipped_rows = None if flipped_indices is None else [rows[index] for index in flipped_indices]
        record = {
            "rows": rows, "classes": y[rows].tolist(), "predictions": original_predictions.tolist(),
            "new_predictions": new_predictions, "status": outcome["status"],
            "optimal": outcome["optimal"], "changed_weights": outcome["changed_count"],
            "changes": outcome["changes"], "solver_seconds": outcome["solver_seconds"],
            "runtime_seconds": outcome["runtime_seconds"], "objective_bound": outcome["objective_bound"],
            "weight_budget": settings["global_budgeted_k"], "exact_budget": settings["global_budgeted_exact"],
            "flipped_count": outcome["flipped_count"], "flipped_indices": flipped_indices,
            "flipped_rows": flipped_rows,
        }
        emit_record("S", "GlobalBudgetedCounterfactual", record, json_quotes=True)
        statistics = {
            "Inputs": len(rows), "Status": outcome["status"], "Optimal": outcome["optimal"],
            "WeightBudget": settings["global_budgeted_k"], "BudgetMode": budget_mode,
            "FlippedInputs": outcome["flipped_count"],
            "FlipRate": None if outcome["flipped_count"] is None else outcome["flipped_count"] / len(rows),
            "ChangedWeights": outcome["changed_count"], "ObjectiveBound": outcome["objective_bound"],
            "SolverTime": outcome["solver_seconds"], "Runtime": outcome["runtime_seconds"],
            "SearchStatus": outcome["search_status"], "StopCause": outcome["stop_cause"],
        }
        for name, value in statistics.items():
            emit_record("S", f"GlobalBudgeted{name}", value)
        comment(SECTION_END)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
