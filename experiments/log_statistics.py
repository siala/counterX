"""Read experiment logs and calculate statistics without solver dependencies.

Each log record is ``P name JSON`` (parameter), ``S name JSON`` (statistic),
or ``C text`` (comment). Repeated dataset parameters delimit independent runs;
only the latest run is retained. Per-example records are authoritative whenever
present. Summary-only input preserves logged aggregates but cannot supply
quantiles or paired comparisons.

Rates are fractions and missing measurements are None, never zero. Counterfactual
solution counts require a finite, nonnegative integer changed_count and, when
provided, a Feasible or Optimal status. Optimal results are
separated from feasible incumbents. Model changes count weights; individual
changes count encoded input coordinates. Neither is a causal importance measure.
Timing summaries include unsuccessful attempts. Memory summaries are per-solve
measurements, not the memory footprint of the whole experiment.
"""

from collections import Counter
import json
from math import floor, isfinite
from pathlib import Path
from statistics import fmean


METHODS = ("model_counterfactual", "individual_counterfactual")
SUMMARY_FIELDS = ("count", "mean", "median", "q1", "q3", "p95", "min", "max", "sum")
TIMEOUT_CAUSES = {
    "timelimit", "timelimitexceeded", "timelimitreached",
    "searchstoppedbytimelimit", "searchstoppedbylimit",
}


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if isfinite(value):
                return float(value)
        except (OverflowError, TypeError):
            pass
    return None


def _count(value):
    number = _number(value)
    return int(number) if number is not None and number >= 0 and number.is_integer() else None


def _nonnegative(value):
    number = _number(value)
    return number if number is not None and number >= 0 else None


def _probability(value):
    number = _number(value)
    return number if number is not None and 0 <= number <= 1 else None


def _quantile(values, probability):
    position = (len(values) - 1) * probability
    low = floor(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def numeric_summary(values):
    """Finite numeric measurements with linearly interpolated sample quantiles.

    Null, booleans, strings, infinities and NaNs are excluded. ``count`` is the
    denominator for all statistics; an empty sample has null values including sum.
    """
    values = sorted(number for value in values if (number := _number(value)) is not None)
    if not values:
        return {key: 0 if key == "count" else None for key in SUMMARY_FIELDS}
    return {
        "count": len(values), "mean": fmean(values),
        "median": _quantile(values, 0.5), "q1": _quantile(values, 0.25),
        "q3": _quantile(values, 0.75), "p95": _quantile(values, 0.95),
        "min": values[0], "max": values[-1], "sum": sum(values),
    }


def _row_key(row):
    value = row.get("row_id")
    if value is None or isinstance(value, (dict, list, bool)):
        return None
    if isinstance(value, (int, float)):
        value = _count(value)
        if value is None:
            return None
    return json.dumps(value, sort_keys=True)


def _reject_constant(value):
    raise ValueError(f"non-JSON constant {value}")


def read_log(path):
    """Return the latest structured run in path, retaining recoverable warnings.

    The result has dataset, source, parameters, statistics, examples, warnings,
    and comments keys. Duplicate per-method row IDs retain their last record.
    Empty files and files without experiment records raise ValueError.
    """
    path = Path(path)
    parameters, statistics = {}, {}
    examples = {method: [] for method in METHODS}
    warnings, comments = [], []
    run_count = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            text = line.rstrip("\r\n")
            if text == "C" or text.startswith("C "):
                comments.append(text[2:] if len(text) > 1 else "")
                continue
            if not (text.startswith("P ") or text.startswith("S ")):
                continue
            try:
                prefix, name, payload = text.split(" ", 2)
                value = json.loads(payload, parse_constant=_reject_constant)
            except (ValueError, json.JSONDecodeError) as error:
                warnings.append(f"Line {line_number}: malformed structured record skipped ({error}).")
                continue
            if prefix == "P" and name == "dataset":
                run_count += 1
                if run_count > 1:
                    parameters, statistics = {}, {}
                    examples = {method: [] for method in METHODS}
                    warnings, comments = [], []
            if prefix == "P":
                parameters[name] = value
            elif name in {f"{method}.example" for method in METHODS}:
                method = name.removesuffix(".example")
                if isinstance(value, dict):
                    examples[method].append(value)
                else:
                    warnings.append(f"Line {line_number}: {name} is not an object and was skipped.")
            else:
                statistics[name] = value
    relevant = "dataset" in parameters or any(
        key.startswith(("dataset.", "training.", "counterfactual.", *METHODS))
        or key == "experiment.status" for key in statistics
    ) or any(examples.values())
    if not relevant:
        raise ValueError(f"{path}: no experiment records found")
    if run_count > 1:
        warnings.insert(0, f"Found {run_count} runs; reporting only the latest run.")
    for method, records in examples.items():
        retained, seen, duplicates = [], set(), 0
        for row in reversed(records):
            key = _row_key(row)
            if key is not None and key in seen:
                duplicates += 1
                continue
            if key is not None:
                seen.add(key)
            retained.append(row)
        examples[method] = list(reversed(retained))
        if duplicates:
            warnings.append(f"{method}: {duplicates} duplicate row_id record(s); retained the last occurrence.")
    dataset = parameters.get("dataset")
    return {
        "dataset": dataset if isinstance(dataset, str) and dataset else path.stem,
        "source": str(path.resolve()), "parameters": parameters,
        "statistics": statistics, "examples": examples,
        "warnings": warnings, "comments": comments,
    }


def _status(row):
    status = row.get("status")
    if status is None and row.get("optimal") is True:
        return "optimal"
    return str(status or "Unknown").casefold()


def _has_solution(row):
    count = _count(row.get("changed_count"))
    status_ok = row.get("status") is None or _status(row) in {"optimal", "feasible"}
    return count is not None and status_ok


def is_optimal_result(row):
    """Whether a record has a valid count and solver-reported optimal status."""
    return _has_solution(row) and _status(row) == "optimal"


def _timeout(cause):
    return "".join(character for character in str(cause).casefold() if character.isalnum()) in TIMEOUT_CAUSES


def _rates(counts, denominator):
    return {key: value / denominator if denominator and value is not None else None
            for key, value in counts.items()}


def _frequency(records, method):
    frequency = Counter()
    for row in records:
        if not _has_solution(row) or not isinstance(row.get("changes"), list):
            continue
        labels = set()
        for change in row["changes"]:
            if not isinstance(change, dict):
                continue
            if method == "individual_counterfactual" and "feature" in change:
                labels.add(f"Feature {change['feature']}")
            elif method == "model_counterfactual" and all(key in change for key in ("layer", "source", "destination")):
                labels.add(f"w[{change['layer']},{change['source']},{change['destination']}]")
        frequency.update(labels)
    return [{"label": label, "count": count}
            for label, count in sorted(frequency.items(), key=lambda item: (-item[1], item[0]))]


def _aggregate(records, method, planned=None):
    solutions = [row for row in records if _has_solution(row)]
    optimal = [row for row in solutions if is_optimal_result(row)]
    feasible = [row for row in solutions if _status(row) != "optimal"]
    infeasible = sum(not _has_solution(row) and _status(row) == "infeasible" for row in records)
    counts = {
        "solution": len(solutions), "optimal": len(optimal), "feasible": len(feasible),
        "infeasible": infeasible, "unresolved": len(records) - len(solutions) - infeasible,
        "timeout": sum(_timeout(row.get("stop_cause")) for row in records),
    }
    peak_values = []
    for row in records:
        solver = row.get("solver_statistics")
        peak = _nonnegative(solver.get("PeakMemoryUsage")) if isinstance(solver, dict) else None
        peak_values.append(peak / 2**20 if peak is not None else None)
    gaps = []
    for row in feasible:
        bound = _number(row.get("objective_bound"))
        value = _number(row.get("changed_count"))
        if bound is not None and value is not None and bound <= value + 1e-8:
            gaps.append(max(0.0, value - bound))
    return {
        "source": "examples" if records else "missing", "recorded": len(records), "planned": planned,
        "counts": counts, "rates": _rates(counts, len(records)),
        "status_counts": dict(sorted(Counter(str(row.get("status") or "Unknown") for row in records).items())),
        "stop_cause_counts": dict(sorted(Counter(str(row.get("stop_cause") or "Unknown") for row in records).items())),
        "changes": {
            "all": numeric_summary(row.get("changed_count") for row in solutions),
            "optimal": numeric_summary(row.get("changed_count") for row in optimal),
            "feasible": numeric_summary(row.get("changed_count") for row in feasible),
            "optimal_le1_rate": sum(row["changed_count"] <= 1 for row in optimal) / len(optimal) if optimal else None,
            "optimal_le2_rate": sum(row["changed_count"] <= 2 for row in optimal) / len(optimal) if optimal else None,
        },
        "timing": {key: numeric_summary(_nonnegative(row.get(key)) for row in records)
                   for key in ("total_seconds", "solver_seconds", "runtime_seconds")},
        "memory": {"solver_memory_mib": numeric_summary(_nonnegative(row.get("solver_memory_mib")) for row in records),
                   "peak_memory_mib": numeric_summary(peak_values)},
        "gaps": numeric_summary(gaps), "change_frequency": _frequency(records, method),
    }


def _logged_numeric(summary, scale=1):
    result = numeric_summary([])
    if not isinstance(summary, dict):
        return result
    result["count"] = _count(summary.get("count")) or 0
    for key in ("mean", "min", "max", "sum"):
        value = _nonnegative(summary.get(key))
        result[key] = value * scale if value is not None else None
    return result


def _summary_aggregate(summary, method, planned=None):
    result = _aggregate([], method, planned)
    result["source"] = "summary"
    recorded = _count(summary.get("examples"))
    result["recorded"] = recorded
    statuses = summary.get("status_counts")
    statuses = {str(key): _count(value) for key, value in statuses.items()} if isinstance(statuses, dict) else {}
    statuses = {key: value for key, value in statuses.items() if value is not None}
    stops = summary.get("stop_cause_counts")
    stops = {str(key): _count(value) for key, value in stops.items()} if isinstance(stops, dict) else {}
    stops = {key: value for key, value in stops.items() if value is not None}
    result["status_counts"], result["stop_cause_counts"] = statuses, stops
    normalized = Counter()
    for key, value in statuses.items():
        normalized[key.casefold()] += value
    status_complete = recorded is not None and sum(statuses.values()) == recorded
    solution = _count(summary.get("solution_examples"))
    optimal = _count(summary.get("optimal_examples"))
    if solution is None and status_complete:
        solution = normalized["optimal"] + normalized["feasible"]
    if optimal is None and status_complete:
        optimal = normalized["optimal"]
    feasible = max(0, solution - optimal) if solution is not None and optimal is not None else None
    infeasible = normalized["infeasible"] if status_complete else None
    unresolved = max(0, recorded - solution - infeasible) if None not in (recorded, solution, infeasible) else None
    timeout = sum(value for key, value in stops.items() if _timeout(key)) if stops else None
    counts = dict(solution=solution, optimal=optimal, feasible=feasible,
                  infeasible=infeasible, unresolved=unresolved, timeout=timeout)
    result["counts"], result["rates"] = counts, _rates(counts, recorded)
    metrics = summary.get("metrics") if isinstance(summary.get("metrics"), dict) else {}
    result["changes"]["all"] = _logged_numeric(metrics.get("changed_count"))
    result["changes"]["optimal"] = _logged_numeric(metrics.get("optimal_changed_count"))
    for key in result["timing"]:
        result["timing"][key] = _logged_numeric(metrics.get(key))
    result["memory"]["solver_memory_mib"] = _logged_numeric(metrics.get("solver_memory_mib"))
    solver = summary.get("solver_statistics") if isinstance(summary.get("solver_statistics"), dict) else {}
    result["memory"]["peak_memory_mib"] = _logged_numeric(solver.get("PeakMemoryUsage"), 1 / 2**20)
    return result


def _class_accuracies(value, confusion):
    if isinstance(value, list):
        return [_probability(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _probability(item) for key, item in value.items()}
    if isinstance(confusion, list):
        result = []
        for index, row in enumerate(confusion):
            if not isinstance(row, list) or index >= len(row):
                return None
            values = [_number(item) for item in row]
            if any(item is None or item < 0 for item in values):
                return None
            total = sum(values)
            result.append(values[index] / total if total else None)
        return result
    return None


def _record_warnings(records, method):
    """Summarize malformed measurements without flooding reports per row."""
    issues = Counter()
    for row in records:
        value = row.get("changed_count")
        if value is not None:
            if _count(value) is None:
                issues["invalid changed_count (requires a nonnegative integer)"] += 1
            elif row.get("status") is not None and _status(row) not in {"optimal", "feasible"}:
                issues["changed_count inconsistent with solve status"] += 1
        elif _status(row) in {"optimal", "feasible"}:
            issues["solution status without changed_count"] += 1
        for field in ("total_seconds", "solver_seconds", "runtime_seconds", "solver_memory_mib"):
            if row.get(field) is not None and _nonnegative(row[field]) is None:
                issues[f"invalid {field}"] += 1
        solver = row.get("solver_statistics")
        if isinstance(solver, dict) and solver.get("PeakMemoryUsage") is not None and _nonnegative(solver["PeakMemoryUsage"]) is None:
            issues["invalid PeakMemoryUsage"] += 1
        if _row_key(row) is None:
            issues["missing or invalid row_id"] += 1
    return [f"{method}: {count} record(s) with {issue}; excluded from the affected metric."
            for issue, count in sorted(issues.items())]


def analyze_log(log):
    """Return report-ready context, predictive, methods, pairing and warnings.

    Counterfactual outcome rates use recorded attempts as denominator. Optimal
    change rates use only optimal solutions. Balanced predictive accuracy uses
    equally weighted class accuracies, while train/test accuracy comes from full
    splits. ``SearchStoppedByLimit`` counts as a timeout because the runner sets
    a time limit; the original stop-cause counts remain available for inspection.
    """
    parameters, statistics = log["parameters"], log["statistics"]
    warnings = list(log.get("warnings", []))
    class_counts = statistics.get("dataset.class_counts")
    class_counts = class_counts if isinstance(class_counts, dict) else {}
    planned_rows = statistics.get("counterfactual.test_row_ids")
    per_class = _count(statistics.get("counterfactual.examples_from_each_class"))
    planned = len(planned_rows) if isinstance(planned_rows, list) else None
    planned_keys = None
    if isinstance(planned_rows, list):
        planned_keys = {key for value in planned_rows if (key := _row_key({"row_id": value})) is not None}
        if len(planned_keys) != len(planned_rows):
            warnings.append("Planned counterfactual row IDs contain duplicates or invalid values; planned count uses unique valid IDs.")
            planned = len(planned_keys)
    if planned is None and per_class is not None and class_counts:
        planned = per_class * len(class_counts)
    status = statistics.get("experiment.status")
    status = status if isinstance(status, str) and status else "incomplete"
    context = {
        "dataset": log["dataset"], "source": log["source"], "status": status,
        "planned": planned, "examples": _count(statistics.get("dataset.examples")),
        "features": _count(statistics.get("dataset.features")),
        "train_examples": _count(statistics.get("train.examples")),
        "test_examples": _count(statistics.get("test.examples")),
        "class_counts": class_counts,
        "train_class_counts": statistics.get("train.class_counts", {}),
        "test_class_counts": statistics.get("test.class_counts", {}),
        "cf_per_class": per_class, "cf_time_limit": _nonnegative(parameters.get("cf_time_limit")),
    }
    predictive = {key: _probability(statistics.get(f"training.{key}"))
                  for key in ("train_accuracy", "test_accuracy", "test_worst_class_accuracy")}
    for split in ("train", "test"):
        confusion = statistics.get(f"training.{split}_confusion")
        predictive[f"{split}_confusion"] = confusion
        predictive[f"{split}_class_accuracy"] = _class_accuracies(
            statistics.get(f"training.{split}_class_accuracy"), confusion)
    class_accuracy = predictive["test_class_accuracy"]
    values = list(class_accuracy.values()) if isinstance(class_accuracy, dict) else class_accuracy
    known_classes = bool(values) and all(value is not None for value in values)
    if class_counts and values is not None and len(values) != len(class_counts):
        known_classes = False
        warnings.append("Test class accuracy does not cover every dataset class; balanced accuracy is unavailable.")
    if isinstance(class_accuracy, dict) and class_counts and set(class_accuracy) != set(map(str, class_counts)):
        known_classes = False
    predictive["test_balanced_accuracy"] = fmean(values) if known_classes else None
    if predictive["test_worst_class_accuracy"] is None and known_classes:
        predictive["test_worst_class_accuracy"] = min(values)
    train, test = predictive["train_accuracy"], predictive["test_accuracy"]
    predictive["generalization_gap"] = train - test if train is not None and test is not None else None
    predictive["training_seconds"] = _nonnegative(statistics.get("training.total_seconds"))
    predictive["training_status"] = statistics.get("training.solver_status")
    methods = {}
    for method in METHODS:
        records = log["examples"].get(method, [])
        summary = statistics.get(f"{method}.summary")
        if records:
            warnings.extend(_record_warnings(records, method))
            if planned_keys is not None:
                unexpected = sum((key := _row_key(row)) is not None and key not in planned_keys for row in records)
                if unexpected:
                    warnings.append(f"{method}: {unexpected} recorded row_id(s) are outside the planned sample; results retain these recorded cases.")
            aggregate = _aggregate(records, method, planned)
            if isinstance(summary, dict):
                expected = _count(summary.get("examples"))
                if expected is not None and expected != len(records):
                    warnings.append(f"{method}: summary reports {expected} examples but {len(records)} unique records are available; using records.")
                for source_key, count_key in (("solution_examples", "solution"), ("optimal_examples", "optimal")):
                    expected = _count(summary.get(source_key))
                    if expected is not None and expected != aggregate["counts"][count_key]:
                        warnings.append(f"{method}: logged {source_key} disagrees with example records; using records.")
            groups = {}
            for row in records:
                label = str(row.get("true_class", "Unknown"))
                groups.setdefault(label, []).append(row)
            aggregate["by_class"] = {label: _aggregate(rows, method) for label, rows in sorted(groups.items())}
            correctness = {"correct": [], "incorrect": []}
            for row in records:
                if row.get("original_prediction") is not None and row.get("true_class") is not None:
                    group = "correct" if row["original_prediction"] == row["true_class"] else "incorrect"
                    correctness[group].append(row)
            aggregate["by_correctness"] = {label: _aggregate(rows, method) for label, rows in correctness.items()}
        elif isinstance(summary, dict):
            aggregate = _summary_aggregate(summary, method, planned)
            aggregate["by_class"] = {}
            prefix = f"{method}.class_"
            for name, value in statistics.items():
                if name.startswith(prefix) and name.endswith(".summary") and isinstance(value, dict):
                    label = name[len(prefix):-len(".summary")]
                    aggregate["by_class"][label] = _summary_aggregate(value, method)
            aggregate["by_correctness"] = {}
            warnings.append(f"{method}: summary-only log; quantiles, change frequencies, correctness groups and paired comparisons are unavailable.")
        else:
            aggregate = _aggregate([], method, planned)
            aggregate["by_class"], aggregate["by_correctness"] = {}, {}
        recorded = aggregate["recorded"]
        if planned is not None and recorded is not None and recorded != planned:
            warnings.append(f"{method}: {recorded} of {planned} planned examples recorded (run status: {status}).")
        methods[method] = aggregate
    if status == "incomplete":
        warnings.append("No terminal experiment.status record; the run may still be running or may have stopped before completion.")
    sets = [{key for row in log["examples"].get(method, []) if (key := _row_key(row)) is not None}
            for method in METHODS]
    pairing = {
        "paired_rows": len(sets[0] & sets[1]),
        "model_only_rows": len(sets[0] - sets[1]),
        "individual_only_rows": len(sets[1] - sets[0]),
    }
    if any(method["source"] == "summary" for method in methods.values()) or any(
        _row_key(row) is None for method in METHODS for row in log["examples"].get(method, [])
    ):
        pairing = dict.fromkeys(pairing)
    return {"context": context, "predictive": predictive, "methods": methods,
            "pairing": pairing, "warnings": list(dict.fromkeys(warnings))}
