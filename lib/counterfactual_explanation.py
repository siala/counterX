"""Flip one prediction by changing as few ternary network weights as possible.

Usage:
    from lib.counterfactual_explanation import Explainer

    explainer = Explainer("examples/anneal/anneal.sol", x, verbosity=0)
    result = explainer.solve(time_limit=300)

The solution is nn2 JSON: a .sol path, the JSON data itself, or the trained nn2
network object (e.g. classifier.network_), so nothing has to be written to disk.
Input features and biases stay fixed. Only binary,
single-output threshold networks with integer inputs are supported.
verbosity=1 prints CP Optimizer's search log to standard output during solve;
verbosity=0 (the default) keeps the solver quiet.
"""

from collections.abc import Mapping
from copy import deepcopy
import json
from math import isfinite
from numbers import Integral, Real
from os import PathLike
import sys
from time import perf_counter

from docplex.cp.expression import INT_MAX
from docplex.cp.model import CpoModel


def _network_json(network):
    """The nn2 JSON that FixedNeuralNetworks.to_json would write, built in memory."""
    data = {
        "L": network.L,
        "d": network.d,
        "n": [network.n[ell] for ell in range(network.L + 2)],
        "W": [[[network.W[ell][k][j] for j in network.N[ell + 1]] for k in network.N[ell]]
              for ell in range(network.L + 1)],
        "b": [[network.b[ell][j] for j in network.N[ell]] for ell in range(1, network.L + 2)],
    }
    if network.classes is not None:
        data["classes"] = list(network.classes)
    if network.low_activation:
        data["low_activation"] = network.low_activation
    if network.input_decimals is not None:
        data["input_decimals"] = network.input_decimals
    if network.head != "threshold":
        data["head"] = network.head
    return data


def read_network(solution):
    """Return nn2 JSON network data from a .sol path, a mapping, or a trained nn2 network.

    A mapping or network object goes through JSON, so it yields exactly the values
    that saving it to a .sol file and reading it back would.
    """
    if isinstance(solution, (str, PathLike)):
        with open(solution, encoding="utf-8-sig") as source:
            return json.load(source)
    if isinstance(solution, Mapping):
        data = solution
    elif all(hasattr(solution, name) for name in ("W", "b", "N", "L")):
        data = _network_json(solution)
    else:
        raise TypeError("solution must be a .sol path, nn2 JSON data, or a trained nn2 network")
    return json.loads(json.dumps(data))


class _CounterfactualBase:
    """Shared saved-network semantics and solver reporting for the explainers."""

    def __init__(self, solution, X, verbosity=0):
        if (isinstance(verbosity, bool) or not isinstance(verbosity, Integral)
                or verbosity not in (0, 1)):
            raise ValueError("verbosity must be 0 or 1")
        self.verbosity = int(verbosity)
        self.original = read_network(solution)
        self._validate_network()
        self.X = self._validated_input(X)

    def _validated_input(self, X):
        """Copy a single vector of integer feature coordinates."""
        try:
            values = list(X)
        except TypeError as error:
            raise ValueError("X must be a one-dimensional sequence of integer features") from error
        if len(values) != self.n[0]:
            raise ValueError(f"X must contain exactly {self.n[0]} features, without the class label")
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
            raise ValueError("X must be a one-dimensional sequence of integer features")
        return [int(v) for v in values]

    def _validate_network(self):
        """Read nn2's dense source-by-destination weight format without importing nn2."""
        if not isinstance(self.original, dict):
            raise ValueError("The solution must be a JSON object")
        self.original_weights = self.original.get("W")
        self.biases = self.original.get("b")
        if (not isinstance(self.original_weights, list) or not self.original_weights
                or not isinstance(self.biases, list)
                or len(self.original_weights) != len(self.biases)):
            raise ValueError("Provide equally many nonempty W matrices and b vectors")
        self.n = []
        for layer, (matrix, biases) in enumerate(zip(self.original_weights, self.biases)):
            if (not isinstance(matrix, list) or not matrix
                    or not isinstance(biases, list) or not biases):
                raise ValueError("Every layer must have nonempty weights and biases")
            if layer == 0:
                self.n.append(len(matrix))
            if len(matrix) != self.n[-1]:
                raise ValueError(f"W[{layer}] has an inconsistent input width")
            for row in matrix:
                if not isinstance(row, list) or len(row) != len(biases):
                    raise ValueError(f"W[{layer}] must be source-by-destination")
                if any(type(w) is not int or w not in (-1, 0, 1) for w in row):
                    raise ValueError("All original weights must belong to {-1, 0, 1}")
            if any(type(b) is not int for b in biases):
                raise ValueError("All biases must be integers")
            self.n.append(len(biases))
        if self.n[-1] != 1 or self.original.get("head", "threshold") != "threshold":
            raise ValueError("Only single-output binary threshold networks are supported")
        self.low_activation = self.original.get("low_activation", 0)
        if type(self.low_activation) is not int or self.low_activation not in (-1, 0):
            raise ValueError("low_activation must be -1 or 0")
        self.classes = self.original.get("classes", [0, 1])
        if (not isinstance(self.classes, list) or len(self.classes) != 2
                or any(type(c) is not int for c in self.classes)
                or self.classes[0] == self.classes[1]):
            raise ValueError("classes must contain two distinct integer labels")
        if self.original.get("input_decimals") is not None:
            raise ValueError("Fixed-point input_decimals networks are not supported")
        for name, expected in (("n", self.n), ("d", self.n[0]), ("L", len(self.n) - 2)):
            if name in self.original and self.original[name] != expected:
                raise ValueError(f"Solution metadata {name!r} disagrees with W and b")

    def _predict(self, X, weights=None):
        """Evaluate X using Python integer arithmetic and fixed biases."""
        previous = X
        for matrix, biases in zip(self.original_weights if weights is None else weights, self.biases):
            previous = [
                1 if sum(matrix[k][j] * value for k, value in enumerate(previous)) + bias >= 0
                else self.low_activation
                for j, bias in enumerate(biases)
            ]
        return self.classes[int(previous[0] == 1)]

    def _solve(self, time_limit, *, seed, execfile):
        """Solve with the model's tolerances and guard solution extraction."""
        if (isinstance(time_limit, bool) or not isinstance(time_limit, Real)
                or not isfinite(time_limit) or time_limit <= 0):
            raise ValueError("time_limit must be a finite positive number of seconds")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**31:
            raise ValueError("seed must be an integer in [0, 2**31)")
        options = dict(TimeLimit=float(time_limit), TimeMode="ElapsedTime", Workers=1,
                       RandomSeed=int(seed), LogVerbosity="Normal" if self.verbosity else "Quiet")
        if self.verbosity:
            options["log_output"] = sys.stdout  # the current stream, even when redirected
        if execfile is not None:
            options["execfile"] = str(execfile)
        started = perf_counter()
        solution = self.model.solve(**options)
        runtime = perf_counter() - started
        feasible = solution.is_solution() and solution.get_solve_status() in ("Feasible", "Optimal")
        bounds = solution.get_objective_bounds()
        solver_statistics = dict(solution.get_solver_infos())
        result = {
            "status": solution.get_solve_status(),
            "search_status": solution.get_search_status(),
            "stop_cause": solution.get_stop_cause(),
            "optimal": solution.get_solve_status() == "Optimal",
            "changed_count": None,
            "changes": None,
            "objective_bound": bounds[0] if bounds and isfinite(bounds[0]) else None,
            "solver_seconds": solution.get_solve_time(),
            "runtime_seconds": runtime,
            "solver_version": solution.get_process_infos().get_solver_version(),
            "solver_variables": solver_statistics.get("NumberOfVariables"),
            "solver_constraints": solver_statistics.get("NumberOfConstraints"),
            "solver_memory_bytes": solver_statistics.get("MemoryUsage"),
            "solver_statistics": solver_statistics,
        }
        return solution if feasible else None, result


class _WeightCounterfactualBase(_CounterfactualBase):
    """One set of weight decisions, with a forward pass for each fixed input."""

    def _build_weight_constraints(self, inputs, *, name):
        """Build shared weight decisions and every forward pass, without an objective."""
        # All potential scores must fit CP Optimizer's exact integer range.
        input_bound = max(sum(abs(v) for v in x) for x in inputs)
        for layer, biases in enumerate(self.biases):
            bound = input_bound if layer == 0 else self.n[layer]
            if bound + max(abs(b) for b in biases) > INT_MAX:
                raise ValueError("Inputs and biases exceed CP Optimizer's exact integer range")

        self.model = CpoModel(name=name)
        self.weights, self.changed, self.activations = [], [], []
        for layer, matrix in enumerate(self.original_weights):
            weights, changes = [], []
            for source, row in enumerate(matrix):
                weight_row, change_row = [], []
                for destination, original_weight in enumerate(row):
                    suffix = f"{layer}_{source}_{destination}"
                    weight = self.model.integer_var(-1, 1, name=f"w_{suffix}")
                    changed = self.model.binary_var(name=f"changed_{suffix}")
                    self.model.add(changed == (weight != original_weight))
                    weight_row.append(weight)
                    change_row.append(changed)
                weights.append(weight_row)
                changes.append(change_row)
            self.weights.append(weights)
            self.changed.append(changes)

        for sample, x in enumerate(inputs):
            previous = x
            sample_activations = []
            for layer, weights in enumerate(self.weights):
                activations = []
                for destination, bias in enumerate(self.biases[layer]):
                    score = self.model.sum(
                        weights[source][destination] * value
                        for source, value in enumerate(previous)
                    ) + bias
                    activation = self.model.integer_var(
                        domain=[self.low_activation, 1],
                        name=f"a_{sample}_{layer}_{destination}"
                    )
                    self.model.add((activation == 1) == (score >= 0))
                    activations.append(activation)
                sample_activations.append(activations)
                previous = activations
            self.activations.append(sample_activations)

        # A weight is counted once, irrespective of how many inputs it affects.
        self.change_count = self.model.sum(
            flag for layer in self.changed for row in layer for flag in row
        )

    def _build_weight_model(self, inputs, predictions, *, name):
        """Require every prediction to flip and minimize the shared change count."""
        self._build_weight_constraints(inputs, name=name)
        for activations, prediction in zip(self.activations, predictions):
            original_bit = int(prediction == self.classes[1])
            self.model.add((activations[-1][0] == 1) == (1 - original_bit))
        self.model.add(self.model.minimize(self.change_count))

    def _weight_solution(self, solution, *, check_change_objective=True):
        """Extract weights and recount changes; check the objective when it counts changes."""
        weights = [[[int(solution[w]) for w in row] for row in layer] for layer in self.weights]
        changes = []
        for layer, matrix in enumerate(weights):
            for source, row in enumerate(matrix):
                for destination, new_weight in enumerate(row):
                    old_weight = self.original_weights[layer][source][destination]
                    if new_weight not in (-1, 0, 1):
                        raise AssertionError("Solver returned a non-ternary weight")
                    if old_weight != new_weight:
                        changes.append(dict(layer=layer, source=source, destination=destination,
                                            old=old_weight, new=new_weight))
        if check_change_objective and len(changes) != int(solution.get_objective_values()[0]):
            raise AssertionError("Changed-weight count disagrees with the CP objective")
        network = deepcopy(self.original)
        network["W"] = weights
        return dict(changed_count=len(changes), changes=changes, network=network)


class Explainer(_WeightCounterfactualBase):
    """Construct the weight counterfactual for one feature vector (without its label).

    verbosity=1 prints CP Optimizer's search log during solve (default 0: quiet).
    """

    def __init__(self, solution, X, *, verbosity=0):
        super().__init__(solution, X, verbosity)
        self.original_prediction = self.predict()
        self._build_weight_model([self.X], [self.original_prediction],
                                 name="counterfactual_explanation")
        # Preserve the single-input explainer's layer-by-neuron activation layout.
        self.activations = self.activations[0]

    def predict(self, weights=None):
        """Evaluate this fixed X using Python integer arithmetic and fixed biases."""
        return self._predict(self.X, weights)

    def solve(self, time_limit=300, *, seed=2027, execfile=None):
        """Return status, predictions, changed weights, timing, and a new network JSON.

        Indices in changes are zero-based (layer, source, destination). The time
        limit is solver elapsed time; runtime_seconds measures the whole solve call.
        solver_variables/solver_constraints are CP Optimizer's reported model counts;
        solver_memory_bytes is its MemoryUsage statistic, not Python process memory.
        search_status describes search completion separately from solution status.
        Missing solver statistics remain None.
        Status='Optimal' certifies optimality under CP Optimizer's default tolerances.
        For integer change counts, a tolerance below one implies an exact minimum.
        Infeasible or interrupted searches without a solution return None values.
        """
        solution, result = self._solve(time_limit, seed=seed, execfile=execfile)
        result.update(original_prediction=self.original_prediction,
                      counterfactual_prediction=None, network=None)
        if solution is None:
            return result

        candidate = self._weight_solution(solution)
        prediction = self.predict(candidate["network"]["W"])
        if prediction == self.original_prediction:
            raise AssertionError("Returned network does not flip the original prediction")
        result.update(candidate, counterfactual_prediction=prediction)
        return result
