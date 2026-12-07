"""Find a prediction flip with the minimum number of changed input features.

Usage:
    from lib.individual_counterfactuals import IndividualCounterfactuals

    explainer = IndividualCounterfactuals(
        "examples/anneal/anneal.sol", x, feature_domains=[{0, 1}] * len(x), verbosity=0
    )
    result = explainer.solve(time_limit=300)
    x_prime = result["counterfactual_input"]

This implements Section 4 of Paper/paper.tex using DOcplex CP / CP Optimizer.
The saved network stays fixed. Domains are supplied explicitly, and every
changed input coordinate costs one, regardless of the magnitude of the change.
"""

from collections.abc import Collection, Mapping
from numbers import Integral

from docplex.cp.expression import INT_MAX, INT_MIN
from docplex.cp.model import CpoModel

from ._counterfactuals_base import _CounterfactualBase


class IndividualCounterfactuals(_CounterfactualBase):
    """Minimize feature Hamming distance from X under a fixed binary network.

    solution is a .sol path, nn2 JSON data or a trained nn2 network, as for
    GlobalCounterfactualsSingleInput. X is an integer feature vector without its class label.
    feature_domains supplies one finite
    collection of allowed integers per coordinate, each containing X[i]. A
    tuple such as (0, 2) allows exactly those two values; use range(0, 3) for
    the inclusive interval 0..2. Unit-step ranges are represented compactly.
    Use {X[i]} for an immutable feature. Continuous inputs are not discretized.

    Both saved activation conventions (low_activation=-1 or 0) and arbitrary
    pairs of integer class labels are respected, as in the existing explainer.

    verbosity=1 prints CP Optimizer's search log during solve (default 0: quiet).
    """

    def __init__(self, solution, X, feature_domains, *, verbosity=0):
        super().__init__(solution, X, verbosity)
        self.feature_domains = self._validated_domains(feature_domains)
        self._validate_score_bounds()
        self.original_prediction = self.predict()
        self.model = CpoModel(name="individual_counterfactuals")
        self.inputs, self.changed, self.activations = [], [], []

        for i, (domain, old_value) in enumerate(zip(self.feature_domains, self.X)):
            if isinstance(domain, range) and abs(domain.step) == 1:
                lower, upper = sorted((domain[0], domain[-1]))
                variable = self.model.integer_var(lower, upper, name=f"x_prime_{i}")
            else:
                variable = self.model.integer_var(domain=sorted(domain), name=f"x_prime_{i}")
            changed = self.model.binary_var(name=f"changed_{i}")
            self.model.add(changed == (variable != old_value))
            self.inputs.append(variable)
            self.changed.append(changed)

        previous = self.inputs
        for layer, (matrix, biases) in enumerate(zip(self.original_weights, self.biases)):
            activations = []
            for destination, bias in enumerate(biases):
                score = self.model.sum(
                    matrix[source][destination] * value
                    for source, value in enumerate(previous)
                    if matrix[source][destination] != 0
                ) + bias
                activation = self.model.integer_var(
                    domain=[self.low_activation, 1], name=f"a_{layer}_{destination}"
                )
                self.model.add((activation == 1) == (score >= 0))
                activations.append(activation)
            self.activations.append(activations)
            previous = activations

        original_bit = int(self.original_prediction == self.classes[1])
        self.model.add((previous[0] == 1) == (1 - original_bit))
        self.change_count = self.model.sum(self.changed)
        self.model.add(self.model.minimize(self.change_count))

    def _validated_domains(self, feature_domains):
        try:
            domains = list(feature_domains)
        except TypeError as error:
            raise ValueError("Supply one finite integer domain per feature") from error
        if len(domains) != self.n[0]:
            raise ValueError(f"feature_domains must contain exactly {self.n[0]} domains")

        normalized = []
        for i, (domain, value) in enumerate(zip(domains, self.X)):
            if (not isinstance(domain, Collection)
                    or isinstance(domain, (str, bytes, Mapping)) or len(domain) == 0):
                raise ValueError(f"Domain {i} must be a nonempty finite collection of integers")
            if isinstance(domain, range):
                lower, upper = sorted((domain[0], domain[-1]))
            else:
                if any(isinstance(v, bool) or not isinstance(v, Integral) for v in domain):
                    raise ValueError(f"Domain {i} must contain only integers")
                domain = tuple(sorted({int(v) for v in domain}))
                lower, upper = domain[0], domain[-1]
            if lower < INT_MIN or upper > INT_MAX:
                raise ValueError(f"Domain {i} exceeds CP Optimizer's exact integer range")
            if value not in domain:
                raise ValueError(f"Domain {i} must contain X[{i}]={value}")
            normalized.append(domain)
        return normalized

    def _validate_score_bounds(self):
        """Bound every sum, including intermediate terms, without cancellation."""
        magnitudes = [max(abs(domain[0]), abs(domain[-1])) for domain in self.feature_domains]
        for matrix, biases in zip(self.original_weights, self.biases):
            for destination, bias in enumerate(biases):
                bound = abs(bias) + sum(
                    abs(matrix[source][destination]) * magnitude
                    for source, magnitude in enumerate(magnitudes)
                )
                if bound > INT_MAX:
                    raise ValueError("Feature domains and biases exceed CP Optimizer's exact integer range")
            magnitudes = [1] * len(biases)

    def predict(self, X=None):
        """Evaluate the fixed network with exact Python integers (default: original X)."""
        return self._predict(self.X if X is None else self._validated_input(X))

    def solve(self, time_limit=300, *, seed=2027, execfile=None):
        """Return the counterfactual input, changed coordinates, and solver status.

        Input vectors are copies. Each entry in changes contains a zero-based
        feature index, old value, and new value. The solution file is never
        modified. Status='Optimal' certifies optimality under CP Optimizer's default
        tolerances; for integer change counts, a tolerance below one implies an exact minimum.
        Infeasible or interrupted searches with no solution return None for the
        counterfactual, its prediction, changed_count, and changes. A feasible
        incumbent is checked and returned even when optimality is unproved.

        time_limit is solver elapsed time in seconds. Solver version, objective
        bound, search/stop status, timing, model counts, and memory statistics
        follow GlobalCounterfactualsSingleInput.solve; unavailable statistics remain None.
        """
        solution, result = self._solve(time_limit, seed=seed, execfile=execfile)
        result.update(original_input=list(self.X), counterfactual_input=None,
                      original_prediction=self.original_prediction,
                      counterfactual_prediction=None)
        if solution is None:
            return result

        candidate = [int(solution[variable]) for variable in self.inputs]
        changes = []
        for i, (old_value, new_value, domain) in enumerate(zip(self.X, candidate, self.feature_domains)):
            if new_value not in domain:
                raise AssertionError(f"Returned feature {i} is outside its allowed domain")
            if old_value != new_value:
                changes.append(dict(feature=i, old=old_value, new=new_value))
        prediction = self.predict(candidate)
        if prediction == self.original_prediction:
            raise AssertionError("Returned input does not flip the fixed network's prediction")
        if len(changes) != solution.get_objective_values()[0]:
            raise AssertionError("Changed-feature count disagrees with the CP objective")
        result.update(counterfactual_input=candidate, counterfactual_prediction=prediction,
                      changed_count=len(changes), changes=changes)
        return result
