"""Find a changed or requested prediction with the fewest changed input features.

Usage:
    from lib.individual_counterfactuals import IndividualCounterfactuals

    explainer = IndividualCounterfactuals(
        "examples/anneal/anneal.sol", x, feature_domains=[{0, 1}] * len(x), verbosity=0
    )
    result = explainer.solve(time_limit=300)
    x_prime = result["counterfactual_input"]

This implements Section 4 of Paper/paper/paper.tex using DOcplex CP / CP Optimizer.
The saved network stays fixed. Domains are supplied explicitly, and every
changed input coordinate costs one, regardless of the magnitude of the change.
It also accepts nn2 multiclass networks and one-hot groups of input columns (see
the class docstring), which Section 4 does not cover.
"""

from collections.abc import Collection, Mapping
from numbers import Integral

from docplex.cp.expression import INT_MAX, INT_MIN
from docplex.cp.model import CpoModel

from ._counterfactuals_base import _CounterfactualBase


class IndividualCounterfactuals(_CounterfactualBase):
    """Minimize feature Hamming distance from X under a fixed network.

    solution is a .sol path, nn2 JSON data or a trained nn2 network, as for
    GlobalCounterfactualsSingleInput. X is an integer feature vector without its class label.
    feature_domains supplies one finite
    collection of allowed integers per coordinate, each containing X[i]. A
    tuple such as (0, 2) allows exactly those two values; use range(0, 3) for
    the inclusive interval 0..2. Unit-step ranges are represented compactly.
    Use {X[i]} for an immutable feature. Continuous inputs are not discretized.

    one_hot_groups (default None) lists disjoint groups of input columns, each the
    one-hot encoding of one feature, as 0-based column indices without the label
    (like the "groups" of data/streed-cleaned/attributes.json). The columns of a
    group have domains within {0, 1}, and X and every candidate have exactly one 1
    in each group. Moving that 1 changes one feature and costs one: changes lists
    both columns, and changed_count counts the feature once.

    Both saved activation conventions (low_activation=-1 or 0) and arbitrary
    integer class labels are respected, as in the existing explainer. Multiclass
    networks (one output per class, with the 'threshold' or 'max' head) are
    decoded as nn2 decodes them: the class of the first active output, or the
    first class when no output fires; the 'max' head activates every output with
    the largest score.

    target_class=None (default) accepts any class different from the original
    prediction. An integer target_class must be one of the network's class
    labels and requires exactly that decoded prediction. If X already has the
    requested class, its zero-change solution is optimal (already at target).

    verbosity=1 prints CP Optimizer's search log during solve (default 0: quiet).
    """

    _multiclass = True

    def __init__(self, solution, X, feature_domains, *, one_hot_groups=None,
                 target_class=None, verbosity=0):
        super().__init__(solution, X, verbosity)
        if target_class is not None and (isinstance(target_class, bool)
                                        or not isinstance(target_class, Integral)
                                        or target_class not in self.classes):
            raise ValueError("target_class must be an integer label from the network's classes")
        self.target_class = None if target_class is None else int(target_class)
        self.feature_domains = self._validated_domains(feature_domains)
        self.one_hot_groups = self._validated_groups(one_hot_groups)
        self._validate_score_bounds()
        self.original_prediction = self.predict()
        self.model = CpoModel(name="individual_counterfactuals")
        self.inputs, self.changed, self.activations = [], [], []

        grouped = {column for group in self.one_hot_groups for column in group}
        for i, (domain, old_value) in enumerate(zip(self.feature_domains, self.X)):
            if isinstance(domain, range) and abs(domain.step) == 1:
                lower, upper = sorted((domain[0], domain[-1]))
                variable = self.model.integer_var(lower, upper, name=f"x_prime_{i}")
            else:
                variable = self.model.integer_var(domain=sorted(domain), name=f"x_prime_{i}")
            self.inputs.append(variable)
            if i not in grouped:
                changed = self.model.binary_var(name=f"changed_{i}")
                self.model.add(changed == (variable != old_value))
                self.changed.append(changed)
        # A group keeps exactly one 1, and its feature changes when its original 1 is cleared.
        for g, group in enumerate(self.one_hot_groups):
            self.model.add(self.model.sum(self.inputs[column] for column in group) == 1)
            active = next(column for column in group if self.X[column] == 1)
            changed = self.model.binary_var(name=f"changed_group_{g}")
            self.model.add(changed == (self.inputs[active] == 0))
            self.changed.append(changed)

        previous = self.inputs
        for layer, (matrix, biases) in enumerate(zip(self.original_weights, self.biases)):
            scores = [
                self.model.sum(
                    matrix[source][destination] * value
                    for source, value in enumerate(previous)
                    if matrix[source][destination] != 0
                ) + bias
                for destination, bias in enumerate(biases)
            ]
            if layer == len(self.biases) - 1 and self.head == "max":
                break  # the output scores are compared with each other, not with zero
            activations = []
            for destination, score in enumerate(scores):
                activation = self.model.integer_var(
                    domain=[self.low_activation, 1], name=f"a_{layer}_{destination}"
                )
                self.model.add((activation == 1) == (score >= 0))
                activations.append(activation)
            self.activations.append(activations)
            previous = activations

        self.model.add(self._prediction_changes(scores, previous) if self.target_class is None
                       else self._prediction_is(scores, previous, self.target_class))
        self.change_count = self.model.sum(self.changed)
        self.model.add(self.model.minimize(self.change_count))

    def _prediction_changes(self, scores, outputs):
        """A constraint that the decoded class differs from the original prediction.

        scores are the output scores; outputs are the output activations, which
        exist only for the threshold head.
        """
        original = self.classes.index(self.original_prediction)
        if self.head == "max":
            # The first largest score decides: another class must tie or beat the
            # original class's score if it comes earlier, and beat it if it comes later.
            return self.model.logical_or(
                [scores[j] >= scores[original] for j in range(original)]
                + [scores[j] > scores[original] for j in range(original + 1, len(scores))])
        if len(outputs) == 1:
            return (outputs[0] == 1) == (1 - original)
        fires = [output == 1 for output in outputs]
        if original == 0:
            # The first class is also the prediction when no output fires.
            return self.model.logical_and([outputs[0] != 1, self.model.logical_or(fires[1:])])
        return self.model.logical_or([outputs[original] != 1] + fires[:original])

    def _prediction_is(self, scores, outputs, target_class):
        """Require the requested decoded label, including ties and the fallback."""
        target = self.classes.index(target_class)
        if self.head == "max":
            # Earlier classes win ties; later classes may share the target's score.
            return self.model.logical_and(
                [scores[target] > scores[j] for j in range(target)]
                + [scores[target] >= scores[j] for j in range(target + 1, len(scores))])
        if len(outputs) == 1:
            return (outputs[0] == 1) == target
        if target == 0:
            return self.model.logical_or([
                outputs[0] == 1, self.model.logical_and([output != 1 for output in outputs])])
        return self.model.logical_and(
            [outputs[target] == 1] + [outputs[j] != 1 for j in range(target)])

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

    def _validated_groups(self, groups):
        """Copy disjoint groups of column indices, each a one-hot block of X with 0/1 domains."""
        if groups is None:
            return []
        if isinstance(groups, (str, bytes, Mapping)) or not isinstance(groups, Collection):
            raise ValueError("one_hot_groups must be a collection of groups of column indices")
        normalized, seen = [], set()
        for g, group in enumerate(groups):
            if (isinstance(group, (str, bytes, Mapping)) or not isinstance(group, Collection)
                    or len(group) == 0
                    or any(isinstance(column, bool) or not isinstance(column, Integral)
                           or not 0 <= column < self.n[0] for column in group)):
                raise ValueError(f"one_hot_groups[{g}] must be a nonempty collection of column "
                                 f"indices from 0 to {self.n[0] - 1}")
            group = tuple(int(column) for column in group)
            if len(set(group)) != len(group) or seen.intersection(group):
                raise ValueError(f"one_hot_groups[{g}] repeats a column")
            seen.update(group)
            for column in group:
                domain = self.feature_domains[column]
                if min(domain[0], domain[-1]) < 0 or max(domain[0], domain[-1]) > 1:
                    raise ValueError(f"Column {column} of one_hot_groups[{g}] needs a domain within {{0, 1}}")
            if sum(self.X[column] for column in group) != 1:
                raise ValueError(f"X must have exactly one 1 in one_hot_groups[{g}]")
            normalized.append(group)
        return normalized

    def _validate_score_bounds(self):
        """Bound every sum, including intermediate terms, without cancellation."""
        magnitudes = [max(abs(domain[0]), abs(domain[-1])) for domain in self.feature_domains]
        for layer, (matrix, biases) in enumerate(zip(self.original_weights, self.biases), 1):
            # The 'max' head compares output scores with each other, doubling their range.
            factor = 2 if layer == len(self.biases) and self.head == "max" else 1
            for destination, bias in enumerate(biases):
                bound = abs(bias) + sum(
                    abs(matrix[source][destination]) * magnitude
                    for source, magnitude in enumerate(magnitudes)
                )
                if factor * bound > INT_MAX:
                    raise ValueError("Feature domains and biases exceed CP Optimizer's exact integer range")
            magnitudes = [1] * len(biases)

    def predict(self, X=None):
        """Evaluate the fixed network with exact Python integers (default: original X)."""
        return self._predict(self.X if X is None else self._validated_input(X))

    def _changed_features(self, changes):
        """Count changed features: an ungrouped column, or a one-hot group, counts once."""
        group_of = {column: g for g, group in enumerate(self.one_hot_groups) for column in group}
        return len({("group", group_of[change["feature"]]) if change["feature"] in group_of
                    else ("column", change["feature"]) for change in changes})

    def solve(self, time_limit=300, *, seed=2027, execfile=None):
        """Return the counterfactual input, requested class, changes, and solver status.

        Input vectors are copies. Each entry in changes contains a zero-based
        input column, old value, and new value; changed_count counts changed
        features, so a one-hot group with two changed columns counts once. The
        solution file is never modified. Status='Optimal' certifies optimality
        under CP Optimizer's default tolerances; for integer change counts, a
        tolerance below one implies an exact minimum.
        With target_class set, the input must predict that label; already being
        at the target permits zero changes. Without it, the prediction must flip.
        Infeasible or interrupted searches with no solution return None for the
        counterfactual, its prediction, changed_count, and changes. A feasible
        incumbent is checked and returned even when optimality is unproved.

        time_limit is solver elapsed time in seconds. Solver version, objective
        bound, search/stop status, timing, model counts, and memory statistics
        follow GlobalCounterfactualsSingleInput.solve; unavailable statistics remain None.
        """
        solution, result = self._solve(time_limit, seed=seed, execfile=execfile)
        result.update(original_input=list(self.X), counterfactual_input=None,
                      target_class=self.target_class,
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
        if any(sum(candidate[column] for column in group) != 1 for group in self.one_hot_groups):
            raise AssertionError("Returned input does not have exactly one 1 in every one-hot group")
        prediction = self.predict(candidate)
        if self.target_class is None:
            if prediction == self.original_prediction:
                raise AssertionError("Returned input does not flip the fixed network's prediction")
        elif prediction != self.target_class:
            raise AssertionError("Returned input does not predict the requested target_class")
        changed_count = self._changed_features(changes)
        if changed_count != solution.get_objective_values()[0]:
            raise AssertionError("Changed-feature count disagrees with the CP objective")
        result.update(counterfactual_input=candidate, counterfactual_prediction=prediction,
                      changed_count=changed_count, changes=changes)
        return result
