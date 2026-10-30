"""Deterministic exact-loop stop rule over committed output tokens.

The rule is a pure function of the committed token prefix, so AR and every
speculative method stop at the same token index when their outputs agree.

After committing token n, for each period p <= max_period let run_p be the
number of consecutive positions j ending at n with t[j] == t[j - p]. The rule
fires when some run_p >= max((min_repeats - 1) * p, min_tokens): the output
then ends with at least ``min_repeats`` exact copies of a p-token segment,
covering at least ``min_tokens + p`` tokens. EOS has priority over this rule.
"""

REPETITION_STOP_KEYS = ("max_period", "min_repeats", "min_tokens")


def normalize_rule(rule):
    """Return a plain validated rule dict; raise ValueError on malformed input."""
    if not isinstance(rule, dict) or set(rule) != set(REPETITION_STOP_KEYS):
        raise ValueError(f"generation.repetition_stop must have exactly {list(REPETITION_STOP_KEYS)}")
    minimum = {"max_period": 1, "min_repeats": 2, "min_tokens": 1}
    for key in REPETITION_STOP_KEYS:
        value = rule[key]
        if type(value) is not int or value < minimum[key]:
            raise ValueError(f"generation.repetition_stop.{key} must be an integer >= {minimum[key]}")
    return {key: rule[key] for key in REPETITION_STOP_KEYS}


class RepetitionStop:
    """Incremental detector; push() each committed token, peek() to test without committing."""

    def __init__(self, rule):
        rule = normalize_rule(rule)
        self.max_period = rule["max_period"]
        self.thresholds = [0] + [max((rule["min_repeats"] - 1) * p, rule["min_tokens"])
                                 for p in range(1, self.max_period + 1)]
        self.tokens = []
        self.runs = [0] * (self.max_period + 1)

    def _advance(self, token):
        tokens, runs, thresholds = self.tokens, self.runs, self.thresholds
        n = len(tokens)
        updated = [0] * (self.max_period + 1)
        fired = False
        for p in range(1, min(self.max_period, n) + 1):
            if tokens[n - p] == token:
                run = runs[p] + 1
                updated[p] = run
                if run >= thresholds[p]:
                    fired = True
        return updated, fired

    def peek(self, token):
        return self._advance(int(token))[1]

    def push(self, token):
        token = int(token)
        self.runs, fired = self._advance(token)
        self.tokens.append(token)
        return fired


def repetition_stop_index(tokens, rule):
    """Index of the first token at which the rule fires, or None."""
    detector = RepetitionStop(rule)
    for index, token in enumerate(tokens):
        if detector.push(token):
            return index
    return None
