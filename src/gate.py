"""Registration gate. The cloud pipeline and the local tests both use this file."""

import json
import math
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("gate.json")
RATE_CHECKS = ("recall", "precision", "pr_auc")
COUNT_CHECKS = ("failures_in_test",)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_minimums(path=DEFAULT_CONFIG) -> dict:
    """Read the limits. A missing or invalid limit is an error, so no check is skipped silently."""
    minimums = json.loads(Path(path).read_text(encoding="utf-8"))["minimums"]
    expected = set(RATE_CHECKS + COUNT_CHECKS)
    if set(minimums) != expected:
        raise ValueError(f"Gate limits must be exactly {sorted(expected)}, found {sorted(minimums)}")
    for name, limit in minimums.items():
        if not _is_number(limit) or limit <= 0 or (name in RATE_CHECKS and limit > 1):
            raise ValueError(f"Invalid gate limit for {name}: {limit!r}")
    return minimums


def check(metrics: dict, minimums: dict) -> dict:
    """Return whether every metric is valid and meets its minimum, with a reason for each failure."""
    failures = []
    for name, limit in minimums.items():
        value = metrics.get(name)
        if not _is_number(value) or value < 0 or (name in RATE_CHECKS and value > 1):
            failures.append(f"{name} is missing or invalid: {value!r}")
        elif value < limit:
            failures.append(f"{name} {value:.4g} is below the minimum {limit:.4g}")
    passed = not failures
    # The pipeline's condition step compares numbers, so the decision is also given as 1 or 0.
    return {"passed": passed, "passed_number": int(passed), "failures": failures}
