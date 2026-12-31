"""The gate must reject anything that is below a limit, missing or invalid."""

import json

import pytest

from gate import check, load_minimums

MINIMUMS = load_minimums()
AT_LIMIT = dict(MINIMUMS)


def test_metrics_exactly_at_the_limits_pass():
    assert check(AT_LIMIT, MINIMUMS) == {"passed": True, "passed_number": 1, "failures": []}


@pytest.mark.parametrize("name", MINIMUMS)
def test_one_metric_just_below_its_limit_fails(name):
    step = 1 if name == "failures_in_test" else 0.001
    result = check({**AT_LIMIT, name: MINIMUMS[name] - step}, MINIMUMS)
    assert not result["passed"] and result["passed_number"] == 0
    assert len(result["failures"]) == 1 and name in result["failures"][0]


@pytest.mark.parametrize("name", MINIMUMS)
@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), "0.99", True, -1])
def test_invalid_value_fails(name, value):
    assert not check({**AT_LIMIT, name: value}, MINIMUMS)["passed"]


@pytest.mark.parametrize("name", MINIMUMS)
def test_missing_metric_fails(name):
    metrics = {key: value for key, value in AT_LIMIT.items() if key != name}
    assert not check(metrics, MINIMUMS)["passed"]


def test_rate_above_one_fails():
    assert not check({**AT_LIMIT, "recall": 1.2}, MINIMUMS)["passed"]


@pytest.mark.parametrize(
    "minimums",
    [{}, {"recall": 0.75}, {**MINIMUMS, "recall": 0}, {**MINIMUMS, "recall": 75}, {**MINIMUMS, "extra": 0.5}],
)
def test_incomplete_or_invalid_limits_are_refused(tmp_path, minimums):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({"minimums": minimums}))
    with pytest.raises(ValueError):
        load_minimums(path)
