"""The serving code accepts valid readings and refuses anything else."""

import json

import pytest

import inference

READING = {
    "type": "L",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


def call(reading, model):
    frame = inference.input_fn(json.dumps(reading), "application/json")
    body, content_type = inference.output_fn(inference.predict_fn(frame, model), "application/json")
    assert content_type == "application/json"
    return json.loads(body)


@pytest.fixture(scope="module")
def loaded(trained):
    return {"model": trained[0], "threshold": trained[1]}


def test_healthy_and_failing_readings(loaded):
    assert call(READING, loaded)["at_risk"] is False
    # High torque on a worn tool: an overstrain failure.
    failing = {**READING, "rotational_speed_rpm": 1350, "torque_nm": 65, "tool_wear_min": 220}
    result = call(failing, loaded)
    assert result["at_risk"] is True and result["failure_probability"] >= result["threshold"]


@pytest.mark.parametrize(
    "change",
    [{"type": "X"}, {"torque_nm": "42"}, {"torque_nm": None}, {"torque_nm": True}, {"torque_nm": -1},
     {"torque_nm": float("nan")}, {"extra": 1}],
)
def test_invalid_readings_are_refused(change):
    with pytest.raises(ValueError):
        inference.input_fn(json.dumps({**READING, **change}), "application/json")


def test_missing_field_list_and_wrong_content_type_are_refused():
    missing = {key: value for key, value in READING.items() if key != "torque_nm"}
    for body, content_type in [(missing, "application/json"), ([READING], "application/json"), (READING, "text/csv")]:
        with pytest.raises(ValueError):
            inference.input_fn(json.dumps(body), content_type)
