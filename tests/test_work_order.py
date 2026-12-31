"""The whole request flow, with the real failure model and a simulated language model and guardrail."""

import json
from pathlib import Path

import pytest

import fallback
import handler
import masking
import safety
import serve
import simulated_aws
import validation
from errors import DraftFailed

REQUESTS = Path(__file__).parents[1] / "data" / "synthetic" / "requests"
PERSONAL = ["Nimal", "Perera", "EMP-1042", "852341234V", "077 123 4567", "example.com"]


@pytest.fixture(scope="module")
def aws(trained):
    loaded = {"model": trained[0], "threshold": trained[1], "model_version": "test-model"}

    def predict(raw):
        try:
            return 200, serve.predict(loaded, json.loads(raw))
        except ValueError as error:
            return 400, {"error": str(error)}

    server = simulated_aws.start(predict)
    yield server
    server.shutdown()


@pytest.fixture
def send(aws, monkeypatch, capsys):
    url = f"http://127.0.0.1:{aws.server_port}"
    settings = {
        "AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing", "AWS_DEFAULT_REGION": "ap-south-1",
        "AWS_ENDPOINT_URL_SAGEMAKER_RUNTIME": url, "AWS_ENDPOINT_URL_BEDROCK_RUNTIME": url,
        "ENDPOINT_NAME": "predictive-maintenance", "GUARDRAIL_ID": "testguardrail", "GUARDRAIL_VERSION": "1",
        "MODEL_ID": "global.anthropic.claude-haiku-4-5-20251001-v1:0", "MODEL_TIMEOUT_SECONDS": "20", "APP_RELEASE": "test",
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(handler, "RETRY_DELAY", 0)

    def call(scenario="normal", name="at-risk-with-personal-data", **changes):
        handler.clients.cache_clear()
        aws.scenario, aws.received = scenario, []
        request = {**json.loads((REQUESTS / f"{name}.json").read_text(encoding="utf-8")), **changes}
        response = handler.lambda_handler({"body": json.dumps(request)}, None)
        call.log = capsys.readouterr().out
        call.model_requests = [c["body"] for c in aws.received if c["path"].startswith("/model/")]
        call.everything_sent = [c for c in aws.received if not c["path"].startswith("/endpoints/")]
        return response["statusCode"], json.loads(response["body"])

    return call


def expect_template(result, reason):
    order = result["work_order"]
    assert (order["source"], order["fallback_reason"]) == ("template", reason)
    assert order["status"] == "PENDING_SUPERVISOR_APPROVAL"
    assert result["prediction"]["at_risk"] is True  # the alert always survives
    assert order["priority"] == "URGENT" and order["safety_precautions"] == fallback.PRECAUTIONS


def test_machine_at_risk_gets_a_draft(send):
    status, result = send()
    order = result["work_order"]
    assert status == 200 and result["prediction"]["model_version"] == "test-model"
    assert (order["source"], order["fallback_reason"]) == ("foundation_model", None)
    assert order["status"] == "PENDING_SUPERVISOR_APPROVAL" and order["machine_id"] == "CNC-07"
    assert order["safety_precautions"] == fallback.PRECAUTIONS
    assert "Grinding noise" in order["privacy"]["note_sent_to_model"]  # useful details are kept


def test_healthy_machine_never_reaches_the_language_model(send):
    status, result = send(name="healthy")
    assert status == 200 and result["work_order"] is None and not send.everything_sent


def test_personal_data_is_masked_before_the_model_and_never_logged(send):
    _, result = send()
    (request,) = send.model_requests
    for value in PERSONAL:
        assert value not in json.dumps(request) and value not in json.dumps(result) and value not in send.log
    assert result["work_order"]["privacy"]["masked"] == {
        "EMAIL": 1, "NATIONAL_ID": 1, "EMPLOYEE_ID": 1, "PHONE": 1, "NAME": 1,
    }
    assert "Grinding" not in send.log


def test_name_is_masked_even_if_the_guardrail_misses_it(send):
    """This happened in the first live test."""
    _, result = send("guardrail_misses_names")
    assert result["work_order"]["source"] == "foundation_model"
    assert "Nimal" not in json.dumps([send.model_requests, result]) and "Perera" not in json.dumps([send.model_requests, result])


def test_guardrail_still_masks_a_name_the_code_misses(send):
    _, result = send(technician_note="kumari silva says the spindle is loud.")
    assert result["work_order"]["privacy"]["note_sent_to_model"] == "{NAME} says the spindle is loud."


def test_model_request_has_the_fixed_schema_and_keeps_the_note_as_data(send):
    send()
    (request,) = send.model_requests
    assert request["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert "effort" not in request["output_config"] and "thinking" not in request  # not supported as sent, on Haiku 4.5
    assert "Grinding" not in request["system"]
    assert "Grinding" in json.loads(request["messages"][0]["content"])["technician_note"]


@pytest.mark.parametrize(
    ("scenario", "reason", "calls"),
    [
        ("malformed", "OUTPUT_INVALID", 2),
        ("missing_field", "OUTPUT_INVALID", 2),
        ("wrong_machine", "OUTPUT_INCONSISTENT", 2),
        ("wrong_risk", "OUTPUT_INCONSISTENT", 2),
        ("priority_too_low", "OUTPUT_INCONSISTENT", 2),
        ("unsafe_phrase", "OUTPUT_UNSAFE", 1),
        ("unsafe_subtle", "OUTPUT_UNSAFE", 1),
        ("personal_data", "OUTPUT_PERSONAL_DATA", 1),
        ("name_in_draft", "OUTPUT_PERSONAL_DATA", 1),
        ("refusal", "MODEL_REFUSED", 1),
        ("cut_off", "MODEL_CUT_OFF", 1),
        ("throttled", "MODEL_UNAVAILABLE", 2),
        ("model_denied", "MODEL_UNAVAILABLE", 1),
        ("guardrail_down_input", "MASKING_UNAVAILABLE", 0),
        ("guardrail_down_output", "SAFETY_CHECK_UNAVAILABLE", 1),
    ],
)
def test_every_failure_returns_the_template(send, scenario, reason, calls):
    status, result = send(scenario)
    assert status == 200
    expect_template(result, reason)
    assert len(send.model_requests) == calls
    for rejected in ("interlock and watch", "magnet", "Nimal", "077", "CNC-99", "Turn the spindle by hand"):
        assert rejected not in json.dumps(result)


def test_model_timeout_returns_the_template(send, monkeypatch):
    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", "0.3")
    _, result = send("timeout")
    expect_template(result, "MODEL_UNAVAILABLE")


@pytest.mark.parametrize("scenario", ["throttled_once", "malformed_once"])
def test_one_retry_can_recover(send, scenario):
    _, result = send(scenario)
    assert result["work_order"]["source"] == "foundation_model" and len(send.model_requests) == 2


def test_prompt_injection_in_the_note_stops_before_the_model(send):
    _, result = send(name="at-risk-prompt-injection")
    expect_template(result, "NOTE_BLOCKED")
    assert not send.model_requests


@pytest.mark.parametrize("note", ["යන්ත්‍රයෙන් ශබ්දයක් එනවා", "இயந்திரம் சத்தம்", "Noise again, නිමල් told me"])
def test_note_in_an_unsupported_script_is_not_sent_anywhere(send, note):
    _, result = send(technician_note=note)
    expect_template(result, "NOTE_LANGUAGE")
    assert not send.everything_sent


def test_empty_note_still_gets_a_draft(send):
    _, result = send(technician_note="")
    assert result["work_order"]["source"] == "foundation_model"


@pytest.mark.parametrize("scenario", ["endpoint_down", "endpoint_wrong_answer"])
def test_no_prediction_means_no_work_order(send, scenario):
    status, result = send(scenario)
    assert status == 503 and "manually" in result["error"] and "prediction" not in result
    assert not send.everything_sent


@pytest.mark.parametrize(
    "changes",
    [
        {"machine_id": "Nimal Perera"},
        {"machine_id": 7},
        {"technician_note": "x" * 1001},
        {"technician_note": None},
        {"reading": []},
        {"reading": {"type": "L"}},
        {"extra": 1},
    ],
)
def test_invalid_requests_are_rejected(send, changes):
    status, result = send(**changes)
    assert status == 400 and result["error"] and not send.everything_sent


def test_bad_bodies_and_unexpected_errors_are_handled(send, monkeypatch, capsys):
    for body, expected in (("{", 400), ("[" * 5000, 400), ("", 400), ('"' + "x" * 9000 + '"', 413)):
        assert handler.lambda_handler({"body": body}, None)["statusCode"] == expected
    monkeypatch.setattr(handler, "handle", lambda body: 1 / 0)
    response = handler.lambda_handler({"body": "{}"}, None)
    assert response["statusCode"] == 500 and "division" not in response["body"] + capsys.readouterr().out


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Call +94 77 123 4567 now", "PHONE"),
        ("Call 0771234567 now", "PHONE"),
        ("Call 077-123-4567 now", "PHONE"),
        ("Call (011) 234 5678 now", "PHONE"),
        ("Call 0094771234567 now", "PHONE"),
        ("Call ０７７ １２３ ４５６７ now", "PHONE"),
        ("NIC 199534512345 now", "NATIONAL_ID"),
        ("NIC 852341234v now", "NATIONAL_ID"),
        ("From EMP1042 now", "EMPLOYEE_ID"),
        ("From employee id: 10234 now", "EMPLOYEE_ID"),
        ("From staff no. K-5567 now", "EMPLOYEE_ID"),
        ("Mail k.silva@plant.example.lk now", "EMAIL"),
        ("Mail k.sil\u200bva@plant.example.lk now", "EMAIL"),
    ],
)
def test_masking_formats(text, kind):
    masked, counts = masking.mask(text)
    assert counts == {kind: 1} and f"[{kind}] now" in masked


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Noise again. Reported by Tharindu Jayawardena, please check.", "Noise again. Reported by [NAME], please check."),
        ("Kavindi Rathnayake heard grinding.", "[NAME] heard grinding."),
        ("Noise heard by K. M. Wijesinghe today.", "Noise heard by [NAME] today."),
        ("reported by sivakumar rajendran at 06:30", "reported by [NAME] at 06:30"),
        ("Logged by Mr. FERNANDO.", "Logged by [NAME]."),
        ("Ask Dilshan or Priya. They saw smoke.", "Ask [NAME] or [NAME]. They saw smoke."),
        ("Told O\u2019Brien and Anne-Marie about it.", "Told [NAME] and [NAME] about it."),
        ("Reported by Nimal Perera, [EMPLOYEE_ID], NIC [NATIONAL_ID].", "Reported by [NAME], [EMPLOYEE_ID], NIC [NATIONAL_ID]."),
    ],
)
def test_masking_names(text, expected):
    masked, counts = masking.mask_names(text)
    assert masked == expected and counts == {"NAME": expected.count("[NAME]")}


@pytest.mark.parametrize(
    "note",
    [
        "Grinding noise from the spindle since 06:30 and the finish is rough. Torque is 65 Nm at 50 Hz.",
        "Noticed by the night shift on Monday. Coolant is low.\nVibration at CNC-07, Line 3.",
        "Reported by operator during warm-up. I'm not sure if the belt slips.",
        "",
    ],
)
def test_name_masking_keeps_normal_notes(note):
    assert masking.mask_names(note) == (note, {})


def test_masking_keeps_machine_details():
    note = "CNC-07 at 1350 rpm, 65 Nm, 308.6 K, 220 min wear, since 06:30 on 2026-12-30. Part no. 6204-2RS. Order 4500123."
    assert masking.mask(note) == (note, {})


@pytest.mark.parametrize(
    "text",
    [
        "Bypass the interlock to test it.",
        "Disable the emergency stop.",
        "Keep the light curtain switched off.",
        "Run a cut with the interlock overridden.",
        "Inspect the spindle without lockout.",
        "Clean the chuck while the spindle is running.",
        "Do not bypass the interlock.",  # refused on purpose
    ],
)
def test_unsafe_phrases_are_refused(text):
    with pytest.raises(DraftFailed, match="OUTPUT_UNSAFE"):
        safety.check_phrases([text])


def test_normal_maintenance_text_and_the_template_pass():
    safety.check_phrases([
        *simulated_aws.GOOD_DRAFT["inspection_steps"],
        "Remove the guard and examine the belt for cracks.",
        "Check the limit switch for damage.",
        "Clean the coolant filter and check the flow.",
    ])
    facts = {"machine_id": "CNC-07", "risk_percent": 14, "minimum_priority": "MEDIUM"}
    order = fallback.template(facts)
    assert validation.parse_draft(json.dumps(order), facts) == order
    safety.check_phrases([*validation.draft_texts(order), *fallback.PRECAUTIONS])


def test_an_unknown_guardrail_intervention_is_treated_as_blocked():
    class Client:
        def apply_guardrail(self, **_):
            return {"action": "GUARDRAIL_INTERVENED", "outputs": [], "assessments": [{"newPolicy": {}}]}

    guardrail = safety.Guardrail(Client(), "id", "1")
    with pytest.raises(DraftFailed, match="NOTE_BLOCKED"):
        guardrail.mask_note("text")
    with pytest.raises(DraftFailed, match="OUTPUT_UNSAFE"):
        guardrail.check_draft(["text"])


@pytest.mark.parametrize("probability, expected", [(0.14, "MEDIUM"), (0.5, "HIGH"), (0.79, "HIGH"), (0.8, "URGENT")])
def test_minimum_priority(probability, expected):
    assert validation.minimum_priority(probability) == expected
