"""Lambda entry point: predict the failure risk, then draft a work order if the machine is at risk.

The draft is always for a supervisor to approve. If any step fails or any check refuses the model's
text, the caller still gets the prediction, with a standard work order and a reason code.
"""

import base64
import json
import os
import time
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

import fallback
import fm_client
import safety
import validation
from errors import DraftFailed, InvalidRequest, PredictionUnavailable
from masking import is_latin, mask, mask_names

MAX_BODY = 8_192
ATTEMPTS = 2  # foundation model calls per request, whatever the reason for the second one
RETRY_DELAY = 0.5  # seconds


@lru_cache
def clients() -> dict:
    """Created once per container. Timeouts add up to less than the function's own limit."""
    model_timeout = float(os.environ.get("MODEL_TIMEOUT_SECONDS", "20"))

    def config(timeout, attempts):
        return Config(connect_timeout=3, read_timeout=timeout, retries={"total_max_attempts": attempts, "mode": "standard"})

    return {
        "endpoint": boto3.client("sagemaker-runtime", config=config(65, 1)),  # a cold start can take a minute
        "guardrail": safety.Guardrail(
            boto3.client("bedrock-runtime", config=config(5, 2)),
            os.environ["GUARDRAIL_ID"],
            os.environ["GUARDRAIL_VERSION"],
        ),
        "model": boto3.client("bedrock-runtime", config=config(model_timeout, 1)),
    }


def predict(reading: dict) -> dict:
    try:
        response = clients()["endpoint"].invoke_endpoint(
            EndpointName=os.environ["ENDPOINT_NAME"], ContentType="application/json", Body=json.dumps(reading)
        )
        return validation.check_prediction(json.loads(response["Body"].read()))
    except ClientError as error:
        if error.response.get("OriginalStatusCode") == 400:
            raise InvalidRequest("reading needs exactly six valid sensor values. See data/synthetic.") from error
        raise PredictionUnavailable from error
    except (BotoCoreError, OSError, ValueError) as error:
        raise PredictionUnavailable from error


def protect_note(note: str) -> tuple[str, dict[str, int]]:
    """Return the only version of the note that the foundation model may see."""
    if not is_latin(note):
        raise DraftFailed("NOTE_LANGUAGE")
    note, counts = mask(note)
    note, names = mask_names(note)
    counts.update(names)
    if note.strip():
        note, more = clients()["guardrail"].mask_note(note)
        counts = {**counts, **{kind: counts.get(kind, 0) + count for kind, count in more.items()}}
    return note, counts


def write_draft(facts: dict) -> dict:
    """Ask for a draft and run every check on it. Unsafe text is never retried or returned."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            draft = validation.parse_draft(
                fm_client.draft(clients()["model"], os.environ["MODEL_ID"], facts), facts
            )
            break
        except DraftFailed as failure:
            if not failure.retry or attempt == ATTEMPTS:
                raise
            time.sleep(RETRY_DELAY)
    texts = validation.draft_texts(draft)
    validation.check_no_personal_data(texts)
    safety.check_phrases(texts)
    clients()["guardrail"].check_draft(texts)
    return draft


def create_work_order(request: dict, prediction: dict) -> dict:
    probability = prediction["failure_probability"]
    facts = {
        "machine_id": request["machine_id"],
        "risk_percent": round(probability * 100),
        "minimum_priority": validation.minimum_priority(probability),
        "reading": request["reading"],
    }
    note_sent, masked, reason = None, {}, None
    try:
        note, masked = protect_note(request["technician_note"])
        note_sent = note
        order, source = write_draft({**facts, "technician_note": note}), "foundation_model"
    except DraftFailed as failure:
        order, source, reason = fallback.template(facts), "template", failure.reason
    return {
        "status": "PENDING_SUPERVISOR_APPROVAL",
        "source": source,
        "fallback_reason": reason,
        **order,
        "safety_precautions": fallback.PRECAUTIONS,
        "privacy": {"masked": masked, "note_sent_to_model": note_sent},
    }


def handle(body: str) -> tuple[int, dict]:
    try:
        request = validation.parse_request(body)
        prediction = predict(request["reading"])
    except InvalidRequest as error:
        return 400, {"error": str(error)}
    except PredictionUnavailable:
        return 503, {"error": "The failure prediction is unavailable. Assess the machine manually.", "work_order": None}
    order = create_work_order(request, prediction) if prediction["at_risk"] else None
    return 200, {"machine_id": request["machine_id"], "prediction": prediction, "work_order": order}


def lambda_handler(event, context):
    started = time.monotonic()
    try:
        body = event.get("body") or ""
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body).decode("utf-8")
        if len(body.encode("utf-8")) > MAX_BODY:
            status, result = 413, {"error": f"The body must be at most {MAX_BODY} bytes."}
        else:
            status, result = handle(body)
    except UnicodeError:
        status, result = 400, {"error": "The body must be UTF-8 text."}
    except Exception as error:  # report a clean failure without exposing details
        print(json.dumps({"unexpected_error": type(error).__name__}))
        status, result = 500, {"error": "The request failed. Assess the machine manually."}

    order = result.get("work_order") or {}
    request_id = getattr(context, "aws_request_id", None)
    # The outcome only. Never the note, the draft, or anything a guardrail matched.
    print(json.dumps({
        "request_id": request_id,
        "status": status,
        "source": order.get("source"),
        "fallback_reason": order.get("fallback_reason"),
        "masked": order.get("privacy", {}).get("masked"),
        "model_version": result.get("prediction", {}).get("model_version"),
        "milliseconds": round((time.monotonic() - started) * 1000),
    }))
    result["app_release"] = os.environ.get("APP_RELEASE", "local")
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json", "Cache-Control": "no-store"},
        "body": json.dumps(result, ensure_ascii=False),
    }
