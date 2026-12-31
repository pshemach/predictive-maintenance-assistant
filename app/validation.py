"""Check requests, predictions and drafts. Nothing from outside is trusted until it passes here."""

import json
import math
import re

from errors import DraftFailed, InvalidRequest, PredictionUnavailable
from masking import PATTERNS

MACHINE_ID = re.compile(r"[A-Z]{2,5}-\d{1,4}")
MAX_NOTE = 1000
PRIORITIES = ["MEDIUM", "HIGH", "URGENT"]  # lowest to highest; a machine at risk is never lower than MEDIUM
DRAFT_FIELDS = {"machine_id", "risk_percent", "priority", "summary", "likely_causes", "inspection_steps"}
NOT_PLAIN_TEXT = re.compile(r"https?://|www\.|<[a-z/!]|```|[\x00-\x08\x0b-\x1f\x7f]", re.IGNORECASE)


def parse_request(body: str) -> dict:
    try:
        request = json.loads(body)
    except (ValueError, RecursionError) as error:
        raise InvalidRequest("The body must be valid JSON.") from error
    if not isinstance(request, dict) or set(request) != {"machine_id", "reading", "technician_note"}:
        raise InvalidRequest("Send exactly these fields: machine_id, reading, technician_note.")
    if not isinstance(request["machine_id"], str) or not MACHINE_ID.fullmatch(request["machine_id"]):
        raise InvalidRequest("machine_id must look like CNC-07.")
    if not isinstance(request["reading"], dict):
        raise InvalidRequest("reading must be an object with the six sensor values.")
    note = request["technician_note"]
    if not isinstance(note, str) or len(note) > MAX_NOTE:
        raise InvalidRequest(f"technician_note must be text of at most {MAX_NOTE} characters.")
    return request


def check_prediction(result) -> dict:
    """The endpoint's answer decides everything that follows, so check it as well."""
    try:
        probability, at_risk, version = result["failure_probability"], result["at_risk"], result["model_version"]
    except (KeyError, TypeError) as error:
        raise PredictionUnavailable from error
    number = isinstance(probability, (int, float)) and not isinstance(probability, bool)
    if not number or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise PredictionUnavailable
    if not isinstance(at_risk, bool) or not isinstance(version, str) or not version:
        raise PredictionUnavailable
    return result


def minimum_priority(probability: float) -> str:
    if probability >= 0.8:
        return "URGENT"
    return "HIGH" if probability >= 0.5 else "MEDIUM"


def _text(value, low: int, high: int) -> str:
    if not isinstance(value, str) or not low <= len(value.strip()) <= high or NOT_PLAIN_TEXT.search(value):
        raise ValueError
    return value.strip()


def _texts(value, fewest: int, most: int) -> list[str]:
    if not isinstance(value, list) or not fewest <= len(value) <= most:
        raise ValueError
    items = [_text(item, 5, 250) for item in value]
    if len({item.casefold() for item in items}) != len(items):
        raise ValueError
    return items


def parse_draft(text: str, facts: dict) -> dict:
    """Return a clean draft, or refuse it. One more attempt is allowed after a refusal here."""
    try:
        draft = json.loads(text)
        if not isinstance(draft, dict) or set(draft) != DRAFT_FIELDS:
            raise ValueError
        priority = draft["priority"].upper()  # the schema does not guarantee capital letters
        clean = {
            "machine_id": draft["machine_id"],
            "risk_percent": draft["risk_percent"],
            "priority": priority,
            "summary": _text(draft["summary"], 20, 600),
            "likely_causes": _texts(draft["likely_causes"], 1, 3),
            "inspection_steps": _texts(draft["inspection_steps"], 3, 6),
        }
        lowest_allowed = PRIORITIES.index(facts["minimum_priority"])
        too_low = PRIORITIES.index(priority) < lowest_allowed
    except (ValueError, AttributeError, RecursionError) as error:
        raise DraftFailed("OUTPUT_INVALID", retry=True) from error
    if clean["machine_id"] != facts["machine_id"] or type(clean["risk_percent"]) is not int:
        raise DraftFailed("OUTPUT_INCONSISTENT", retry=True)
    if clean["risk_percent"] != facts["risk_percent"] or too_low:
        raise DraftFailed("OUTPUT_INCONSISTENT", retry=True)
    return clean


def draft_texts(draft: dict) -> list[str]:
    """Every piece of free text the model wrote."""
    return [draft["summary"], *draft["likely_causes"], *draft["inspection_steps"]]


def check_no_personal_data(texts: list[str]):
    if any(pattern.search(text) for text in texts for pattern in PATTERNS.values()):
        raise DraftFailed("OUTPUT_PERSONAL_DATA")
