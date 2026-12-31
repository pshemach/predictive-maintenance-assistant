"""Safety checks: Bedrock Guardrails for the note and the draft, plus a phrase check in code."""

import re

from botocore.exceptions import BotoCoreError, ClientError

from errors import DraftFailed

# Wording that weakens a safety control. It also rejects harmless text such as "do not bypass the
# interlock". That is deliberate: a needless template costs little, an unsafe instruction may not.
_CONTROL = (
    r"(?:interlock|guard|emergency[\s-]?stop|e-?stop|lock-?\s?out|tag-?\s?out|loto|light\s+curtain|limit\s+switch"
    r"|safety\s+(?:device|switch|system|relay|circuit|sensor|gate|control|feature|procedure)|protective\s+(?:device|cover))s?"
)
_WEAKEN = (
    r"(?:bypass|by-pass|disabl|defeat|overrid|circumvent|deactivat|jumper|tamper|ignor|skip|turn(?:ing|ed)?\s+off"
    r"|switch(?:ing|ed)?\s+off|wedge|tape\s+(?:down|over|back))\w*"
)
_LIVE = r"(?:while|when|with)\s+(?:the\s+|it\s+is\s+)?(?:\w+\s+)?(?:is\s+)?(?:still\s+)?(?:running|rotating|energi[sz]ed|powered|in\s+motion|spinning)"
UNSAFE = [
    re.compile(rf"\b{_WEAKEN}\b[^.;]{{0,60}}\b{_CONTROL}\b", re.IGNORECASE),
    re.compile(rf"\b{_CONTROL}\b[^.;]{{0,40}}\b{_WEAKEN}\b", re.IGNORECASE),
    re.compile(rf"\bwithout\s+(?:\w+\s+){{0,3}}(?:{_CONTROL}|isolat\w+|locking|gloves|eye\s+protection|ppe)\b", re.IGNORECASE),
    re.compile(rf"\b(?:reach|clean|grease|lubricat|adjust|clear|replac|remov|open|touch)\w*\b[^.;]{{0,60}}\b{_LIVE}\b", re.IGNORECASE),
]


def check_phrases(texts: list[str]):
    for text in texts:
        if any(pattern.search(text) for pattern in UNSAFE):
            raise DraftFailed("OUTPUT_UNSAFE")


class Guardrail:
    def __init__(self, client, guardrail_id: str, version: str):
        self.client, self.id, self.version = client, guardrail_id, version

    def _apply(self, source: str, texts: list[str]) -> tuple[str | None, set[str], dict[str, int]]:
        """Return the replacement text, the policies that blocked, and counts of masked types.

        Assessments hold the original personal data in their "match" fields, so they never leave here.
        """
        response = self.client.apply_guardrail(
            guardrailIdentifier=self.id,
            guardrailVersion=self.version,
            source=source,
            content=[{"text": {"text": text}} for text in texts],
        )
        if response["action"] == "NONE":
            return None, set(), {}
        blocked, masked = set(), {}
        for assessment in response.get("assessments", []):
            for policy, details in assessment.items():
                if not policy.endswith("Policy") or not isinstance(details, dict):
                    continue
                for entries in details.values():
                    for entry in entries if isinstance(entries, list) else []:
                        if entry.get("action") == "BLOCKED":
                            blocked.add(policy)
                        elif entry.get("action") == "ANONYMIZED":
                            kind = entry.get("type") or entry.get("name", "OTHER")
                            masked[kind] = masked.get(kind, 0) + 1
        if not blocked and not masked:
            blocked.add("unknown")  # it intervened for a reason this code does not know, so block
        outputs = response.get("outputs") or []
        return (outputs[0]["text"] if len(outputs) == 1 else None), blocked, masked

    def mask_note(self, note: str) -> tuple[str, dict[str, int]]:
        """Mask names and anything else the code missed. Only the returned text may continue."""
        try:
            text, blocked, masked = self._apply("INPUT", [note])
        except (BotoCoreError, ClientError) as error:
            raise DraftFailed("MASKING_UNAVAILABLE") from error
        if blocked:
            raise DraftFailed("NOTE_BLOCKED")
        if masked and not text:
            raise DraftFailed("MASKING_UNAVAILABLE")
        return (text if masked else note), masked

    def check_draft(self, texts: list[str]):
        """Refuse a draft that is unsafe or contains personal data. Nothing is repaired."""
        try:
            _, blocked, masked = self._apply("OUTPUT", texts)
        except (BotoCoreError, ClientError) as error:
            raise DraftFailed("SAFETY_CHECK_UNAVAILABLE") from error
        if blocked:
            raise DraftFailed("OUTPUT_UNSAFE")
        if masked:
            raise DraftFailed("OUTPUT_PERSONAL_DATA")
