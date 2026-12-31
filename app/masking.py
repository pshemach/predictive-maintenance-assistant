"""Replace personal data that has a recognisable format, before the note leaves this function.

Names have no fixed format, so Bedrock Guardrails looks for those in a second pass (safety.py).
"""

import re
import unicodedata

# Order matters: specific formats come first, so a phone pattern cannot take part of an ID.
PATTERNS = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    # Sri Lankan identity cards: nine digits and V or X, or twelve digits starting with the birth year.
    "NATIONAL_ID": re.compile(r"(?<!\w)(?:\d{9}\s?[VX]|(?:19|20)\d{10})(?!\w)", re.IGNORECASE),
    # EMP-1042, EMP1042, employee ID 1042, staff no. 1042
    "EMPLOYEE_ID": re.compile(
        r"(?<!\w)(?:EMP[\s#:-]*\d{2,8}|(?:employee|staff|badge)\s*(?:id|no\.?|number|#)?\s*[:#-]?\s*[A-Z]{0,3}-?\d{2,8})(?!\w)",
        re.IGNORECASE,
    ),
    # +94 77 123 4567, 0094771234567, 077-123-4567, (011) 234 5678
    "PHONE": re.compile(r"(?<![\w.])(?:(?:\+|00)\d{1,3}[\s.-]?\(?\d|\(?0\d)(?:[\s().-]{0,2}\d){7,9}(?!\w)"),
}


def mask(text: str) -> tuple[str, dict[str, int]]:
    """Return the masked text and how many of each type were replaced, never the values themselves."""
    text = unicodedata.normalize("NFKC", text)  # so full-width or styled characters cannot hide a match
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")  # nor invisible ones
    counts = {}
    for kind, pattern in PATTERNS.items():
        text, found = pattern.subn(f"[{kind}]", text)
        if found:
            counts[kind] = found
    return text, counts


def is_latin(text: str) -> bool:
    """The guardrail's language support does not cover Sinhala or Tamil, so names there could be missed."""
    return all("LATIN" in unicodedata.name(c, "") for c in unicodedata.normalize("NFKC", text) if c.isalpha() and c not in "µμºªΩ°")
