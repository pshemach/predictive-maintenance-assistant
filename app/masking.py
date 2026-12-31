"""Replace personal data before the note leaves this function.

Names have no fixed format. In the first live test, Bedrock Guardrails did not mask a Sri Lankan name,
so mask_names() looks for them here too. The guardrail (safety.py) still runs afterwards.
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


_WORD = re.compile(r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*")
# "Reported by nimal perera" and "Mr. PERERA" give a name away even without normal capital letters.
_CUE = re.compile(
    r"\b(?:(?:reported|noticed|noted|logged|seen|written|raised|signed)\s+by|(?:my|his|her|their)\s+name\s+is|mr|mrs|ms|miss|dr)\b[\s.:]*$",
    re.IGNORECASE,
)
# Capitalised words that are not names. Masking a normal word by mistake costs little, missing a name costs more.
_NOT_NAMES = set(
    "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august "
    "september october november december machine line bay unit shift spindle tool type error alarm model "
    "hz khz nm mm cm pa kpa mpa rpm kw celsius kelvin i'm i've i'll "
    "ask asked call called tell told contact inform informed see saw please".split()
)
_AFTER_CUE = set(
    "the a an me my our us we i it this that someone operator operators technician technicians supervisor staff team "
    "maintenance night day morning evening shift at on in during after before when while and or with from for since".split()
)


def mask_names(text: str) -> tuple[str, dict[str, int]]:
    """Mask words that look like names: capitalised inside a sentence, in pairs, or after a cue."""
    words = list(_WORD.finditer(text))

    def capitalised(match):
        word = match.group()
        return word[0].isupper() and any(c.islower() for c in word) and word.lower().replace("\u2019", "'") not in _NOT_NAMES

    def initial(match):
        return len(match.group()) == 1 and match.group().isupper() and text[match.end() : match.end() + 1] == "."

    def starts_sentence(position):
        before = text[:position].rstrip(" \t\"'([")
        after_initial = re.search(r"\b[A-Z]\.$", before)  # the dot in "N. Perera" does not end a sentence
        return not after_initial and (not before or before[-1] in ".!?:;\n\r")

    def joined(first, second):
        return re.fullmatch(r"\.?[ \t]*", text[first.end() : second.start()]) is not None

    found = set()
    for n, word in enumerate(words):
        following = words[n + 1] if n + 1 < len(words) else None
        if capitalised(word):
            in_pair = following and capitalised(following) and text[word.end() : following.start()].strip(" \t") == ""
            if in_pair or not starts_sentence(word.start()):
                found.add(n)
                if in_pair:
                    found.add(n + 1)
        if _CUE.search(text[: word.start()]):
            for m in range(n, min(n + 3, len(words))):
                if words[m].group().lower() in _AFTER_CUE or (m > n and not joined(words[m - 1], words[m])):
                    break
                found.add(m)
    for n in range(len(words) - 2, -1, -1):  # initials belong to the name that follows them
        if n + 1 in found and initial(words[n]) and joined(words[n], words[n + 1]):
            found.add(n)

    pieces, position, count, previous = [], 0, 0, None
    for n in sorted(found):
        if previous is not None and n == previous + 1 and joined(words[previous], words[n]):
            position = words[n].end()  # one placeholder for the whole name
        else:
            pieces += [text[position : words[n].start()], "[NAME]"]
            position, count = words[n].end(), count + 1
        previous = n
    return "".join(pieces) + text[position:], {"NAME": count} if count else {}


def is_latin(text: str) -> bool:
    """The guardrail's language support does not cover Sinhala or Tamil, so names there could be missed."""
    return all("LATIN" in unicodedata.name(c, "") for c in unicodedata.normalize("NFKC", text) if c.isalpha() and c not in "µμºªΩ°")
