"""Run by scripts/smoke-containers.sh. Sends fabricated requests to the function in its AWS container."""

import json
import sys
import time
import urllib.request
from pathlib import Path

FUNCTION = "http://pm-app:8080/2015-03-31/functions/function/invocations"
SIMULATOR = "http://127.0.0.1:9000/simulate"
CASES = [  # request, simulated behaviour, expected status, source and reason
    ("healthy", "normal", 200, None, None),
    ("at-risk-with-personal-data", "normal", 200, "foundation_model", None),
    ("at-risk-with-personal-data", "unsafe_phrase", 200, "template", "OUTPUT_UNSAFE"),
    ("at-risk-with-personal-data", "unsafe_subtle", 200, "template", "OUTPUT_UNSAFE"),
    ("at-risk-with-personal-data", "malformed", 200, "template", "OUTPUT_INVALID"),
    ("at-risk-with-personal-data", "model_denied", 200, "template", "MODEL_UNAVAILABLE"),
    ("at-risk-with-personal-data", "guardrail_down_input", 200, "template", "MASKING_UNAVAILABLE"),
    ("at-risk-prompt-injection", "normal", 200, "template", "NOTE_BLOCKED"),
    ("at-risk-with-personal-data", "endpoint_down", 503, None, None),
]


def post(url, value):
    request = urllib.request.Request(url, json.dumps(value).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def main(requests: Path, output: Path):
    for attempt in range(30):
        try:
            post(SIMULATOR, {"scenario": "normal"})
            break
        except OSError:
            time.sleep(1)
    results = []
    for name, scenario, status, source, reason in CASES:
        post(SIMULATOR, {"scenario": scenario})
        response = post(FUNCTION, {"body": (requests / f"{name}.json").read_text(encoding="utf-8")})
        body = json.loads(response["body"])
        order = body.get("work_order") or {}
        actual = (response["statusCode"], order.get("source"), order.get("fallback_reason"))
        assert actual == (status, source, reason), f"{name}/{scenario}: expected {(status, source, reason)}, got {actual}"
        with urllib.request.urlopen(SIMULATOR, timeout=10) as received:
            sent = [call for call in json.loads(received.read()) if call["path"].startswith("/model/")]
        for value in ("Nimal", "EMP-1042", "852341234V", "077 123 4567", "example.com"):
            assert value not in json.dumps(sent) + response["body"], f"{name}/{scenario}: personal data was not masked"
        print(f"passed: {name}, simulated {scenario} -> HTTP {status}, {source or 'no work order'}{', ' + reason if reason else ''}")
        results.append({"request": name, "simulated": scenario, "status": status, "sent_to_model": [
            json.loads(call["body"]["messages"][0]["content"]) for call in sent
        ], "response": body})
    note = "The failure model is real. The language model and guardrail are simulated by tests/simulated_aws.py."
    output.write_text(json.dumps({"note": note, "results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
