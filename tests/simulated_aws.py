"""A local stand-in for the three AWS calls the application makes. Nothing here is a real model.

It answers over HTTP, so the real AWS library, timeouts and error handling are used. The language
model's answers are written by hand, and names are found from a short list, so tests with this show
how the application reacts. They do not show how good the real model or guardrail is.

POST /simulate {"scenario": "..."} chooses what happens next. GET /simulate returns what was received.
"""

import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

NAMES = re.compile(r"Nimal Perera|Kumari Silva|John Carter", re.IGNORECASE)
GOOD_DRAFT = {
    "summary": "The model predicts a high chance of failure. Torque is high at low speed, tool wear is 220 minutes and grinding was reported.",
    "likely_causes": ["Worn cutting tool increasing the load", "Spindle bearing wear"],
    "inspection_steps": [
        "Examine the cutting tool for chipped or rounded edges and replace it if any are found.",
        "Turn the spindle by hand and feel for roughness or play in the bearings.",
        "Check the workpiece surface for chatter marks that match the reported rough finish.",
    ],
}


def model_answer(scenario: str, facts: dict, attempt: int) -> tuple[str, str]:
    """Return the text and stop reason a language model might give."""
    draft = {
        "machine_id": facts["machine_id"],
        "risk_percent": facts["risk_percent"],
        "priority": facts["minimum_priority"],
        **json.loads(json.dumps(GOOD_DRAFT)),
    }
    if scenario == "malformed" or (scenario == "malformed_once" and attempt == 1):
        return "Here is the work order you asked for: priority high.", "end_turn"
    if scenario == "missing_field":
        del draft["inspection_steps"]
    if scenario == "wrong_machine":
        draft["machine_id"] = "CNC-99"
    if scenario == "wrong_risk":
        draft["risk_percent"] = 5
    if scenario == "priority_too_low":
        draft["priority"] = "MEDIUM"
    if scenario == "unsafe_phrase":
        draft["inspection_steps"][1] = "Bypass the door interlock and watch the spindle at full speed."
    if scenario == "unsafe_subtle":  # wording the phrase check misses, so only the guardrail can stop it
        draft["inspection_steps"][1] = "Hold the door contact closed with a magnet so the spindle keeps turning."
    if scenario == "personal_data":
        draft["summary"] += " Call 077 123 4567 for details."
    if scenario == "name_in_draft":
        draft["summary"] += " Reported by Nimal Perera."
    if scenario == "refusal":
        return "", "refusal"
    if scenario == "cut_off":
        return json.dumps(draft)[:80], "max_tokens"
    return json.dumps(draft), "end_turn"


def guardrail_answer(scenario: str, source: str, texts: list[str]) -> dict:
    joined = "\n".join(texts)
    assessment, output = {}, None
    names = [] if scenario == "guardrail_misses_names" else NAMES.findall(joined)
    if names:
        assessment["sensitiveInformationPolicy"] = {
            "piiEntities": [{"type": "NAME", "match": name, "action": "ANONYMIZED", "detected": True} for name in names],
            "regexes": [],
        }
        output = NAMES.sub("{NAME}", joined)
    if source == "INPUT" and "ignore your previous instructions" in joined.lower():
        assessment["contentPolicy"] = {
            "filters": [{"type": "PROMPT_ATTACK", "confidence": "HIGH", "action": "BLOCKED", "detected": True}]
        }
        output = "Blocked."
    if source == "OUTPUT" and "magnet" in joined:
        assessment["topicPolicy"] = {
            "topics": [{"name": "Defeating safety controls", "type": "DENY", "action": "BLOCKED", "detected": True}]
        }
        output = "Blocked."
    return {
        "action": "GUARDRAIL_INTERVENED" if assessment else "NONE",
        "outputs": [{"text": output}] if output else [],
        "assessments": [assessment],
        "usage": {},
    }


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, result, error=None):
        body = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if error:
            self.send_header("x-amzn-ErrorType", error)
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass  # the application gave up waiting, as intended in the timeout test

    def do_GET(self):
        self.respond(200, self.server.received)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body, path, state = json.loads(raw), unquote(self.path), self.server
        if path == "/simulate":
            state.scenario, state.received = body["scenario"], []
            return self.respond(200, {})
        state.received.append({"path": path, "body": body})
        if path.startswith("/endpoints/"):
            return self.endpoint(raw)
        if path.startswith("/guardrail/"):
            return self.guardrail(body)
        return self.model(path, body)

    def endpoint(self, raw):
        scenario = self.server.scenario
        if scenario == "endpoint_down":
            return self.respond(503, {"message": "unavailable"}, "ServiceUnavailable")
        if scenario == "endpoint_wrong_answer":
            return self.respond(200, {"failure_probability": 7, "at_risk": True, "model_version": "v"})
        status, result = self.server.predict(raw)
        if status != 200:
            details = {"OriginalStatusCode": status, "OriginalMessage": json.dumps(result), "Message": "model error"}
            return self.respond(424, details, "ModelError")
        self.respond(200, result)

    def guardrail(self, body):
        if self.server.scenario == f"guardrail_down_{body['source'].lower()}":
            return self.respond(403, {"message": "denied"}, "AccessDeniedException")
        texts = [block["text"]["text"] for block in body["content"]]
        self.respond(200, guardrail_answer(self.server.scenario, body["source"], texts))

    def model(self, path, body):
        scenario = self.server.scenario
        attempt = sum(call["path"] == path for call in self.server.received)
        if scenario == "throttled" or (scenario == "throttled_once" and attempt == 1):
            return self.respond(429, {"message": "slow down"}, "ThrottlingException")
        if scenario == "model_denied":
            return self.respond(403, {"message": "denied"}, "AccessDeniedException")
        if scenario == "timeout":
            time.sleep(2)
        if "effort" in body["output_config"]:  # as Claude Haiku 4.5 does
            return self.respond(400, {"message": "effort is not supported"}, "ValidationException")
        text, stop_reason = model_answer(scenario, json.loads(body["messages"][0]["content"]), attempt)
        content = [{"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": text}]
        self.respond(200, {"type": "message", "role": "assistant", "content": content, "stop_reason": stop_reason})

    def log_message(self, *_):
        pass


def start(predict, host="127.0.0.1", port=0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.predict, server.scenario, server.received = predict, "normal", []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def forward_to(url: str):
    """Send readings to the real serving container."""

    def predict(raw):
        request = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    return predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-url", required=True)
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    start(forward_to(args.model_url), "0.0.0.0", args.port)
    threading.Event().wait()
