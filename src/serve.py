"""Serve the model over the HTTP contract SageMaker expects: GET /ping and POST /invocations.

Adapted from src/serve.py in the SageMaker AI workshop (see NOTICE.md).
"""

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import pandas as pd

from features import PRODUCT_TYPES, RAW_FEATURES

MAX_REQUEST_BYTES = 16_384


def load(model_dir) -> dict:
    folder = Path(model_dir)
    metadata = json.loads((folder / "metadata.json").read_text())
    return {
        "model": joblib.load(folder / "model.joblib"),
        "threshold": metadata["threshold"],
        "model_version": metadata["model_version"],
    }


def predict(loaded: dict, reading) -> dict:
    """Score one JSON object that holds exactly the six raw readings."""
    if not isinstance(reading, dict) or set(reading) != set(RAW_FEATURES):
        raise ValueError(f"The request must contain exactly these fields: {', '.join(RAW_FEATURES)}")
    if reading["type"] not in PRODUCT_TYPES:
        raise ValueError(f"type must be one of {', '.join(PRODUCT_TYPES)}")
    for name in RAW_FEATURES[1:]:
        value = reading[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1e6:
            raise ValueError(f"{name} must be a number from 0 to 1000000")
    frame = pd.DataFrame([reading], columns=RAW_FEATURES)
    probability = float(loaded["model"].predict_proba(frame)[0, 1])
    if not math.isfinite(probability):
        raise RuntimeError("The model returned an invalid probability")
    return {
        "failure_probability": probability,
        "at_risk": probability >= loaded["threshold"],
        "threshold": loaded["threshold"],
        "model_version": loaded["model_version"],
    }


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, result):
        body = json.dumps(result).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            self.respond(200, {"status": "ok"})
        else:
            self.respond(404, {"error": "unknown route"})

    def do_POST(self):
        if self.path != "/invocations":
            return self.respond(404, {"error": "unknown route"})
        if self.headers.get_content_type() != "application/json":
            return self.respond(415, {"error": "Content-Type must be application/json"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_REQUEST_BYTES:
            return self.respond(400, {"error": "invalid body length"})

        self.connection.settimeout(5)
        try:
            reading = json.loads(self.rfile.read(size))
        except TimeoutError:
            return self.respond(408, {"error": "request body timed out"})
        except (ValueError, RecursionError):
            return self.respond(400, {"error": "body must be valid JSON"})
        try:
            result = predict(self.server.loaded, reading)
        except ValueError as error:
            return self.respond(400, {"error": str(error)})
        except Exception as error:  # report a clean failure without exposing details
            print(json.dumps({"error": type(error).__name__}), flush=True)
            return self.respond(500, {"error": "prediction failed"})
        self.respond(200, result)

    def log_request(self, code="-", size="-"):
        """Log the outcome only, never the readings."""
        print(json.dumps({"status": int(code), "method": self.command}), flush=True)


def create_server(model_dir, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.loaded = load(model_dir)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve"])  # SageMaker starts the container with "serve"
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-dir", default="/opt/ml/model")
    args = parser.parse_args()
    with create_server(args.model_dir, args.host, args.port) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
