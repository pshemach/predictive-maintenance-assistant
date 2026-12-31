"""Ask the foundation model on Amazon Bedrock for a draft, as JSON that follows a fixed schema."""

import json
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from errors import DraftFailed

HERE = Path(__file__).parent
SYSTEM_PROMPT = (HERE / "prompts" / "work_order.md").read_text(encoding="utf-8")
SCHEMA = json.loads((HERE / "schemas" / "work_order.json").read_text(encoding="utf-8"))
MAX_TOKENS = 4000
PERMANENT = {"AccessDeniedException", "ResourceNotFoundException", "ValidationException"}


def build_request(facts: dict) -> dict:
    return {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM_PROMPT,
        # The note travels as a JSON value, so it cannot be mistaken for part of the instructions.
        "messages": [{"role": "user", "content": json.dumps(facts, ensure_ascii=False)}],
        # Claude Haiku 4.5 does not support output_config.effort, so only the format is set.
        "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
    }


def draft(client, model_id: str, facts: dict) -> str:
    """Return the model's text. Raises DraftFailed for an outage, a refusal or a cut-off answer."""
    try:
        response = client.invoke_model(
            modelId=model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(build_request(facts)),
        )
        message = json.loads(response["body"].read())
        stop_reason = message["stop_reason"]
        text = "".join(block["text"] for block in message["content"] if block["type"] == "text")
    except ClientError as error:
        permanent = error.response.get("Error", {}).get("Code") in PERMANENT
        raise DraftFailed("MODEL_UNAVAILABLE", retry=not permanent) from error
    except (BotoCoreError, OSError) as error:  # timeouts and connection failures
        raise DraftFailed("MODEL_UNAVAILABLE", retry=True) from error
    except (ValueError, KeyError, TypeError) as error:
        raise DraftFailed("MODEL_UNAVAILABLE", retry=True) from error
    if stop_reason == "refusal":
        raise DraftFailed("MODEL_REFUSED")
    if stop_reason != "end_turn":
        raise DraftFailed("MODEL_CUT_OFF")
    return text
