"""OpenAI Responses API adapter with server-side credentials."""

from dataclasses import dataclass, field
import json
import os
import socket
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-5.4-mini"
MISSING_KEY = "Set OPENAI_API_KEY in .env and restart the app to use OpenAI."
STRING = {"type": "string"}


def object_schema(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def array_schema(items):
    return {"type": "array", "items": items}


@dataclass(frozen=True)
class Model:
    name: str
    api_key: str = field(repr=False)

    @classmethod
    def from_env(cls):
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            return None
        name = os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL
        return cls(name, key)

    def ask(self, instructions, *, schema, max_output_tokens=3500, **context):
        payload = {
            "model": self.name, "instructions": instructions,
            "input": json.dumps(context, ensure_ascii=False),
            "text": {"format": {"type": "json_schema", "name": "wiki_response",
                                "schema": schema, "strict": True}},
            "store": False, "max_output_tokens": max_output_tokens,
        }
        request = Request(RESPONSES_URL, json.dumps(payload).encode(),
                          {"Content-Type": "application/json",
                           "Authorization": f"Bearer {self.api_key}"}, method="POST")
        try:
            with urlopen(request, timeout=40) as response:
                data = json.load(response)
        except HTTPError as error:
            quota_exhausted = False
            with error:
                if error.code == 429:
                    try:
                        quota_exhausted = json.load(error).get("error", {}).get("code") == "insufficient_quota"
                    except (ValueError, AttributeError):
                        pass
            messages = {
                401: "OpenAI rejected the API key. Check your .env file and restart the app.",
                403: "OpenAI denied access. Check the API key permissions and project.",
                404: f"OpenAI could not find {self.name} for this project. Check OPENAI_MODEL.",
                429: ("The OpenAI project has insufficient API quota."
                      if quota_exhausted else "OpenAI rate-limited the request. Try again shortly."),
            }
            raise RuntimeError(messages.get(error.code, f"OpenAI returned HTTP {error.code}.")) from None
        except URLError as error:
            if isinstance(error.reason, socket.gaierror):
                raise RuntimeError("This process could not resolve api.openai.com.") from None
            raise RuntimeError("This process could not reach api.openai.com.") from None
        except TimeoutError:
            raise RuntimeError("The OpenAI request timed out.") from None
        except (ValueError, UnicodeError):
            raise RuntimeError("OpenAI returned an unreadable response.") from None

        if not isinstance(data, dict) or data.get("status") != "completed":
            raise RuntimeError("OpenAI could not complete its response.")
        try:
            parts = [part for item in data["output"] if item.get("type") == "message"
                     for part in item["content"]]
            if any(part.get("type") == "refusal" for part in parts):
                raise RuntimeError("OpenAI declined to complete this request.")
            result = json.loads("".join(part["text"] for part in parts if part.get("type") == "output_text"))
            if not isinstance(result, dict):
                raise ValueError("Expected an object")
        except (KeyError, TypeError, ValueError, AttributeError):
            raise RuntimeError("OpenAI returned an unexpected response.") from None
        usage = data.get("usage")
        if isinstance(usage, dict):
            result["_usage"] = {key: usage[key] for key in ("input_tokens", "output_tokens")
                                if isinstance(usage.get(key), int)}
        return result
