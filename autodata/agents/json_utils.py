from __future__ import annotations

import json
from pydantic import BaseModel, ValidationError
from autodata.core.errors import ParseError


def extract_json_object(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    raise ParseError(f"No JSON object found in model output: {text[:200]}")


def parse_model_json(model_cls: type[BaseModel], text: str) -> BaseModel:
    try:
        obj = json.loads(extract_json_object(text))
        return model_cls.model_validate(obj)
    except (json.JSONDecodeError, ValidationError, ParseError) as e:
        raise ParseError(f"Could not parse {model_cls.__name__}: {e}\nOutput was:\n{text}") from e
