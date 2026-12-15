import argparse
import asyncio
import base64
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from services.image import resize_image_if_needed, validate_image
from services.vision import ANALYSIS_MODELS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = Path(__file__).resolve().parent / "275d582ebea54f67b54c4af216395bb6.jpg"
API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
DESCRIPTION_PROMPT = (
    "Describe the visible plant and any clearly observable symptoms. "
    "Do not infer a disease if the image is unclear."
)


def _failure_detail(response: httpx.Response, api_key: str) -> str:
    try:
        payload = response.json()
        error = payload.get("error", {})
        detail = error.get("message") or response.text
    except (ValueError, AttributeError):
        detail = response.text
    return str(detail).replace(api_key, "[REDACTED]")[:500]


def _response_text(payload: dict[str, Any]) -> str:
    text_parts = []
    for candidate in payload.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text")
            if isinstance(text, str):
                text_parts.append(text)
    return "\n".join(text_parts)


async def _run_model(
    client: httpx.AsyncClient,
    model: str,
    image_data: str,
    content_type: str,
    api_key: str,
    timeout_seconds: int,
    streaming: bool,
) -> dict[str, Any]:
    url = f"{API_BASE_URL}/{model}:{'streamGenerateContent' if streaming else 'generateContent'}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": DESCRIPTION_PROMPT},
                    {
                        "inline_data": {
                            "mime_type": content_type,
                            "data": image_data,
                        }
                    },
                ]
            }
        ]
    }
    headers = {"x-goog-api-key": api_key}
    started = time.perf_counter()
    first_event_ms: float | None = None
    first_text_ms: float | None = None
    status_code: int | None = None
    text_parts: list[str] = []

    try:
        async with asyncio.timeout(timeout_seconds + 5):
            if streaming:
                async with client.stream(
                    "POST",
                    url,
                    params={"alt": "sse"},
                    headers=headers,
                    json=payload,
                ) as response:
                    status_code = response.status_code
                    if status_code >= 400:
                        await response.aread()
                        return {
                            "model": model,
                            "elapsed_seconds": round(time.perf_counter() - started, 2),
                            "http_status": status_code,
                            "error": _failure_detail(response, api_key),
                        }

                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        event_data = line[5:].strip()
                        if not event_data or event_data == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(event_data)
                        except json.JSONDecodeError:
                            continue
                        if first_event_ms is None:
                            first_event_ms = round(
                                (time.perf_counter() - started) * 1000, 1
                            )
                        chunk_text = _response_text(chunk)
                        if chunk_text:
                            if first_text_ms is None:
                                first_text_ms = round(
                                    (time.perf_counter() - started) * 1000, 1
                                )
                            text_parts.append(chunk_text)
            else:
                response = await client.post(
                    url,
                    headers=headers,
                    json=payload,
                )
                status_code = response.status_code
                if status_code >= 400:
                    return {
                        "model": model,
                        "elapsed_seconds": round(time.perf_counter() - started, 2),
                        "http_status": status_code,
                        "error": _failure_detail(response, api_key),
                    }
                text_parts.append(_response_text(response.json()))

        return {
            "model": model,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "http_status": status_code,
            "first_event_ms": first_event_ms if streaming else None,
            "first_text_ms": first_text_ms if streaming else None,
            "description": "\n".join(text_parts)[:500],
            "error": None if text_parts else "Successful HTTP response contained no text.",
        }
    except (httpx.HTTPError, TimeoutError, ValueError) as error:
        detail = str(error).replace(api_key, "[REDACTED]")[:500]
        return {
            "model": model,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "http_status": status_code,
            "first_event_ms": first_event_ms if streaming else None,
            "first_text_ms": first_text_ms if streaming else None,
            "error": f"{type(error).__name__}: {detail}",
        }


async def _diagnose(
    image_data: str,
    content_type: str,
    api_key: str,
    timeout_seconds: int,
    streaming: bool,
) -> None:
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        for model in ANALYSIS_MODELS:
            result = await _run_model(
                client,
                model,
                image_data,
                content_type,
                api_key,
                timeout_seconds,
                streaming,
            )
            result["mode"] = "stream" if streaming else "generate"
            print(json.dumps(result, ensure_ascii=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe each configured Gemini model with one crop-image request."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE,
        help="Image file to send (default: a small project sample image).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=60,
        help="Per-model timeout; each model is called only once (default: 60).",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming to record first-event and first-text latency.",
    )
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be greater than zero")

    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is missing from the project .env file.")
    if not args.image.is_file():
        raise SystemExit(f"Image file does not exist: {args.image}")

    image_content = args.image.read_bytes()
    declared_type = mimetypes.guess_type(args.image.name)[0] or "image/jpeg"
    validation = validate_image(image_content, declared_type)
    if not validation["is_valid"]:
        raise SystemExit(f"Image validation failed: {validation['message']}")

    normalized_content = resize_image_if_needed(image_content)
    encoded_image = base64.b64encode(normalized_content).decode("ascii")
    asyncio.run(
        _diagnose(
            encoded_image,
            validation["content_type"],
            api_key,
            args.timeout_seconds,
            args.stream,
        )
    )


if __name__ == "__main__":
    main()
