import asyncio
import json
import logging
import os
import random
from pathlib import Path

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError


env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path, override=True)

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

REQUEST_TIMEOUT_MS = 20_000
ANALYSIS_TIMEOUT_SECONDS = 75
MAX_MODEL_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 0.5
RETRY_MAX_DELAY_SECONDS = 2.0
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=None,
    ),
)
logger = logging.getLogger(__name__)
ANALYSIS_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
)
REQUIRED_ANALYSIS_FIELDS = {
    "crop_detected",
    "severity",
    "diseases",
    "treatments",
    "overall_health",
    "additional_notes",
}
VALID_SEVERITIES = {"healthy", "mild", "moderate", "severe", "critical"}
VALID_TREATMENT_TYPES = {"organic", "chemical", "preventive"}
VALID_TREATMENT_URGENCIES = {"immediate", "within_week", "seasonal"}

CROP_ANALYSIS_PROMPT = """
You are an expert agricultural scientist specializing in crop
disease detection.

Analyze the provided image of a crop or plant and return a
detailed disease assessment.

Return ONLY a valid JSON object with exactly this structure:

{
    "crop_detected": "Name of detected crop or None",
    "severity": "healthy",
    "diseases": [
        {
            "name": "Disease name",
            "confidence": 0.0,
            "description": "Brief description of visible symptoms"
        }
    ],
    "treatments": [
        {
            "treatment_name": "Name of treatment",
            "treatment_type": "organic",
            "instructions": "Step-by-step treatment instructions",
            "urgency": "within_week"
        }
    ],
    "overall_health": "One sentence summary of plant health",
    "additional_notes": "Other observations or recommendations"
}

Rules:
- severity must be healthy, mild, moderate, severe, or critical.
- treatment_type must be organic, chemical, or preventive.
- urgency must be immediate, within_week, or seasonal.
- confidence must be a number between 0.0 and 1.0.
- If no disease is detected, return an empty diseases list.
- Do not invent a disease if the image is unclear.
- Recommend treatments appropriate to the identified disease.
"""


def _failure_reason(error: Exception) -> str:
    reason = getattr(error, "message", None) or str(error)
    if api_key:
        reason = reason.replace(api_key, "[REDACTED]")
    return reason[:500]


def _retry_delay(attempt: int) -> float:
    base_delay = min(
        RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1)),
        RETRY_MAX_DELAY_SECONDS,
    )
    return base_delay + random.uniform(0, base_delay * 0.25)


def _validate_analysis_result(result: object) -> dict:
    if not isinstance(result, dict) or set(result) != REQUIRED_ANALYSIS_FIELDS:
        raise ValueError("Gemini response does not match the required schema.")
    if (
        not isinstance(result["crop_detected"], str)
        or result["severity"] not in VALID_SEVERITIES
        or not isinstance(result["diseases"], list)
        or not isinstance(result["treatments"], list)
        or not isinstance(result["overall_health"], str)
        or not isinstance(result["additional_notes"], str)
    ):
        raise ValueError("Gemini response contains invalid field values.")

    for disease in result["diseases"]:
        if (
            not isinstance(disease, dict)
            or set(disease) != {"name", "confidence", "description"}
            or not isinstance(disease["name"], str)
            or not isinstance(disease["confidence"], (int, float))
            or isinstance(disease["confidence"], bool)
            or not 0 <= disease["confidence"] <= 1
            or not isinstance(disease["description"], str)
        ):
            raise ValueError("Gemini response contains an invalid disease entry.")

    for treatment in result["treatments"]:
        if (
            not isinstance(treatment, dict)
            or set(treatment)
            != {
                "treatment_name",
                "treatment_type",
                "instructions",
                "urgency",
            }
            or not isinstance(treatment["treatment_name"], str)
            or treatment["treatment_type"] not in VALID_TREATMENT_TYPES
            or not isinstance(treatment["instructions"], str)
            or treatment["urgency"] not in VALID_TREATMENT_URGENCIES
        ):
            raise ValueError("Gemini response contains an invalid treatment entry.")

    return result


async def _analyse_with_fallback(
    image_content: bytes,
    content_type: str,
) -> dict:
    contents = [
        CROP_ANALYSIS_PROMPT,
        types.Part.from_bytes(data=image_content, mime_type=content_type),
    ]
    config = types.GenerateContentConfig(response_mime_type="application/json")
    last_error: APIError | httpx.TransportError | None = None

    unavailable_models: set[str] = set()
    for attempt in range(1, MAX_MODEL_ATTEMPTS + 1):
        for model in ANALYSIS_MODELS:
            if model in unavailable_models:
                continue
            try:
                response = await client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                result = _validate_analysis_result(json.loads(response.text))
                logger.info("Crop image analysis completed with model %s", model)
                return result
            except APIError as error:
                last_error = error
                reason = _failure_reason(error)
                logger.warning(
                    "Gemini model %s failed with HTTP %s on attempt %s/%s: %s",
                    model,
                    error.code,
                    attempt,
                    MAX_MODEL_ATTEMPTS,
                    reason,
                )
                if error.code == 404:
                    unavailable_models.add(model)
                    continue
                if error.code not in RETRYABLE_STATUS_CODES:
                    raise
                if attempt < MAX_MODEL_ATTEMPTS:
                    await asyncio.sleep(_retry_delay(attempt))
            except httpx.TransportError as error:
                last_error = error
                logger.warning(
                    "Gemini model %s failed with transport error on attempt "
                    "%s/%s: %s",
                    model,
                    attempt,
                    MAX_MODEL_ATTEMPTS,
                    _failure_reason(error),
                )
                if attempt < MAX_MODEL_ATTEMPTS:
                    await asyncio.sleep(_retry_delay(attempt))
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                logger.error(
                    "Gemini model %s returned an invalid analysis response: %s",
                    model,
                    _failure_reason(error),
                )
                raise ValueError("Gemini returned an invalid analysis response.") from error

    if last_error is not None:
        raise last_error
    raise RuntimeError("No Gemini models are configured for crop analysis.")


async def analyse_image(image_content: bytes, content_type: str) -> dict:
    try:
        async with asyncio.timeout(ANALYSIS_TIMEOUT_SECONDS):
            return await _analyse_with_fallback(image_content, content_type)
    except TimeoutError:
        logger.error(
            "Gemini image analysis exceeded the %s-second overall deadline",
            ANALYSIS_TIMEOUT_SECONDS,
        )
        raise
