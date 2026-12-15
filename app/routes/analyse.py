import logging
import sqlite3
import uuid

import httpx
from fastapi import APIRouter, File, HTTPException, UploadFile
from google.genai.errors import APIError

from services.database import get_analysis, save_analysis
from services.image import save_image, resize_image_if_needed, validate_image
from services.vision import analyse_image as vision_analyse_image


router = APIRouter(prefix="/analyse", tags=["Analyse"])
analyses_router = APIRouter(prefix="/analyses", tags=["Analyses"])
logger = logging.getLogger(__name__)
MAX_BATCH_IMAGES = 5
TRANSIENT_GEMINI_STATUS_CODES = {429, 500, 502, 503, 504}


async def process_single_image(file: UploadFile) -> dict:
    content = await file.read()
    uploaded_content_type = file.content_type or ""
    validation = validate_image(content, uploaded_content_type)
    if not validation["is_valid"]:
        raise HTTPException(status_code=400, detail=validation["message"])

    content_type = validation["content_type"]
    processed = resize_image_if_needed(content)
    filename = file.filename or "upload.jpg"
    extension = "jpg" if content_type == "image/jpeg" else "png"
    stored_filename = f"{uuid.uuid4().hex}.{extension}"

    try:
        save_image(processed, "uploads", stored_filename)
    except OSError as error:
        logger.exception("Could not save uploaded image")
        raise HTTPException(
            status_code=500,
            detail="Uploaded image could not be saved.",
        ) from error

    try:
        result = await vision_analyse_image(processed, content_type)
    except APIError as error:
        logger.error("Gemini analysis ended with HTTP %s", error.code)
        if error.code == 429:
            raise HTTPException(
                status_code=429,
                detail="Gemini rate limit reached. Please retry shortly.",
            ) from error
        if error.code == 504:
            raise HTTPException(
                status_code=504,
                detail="Gemini analysis timed out after bounded retries.",
            ) from error
        if error.code in {500, 502, 503}:
            raise HTTPException(
                status_code=503,
                detail="Gemini is temporarily unavailable. Please retry shortly.",
            ) from error
        if error.code == 404:
            raise HTTPException(
                status_code=502,
                detail="No configured Gemini model is currently available.",
            ) from error
        if error.code in {401, 403}:
            raise HTTPException(
                status_code=502,
                detail="Gemini authentication failed. Verify GEMINI_API_KEY.",
            ) from error
        raise HTTPException(
            status_code=502,
            detail="Gemini rejected the image analysis request.",
        ) from error
    except httpx.TimeoutException as error:
        raise HTTPException(
            status_code=504,
            detail="Gemini image analysis timed out.",
        ) from error
    except httpx.TransportError as error:
        raise HTTPException(
            status_code=503,
            detail="Gemini could not be reached. Please retry shortly.",
        ) from error
    except TimeoutError as error:
        raise HTTPException(
            status_code=504,
            detail="Gemini analysis exceeded the overall time limit.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="Gemini returned an invalid analysis response.",
        ) from error

    analysis_id = uuid.uuid4().hex
    return save_analysis(analysis_id, filename, content_type, result)


@router.post("/batch")
async def analyse_images(files: list[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="At least one image is required.")
    if len(files) > MAX_BATCH_IMAGES:
        raise HTTPException(
            status_code=413,
            detail=f"A batch can contain at most {MAX_BATCH_IMAGES} images.",
        )

    results = []
    for file in files:
        try:
            result = await process_single_image(file)
        except HTTPException as error:
            results.append(
                {
                    "filename": file.filename,
                    "result": None,
                    "content_type": file.content_type,
                    "status": "error",
                    "error": {
                        "status_code": error.status_code,
                        "detail": error.detail,
                    },
                }
            )
        except sqlite3.Error:
            logger.exception(
                "Could not persist analysis for uploaded file %s",
                file.filename,
            )
            results.append(
                {
                    "filename": file.filename,
                    "result": None,
                    "content_type": file.content_type,
                    "status": "error",
                    "error": {
                        "status_code": 500,
                        "detail": "Analysis could not be saved.",
                    },
                }
            )
        else:
            results.append(
                {
                    "filename": file.filename,
                    "result": result,
                    "content_type": result["content_type"],
                    "status": "success",
                }
            )

    successful = sum(item["status"] == "success" for item in results)
    failed = len(results) - successful
    return {
        "message": (
            "Batch analysis completed."
            if failed == 0
            else "Batch analysis completed with per-image errors."
        ),
        "results": results,
        "summary": {
            "total": len(results),
            "succeeded": successful,
            "failed": failed,
        },
    }


@router.post("/")
async def analyse_image(file: UploadFile = File(...)) -> dict:
    result = await process_single_image(file)
    return {
        "filename": file.filename,
        **result,
        "content_type": result["content_type"],
        "message": "Image received and processed for disease detection.",
    }


@analyses_router.get("/{analysis_id}")
async def get_analysis_by_id(analysis_id: str) -> dict:
    analysis = get_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return analysis
