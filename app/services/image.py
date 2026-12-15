import io
import os
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError


ALLOWED_IMAGE_TYPES = {
    "image/jpeg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}
OUTPUT_MIME_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
}
MAX_IMAGE_DIMENSION = 2048
MAX_IMAGE_SIZE_BYTES = 15 * 1024 * 1024


def _load_image(content: bytes) -> tuple[Image.Image, str, str]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as probe:
                image_format = probe.format
                if image_format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Only JPEG, PNG and WebP images are supported.")
                probe.verify()

            with Image.open(io.BytesIO(content)) as source:
                source.load()
                image = ImageOps.exif_transpose(source)
                image.load()
                output_format = image_format
                if image_format == "WEBP":
                    has_alpha = "A" in image.getbands() or "transparency" in image.info
                    output_format = "PNG" if has_alpha else "JPEG"
                if output_format == "JPEG" and image.mode not in {
                    "RGB",
                    "L",
                    "CMYK",
                }:
                    image = image.convert("RGB")
                elif output_format == "PNG" and image.mode == "CMYK":
                    image = image.convert("RGB")
                return image.copy(), image_format, output_format
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as error:
        raise ValueError("Invalid or corrupt image.") from error


def validate_image(content: bytes, content_type: str | None) -> dict:
    if content_type not in ALLOWED_IMAGE_TYPES:
        return {"is_valid": False, "message": "Image type not allowed"}

    size_mb = len(content) / (1024 * 1024)
    if len(content) > MAX_IMAGE_SIZE_BYTES:
        return {
            "is_valid": False,
            "message": "Image size exceeds 15 MB limit",
        }

    try:
        image, image_format, output_format = _load_image(content)
    except ValueError:
        return {"is_valid": False, "message": "Invalid or corrupt image"}

    try:
        declared_format = ALLOWED_IMAGE_TYPES[content_type]
        if image_format != declared_format and not (
            image_format == "WEBP"
            and declared_format in {"JPEG", "WEBP"}
        ):
            return {"is_valid": False, "message": "Image type does not match content"}

        return {
            "is_valid": True,
            "message": "Image is valid",
            "width": image.width,
            "height": image.height,
            "size_db": size_mb,
            "content_type": OUTPUT_MIME_TYPES[output_format],
        }
    finally:
        image.close()


def resize_image_if_needed(content: bytes) -> bytes:
    image, _, output_format = _load_image(content)
    try:
        image.thumbnail(
            (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION),
            Image.Resampling.LANCZOS,
        )
        output = io.BytesIO()
        image.save(output, format=output_format)
        return output.getvalue()
    finally:
        image.close()


def save_image(content: bytes, upload_path: str, filename: str) -> str:
    os.makedirs(upload_path, exist_ok=True)
    file_path = os.path.join(upload_path, filename)

    with open(file_path, "wb") as image_file:
        image_file.write(content)
    return file_path
