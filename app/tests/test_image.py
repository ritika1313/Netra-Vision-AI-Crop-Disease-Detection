import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from services.image import (
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_SIZE_BYTES,
    resize_image_if_needed,
    save_image,
    validate_image,
)


def image_bytes(
    image_format: str = "PNG",
    mode: str = "RGB",
    size: tuple[int, int] = (32, 24),
    exif: Image.Exif | None = None,
) -> bytes:
    image = Image.new(mode, size)
    output = io.BytesIO()
    if exif is None:
        image.save(output, format=image_format)
    else:
        image.save(output, format=image_format, exif=exif)
    return output.getvalue()


class ImageServiceTests(unittest.TestCase):
    def test_accepts_jpeg_and_png(self) -> None:
        for content_type, image_format in (
            ("image/jpeg", "JPEG"),
            ("image/png", "PNG"),
        ):
            with self.subTest(content_type=content_type):
                result = validate_image(
                    image_bytes(image_format=image_format),
                    content_type,
                )
                self.assertTrue(result["is_valid"])

    def test_normalizes_webp_bytes_mislabeled_as_jpeg(self) -> None:
        content = image_bytes("WEBP")

        validation = validate_image(content, "image/jpeg")
        resized = resize_image_if_needed(content)

        self.assertTrue(validation["is_valid"])
        self.assertEqual(validation["content_type"], "image/jpeg")
        with Image.open(io.BytesIO(resized)) as image:
            self.assertEqual(image.format, "JPEG")

    def test_normalizes_transparent_webp_to_png(self) -> None:
        content = image_bytes("WEBP", "RGBA")

        validation = validate_image(content, "image/webp")
        resized = resize_image_if_needed(content)

        self.assertTrue(validation["is_valid"])
        self.assertEqual(validation["content_type"], "image/png")
        with Image.open(io.BytesIO(resized)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.mode, "RGBA")

    def test_rejects_unsupported_content_type(self) -> None:
        result = validate_image(b"not an image", "image/gif")

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["message"], "Image type not allowed")

    def test_rejects_files_over_15_mib(self) -> None:
        result = validate_image(
            b"x" * (MAX_IMAGE_SIZE_BYTES + 1),
            "image/png",
        )

        self.assertFalse(result["is_valid"])
        self.assertEqual(
            result["message"],
            "Image size exceeds 15 MB limit",
        )

    def test_rejects_corrupt_image(self) -> None:
        result = validate_image(b"not a decodable image", "image/png")

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["message"], "Invalid or corrupt image")

    def test_rejects_mime_type_that_does_not_match_image(self) -> None:
        result = validate_image(image_bytes(), "image/jpeg")

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["message"], "Image type does not match content")

    def test_applies_exif_orientation_before_reporting_dimensions(self) -> None:
        exif = Image.Exif()
        exif[274] = 6
        content = image_bytes("JPEG", size=(20, 10), exif=exif)

        result = validate_image(content, "image/jpeg")

        self.assertTrue(result["is_valid"])
        self.assertEqual((result["width"], result["height"]), (10, 20))

    def test_resizes_rgba_png_without_losing_alpha(self) -> None:
        content = image_bytes("PNG", "RGBA", (MAX_IMAGE_DIMENSION + 20, 10))

        resized = resize_image_if_needed(content)
        with Image.open(io.BytesIO(resized)) as image:
            self.assertEqual(image.mode, "RGBA")
            self.assertEqual(image.width, MAX_IMAGE_DIMENSION)

    def test_resizes_grayscale_png(self) -> None:
        content = image_bytes("PNG", "L", (MAX_IMAGE_DIMENSION + 20, 10))

        resized = resize_image_if_needed(content)
        with Image.open(io.BytesIO(resized)) as image:
            self.assertEqual(image.mode, "L")
            self.assertEqual(image.width, MAX_IMAGE_DIMENSION)

    def test_saves_content_to_upload_directory(self) -> None:
        content = b"image content"

        with tempfile.TemporaryDirectory() as upload_path:
            saved_path = Path(save_image(content, upload_path, "upload.jpg"))

            self.assertEqual(saved_path, Path(upload_path) / "upload.jpg")
            self.assertEqual(saved_path.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
