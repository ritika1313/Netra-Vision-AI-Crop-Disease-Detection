import asyncio
import json
import os
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("GEMINI_API_KEY", "test-only-key")

import httpx
from fastapi.testclient import TestClient
from google.genai.errors import APIError
from PIL import Image

from main import app
import routes.analyse as analyse
import services.database as database
import services.vision as vision


def image_bytes(
    image_format: str = "PNG",
    size: tuple[int, int] = (32, 24),
) -> bytes:
    output = BytesIO()
    Image.new("RGB", size).save(output, format=image_format)
    return output.getvalue()


def analysis_result(crop: str = "tomato") -> dict:
    return {
        "crop_detected": crop,
        "severity": "mild",
        "diseases": [
            {
                "name": "leaf spot",
                "confidence": 0.8,
                "description": "Small dark spots are visible.",
            }
        ],
        "treatments": [
            {
                "treatment_name": "Remove affected leaves",
                "treatment_type": "preventive",
                "instructions": "Remove affected leaves and monitor the plant.",
                "urgency": "within_week",
            }
        ],
        "overall_health": "The plant has visible leaf spots.",
        "additional_notes": "Test fixture response.",
    }


def api_error(code: int) -> APIError:
    return APIError(
        code,
        {
            "error": {
                "code": code,
                "message": f"Mock Gemini error {code}",
                "status": "MOCK_ERROR",
            }
        },
    )


def mock_gemini_client(*side_effects):
    generate_content = AsyncMock(side_effect=list(side_effects))
    client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content)
        )
    )
    return client, generate_content


class AnalyseEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = TemporaryDirectory()
        database_path = Path(self.temp_directory.name) / "test-analyses.db"
        self.database_patcher = patch.object(
            database,
            "DATABASE_PATH",
            database_path,
        )
        self.database_patcher.start()
        self.save_image_patcher = patch.object(analyse, "save_image")
        self.save_image_patcher.start()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.save_image_patcher.stop()
        self.database_patcher.stop()
        self.temp_directory.cleanup()

    def test_single_image_analysis_persists_result(self) -> None:
        expected = analysis_result()
        with patch.object(
            analyse,
            "vision_analyse_image",
            new=AsyncMock(return_value=expected),
        ):
            response = self.client.post(
                "/analyse/",
                files={
                    "file": (
                        "leaf.png",
                        image_bytes(),
                        "image/png",
                    )
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["result"], expected)
        self.assertIn("analysis_id", body)

        persisted = self.client.get(f"/analyses/{body['analysis_id']}")
        self.assertEqual(persisted.status_code, 200)
        self.assertEqual(persisted.json()["result"], expected)

    def test_single_image_normalizes_webp_bytes_labeled_as_jpeg(self) -> None:
        expected = analysis_result()
        with patch.object(
            analyse,
            "vision_analyse_image",
            new=AsyncMock(return_value=expected),
        ) as analyze:
            response = self.client.post(
                "/analyse/",
                files={
                    "file": (
                        "leaf.jpg",
                        image_bytes("WEBP"),
                        "image/jpeg",
                    )
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["content_type"], "image/jpeg")
        self.assertEqual(analyze.await_args.args[1], "image/jpeg")
        with Image.open(BytesIO(analyze.await_args.args[0])) as sent_image:
            self.assertEqual(sent_image.format, "JPEG")

    def test_batch_processes_multiple_images(self) -> None:
        expected = [analysis_result("tomato"), analysis_result("potato")]
        with patch.object(
            analyse,
            "vision_analyse_image",
            new=AsyncMock(side_effect=expected),
        ):
            response = self.client.post(
                "/analyse/batch",
                files=[
                    ("files", ("tomato.png", image_bytes(), "image/png")),
                    ("files", ("potato.png", image_bytes(), "image/png")),
                ],
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["summary"], {"total": 2, "succeeded": 2, "failed": 0})
        self.assertEqual(
            [item["result"]["result"] for item in body["results"]],
            expected,
        )
        self.assertTrue(all(item["status"] == "success" for item in body["results"]))

    def test_batch_normalizes_webp_bytes_labeled_as_jpeg(self) -> None:
        expected = analysis_result()
        with patch.object(
            analyse,
            "vision_analyse_image",
            new=AsyncMock(return_value=expected),
        ) as analyze:
            response = self.client.post(
                "/analyse/batch",
                files=[
                    ("files", ("leaf.jpg", image_bytes("WEBP"), "image/jpeg"))
                ],
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["summary"], {"total": 1, "succeeded": 1, "failed": 0})
        self.assertEqual(body["results"][0]["content_type"], "image/jpeg")
        self.assertEqual(analyze.await_args.args[1], "image/jpeg")
        with Image.open(BytesIO(analyze.await_args.args[0])) as sent_image:
            self.assertEqual(sent_image.format, "JPEG")

    def test_batch_returns_partial_results_after_one_gemini_failure(self) -> None:
        expected_first = analysis_result("tomato")
        expected_last = analysis_result("potato")
        with patch.object(
            analyse,
            "vision_analyse_image",
            new=AsyncMock(
                side_effect=[
                    expected_first,
                    api_error(504),
                    expected_last,
                ]
            ),
        ):
            response = self.client.post(
                "/analyse/batch",
                files=[
                    ("files", ("tomato.png", image_bytes(), "image/png")),
                    ("files", ("failed.png", image_bytes(), "image/png")),
                    ("files", ("potato.png", image_bytes(), "image/png")),
                ],
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["summary"], {"total": 3, "succeeded": 2, "failed": 1})
        self.assertEqual(body["results"][0]["result"]["result"], expected_first)
        self.assertEqual(body["results"][1]["status"], "error")
        self.assertEqual(body["results"][1]["error"]["status_code"], 504)
        self.assertIsNone(body["results"][1]["result"])
        self.assertEqual(body["results"][2]["result"]["result"], expected_last)

    def test_batch_rejects_more_than_five_images(self) -> None:
        with patch.object(analyse, "vision_analyse_image", new=AsyncMock()) as analyze:
            response = self.client.post(
                "/analyse/batch",
                files=[
                    ("files", (f"{index}.png", image_bytes(), "image/png"))
                    for index in range(analyse.MAX_BATCH_IMAGES + 1)
                ],
            )

        self.assertEqual(response.status_code, 413)
        analyze.assert_not_awaited()

    def test_rejects_invalid_file_type(self) -> None:
        with patch.object(analyse, "vision_analyse_image", new=AsyncMock()) as analyze:
            response = self.client.post(
                "/analyse/",
                files={"file": ("notes.txt", b"not an image", "text/plain")},
            )

        self.assertEqual(response.status_code, 400)
        analyze.assert_not_awaited()

    def test_rejects_oversized_image(self) -> None:
        oversized = b"x" * (15 * 1024 * 1024 + 1)
        with patch.object(analyse, "vision_analyse_image", new=AsyncMock()) as analyze:
            response = self.client.post(
                "/analyse/",
                files={"file": ("large.png", oversized, "image/png")},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("15 MB", response.json()["detail"])
        analyze.assert_not_awaited()

    def test_rejects_corrupt_image(self) -> None:
        with patch.object(analyse, "vision_analyse_image", new=AsyncMock()) as analyze:
            response = self.client.post(
                "/analyse/",
                files={"file": ("broken.png", b"not an image", "image/png")},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Invalid or corrupt image")
        analyze.assert_not_awaited()

    def test_maps_gemini_status_codes_to_http_responses(self) -> None:
        expected_statuses = {
            429: 429,
            500: 503,
            502: 503,
            503: 503,
            504: 504,
        }
        for provider_status, expected_status in expected_statuses.items():
            with self.subTest(provider_status=provider_status):
                with patch.object(
                    analyse,
                    "vision_analyse_image",
                    new=AsyncMock(side_effect=api_error(provider_status)),
                ):
                    response = self.client.post(
                        "/analyse/",
                        files={
                            "file": (
                                "leaf.png",
                                image_bytes(),
                                "image/png",
                            )
                        },
                    )

                self.assertEqual(response.status_code, expected_status)

    def test_maps_transport_and_overall_timeout_errors(self) -> None:
        error_cases = (
            (httpx.RemoteProtocolError("connection closed"), 503),
            (TimeoutError("analysis deadline"), 504),
        )
        for error, expected_status in error_cases:
            with self.subTest(expected_status=expected_status):
                with patch.object(
                    analyse,
                    "vision_analyse_image",
                    new=AsyncMock(side_effect=error),
                ):
                    response = self.client.post(
                        "/analyse/",
                        files={
                            "file": (
                                "leaf.png",
                                image_bytes(),
                                "image/png",
                            )
                        },
                    )

                self.assertEqual(response.status_code, expected_status)


class GeminiRetryTests(unittest.TestCase):
    def test_retries_each_transient_status_before_succeeding(self) -> None:
        for status_code in (429, 500, 502, 503, 504):
            with self.subTest(status_code=status_code):
                client, generate_content = mock_gemini_client(
                    api_error(status_code),
                    SimpleNamespace(text=json.dumps(analysis_result())),
                )
                with (
                    patch.object(vision, "client", client),
                    patch.object(vision.asyncio, "sleep", new=AsyncMock()) as sleep,
                    patch.object(vision.random, "uniform", return_value=0),
                ):
                    result = asyncio.run(
                        vision.analyse_image(b"image bytes", "image/png")
                    )

                self.assertEqual(result, analysis_result())
                self.assertEqual(generate_content.await_count, 2)
                self.assertEqual(sleep.await_count, 1)
                self.assertEqual(
                    [
                        item.kwargs["model"]
                        for item in generate_content.await_args_list
                    ],
                    [vision.ANALYSIS_MODELS[0], vision.ANALYSIS_MODELS[1]],
                )

    def test_retries_transient_504_then_falls_back_to_next_model(self) -> None:
        client, generate_content = mock_gemini_client(
            api_error(504),
            api_error(504),
            api_error(504),
            SimpleNamespace(text=json.dumps(analysis_result())),
        )
        with (
            patch.object(vision, "client", client),
            patch.object(vision.asyncio, "sleep", new=AsyncMock()),
            patch.object(vision.random, "uniform", return_value=0),
        ):
            result = asyncio.run(
                vision.analyse_image(b"image bytes", "image/png")
            )

        self.assertEqual(result, analysis_result())
        attempted_models = [
            call.kwargs["model"] for call in generate_content.await_args_list
        ]
        self.assertEqual(
            attempted_models,
            [
                vision.ANALYSIS_MODELS[0],
                vision.ANALYSIS_MODELS[1],
                vision.ANALYSIS_MODELS[2],
                vision.ANALYSIS_MODELS[0],
            ],
        )

    def test_falls_back_without_retry_for_unknown_model(self) -> None:
        client, generate_content = mock_gemini_client(
            api_error(404),
            SimpleNamespace(text=json.dumps(analysis_result())),
        )
        with patch.object(vision, "client", client):
            result = asyncio.run(
                vision.analyse_image(b"image bytes", "image/png")
            )

        self.assertEqual(result, analysis_result())
        self.assertEqual(generate_content.await_count, 2)
        self.assertEqual(
            generate_content.await_args_list[1].kwargs["model"],
            vision.ANALYSIS_MODELS[1],
        )

    def test_does_not_retry_authentication_or_malformed_request_errors(self) -> None:
        for status_code in (400, 401, 403):
            with self.subTest(status_code=status_code):
                client, generate_content = mock_gemini_client(
                    api_error(status_code),
                    SimpleNamespace(text=json.dumps(analysis_result())),
                )
                with patch.object(vision, "client", client):
                    with self.assertRaises(APIError):
                        asyncio.run(
                            vision.analyse_image(b"image bytes", "image/png")
                        )

                self.assertEqual(generate_content.await_count, 1)

    def test_transport_failure_retries_then_uses_next_model(self) -> None:
        failure = httpx.RemoteProtocolError("connection closed")
        client, generate_content = mock_gemini_client(
            failure,
            failure,
            failure,
            SimpleNamespace(text=json.dumps(analysis_result())),
        )
        with (
            patch.object(vision, "client", client),
            patch.object(vision.asyncio, "sleep", new=AsyncMock()),
            patch.object(vision.random, "uniform", return_value=0),
        ):
            result = asyncio.run(
                vision.analyse_image(b"image bytes", "image/png")
            )

        self.assertEqual(result, analysis_result())
        self.assertEqual(generate_content.await_count, 4)
        self.assertEqual(
            [
                item.kwargs["model"]
                for item in generate_content.await_args_list
            ],
            [
                vision.ANALYSIS_MODELS[0],
                vision.ANALYSIS_MODELS[1],
                vision.ANALYSIS_MODELS[2],
                vision.ANALYSIS_MODELS[0],
            ],
        )

    def test_invalid_analysis_json_is_not_reported_as_success(self) -> None:
        client, _ = mock_gemini_client(
            SimpleNamespace(text="{invalid json")
        )
        with patch.object(vision, "client", client):
            with self.assertRaisesRegex(ValueError, "invalid analysis response"):
                asyncio.run(vision.analyse_image(b"image bytes", "image/png"))

    def test_analysis_with_wrong_schema_is_not_reported_as_success(self) -> None:
        client, _ = mock_gemini_client(SimpleNamespace(text='{"severity":"mild"}'))
        with patch.object(vision, "client", client):
            with self.assertRaisesRegex(ValueError, "invalid analysis response"):
                asyncio.run(vision.analyse_image(b"image bytes", "image/png"))

    def test_failure_logs_do_not_include_api_key(self) -> None:
        fake_key = "test-key-that-must-not-be-logged"
        error = APIError(
            403,
            {"message": f"Rejected key {fake_key}", "status": "PERMISSION_DENIED"},
        )
        client, _ = mock_gemini_client(error)
        with (
            patch.object(vision, "api_key", fake_key),
            patch.object(vision, "client", client),
            self.assertLogs("services.vision", level="WARNING") as captured,
        ):
            with self.assertRaises(APIError):
                asyncio.run(vision.analyse_image(b"image bytes", "image/png"))

        self.assertNotIn(fake_key, "\n".join(captured.output))

    def test_analysis_has_an_overall_deadline(self) -> None:
        async def slow_analysis(
            image_content: bytes,
            content_type: str,
        ) -> None:
            await asyncio.sleep(
                (len(image_content) + len(content_type)) * 0.05
            )

        with (
            patch.object(vision, "ANALYSIS_TIMEOUT_SECONDS", 0.001),
            patch.object(
                vision,
                "_analyse_with_fallback",
                new=AsyncMock(side_effect=slow_analysis),
            ),
        ):
            with self.assertRaises(TimeoutError):
                asyncio.run(vision.analyse_image(b"image bytes", "image/png"))


if __name__ == "__main__":
    unittest.main()
