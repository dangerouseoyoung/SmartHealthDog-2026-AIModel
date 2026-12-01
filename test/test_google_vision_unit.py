"""Offline tests (프로젝트 루트): python -m pytest -q test/test_google_vision_unit.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from PIL import Image
from google.api_core import exceptions as errors
from ocr.google_vision_ocr import extract_document, extract_text, validate_image


def png_bytes():
    out = io.BytesIO()
    Image.new("RGB", (12, 12), "white").save(out, format="PNG")
    return out.getvalue()


def response(text="hello", message="", code=0):
    return SimpleNamespace(
        error=SimpleNamespace(message=message, code=code),
        full_text_annotation=SimpleNamespace(text=text),
    )


class OCRTests(unittest.TestCase):
    def setUp(self):
        # 사용량 카운터(Redis)를 건드리지 않도록 예약 함수를 대체한다.
        from unittest.mock import patch
        patcher = patch("ocr.google_vision_ocr.reserve_document_text_unit")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_empty(self):
        self.assertEqual(extract_text(b"")["error"], "INVALID_IMAGE")

    def test_wrong_type(self):
        self.assertEqual(extract_text("not bytes")["error"], "INVALID_IMAGE")

    def test_pdf(self):
        self.assertEqual(extract_text(b"%PDF-1.4 fake")["error"], "UNSUPPORTED_FORMAT")

    def test_broken_image(self):
        self.assertEqual(extract_text(png_bytes()[:35])["error"], "INVALID_IMAGE")

    def test_large(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {"OCR_MAX_IMAGE_BYTES": "10"}):
            self.assertEqual(validate_image(png_bytes()), "IMAGE_TOO_LARGE")

    def test_success(self):
        client = Mock()
        client.document_text_detection.return_value = response(" 고양이\n ")
        self.assertEqual(extract_text(png_bytes(), client=client),
                         {"success": True, "rawText": "고양이", "error": None})
        self.assertEqual(client.document_text_detection.call_args.kwargs["timeout"], 60)

    def test_decompression_bomb_is_too_large_and_not_billed(self):
        buffer = io.BytesIO()
        Image.new("1", (20000, 10000)).save(buffer, "PNG")  # 2억 픽셀, 수십 KB
        for extract in (extract_text, extract_document):
            client = Mock()
            result = extract(buffer.getvalue(), client=client)
            self.assertFalse(result["success"])
            self.assertEqual(result["error"], "IMAGE_TOO_LARGE")
            client.document_text_detection.assert_not_called()

    def test_no_text(self):
        client = Mock()
        client.document_text_detection.return_value = response("")
        self.assertEqual(extract_text(png_bytes(), client=client)["error"], "NO_TEXT_DETECTED")

    def test_provider_auth_response(self):
        client = Mock()
        client.document_text_detection.return_value = response(message="forbidden", code=7)
        self.assertEqual(extract_text(png_bytes(), client=client)["error"], "OCR_AUTH_ERROR")

    def test_provider_rate_response(self):
        client = Mock()
        client.document_text_detection.return_value = response(message="quota", code=8)
        self.assertEqual(extract_text(png_bytes(), client=client)["error"], "OCR_RATE_LIMIT")

    def test_auth_exception(self):
        client = Mock()
        client.document_text_detection.side_effect = errors.PermissionDenied("secret")
        self.assertEqual(extract_text(png_bytes(), client=client)["error"], "OCR_AUTH_ERROR")

    def test_timeout(self):
        client = Mock()
        client.document_text_detection.side_effect = errors.DeadlineExceeded("timeout")
        self.assertEqual(extract_text(png_bytes(), client=client)["error"], "OCR_TIMEOUT")

    def test_rate_limit(self):
        client = Mock()
        client.document_text_detection.side_effect = errors.ResourceExhausted("quota")
        self.assertEqual(extract_text(png_bytes(), client=client)["error"], "OCR_RATE_LIMIT")

    def test_other_error(self):
        client = Mock()
        client.document_text_detection.side_effect = RuntimeError("sensitive error")
        self.assertEqual(extract_text(png_bytes(), client=client),
                         {"success": False, "rawText": None, "error": "OCR_SERVICE_ERROR"})


if __name__ == "__main__":
    unittest.main()
