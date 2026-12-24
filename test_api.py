import base64
import io
import os
import sys
import unittest
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.testclient import TestClient
import main


def _make_jpeg_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_sharp_lesion_image(size: int = 320) -> np.ndarray:
    rng = np.random.default_rng(42)
    img = rng.integers(150, 210, size=(size, size, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    center = size // 2
    dist = np.sqrt((xx - center) ** 2 + (yy - center) ** 2)
    img[dist < 55] = np.array([95, 58, 42], dtype=np.uint8)
    img[dist < 28] = np.array([62, 34, 24], dtype=np.uint8)
    return img


class DermaIzApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(main.app)

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("status"), "ok")
        self.assertEqual(data.get("num_classes"), 13)
        self.assertIn("ensemble_active", data)

    def test_quality_filter_rejects_dark_and_bright_and_flat(self):
        dark = np.full((300, 300, 3), 10, dtype=np.uint8)
        ok, msg = main.check_image_quality(dark)
        self.assertFalse(ok)
        self.assertIsNotNone(msg)

        bright = np.full((300, 300, 3), 250, dtype=np.uint8)
        ok, msg = main.check_image_quality(bright)
        self.assertFalse(ok)
        self.assertIsNotNone(msg)

        flat = np.full((300, 300, 3), 128, dtype=np.uint8)
        ok, msg = main.check_image_quality(flat)
        self.assertFalse(ok)
        self.assertIsNotNone(msg)

    def test_quality_filter_accepts_sharp_textured_image(self):
        sharp = _make_sharp_lesion_image()
        ok, msg = main.check_image_quality(sharp)
        self.assertTrue(ok)
        self.assertIsNone(msg)

    def test_analyze_rejects_invalid_mime_and_corrupt_bytes(self):
        r1 = self.client.post(
            "/analyze",
            files={"file": ("note.txt", b"hello", "text/plain")},
        )
        self.assertEqual(r1.status_code, 400)

        r2 = self.client.post(
            "/analyze",
            files={"file": ("bad.jpg", b"not-a-real-jpeg", "image/jpeg")},
        )
        self.assertEqual(r2.status_code, 400)

        r3 = self.client.post(
            "/analyze",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        self.assertEqual(r3.status_code, 400)

    def test_analyze_valid_image_schema(self):
        img_bytes = _make_jpeg_bytes(_make_sharp_lesion_image())
        resp = self.client.post(
            "/analyze",
            files={"file": ("lesion.jpg", img_bytes, "image/jpeg")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertIn(data["prediction"], main.CLASSES)
        self.assertTrue(0.0 <= data["confidence"] <= 1.0)
        self.assertTrue(0.0 <= data["raw_confidence"] <= 1.0)
        self.assertTrue(0.0 <= data["entropy"] <= 1.0)
        self.assertEqual(data["temperature"], main.TEMPERATURE)
        self.assertIsInstance(data["is_uncertain"], bool)
        self.assertIsInstance(data["is_quality_ok"], bool)

        # Grad-CAM base64 geçerli JPEG olmalı
        decoded = base64.b64decode(data["gradcam_base64"])
        self.assertGreater(len(decoded), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
