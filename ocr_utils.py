"""Image OCR utilities for extracting news article text from uploaded screenshots or photos."""

from __future__ import annotations

import io
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

_PS_SCRIPT = Path(__file__).resolve().parent / "ocr_win.ps1"


@dataclass(frozen=True)
class OCRResult:
    """Extracted text and metadata from an uploaded article image."""

    text: str
    width: int
    height: int
    engine: str


def _prepare_image(image_bytes: bytes) -> tuple[Image.Image, int, int]:
    """Load, orient, and upscale small images to improve OCR readability."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    orig_w, orig_h = img.size

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # Upscale small screenshots for better OCR accuracy
    if orig_w < 1000:
        scale = min(2.0, 1000.0 / max(orig_w, 1))
        new_size = (max(1, int(orig_w * scale)), max(1, int(orig_h * scale)))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    return img, orig_w, orig_h


def _normalize_ocr_text(raw_text: str) -> str:
    """Clean whitespace artifacts from OCR output."""
    text = re.sub(r"\s+", " ", raw_text or "").strip()
    return text


def extract_text_from_image(image_bytes: bytes) -> OCRResult:
    """Extract readable article text from image bytes using Windows OCR or pytesseract."""
    img, orig_w, orig_h = _prepare_image(image_bytes)

    if os.name == "nt" and _PS_SCRIPT.exists():
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_path = tmp.name
        tmp.close()
        try:
            img.save(tmp_path, format="PNG")
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(_PS_SCRIPT),
                    "-ImagePath",
                    tmp_path,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=20,
            )
            if proc.returncode == 0:
                cleaned = _normalize_ocr_text(proc.stdout)
                return OCRResult(
                    text=cleaned,
                    width=orig_w,
                    height=orig_h,
                    engine="Windows OCR",
                )
            win_err = proc.stderr.strip()
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    else:
        win_err = "Windows OCR script unavailable"

    try:
        import pytesseract

        cleaned = _normalize_ocr_text(pytesseract.image_to_string(img))
        return OCRResult(
            text=cleaned,
            width=orig_w,
            height=orig_h,
            engine="Tesseract OCR",
        )
    except Exception as exc:
        raise RuntimeError(f"OCR failed ({win_err}; fallback error: {exc})") from exc
