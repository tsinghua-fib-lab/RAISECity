"""Image encoding and processing utilities (deduplicated from 7+ scripts)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image


# ---------------------------------------------------------------------------
# MIME helpers
# ---------------------------------------------------------------------------

_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def get_image_mime_type(image_path: str) -> str:
    """Return the MIME type for an image based on its file extension."""
    ext = Path(image_path).suffix.lower()
    return _MIME_TYPES.get(ext, "image/jpeg")


# ---------------------------------------------------------------------------
# Size checks
# ---------------------------------------------------------------------------

def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """Return (width, height) of an image, or (0, 0) on failure."""
    try:
        with Image.open(image_path) as img:
            return img.size
    except Exception:
        return (0, 0)


def is_image_size_valid(image_path: str, min_width: int = 100, min_height: int = 100) -> bool:
    """Check whether an image meets minimum size requirements."""
    w, h = get_image_dimensions(image_path)
    return w >= min_width and h >= min_height


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def resize_image_if_needed(
    image_path: str,
    *,
    quality: int = 85,
    max_size: Optional[Tuple[int, int]] = None,
) -> Optional[str]:
    """Load an image, optionally resize, compress to JPEG, and return base64 string.

    Args:
        image_path: Path to the source image.
        quality: JPEG quality (1-100).
        max_size: If provided, thumbnail the image to fit within (w, h).

    Returns:
        Base64-encoded JPEG string, or None on failure.
    """
    try:
        with Image.open(image_path) as img:
            # Convert to RGB
            if img.mode in ("RGBA", "LA"):
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[-1] if img.mode == "RGBA" else None)
                img = background
            elif img.mode != "RGB":
                img = img.convert("RGB")

            if max_size is not None:
                img.thumbnail(max_size, Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            buf.seek(0)
            return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None


def encode_image_to_base64(image_path: str, *, quality: int = 95) -> Optional[str]:
    """Encode an image file to a ``data:<mime>;base64,...`` URL.

    This is the canonical version used by all VLM-calling code.
    """
    b64 = resize_image_if_needed(image_path, quality=quality)
    if b64:
        mime = get_image_mime_type(image_path)
        return f"data:{mime};base64,{b64}"
    return None


def encode_image_raw_base64(image_path: str) -> Optional[str]:
    """Encode an image file to raw base64 (no compression, no data URL prefix)."""
    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        print(f"Error reading image {image_path}: {e}")
        return None


def list_image_files(directory: str, extensions: Optional[set] = None) -> list[str]:
    """Return sorted list of image file paths in a directory."""
    if extensions is None:
        extensions = {".png", ".jpg", ".jpeg", ".webp"}
    p = Path(directory)
    if not p.is_dir():
        return []
    return sorted(str(f) for f in p.iterdir() if f.suffix.lower() in extensions)
