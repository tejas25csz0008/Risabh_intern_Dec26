import os
import random
import shutil
import time
from pathlib import Path
from typing import List

import piexif
import piexif.helper
from google import genai
from google.genai import errors, types
from PIL import Image, PngImagePlugin
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

# --- Configuration ---
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "03"
OUTPUT_DIR = SCRIPT_DIR / "annotated_03"
MODEL_ID = "gemini-3.5-flash-lite"

# Set to True only if your key is a Vertex AI Express Mode key and returns 401/403
USE_VERTEX_EXPRESS = False

RETRYABLE_CODES = {429, 500, 503, 504}
MAX_RETRIES = 5         # Retries per image on temporary 429/503 errors
REQUEST_DELAY = 0.5     # Seconds between successful calls (raise to 4.0-5.0 on free tier)

MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


# --- 1. Annotation Schema ---
class ImageAnnotation(BaseModel):
    caption: str = Field(description="Concise 1-sentence description of the image.")
    category: str = Field(description="High-level scene or subject category.")
    tags: List[str] = Field(description="5 to 10 lowercase searchable keywords.")
    objects: List[str] = Field(description="Primary distinct objects visible in the image.")


# --- 2. Client Initialization ---
def create_client() -> genai.Client:
    if load_dotenv is not None:
        load_dotenv(SCRIPT_DIR / ".env")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set it in PowerShell "
            '($env:GEMINI_API_KEY="YOUR_KEY") or in a .env file next to this script.'
        )

    if USE_VERTEX_EXPRESS:
        return genai.Client(vertexai=True, api_key=api_key)
    return genai.Client(api_key=api_key)


# --- 3. Vision Model Call with Exponential Backoff ---
def annotate_image(client: genai.Client, image_path: Path) -> ImageAnnotation:
    mime_type = MIME_TYPES[image_path.suffix.lower()]
    image_bytes = image_path.read_bytes()
    last_error: Exception | None = None

    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    "Analyze this image accurately for dataset annotation and searchable tagging.",
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ImageAnnotation,
                    temperature=0.2,
                ),
            )
            if not response.text:
                raise ValueError(f"Empty response from {MODEL_ID}")
            return ImageAnnotation.model_validate_json(response.text)

        except errors.APIError as exc:
            last_error = exc
            if exc.code in RETRYABLE_CODES and attempt < MAX_RETRIES - 1:
                wait_s = min(60.0, (2 ** attempt) * 4 + random.uniform(0.5, 2.0))
                print(
                    f"  [{MODEL_ID}] HTTP {exc.code} "
                    f"(attempt {attempt + 1}/{MAX_RETRIES}) - waiting {wait_s:.1f}s..."
                )
                time.sleep(wait_s)
                continue
            raise

    raise RuntimeError(f"Failed after {MAX_RETRIES} retries: {last_error}")


# --- 4. Metadata Writers ---
def build_exif_bytes(src_path: Path, annotation: ImageAnnotation) -> bytes:
    caption_bytes = annotation.caption.encode("utf-8")
    keywords_bytes = (";".join(annotation.tags) + "\x00").encode("utf-16le")
    comment_bytes = piexif.helper.UserComment.dump(
        annotation.model_dump_json(), encoding="unicode"
    )

    try:
        exif_dict = piexif.load(str(src_path))
    except Exception:
        exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}

    exif_dict["0th"][piexif.ImageIFD.ImageDescription] = caption_bytes
    exif_dict["0th"][piexif.ImageIFD.XPKeywords] = keywords_bytes
    exif_dict["Exif"][piexif.ExifIFD.UserComment] = comment_bytes

    try:
        return piexif.dump(exif_dict)
    except ValueError:
        clean_exif = {
            "0th": {
                piexif.ImageIFD.ImageDescription: caption_bytes,
                piexif.ImageIFD.XPKeywords: keywords_bytes,
            },
            "Exif": {
                piexif.ExifIFD.UserComment: comment_bytes,
            },
            "GPS": {},
            "1st": {},
            "thumbnail": None,
        }
        return piexif.dump(clean_exif)


def save_exif_metadata(src_path: Path, dst_path: Path, annotation: ImageAnnotation) -> None:
    """Copy JPEG/WebP and inject annotation into EXIF fields."""
    exif_bytes = build_exif_bytes(src_path, annotation)
    shutil.copy2(src_path, dst_path)

    try:
        piexif.insert(exif_bytes, str(dst_path))
    except Exception:
        if src_path.suffix.lower() == ".webp":
            with Image.open(src_path) as img:
                img.save(dst_path, "WEBP", exif=exif_bytes)
        else:
            dst_path.unlink(missing_ok=True)
            raise


def save_png_metadata(src_path: Path, dst_path: Path, annotation: ImageAnnotation) -> None:
    """Embed annotation into PNG tEXt chunks without losing existing text metadata."""
    with Image.open(src_path) as img:
        meta = PngImagePlugin.PngInfo()
        for key, value in img.info.items():
            if isinstance(value, str):
                meta.add_text(key, value)

        meta.add_text("Description", annotation.caption)
        meta.add_text("Keywords", "; ".join(annotation.tags))
        meta.add_text("AnnotationJSON", annotation.model_dump_json())
        img.save(dst_path, "PNG", pnginfo=meta)


# --- 5. Batch Runner ---
def process_folder(input_dir: Path, output_dir: Path) -> None:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")

    client = create_client()
    output_dir.mkdir(parents=True, exist_ok=True)
    failed_log = output_dir / "failed_images.txt"

    image_files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in MIME_TYPES
    )
    print(f"Model: {MODEL_ID} | Found {len(image_files)} images in '{input_dir}'")

    processed = 0
    skipped = 0
    failed: list[str] = []

    try:
        for idx, src_path in enumerate(image_files, start=1):
            rel_path = src_path.relative_to(input_dir)
            dst_path = output_dir / rel_path
            dst_path.parent.mkdir(parents=True, exist_ok=True)

            if dst_path.exists():
                skipped += 1
                continue

            try:
                annotation = annotate_image(client, src_path)

                if src_path.suffix.lower() == ".png":
                    save_png_metadata(src_path, dst_path, annotation)
                else:
                    save_exif_metadata(src_path, dst_path, annotation)

                processed += 1
                print(f"[{idx}/{len(image_files)}] Annotated -> {rel_path}")
                time.sleep(REQUEST_DELAY)
            except Exception as exc:
                print(f"[{idx}/{len(image_files)}] Failed on {rel_path}: {exc}")
                failed.append(f"{rel_path}\t{exc}")
    except KeyboardInterrupt:
        print("\nStopped by user. Re-run anytime to resume.")
    finally:
        print(f"\nDone. Annotated: {processed} | Skipped: {skipped} | Failed: {len(failed)}")
        if failed:
            failed_log.write_text("\n".join(failed) + "\n", encoding="utf-8")
            print(f"Failure log saved to: {failed_log}")


if __name__ == "__main__":
    process_folder(INPUT_DIR, OUTPUT_DIR)