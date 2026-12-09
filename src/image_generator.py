from io import BytesIO
import os
import re
import time
from typing import Optional
from urllib.parse import quote

from google import genai
from google.genai import types
from google.genai.errors import APIError
from PIL import Image, ImageOps
import requests

TARGET_SIZE = (1080, 1920)
GEMINI_IMAGE_MODELS = (
    "gemini-2.5-flash-image",
)
QUOTA_BILLING_MARKERS = (
    "quota",
    "billing",
    "billed",
    "resource_exhausted",
    "rate limit",
    "exceeded",
    "payment",
    "not supported",
    "enterprise",
    "limit: 0",
    "429",
    "402",
    "403",
)


def _is_quota_or_billing_error(exc: Exception) -> bool:
    """Return True when an exception indicates Gemini image quota, billing, or access limits."""
    if isinstance(exc, APIError):
        status = getattr(exc, "code", None)
        if status in (400, 402, 403, 404, 429):
            return True
    msg = str(exc).lower()
    return any(marker in msg for marker in QUOTA_BILLING_MARKERS)


def _save_vertical_png(image_bytes: bytes, output_path: str) -> str:
    """Decode raw image bytes, normalize to 1080x1920 RGB, and save as PNG."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.size != TARGET_SIZE:
            rgb = ImageOps.fit(rgb, TARGET_SIZE, method=Image.Resampling.LANCZOS)
        rgb.save(output_path, format="PNG")
    return output_path


def _generate_with_gemini_image(
    prompt: str,
    api_key: str,
    reference_images: Optional[list[bytes]] = None,
) -> bytes:
    """Generate a 9:16 image via Gemini Developer API multimodal generate_content."""
    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )

    contents: list[object] = [prompt]
    if reference_images:
        contents[0] = (
            "Maintaining the exact same object, camera angle, framing, and Octane Render "
            "aesthetic on a pure pitch-black background (#000000) as the reference image(s): "
            + prompt
        )
        for ref_bytes in reference_images:
            contents.append(Image.open(BytesIO(ref_bytes)))

    last_error: Optional[Exception] = None
    for model_name in GEMINI_IMAGE_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio="9:16"),
                ),
            )
            candidates = getattr(response, "candidates", None) or []
            for candidate in candidates:
                content = getattr(candidate, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline_data = getattr(part, "inline_data", None)
                    if inline_data and getattr(inline_data, "data", None):
                        return inline_data.data
            raise RuntimeError(f"{model_name} no devolvió datos de imagen en la respuesta.")
        except Exception as exc:
            last_error = exc
            if _is_quota_or_billing_error(exc):
                raise
            time.sleep(3)

    raise RuntimeError(f"Gemini Image no pudo generar la imagen: {last_error}")


def _extract_retry_seconds(text: str, default: int = 48) -> int:
    """Parse 'Retry after Xs' from Pollinations rate-limit response."""
    match = re.search(r"retry\s+after\s+(\d+)\s*s", text, re.IGNORECASE)
    if match:
        return int(match.group(1)) + 4
    return default


def _generate_with_pollinations(prompt: str, seed: int = 42, max_retries: int = 5) -> bytes:
    """Generate image via Pollinations Flux endpoint respecting the 1 req / 45s IP rate limit."""
    encoded_prompt = quote(prompt, safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        f"?width=576&height=1024&model=flux&nologo=true&seed={seed}"
    )
    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=120)
            if response.status_code == 200 and response.headers.get("content-type", "").startswith("image/"):
                return response.content

            body_preview = response.text[:250]
            last_error = RuntimeError(f"Pollinations ({response.status_code}): {body_preview}")

            if response.status_code in (402, 429, 503):
                wait_s = _extract_retry_seconds(body_preview, default=48)
                print(f"[image_generator] Límite de velocidad en Pollinations. Esperando {wait_s}s...")
                time.sleep(wait_s)
                continue
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(10)

    raise RuntimeError(f"No se pudo generar la imagen con Pollinations: {last_error}")


def generate_3_images(plan: dict, out_dir: str) -> dict[str, str]:
    """
    Generate the 3 vertical 1080x1920 images from plan['prompt_img_1..3'].

    1. Tries Gemini Image (if quota > 0).
    2. Falls back to Pollinations Flux with a 47s cooldown between images.
    """
    os.makedirs(out_dir, exist_ok=True)
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

    use_gemini = bool(gemini_key)
    image_paths: dict[str, str] = {}
    generated_refs: list[bytes] = []

    for idx in (1, 2, 3):
        key = f"img{idx}"
        prompt_key = f"prompt_img_{idx}"
        prompt = plan[prompt_key]
        out_path = os.path.join(out_dir, f"{key}.png")

        image_bytes: Optional[bytes] = None

        # 1. Intento con Gemini Image
        if use_gemini:
            try:
                print(f"[image_generator] Generando {key} con Gemini Image (v1beta)...")
                image_bytes = _generate_with_gemini_image(
                    prompt,
                    gemini_key,
                    reference_images=generated_refs if generated_refs else None,
                )
            except Exception as exc:
                if _is_quota_or_billing_error(exc):
                    print("[image_generator] Gemini Image sin cuota gratuita (limit: 0). Pasando a Pollinations Flux...")
                    use_gemini = False
                else:
                    print(f"[image_generator] Error en Gemini Image ({exc}). Pasando a Pollinations Flux...")
                    use_gemini = False

        # 2. Respaldo gratuito con Pollinations (respeta el límite de 1 imagen cada 45s por IP)
        if image_bytes is None:
            if idx > 1:
                print("[image_generator] Esperando 47s para respetar el límite gratuito de Pollinations...")
                time.sleep(47)
            print(f"[image_generator] Generando {key} con Pollinations Flux...")
            image_bytes = _generate_with_pollinations(prompt, seed=100 + idx)

        generated_refs.append(image_bytes)
        _save_vertical_png(image_bytes, out_path)
        image_paths[key] = out_path
        print(f"[image_generator] Guardada {key} en {out_path} (1080x1920)")

    return image_paths
