from io import BytesIO
import os
import time
from typing import Optional

from google import genai
from google.genai import types
from google.genai.errors import APIError
from PIL import Image, ImageOps
import requests

TARGET_SIZE = (1080, 1920)
IMAGEN_MODEL = "imagen-3.0-generate-002"
HF_FLUX_URLS = (
    "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
    "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell",
)
QUOTA_BILLING_MARKERS = (
    "quota",
    "billing",
    "billed",
    "resource_exhausted",
    "rate limit",
    "exceeded",
    "payment",
    "429",
    "402",
    "403",
)


def _is_quota_or_billing_error(exc: Exception) -> bool:
    """Return True when an exception indicates Imagen quota, billing, or access limits."""
    if isinstance(exc, APIError):
        status = getattr(exc, "code", None)
        if status in (400, 402, 403, 429):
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


def _generate_with_imagen(prompt: str, api_key: str) -> bytes:
    """Generate a 9:16 image via Google GenAI Imagen 3."""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_images(
        model=IMAGEN_MODEL,
        prompt=prompt,
        config=types.GenerateImagesConfig(
            number_of_images=1,
            aspect_ratio="9:16",
            output_mime_type="image/png",
        ),
    )
    if not response.generated_images:
        raise RuntimeError("Imagen 3 no devolvió ninguna imagen.")
    image_bytes: Optional[bytes] = response.generated_images[0].image.image_bytes
    if not image_bytes:
        raise RuntimeError("Imagen 3 devolvió bytes vacíos.")
    return image_bytes


def _generate_with_huggingface(prompt: str, hf_token: str, max_retries: int = 4) -> bytes:
    """Fallback image generation using Hugging Face FLUX.1-schnell."""
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Accept": "image/png",
    }
    payload = {
        "inputs": prompt,
        "parameters": {
            "width": 576,
            "height": 1024,
            "num_inference_steps": 4,
        },
    }

    last_error: Optional[Exception] = None
    for url in HF_FLUX_URLS:
        for attempt in range(max_retries):
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            if response.status_code == 200 and response.headers.get("content-type", "").startswith("image/"):
                return response.content

            if response.status_code in (404, 410):
                last_error = RuntimeError(f"Endpoint HF no disponible ({response.status_code}): {url}")
                break

            if response.status_code in (503, 429):
                wait_s = 15
                try:
                    data = response.json()
                    wait_s = min(int(float(data.get("estimated_time", 15))) + 2, 45)
                except ValueError:
                    pass
                last_error = RuntimeError(f"HF temporal ({response.status_code}): {response.text[:200]}")
                if attempt < max_retries - 1:
                    time.sleep(wait_s)
                    continue
                break

            raise RuntimeError(
                f"Error en Hugging Face API ({response.status_code}): {response.text[:300]}"
            )

    raise RuntimeError(f"No se pudo generar la imagen con Hugging Face FLUX.1-schnell: {last_error}")


def generate_3_images(plan: dict, out_dir: str) -> dict[str, str]:
    """
    Generate the 3 vertical 1080x1920 images from plan['prompt_img_1..3'].

    Attempts Google GenAI Imagen 3 first using GEMINI_API_KEY; falls back to
    Hugging Face FLUX.1-schnell (HF_TOKEN) on quota/billing errors.
    """
    os.makedirs(out_dir, exist_ok=True)
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    use_hf_fallback = not bool(gemini_key)
    image_paths: dict[str, str] = {}

    for idx in (1, 2, 3):
        key = f"img{idx}"
        prompt_key = f"prompt_img_{idx}"
        prompt = plan[prompt_key]
        out_path = os.path.join(out_dir, f"{key}.png")

        image_bytes: Optional[bytes] = None
        if not use_hf_fallback:
            try:
                print(f"[image_generator] Generando {key} con Imagen 3...")
                image_bytes = _generate_with_imagen(prompt, gemini_key)
            except Exception as exc:
                if _is_quota_or_billing_error(exc):
                    print(f"[image_generator] Imagen 3 sin cuota/facturación ({exc}). Cambiando a Hugging Face FLUX.1-schnell...")
                    use_hf_fallback = True
                else:
                    raise

        if use_hf_fallback:
            if not hf_token:
                raise EnvironmentError(
                    "Imagen 3 requiere facturación/cuota y falta HF_TOKEN para el respaldo gratuito con FLUX.1-schnell."
                )
            print(f"[image_generator] Generando {key} con Hugging Face FLUX.1-schnell...")
            image_bytes = _generate_with_huggingface(prompt, hf_token)

        assert image_bytes is not None
        _save_vertical_png(image_bytes, out_path)
        image_paths[key] = out_path
        print(f"[image_generator] Guardada {key} en {out_path} (1080x1920)")

    return image_paths
