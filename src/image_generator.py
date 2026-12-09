from io import BytesIO
import os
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
# Endpoints vigentes de Hugging Face Inference Providers (router.huggingface.co)
HF_IMAGE_URLS = (
    "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
    "https://router.huggingface.co/hf-inference/models/stabilityai/stable-diffusion-xl-base-1.0",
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


def _generate_with_huggingface(prompt: str, hf_token: str, max_retries: int = 3) -> bytes:
    """Fallback image generation using Hugging Face router.huggingface.co."""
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
    for url in HF_IMAGE_URLS:
        for attempt in range(max_retries):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=120)
            except requests.RequestException as req_err:
                last_error = req_err
                print(f"[image_generator] Error de red en {url}: {req_err}")
                break

            if response.status_code == 200 and response.headers.get("content-type", "").startswith("image/"):
                return response.content

            if response.status_code in (401, 403, 404, 410):
                last_error = RuntimeError(f"Endpoint HF ({response.status_code}) en {url}: {response.text[:180]}")
                print(f"[image_generator] {last_error}")
                break

            if response.status_code in (503, 429):
                wait_s = 15
                try:
                    data = response.json()
                    wait_s = min(int(float(data.get("estimated_time", 15))) + 2, 45)
                except ValueError:
                    pass
                last_error = RuntimeError(f"HF temporal ({response.status_code}): {response.text[:180]}")
                if attempt < max_retries - 1:
                    print(f"[image_generator] HF saturado, esperando {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                break

            last_error = RuntimeError(f"Error en HF ({response.status_code}): {response.text[:200]}")
            break

    raise RuntimeError(f"No se pudo generar la imagen con Hugging Face: {last_error}")


def _generate_with_pollinations(prompt: str, seed: int = 42, max_retries: int = 3) -> bytes:
    """Second free fallback using Pollinations Flux endpoint (no API key required)."""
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
            last_error = RuntimeError(f"Pollinations ({response.status_code}): {response.text[:180]}")
        except requests.RequestException as exc:
            last_error = exc
        if attempt < max_retries - 1:
            time.sleep(5 * (attempt + 1))

    raise RuntimeError(f"No se pudo generar la imagen con Pollinations: {last_error}")


def generate_3_images(plan: dict, out_dir: str) -> dict[str, str]:
    """
    Generate the 3 vertical 1080x1920 images from plan['prompt_img_1..3'].

    1. Tries Gemini Image (if quota > 0).
    2. Falls back to Hugging Face router (FLUX.1-schnell / SDXL).
    3. Falls back to Pollinations Flux if HF has token/provider restrictions.
    """
    os.makedirs(out_dir, exist_ok=True)
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    hf_token = os.environ.get("HF_TOKEN", "").strip()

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
                    print("[image_generator] Gemini Image sin cuota gratuita (limit: 0). Pasando a proveedores abiertos...")
                    use_gemini = False
                else:
                    print(f"[image_generator] Error en Gemini Image ({exc}). Pasando a respaldo...")
                    use_gemini = False

        # 2. Respaldo con Hugging Face
        if image_bytes is None and hf_token:
            try:
                print(f"[image_generator] Generando {key} con Hugging Face...")
                image_bytes = _generate_with_huggingface(prompt, hf_token)
            except Exception as exc:
                print(f"[image_generator] Hugging Face falló ({exc}). Probando respaldo Pollinations...")

        # 3. Respaldo final gratuito con Pollinations (misma seed base para consistencia)
        if image_bytes is None:
            print(f"[image_generator] Generando {key} con Pollinations Flux...")
            image_bytes = _generate_with_pollinations(prompt, seed=100 + idx)

        generated_refs.append(image_bytes)
        _save_vertical_png(image_bytes, out_path)
        image_paths[key] = out_path
        print(f"[image_generator] Guardada {key} en {out_path} (1080x1920)")

    return image_paths
