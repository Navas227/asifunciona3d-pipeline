from io import BytesIO
import os
import re
import time
from typing import Optional
from urllib.parse import quote

from PIL import Image, ImageOps
import requests

TARGET_SIZE = (1080, 1920)
POLLINATIONS_COOLDOWN_S = 47

STYLE_SUFFIX = (
    ", 3D hyperrealistic longitudinal cross-section cutaway, centered vertically, "
    "pure pitch black background, Octane Render, Cinema 4D, volumetric rim lighting, "
    "ultra sharp technical illustration, vertical 9:16, no text, no letters, no watermark"
)


def _enrich_prompt(raw_prompt: str) -> str:
    """Normalize prompt and guarantee the Octane/Cinema4D longitudinal cutaway style."""
    clean = " ".join(raw_prompt.strip().split())
    # Strip raw hex tokens so Flux never renders '#000000' or '#00E5FF' as text
    clean = re.sub(r"#[0-9A-Fa-f]{6}\b", "", clean)
    clean = re.sub(r"\s{2,}", " ", clean).strip(" ,.")

    if "octane render" not in clean.lower():
        clean = f"{clean}{STYLE_SUFFIX}"
    elif "no text" not in clean.lower():
        clean = f"{clean}, no text, no letters"
    return clean


def _save_vertical_png(image_bytes: bytes, output_path: str) -> str:
    """Decode raw image bytes, normalize to 1080x1920 RGB, and save as PNG."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.size != TARGET_SIZE:
            rgb = ImageOps.fit(rgb, TARGET_SIZE, method=Image.Resampling.LANCZOS)
        rgb.save(output_path, format="PNG")
    return output_path


def _extract_retry_seconds(text: str, default: int = 48) -> int:
    """Parse 'Retry after Xs' from Pollinations rate-limit response."""
    match = re.search(r"retry\s+after\s+(\d+)\s*s", text, re.IGNORECASE)
    if match:
        return int(match.group(1)) + 4
    return default


def _generate_with_pollinations(prompt: str, seed: int = 42, max_retries: int = 6) -> bytes:
    """Generate image via Pollinations Flux endpoint respecting the 1 req / 45s IP rate limit."""
    styled_prompt = _enrich_prompt(prompt)
    encoded_prompt = quote(styled_prompt, safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        f"?width=576&height=1024&model=flux&nologo=true&enhance=false&seed={seed}"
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


def generate_all_images(plan: dict, out_dir: str) -> dict[str, str]:
    """
    Generate all prompt_img_1..N images defined in the plan (7 images by default).
    """
    os.makedirs(out_dir, exist_ok=True)
    prompt_keys = sorted(
        [k for k in plan.keys() if k.startswith("prompt_img_")],
        key=lambda k: int(k.split("_")[-1]),
    )
    if not prompt_keys:
        raise ValueError("El plan no contiene claves 'prompt_img_X'.")

    image_paths: dict[str, str] = {}
    # Keep a fixed seed per video so object proportions, lighting and camera stay consistent across all 7 cuts
    video_seed = abs(hash(plan.get("slug", "asifunciona3d"))) % 100000

    for step, p_key in enumerate(prompt_keys, start=1):
        img_key = f"img{step}"
        out_path = os.path.join(out_dir, f"{img_key}.png")

        if step > 1:
            print(f"[image_generator] Esperando {POLLINATIONS_COOLDOWN_S}s antes de {img_key}...")
            time.sleep(POLLINATIONS_COOLDOWN_S)

        print(f"[image_generator] Generando {img_key}/{len(prompt_keys)} con Pollinations Flux...")
        image_bytes = _generate_with_pollinations(plan[p_key], seed=video_seed)
        _save_vertical_png(image_bytes, out_path)
        image_paths[img_key] = out_path
        print(f"[image_generator] Guardada {img_key} en {out_path} (1080x1920)")

    return image_paths
