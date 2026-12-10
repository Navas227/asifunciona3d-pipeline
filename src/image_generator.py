import base64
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

CF_MODELS = (
    "@cf/black-forest-labs/flux-2-dev",
    "@cf/black-forest-labs/flux-1-schnell",
)

STYLE_SUFFIX = (
    ", 3D hyperrealistic longitudinal cross-section cutaway, centered vertically, "
    "isolated on pure pitch black background, Octane Render, Cinema 4D, "
    "volumetric studio rim lighting, glowing cyan and copper internal components, "
    "ultra sharp industrial design render"
)


def _enrich_prompt(raw_prompt: str) -> str:
    """Clean prompt and enforce consistent Octane/Cinema4D longitudinal cutaway style."""
    clean = " ".join(raw_prompt.strip().split())
    clean = re.sub(r"#[0-9A-Fa-f]{6}\b", "", clean)
    clean = re.sub(
        r"\b(no text|no letters|no watermark|without text|vertical 9:16)\b",
        "",
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(r"\s{2,}", " ", clean).strip(" ,.")

    if "octane render" not in clean.lower():
        clean = f"{clean}{STYLE_SUFFIX}"
    return clean


def _save_vertical_png(image_bytes: bytes, output_path: str, crop_bottom_px: int = 0) -> str:
    """Decode raw bytes, optionally strip watermark bar, normalize to 1080x1920 RGB, and save."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if crop_bottom_px > 0 and rgb.height > crop_bottom_px + 200:
            rgb = rgb.crop((0, 0, rgb.width, rgb.height - crop_bottom_px))
        if rgb.size != TARGET_SIZE:
            rgb = ImageOps.fit(rgb, TARGET_SIZE, method=Image.Resampling.LANCZOS)
        rgb.save(output_path, format="PNG")
    return output_path


def _generate_with_cloudflare(
    prompt: str,
    account_id: str,
    api_token: str,
    seed: int = 42,
) -> bytes:
    """Generate clean 768x1344 FLUX image via Cloudflare Workers AI Free Tier."""
    headers = {"Authorization": f"Bearer {api_token}"}
    styled_prompt = _enrich_prompt(prompt)

    last_error: Optional[Exception] = None
    for model_id in CF_MODELS:
        url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_id}"
        is_flux2 = "flux-2" in model_id

        for attempt in range(3):
            try:
                if is_flux2:
                    # flux-2-dev requires multipart/form-data fields
                    multipart_fields = {
                        "prompt": (None, styled_prompt),
                        "width": (None, "768"),
                        "height": (None, "1344"),
                        "steps": (None, "20"),
                        "seed": (None, str(seed)),
                    }
                    response = requests.post(url, headers=headers, files=multipart_fields, timeout=120)
                else:
                    # flux-1-schnell expects JSON payload
                    json_headers = {**headers, "Content-Type": "application/json"}
                    payload = {
                        "prompt": styled_prompt,
                        "width": 768,
                        "height": 1344,
                        "steps": 8,
                        "seed": seed,
                    }
                    response = requests.post(url, headers=json_headers, json=payload, timeout=120)

                if response.status_code == 200:
                    data = response.json()
                    b64_img = data.get("result", {}).get("image")
                    if b64_img:
                        return base64.b64decode(b64_img)
                    last_error = RuntimeError(f"Cloudflare {model_id} sin imagen: {str(data)[:220]}")
                else:
                    last_error = RuntimeError(
                        f"Cloudflare {model_id} ({response.status_code}): {response.text[:240]}"
                    )
                    if response.status_code in (400, 404):
                        break
                    if response.status_code in (429, 500, 502, 503):
                        time.sleep(6 * (attempt + 1))
                        continue
                    break
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(5)

    raise RuntimeError(f"Cloudflare Workers AI falló: {last_error}")


def _extract_retry_seconds(text: str, default: int = 48) -> int:
    match = re.search(r"retry\s+after\s+(\d+)\s*s", text, re.IGNORECASE)
    if match:
        return int(match.group(1)) + 4
    return default


def _generate_with_pollinations_clean(prompt: str, seed: int = 42, max_retries: int = 6) -> bytes:
    """Fallback free generation at 768x1408 with bottom 64px cropped to remove watermark."""
    styled_prompt = _enrich_prompt(prompt)
    encoded_prompt = quote(styled_prompt, safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        f"?width=768&height=1408&model=flux&nologo=true&enhance=true&seed={seed}"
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
    Generate all 7 vertical 1080x1920 images 100% automatically and watermark-free.
    Primary: Cloudflare Workers AI (@cf/black-forest-labs/flux-2-dev, free tier).
    Fallback: Cloudflare flux-1-schnell -> Pollinations with bottom watermark cropped out.
    """
    os.makedirs(out_dir, exist_ok=True)
    cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()

    prompt_keys = sorted(
        [k for k in plan.keys() if k.startswith("prompt_img_")],
        key=lambda k: int(k.split("_")[-1]),
    )
    if not prompt_keys:
        raise ValueError("El plan no contiene claves 'prompt_img_X'.")

    image_paths: dict[str, str] = {}
    video_seed = abs(hash(plan.get("slug", "asifunciona3d"))) % 100000
    use_cloudflare = bool(cf_account and cf_token)

    for step, p_key in enumerate(prompt_keys, start=1):
        img_key = f"img{step}"
        out_path = os.path.join(out_dir, f"{img_key}.png")
        image_bytes: Optional[bytes] = None
        crop_watermark = 0

        if use_cloudflare:
            try:
                if step > 1:
                    time.sleep(1.5)
                print(f"[image_generator] Generando {img_key}/{len(prompt_keys)} con Cloudflare FLUX.2-dev (768x1344)...")
                image_bytes = _generate_with_cloudflare(
                    plan[p_key],
                    account_id=cf_account,
                    api_token=cf_token,
                    seed=video_seed,
                )
            except Exception as exc:
                print(f"[image_generator] Cloudflare falló ({exc}). Cambiando a respaldo limpio...")
                use_cloudflare = False

        if image_bytes is None:
            if step > 1:
                print(f"[image_generator] Esperando {POLLINATIONS_COOLDOWN_S}s antes de {img_key}...")
                time.sleep(POLLINATIONS_COOLDOWN_S)
            print(f"[image_generator] Generando {img_key}/{len(prompt_keys)} con Pollinations sin marca...")
            image_bytes = _generate_with_pollinations_clean(plan[p_key], seed=video_seed)
            crop_watermark = 64

        _save_vertical_png(image_bytes, out_path, crop_bottom_px=crop_watermark)
        image_paths[img_key] = out_path
        print(f"[image_generator] Guardada {img_key} en {out_path} (1080x1920)")

    return image_paths
