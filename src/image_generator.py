import base64
from io import BytesIO
import json
import os
import re
import subprocess
import time
from typing import Optional
from urllib.parse import quote

from PIL import Image, ImageOps
import requests

TARGET_SIZE = (1080, 1920)
POLLINATIONS_COOLDOWN_S = 47
ALLOW_POLLINATIONS_FALLBACK = False

STYLE_SUFFIX = (
    " cut in half longitudinally, 3D hyperrealistic cross-section cutaway, "
    "symmetrical front view dead center in frame, isolated on pure pitch black background, "
    "Octane Render, Cinema 4D, volumetric studio rim lighting, "
    "glowing cyan and copper internal mechanical components, ultra sharp industrial design render"
)


def _enrich_prompt(raw_prompt: str) -> str:
    """Match the exact prompt structure that produced the clean centered cutaway in prueba_flux2."""
    clean = " ".join(raw_prompt.strip().split())
    clean = re.sub(r"#[0-9A-Fa-f]{6}\b", "", clean)
    clean = re.sub(
        r"\b(no text|no letters|no watermark|without text|vertical 9:16|unreal engine|split|table|floor|surface|car interior|steering wheel)\b",
        "",
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(r"\s{2,}", " ", clean).strip(" ,.")
    words = clean.split()
    if len(words) > 22:
        clean = " ".join(words[:22]).rstrip(" ,.")

    return f"{clean}{STYLE_SUFFIX}"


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


def _generate_with_flux2_curl(
    styled_prompt: str,
    account_id: str,
    api_token: str,
    seed: int,
) -> bytes:
    """Call Cloudflare @cf/black-forest-labs/flux-2-dev via native curl -F (12 steps for 2 videos/day)."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-2-dev"
    cmd = [
        "curl",
        "-sS",
        "-X",
        "POST",
        url,
        "-H",
        f"Authorization: Bearer {api_token}",
        "-F",
        f"prompt={styled_prompt}",
        "-F",
        "width=768",
        "-F",
        "height=1344",
        "-F",
        "steps=12",
        "-F",
        f"seed={seed}",
    ]
    last_error: Optional[Exception] = None
    for attempt in range(3):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=150)
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                data = json.loads(proc.stdout)
                if data.get("success") and data.get("result", {}).get("image"):
                    return base64.b64decode(data["result"]["image"])
                err_txt = proc.stdout[:260]
                last_error = RuntimeError(f"flux-2-dev respuesta inválida: {err_txt}")
                if "10,000 neurons" in err_txt or "4006" in err_txt:
                    break
            except json.JSONDecodeError as exc:
                last_error = RuntimeError(f"flux-2-dev JSON inválido ({exc}): {proc.stdout[:220]}")
        else:
            last_error = RuntimeError(f"curl exit {proc.returncode}: {proc.stderr[:220]}")
        time.sleep(4 * (attempt + 1))

    raise RuntimeError(str(last_error))


def _generate_with_flux1_schnell(
    styled_prompt: str,
    account_id: str,
    api_token: str,
) -> bytes:
    """Fallback Cloudflare model @cf/black-forest-labs/flux-1-schnell (accepts strictly 'prompt')."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "prompt": f"Vertical 9:16 portrait composition, {styled_prompt}",
    }
    response = requests.post(url, headers=headers, json=payload, timeout=120)
    if response.status_code == 200:
        data = response.json()
        b64_img = data.get("result", {}).get("image")
        if b64_img:
            return base64.b64decode(b64_img)
    raise RuntimeError(f"flux-1-schnell ({response.status_code}): {response.text[:240]}")


def _generate_with_cloudflare(
    prompt: str,
    account_id: str,
    api_token: str,
    seed: int = 42,
) -> bytes:
    styled_prompt = _enrich_prompt(prompt)
    try:
        return _generate_with_flux2_curl(styled_prompt, account_id, api_token, seed)
    except Exception as flux2_err:
        print(f"[image_generator] flux-2-dev aviso ({flux2_err}), probando flux-1-schnell...")
        return _generate_with_flux1_schnell(styled_prompt, account_id, api_token)


def _extract_retry_seconds(text: str, default: int = 48) -> int:
    match = re.search(r"retry\s+after\s+(\d+)\s*s", text, re.IGNORECASE)
    if match:
        return int(match.group(1)) + 4
    return default


def _generate_with_pollinations_clean(prompt: str, seed: int = 42, max_retries: int = 6) -> bytes:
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
                time.sleep(wait_s)
                continue
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(10)

    raise RuntimeError(f"No se pudo generar la imagen con Pollinations: {last_error}")


def generate_all_images(plan: dict, out_dir: str) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()

    if not (cf_account and cf_token) and not ALLOW_POLLINATIONS_FALLBACK:
        raise EnvironmentError("Faltan CLOUDFLARE_ACCOUNT_ID o CLOUDFLARE_API_TOKEN en GitHub Secrets.")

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
                if not ALLOW_POLLINATIONS_FALLBACK:
                    raise RuntimeError(
                        f"Cloudflare agotado o con error (se reinicia a las 00:00 UTC): {exc}"
                    ) from exc
                print(f"[image_generator] Cloudflare falló ({exc}). Cambiando a respaldo limpio...")
                use_cloudflare = False

        if image_bytes is None:
            if step > 1:
                time.sleep(POLLINATIONS_COOLDOWN_S)
            print(f"[image_generator] Generando {img_key}/{len(prompt_keys)} con Pollinations sin marca...")
            image_bytes = _generate_with_pollinations_clean(plan[p_key], seed=video_seed)
            crop_watermark = 64

        _save_vertical_png(image_bytes, out_path, crop_bottom_px=crop_watermark)
        image_paths[img_key] = out_path
        print(f"[image_generator] Guardada {img_key} en {out_path} (1080x1920)")

    return image_paths
