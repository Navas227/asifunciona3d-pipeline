@'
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
CF_STEPS = 20
CF_GUIDANCE = 4.0

STYLE_SUFFIX = (
    " cut in half longitudinally, 3D hyperrealistic cross-section cutaway, "
    "symmetrical front view dead center in frame, isolated on pure pitch black background, "
    "Octane Render, Cinema 4D, volumetric studio rim lighting, "
    "glowing cyan and copper internal mechanical components, ultra sharp industrial design render"
)

HF_FLUX_MODELS = (
    "black-forest-labs/FLUX.1-dev",
    "stabilityai/stable-diffusion-3.5-large",
)


def _enrich_prompt(raw_prompt: str) -> str:
    """Match the exact prompt structure that produced the clean centered cutaway."""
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


def _save_vertical_png(image_bytes: bytes, output_path: str) -> str:
    """Decode raw bytes, normalize cleanly to 1080x1920 RGB, and save."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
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
    """Call Cloudflare @cf/black-forest-labs/flux-2-dev via native curl -F."""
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
        f"steps={CF_STEPS}",
        "-F",
        f"guidance={CF_GUIDANCE}",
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
                if "10,000 neurons" in err_txt or "4006" in err_txt or "Authentication" in err_txt:
                    break
            except json.JSONDecodeError as exc:
                last_error = RuntimeError(f"flux-2-dev JSON inválido ({exc}): {proc.stdout[:220]}")
        else:
            last_error = RuntimeError(f"curl exit {proc.returncode}: {proc.stderr[:220]}")
        time.sleep(4 * (attempt + 1))

    raise RuntimeError(str(last_error))


def _generate_with_huggingface(
    styled_prompt: str,
    hf_token: str,
    seed: int,
) -> bytes:
    """Generate vertical render via Hugging Face Router Inference API."""
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
    }
    last_error: Optional[Exception] = None

    for model in HF_FLUX_MODELS:
        url = f"https://router.huggingface.co/hf-inference/models/{model}"
        payload = {
            "inputs": styled_prompt,
            "parameters": {
                "width": 768,
                "height": 1344,
                "num_inference_steps": 24,
                "guidance_scale": 3.5,
                "seed": seed,
            },
        }
        for attempt in range(2):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=150)
                if response.status_code == 200 and response.content:
                    if response.headers.get("content-type", "").startswith("image/"):
                        return response.content
                last_error = RuntimeError(
                    f"HF {model} ({response.status_code}): {response.text[:220]}"
                )
                if response.status_code in (401, 402, 403, 404, 410):
                    break
                if response.status_code in (429, 500, 502, 503, 504):
                    time.sleep(10 * (attempt + 1))
                    continue
                break
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(5)

    raise RuntimeError(f"Hugging Face falló: {last_error}")


def _generate_with_pollinations(styled_prompt: str, seed: int) -> bytes:
    """
    Free fallback using Pollinations FLUX endpoint.
    Respects the 1-image-per-45s IP rate limit automatically so it never fails on 402/429.
    """
    encoded = quote(styled_prompt)
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width=768&height=1344&model=flux&seed={seed}&nologo=true&enhance=false"
    )
    last_error: Optional[Exception] = None
    for attempt in range(5):
        try:
            response = requests.get(url, timeout=180)
            if response.status_code == 200 and len(response.content) > 5000:
                ctype = response.headers.get("content-type", "")
                if "image" in ctype or response.content[:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1", b"RIFF"):
                    return response.content

            err_body = response.text[:240]
            last_error = RuntimeError(f"Pollinations ({response.status_code}): {err_body}")

            match = re.search(r"Retry after\s+(\d+)s", err_body, re.IGNORECASE)
            wait_s = (int(match.group(1)) + 3) if match else 46
            print(f"[image_generator] Pollinations rate limit, esperando {wait_s}s para generar siguiente imagen...")
            time.sleep(wait_s)
            continue
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(15)

    raise RuntimeError(f"Pollinations falló: {last_error}")


def _build_providers() -> tuple[list[dict], list[dict]]:
    """Separate Cloudflare accounts (for round-robin balancing) from fallback providers."""
    cf_providers: list[dict] = []
    fallbacks: list[dict] = []

    cf_slots = (
        ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "Cloudflare #1 (FLUX.2-dev)"),
        ("CLOUDFLARE_ACCOUNT_ID_2", "CLOUDFLARE_API_TOKEN_2", "Cloudflare #2 (FLUX.2-dev)"),
        ("CLOUDFLARE_ACCOUNT_ID_3", "CLOUDFLARE_API_TOKEN_3", "Cloudflare #3 (FLUX.2-dev)"),
        ("CLOUDFLARE_ACCOUNT_ID_4", "CLOUDFLARE_API_TOKEN_4", "Cloudflare #4 (FLUX.2-dev)"),
    )
    for id_env, tok_env, label in cf_slots:
        cf_id = os.environ.get(id_env, "").strip()
        cf_tok = os.environ.get(tok_env, "").strip()
        if cf_id and cf_tok:
            cf_providers.append(
                {
                    "name": label,
                    "type": "cloudflare",
                    "account_id": cf_id,
                    "api_token": cf_tok,
                }
            )

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        fallbacks.append(
            {
                "name": "Hugging Face (FLUX.1-dev)",
                "type": "huggingface",
                "api_key": hf_token,
            }
        )

    fallbacks.append(
        {
            "name": "Pollinations (FLUX gratuito)",
            "type": "pollinations",
        }
    )

    return cf_providers, fallbacks


def generate_all_images(plan: dict, out_dir: str) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    cf_providers, fallbacks = _build_providers()
    exhausted_cf: set[str] = set()

    prompt_keys = sorted(
        [k for k in plan.keys() if k.startswith("prompt_img_")],
        key=lambda k: int(k.split("_")[-1]),
    )
    if not prompt_keys:
        raise ValueError("El plan no contiene claves 'prompt_img_X'.")

    image_paths: dict[str, str] = {}
    video_seed = abs(hash(plan.get("slug", "asifunciona3d"))) % 100000
    print(
        f"[image_generator] Cuentas Cloudflare activas: {len(cf_providers)} | "
        f"Steps: {CF_STEPS} | Guidance: {CF_GUIDANCE} | Seed: {video_seed}"
    )

    for step, p_key in enumerate(prompt_keys, start=1):
        img_key = f"img{step}"
        out_path = os.path.join(out_dir, f"{img_key}.png")
        styled_prompt = _enrich_prompt(plan[p_key])
        image_bytes: Optional[bytes] = None
        last_err: Optional[Exception] = None

        # 1. Rotación Round-Robin equitativa entre las cuentas Cloudflare disponibles
        if cf_providers:
            n_cf = len(cf_providers)
            ordered_cf = [cf_providers[(step - 1 + offset) % n_cf] for offset in range(n_cf)]
            for provider in ordered_cf:
                if provider["name"] in exhausted_cf:
                    continue
                try:
                    if step > 1:
                        time.sleep(1.0)
                    print(
                        f"[image_generator] Generando {img_key}/{len(prompt_keys)} "
                        f"con {provider['name']} (steps={CF_STEPS})..."
                    )
                    image_bytes = _generate_with_flux2_curl(
                        styled_prompt,
                        account_id=provider["account_id"],
                        api_token=provider["api_token"],
                        seed=video_seed,
                    )
                    break
                except Exception as exc:
                    last_err = exc
                    exhausted_cf.add(provider["name"])
                    print(
                        f"[image_generator] {provider['name']} agotado/error ({exc}). "
                        f"Rotando a siguiente cuenta Cloudflare..."
                    )

        # 2. Respaldos (Hugging Face -> Pollinations) solo si todas las cuentas CF se agotaron
        if image_bytes is None:
            for provider in fallbacks:
                try:
                    if step > 1:
                        time.sleep(46.0 if provider["type"] == "pollinations" else 2.0)
                    print(f"[image_generator] Generando {img_key}/{len(prompt_keys)} con {provider['name']}...")
                    if provider["type"] == "huggingface":
                        image_bytes = _generate_with_huggingface(
                            styled_prompt,
                            hf_token=provider["api_key"],
                            seed=video_seed,
                        )
                    else:
                        image_bytes = _generate_with_pollinations(
                            styled_prompt,
                            seed=video_seed,
                        )
