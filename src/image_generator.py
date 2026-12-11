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

STYLE_SUFFIX = (
    " cut in half longitudinally, 3D hyperrealistic cross-section cutaway, "
    "symmetrical front view dead center in frame, isolated on pure pitch black background, "
    "Octane Render, Cinema 4D, volumetric studio rim lighting, "
    "glowing cyan and copper internal mechanical components, ultra sharp industrial design render"
)

NVIDIA_FLUX_ENDPOINTS = (
    "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-dev",
    "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell",
)

HF_FLUX_MODELS = (
    "black-forest-labs/FLUX.1-dev",
    "black-forest-labs/FLUX.1-schnell",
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
    """Generate vertical render via Hugging Face Router Inference API (FLUX.1-dev / FLUX.1-schnell)."""
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
    }
    last_error: Optional[Exception] = None

    for model in HF_FLUX_MODELS:
        url = f"https://router.huggingface.co/hf-inference/models/{model}"
        is_schnell = "schnell" in model
        payload = {
            "inputs": styled_prompt,
            "parameters": {
                "width": 768,
                "height": 1344,
                "num_inference_steps": 4 if is_schnell else 24,
                "guidance_scale": 0.0 if is_schnell else 3.5,
                "seed": seed,
            },
        }
        for attempt in range(3):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=150)
                if response.status_code == 200 and response.content:
                    if response.headers.get("content-type", "").startswith("image/"):
                        return response.content
                last_error = RuntimeError(
                    f"HF {model} ({response.status_code}): {response.text[:220]}"
                )
                if response.status_code in (401, 402, 403, 404):
                    break
                if response.status_code in (429, 500, 502, 503, 504):
                    time.sleep(10 * (attempt + 1))
                    continue
                break
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(6)

    raise RuntimeError(f"Hugging Face falló: {last_error}")


def _generate_with_nvidia_nim(
    styled_prompt: str,
    api_key: str,
    seed: int,
) -> bytes:
    """Generate high-detail vertical render via NVIDIA NIM."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    last_error: Optional[Exception] = None

    for endpoint in NVIDIA_FLUX_ENDPOINTS:
        is_schnell = "schnell" in endpoint
        payload = {
            "prompt": styled_prompt,
            "mode": "base",
            "cfg_scale": 0.0 if is_schnell else 3.5,
            "width": 768,
            "height": 1344,
            "seed": seed,
            "steps": 4 if is_schnell else 28,
        }

        for attempt in range(3):
            try:
                response = requests.post(endpoint, headers=headers, json=payload, timeout=150)
                if response.status_code == 200:
                    data = response.json()
                    artifacts = data.get("artifacts") or []
                    b64_img = (
                        artifacts[0].get("base64")
                        if artifacts
                        else data.get("image") or data.get("b64_json")
                    )
                    if b64_img:
                        return base64.b64decode(b64_img)
                    last_error = RuntimeError(f"NVIDIA NIM sin imagen: {str(data)[:220]}")
                else:
                    last_error = RuntimeError(
                        f"NVIDIA NIM {endpoint.split('/')[-1]} ({response.status_code}): {response.text[:240]}"
                    )
                    if response.status_code in (401, 403, 404):
                        break
                    if response.status_code in (429, 500, 502, 503, 504):
                        time.sleep(8 * (attempt + 1))
                        continue
                    break
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(6)

    raise RuntimeError(f"NVIDIA NIM falló: {last_error}")


def _generate_with_pollinations(styled_prompt: str, seed: int) -> bytes:
    """Emergency zero-quota fallback using Pollinations FLUX endpoint."""
    encoded = quote(styled_prompt)
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width=768&height=1344&model=flux&seed={seed}&nologo=true&enhance=false"
    )
    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=150)
            if response.status_code == 200 and len(response.content) > 5000:
                return response.content
            last_error = RuntimeError(f"Pollinations ({response.status_code}): {response.text[:180]}")
        except requests.RequestException as exc:
            last_error = exc
        time.sleep(5 * (attempt + 1))

    raise RuntimeError(f"Pollinations falló: {last_error}")


def _build_providers() -> list[dict]:
    """Assemble ordered list of configured high-quality image providers."""
    providers: list[dict] = []

    cf_id_1 = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    cf_tok_1 = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if cf_id_1 and cf_tok_1:
        providers.append(
            {
                "name": "Cloudflare #1 (FLUX.2-dev)",
                "type": "cloudflare",
                "account_id": cf_id_1,
                "api_token": cf_tok_1,
            }
        )

    cf_id_2 = os.environ.get("CLOUDFLARE_ACCOUNT_ID_2", "").strip()
    cf_tok_2 = os.environ.get("CLOUDFLARE_API_TOKEN_2", "").strip()
    if cf_id_2 and cf_tok_2:
        providers.append(
            {
                "name": "Cloudflare #2 (FLUX.2-dev)",
                "type": "cloudflare",
                "account_id": cf_id_2,
                "api_token": cf_tok_2,
            }
        )

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        providers.append(
            {
                "name": "Hugging Face (FLUX.1-dev/schnell)",
                "type": "huggingface",
                "api_key": hf_token,
            }
        )

    nvidia_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if nvidia_key:
        providers.append(
            {
                "name": "NVIDIA NIM (FLUX.1)",
                "type": "nvidia",
                "api_key": nvidia_key,
            }
        )

    providers.append(
        {
            "name": "Pollinations (FLUX fallback)",
            "type": "pollinations",
        }
    )

    return providers


def generate_all_images(plan: dict, out_dir: str) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    providers = _build_providers()

    prompt_keys = sorted(
        [k for k in plan.keys() if k.startswith("prompt_img_")],
        key=lambda k: int(k.split("_")[-1]),
    )
    if not prompt_keys:
        raise ValueError("El plan no contiene claves 'prompt_img_X'.")

    image_paths: dict[str, str] = {}
    video_seed = abs(hash(plan.get("slug", "asifunciona3d"))) % 100000
    active_idx = 0

    for step, p_key in enumerate(prompt_keys, start=1):
        img_key = f"img{step}"
        out_path = os.path.join(out_dir, f"{img_key}.png")
        styled_prompt = _enrich_prompt(plan[p_key])
        image_bytes: Optional[bytes] = None
        last_err: Optional[Exception] = None

        while active_idx < len(providers):
            provider = providers[active_idx]
            try:
                if step > 1:
                    time.sleep(2.0 if provider["type"] in ("nvidia", "huggingface") else 1.2)
                print(f"[image_generator] Generando {img_key}/{len(prompt_keys)} con {provider['name']}...")
                if provider["type"] == "cloudflare":
                    image_bytes = _generate_with_flux2_curl(
                        styled_prompt,
                        account_id=provider["account_id"],
                        api_token=provider["api_token"],
                        seed=video_seed,
                    )
                elif provider["type"] == "huggingface":
                    image_bytes = _generate_with_huggingface(
                        styled_prompt,
                        hf_token=provider["api_key"],
                        seed=video_seed,
                    )
                elif provider["type"] == "nvidia":
                    image_bytes = _generate_with_nvidia_nim(
                        styled_prompt,
                        api_key=provider["api_key"],
                        seed=video_seed,
                    )
                else:
                    image_bytes = _generate_with_pollinations(
                        styled_prompt,
                        seed=video_seed,
                    )
                break
            except Exception as exc:
                last_err = exc
                print(f"[image_generator] {provider['name']} agotado/error ({exc}). Saltando al siguiente respaldo...")
                active_idx += 1

        if image_bytes is None:
            raise RuntimeError(f"Todos los proveedores de imagen fallaron en {img_key}: {last_err}")

        _save_vertical_png(image_bytes, out_path)
        image_paths[img_key] = out_path
        print(f"[image_generator] Guardada {img_key} en {out_path} (1080x1920)")

    return image_paths
