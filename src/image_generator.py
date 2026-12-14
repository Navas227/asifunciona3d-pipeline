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
CF_GUIDANCE = 4.2

CAMERA_RIG_PREFIX = (
    "Single consistent 3D CAD studio product cutaway of the exact same industrial mechanism, "
    "fixed locked-off 85mm macro lens, symmetrical front-elevation orthographic-style framing dead center in frame, "
    "isolated on pure pitch-black void background (#000000), "
)

STYLE_SUFFIX = (
    ", longitudinal cross-section cutaway revealing internal assembly, "
    "consistent brushed titanium housing, glowing cyan energy accents and polished copper internal coils, "
    "Octane Render, Cinema 4D, fixed three-point volumetric studio rim lighting, "
    "identical object scale and proportions across sequence, ultra-sharp industrial engineering visualization, "
    "strictly no text, no letters, no numbers, no labels, no watermarks"
)

HF_FLUX_MODELS = (
    "black-forest-labs/FLUX.1-dev",
    "stabilityai/stable-diffusion-3.5-large",
)


def _clean_fragment(text: str, max_words: int = 18) -> str:
    """Limpia ruido de texto o cámara conflictiva manteniendo la descripción mecánica pura."""
    clean = " ".join(text.strip().split())
    clean = re.sub(r"#[0-9A-Fa-f]{6}\b", "", clean)
    clean = re.sub(
        r"\b(no text|no letters|no watermark|without text|vertical 9:16|unreal engine|split|"
        r"table|floor|surface|car interior|steering wheel|close[- ]up|wide shot|zoom in|zoom out|"
        r"top view|side view|angled view|perspective|camera)\b",
        "",
        clean,
        flags=re.IGNORECASE,
    )
    clean = re.sub(r"\s{2,}", " ", clean).strip(" ,.")
    words = clean.split()
    if len(words) > max_words:
        clean = " ".join(words[:max_words]).rstrip(" ,.")
    return clean


def _build_visual_anchor(plan: dict, prompt_keys: list[str]) -> str:
    """
    Construye un ancla visual invariable a partir de la escena 1 (o el slug/título)
    para que el chasis exterior y los materiales no muten entre img1 e img10.
    """
    explicit_anchor = (plan.get("visual_anchor") or plan.get("subject_en") or "").strip()
    if explicit_anchor:
        return _clean_fragment(explicit_anchor, max_words=16)

    first_prompt = plan.get(prompt_keys[0], "")
    anchor = _clean_fragment(first_prompt, max_words=14)
    if anchor:
        return anchor

    slug_clean = plan.get("slug", "mechanical device").replace("-", " ")
    return _clean_fragment(slug_clean, max_words=10)


def _enrich_prompt(raw_prompt: str, visual_anchor: str, step: int, total_steps: int) -> str:
    """Combina cámara fija + ancla invariable del objeto + detalle específico de la escena."""
    scene_detail = _clean_fragment(raw_prompt, max_words=18)

    if scene_detail.lower().startswith(visual_anchor.lower()):
        core_subject = scene_detail
    else:
        core_subject = f"{visual_anchor}, focusing on internal stage {step}/{total_steps}: {scene_detail}"

    return f"{CAMERA_RIG_PREFIX}{core_subject}{STYLE_SUFFIX}"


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
                "guidance_scale": CF_GUIDANCE,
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
    visual_anchor = _build_visual_anchor(plan, prompt_keys)
    total_steps = len(prompt_keys)

    print(
        f"[image_generator] Cuentas Cloudflare activas: {len(cf_providers)} | "
        f"Steps: {CF_STEPS} | Guidance: {CF_GUIDANCE} | Seed fijo: {video_seed} | "
        f"Ancla visual: '{visual_anchor}'"
    )

    for step, p_key in enumerate(prompt_keys, start=1):
        img_key = f"img{step}"
        out_path = os.path.join(out_dir, f"{img_key}.png")
        styled_prompt = _enrich_prompt(plan[p_key], visual_anchor, step, total_steps)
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
                        f"[image_generator] Generando {img_key}/{total_steps} "
                        f"con {provider['name']} (steps={CF_STEPS}, seed={video_seed})..."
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
                    print(f"[image_generator] Generando {img_key}/{total_steps} con {provider['name']}...")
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
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"[image_generator] {provider['name']} falló ({exc}). Saltando...")

        if image_bytes is None:
            raise RuntimeError(f"Todos los proveedores de imagen fallaron en {img_key}: {last_err}")

        _save_vertical_png(image_bytes, out_path)
        image_paths[img_key] = out_path
        print(f"[image_generator] Guardada {img_key} en {out_path} (1080x1920)")

    return image_paths
