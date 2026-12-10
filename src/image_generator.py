from io import BytesIO
import os
import re
import time
from typing import Optional

from PIL import Image, ImageOps
import requests

TARGET_SIZE = (1080, 1920)

HF_MODELS = (
    "black-forest-labs/FLUX.1-dev",
    "black-forest-labs/FLUX.1-schnell",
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


def _save_vertical_png(image_bytes: bytes, output_path: str) -> str:
    """Decode raw bytes, normalize to 1080x1920 RGB, and save as PNG."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.size != TARGET_SIZE:
            rgb = ImageOps.fit(rgb, TARGET_SIZE, method=Image.Resampling.LANCZOS)
        rgb.save(output_path, format="PNG")
    return output_path


def _generate_with_huggingface(prompt: str, hf_token: str, seed: int = 42) -> bytes:
    """Generate 768x1344 technical cutaway via Hugging Face Inference API (FLUX.1-dev / schnell)."""
    styled_prompt = _enrich_prompt(prompt)
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
    }

    last_error: Optional[Exception] = None
    for model_id in HF_MODELS:
        url = f"https://router.huggingface.co/hf-inference/models/{model_id}"
        is_dev = "dev" in model_id.lower()
        payload = {
            "inputs": styled_prompt,
            "parameters": {
                "width": 768,
                "height": 1344,
                "num_inference_steps": 24 if is_dev else 4,
                "guidance_scale": 3.5 if is_dev else 0.0,
                "seed": seed,
            },
        }

        for attempt in range(3):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=120)
                if response.status_code == 200 and response.headers.get("content-type", "").startswith("image/"):
                    return response.content

                body_preview = response.text[:250]
                last_error = RuntimeError(f"HF {model_id} ({response.status_code}): {body_preview}")

                # Model cold-start or rate-limit: wait and retry
                if response.status_code in (429, 502, 503, 504):
                    wait_s = 12 * (attempt + 1)
                    print(f"[image_generator] {model_id} cargando o saturado ({response.status_code}). Reintentando en {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                break
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(6)

    raise RuntimeError(f"No se pudo generar la imagen con Hugging Face: {last_error}")


def generate_all_images(plan: dict, out_dir: str) -> dict[str, str]:
    """
    Generate all 7 vertical 1080x1920 images watermark-free via Hugging Face FLUX.1-dev.
    """
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise EnvironmentError(
            "Falta la variable de entorno HF_TOKEN. Añade tu token gratuito de Hugging Face en GitHub Secrets."
        )

    os.makedirs(out_dir, exist_ok=True)
    prompt_keys = sorted(
        [k for k in plan.keys() if k.startswith("prompt_img_")],
        key=lambda k: int(k.split("_")[-1]),
    )
    if not prompt_keys:
        raise ValueError("El plan no contiene claves 'prompt_img_X'.")

    image_paths: dict[str, str] = {}
    video_seed = abs(hash(plan.get("slug", "asifunciona3d"))) % 100000

    for step, p_key in enumerate(prompt_keys, start=1):
        img_key = f"img{step}"
        out_path = os.path.join(out_dir, f"{img_key}.png")

        if step > 1:
            time.sleep(2)

        print(f"[image_generator] Generando {img_key}/{len(prompt_keys)} con FLUX.1-dev (768x1344)...")
        image_bytes = _generate_with_huggingface(plan[p_key], hf_token=hf_token, seed=video_seed)
        _save_vertical_png(image_bytes, out_path)
        image_paths[img_key] = out_path
        print(f"[image_generator] Guardada {img_key} en {out_path} (1080x1920)")

    return image_paths
