from io import BytesIO
import os
import re
import time
from typing import Optional

from huggingface_hub import InferenceClient
from PIL import Image, ImageOps

TARGET_SIZE = (1080, 1920)

HF_MODELS = (
    "black-forest-labs/FLUX.1-dev",
    "black-forest-labs/FLUX.1-schnell",
    "stabilityai/stable-diffusion-xl-base-1.0",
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


def _save_vertical_pil(img: Image.Image, output_path: str) -> str:
    """Normalize PIL image to 1080x1920 RGB and save as PNG."""
    rgb = img.convert("RGB")
    if rgb.size != TARGET_SIZE:
        rgb = ImageOps.fit(rgb, TARGET_SIZE, method=Image.Resampling.LANCZOS)
    rgb.save(output_path, format="PNG")
    return output_path


def _generate_with_hf_router(prompt: str, hf_token: str, seed: int = 42) -> Image.Image:
    """Generate 768x1344 image via Hugging Face Inference Router (provider='auto')."""
    styled_prompt = _enrich_prompt(prompt)
    client = InferenceClient(provider="auto", api_key=hf_token)

    last_error: Optional[Exception] = None
    for model_id in HF_MODELS:
        is_dev = "dev" in model_id.lower()
        is_flux = "flux" in model_id.lower()
        steps = 24 if is_dev else (4 if is_flux else 28)
        guidance = 3.5 if is_dev else (0.0 if is_flux else 7.0)

        for attempt in range(2):
            try:
                img = client.text_to_image(
                    prompt=styled_prompt,
                    model=model_id,
                    width=768,
                    height=1344,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    seed=seed,
                )
                return img
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                print(f"[image_generator] {model_id} falló (intento {attempt + 1}/2): {err_str[:180]}")
                if any(code in err_str for code in ("400", "404", "410", "not supported", "deprecated")):
                    break
                time.sleep(8 * (attempt + 1))

    raise RuntimeError(f"No se pudo generar la imagen con Hugging Face Router: {last_error}")


def generate_all_images(plan: dict, out_dir: str) -> dict[str, str]:
    """
    Generate all 7 vertical 1080x1920 images watermark-free via Hugging Face Router.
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

        print(f"[image_generator] Generando {img_key}/{len(prompt_keys)} con HF Router (768x1344)...")
        pil_img = _generate_with_hf_router(plan[p_key], hf_token=hf_token, seed=video_seed)
        _save_vertical_pil(pil_img, out_path)
        image_paths[img_key] = out_path
        print(f"[image_generator] Guardada {img_key} en {out_path} (1080x1920)")

    return image_paths
