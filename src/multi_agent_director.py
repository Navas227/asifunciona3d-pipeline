import base64
from io import BytesIO
import json
import os
import re
from typing import Optional

from PIL import Image, ImageDraw
import requests

from src.image_generator import (
    _build_providers,
    _build_visual_anchor,
    _enrich_prompt,
    _generate_with_flux2_curl,
    _generate_with_pollinations,
    _save_vertical_png,
)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GROQ_PREFERRED_MODELS = (
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.1-8b-instant",
)
GEMINI_VISION_MODEL = "gemini-2.5-flash"


def _extract_json_block(raw_text: str) -> dict:
    """Extrae un objeto JSON válido aunque venga envuelto en bloques markdown."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _get_candidate_groq_models(api_key: str) -> list[str]:
    """Consulta /models en Groq y devuelve los modelos activos priorizados."""
    try:
        r = requests.get(
            GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if r.status_code == 200:
            available = [m.get("id", "") for m in r.json().get("data", []) if m.get("id")]
            available_set = set(available)
            ordered = [m for m in GROQ_PREFERRED_MODELS if m in available_set]
            for mid in sorted(available):
                if mid not in ordered and not any(
                    x in mid for x in ("whisper", "guard", "tts", "safeguard", "prompt")
                ):
                    ordered.append(mid)
            if ordered:
                return ordered
    except Exception:
        pass
    return list(GROQ_PREFERRED_MODELS)


def refine_plan_with_groq_critic(plan: dict) -> dict:
    """
    IA #2 (Director de Retención - Groq):
    Audita y mejora el guion generado por Gemini antes de gastar neuronas de imagen.
    """
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        print("[multi_agent] GROQ_API_KEY no configurada; se mantiene el plan original de Gemini.")
        return plan

    system_prompt = (
        "Eres un Director Creativo y Experto en Retención de YouTube Shorts de ingeniería 3D "
        "(estilo Zack D. Films). Recibirás un plan JSON generado por otra IA y tu trabajo es "
        "auditarlo y mejorarlo radicalmente manteniendo EXACTAMENTE todas las claves originales "
        "(slug, youtube_title, youtube_description, youtube_tags, scenes, prompt_img_1..10, etc.).\n"
        "REGLAS ESTRICTAS:\n"
        "1. HOOK BRUTAL (Escena 1 y youtube_title): La primera frase debe enganchar en menos de 2.5 segundos "
        "con curiosidad física o un dato extremo, sin saludos ni introducciones lentas.\n"
        "2. RITMO DE LOCUCIÓN: Acorta narraciones largas para que cada escena sea directa, tensa y clara "
        "(máximo 14-18 palabras por escena en español natural).\n"
        "3. HUD Y MOVIMIENTO: Asegura que la escena 1 use motion='punch_in', los momentos de impacto o "
        "presión extrema usen motion='shake_hit', y los pointer_label sean técnicos y ultra cortos (2-4 palabras).\n"
        "4. PROMPTS DE IMAGEN (prompt_img_1..10): Mantén coherencia absoluta del mismo objeto mecánico en "
        "inglés técnico puro, sin palabras de cámara variable ('wide shot', 'top view') ni peticiones de texto.\n"
        "5. Devuelve ÚNICAMENTE el JSON completo corregido, sin texto adicional."
    )

    candidates = _get_candidate_groq_models(api_key)
    for model_id in candidates[:3]:
        payload = {
            "model": model_id,
            "temperature": 0.45,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(plan, ensure_ascii=False)},
            ],
        }

        try:
            print(f"[multi_agent] IA #2 ({model_id}) auditando y mejorando el guion...")
            resp = requests.post(
                GROQ_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=60,
            )
            if resp.status_code == 404:
                print(f"[multi_agent] Modelo {model_id} no disponible en esta cuenta; probando siguiente...")
                continue
            if resp.status_code != 200:
                print(f"[multi_agent] Groq ({model_id}) respondió HTTP {resp.status_code}: {resp.text[:200]}")
                return plan

            content = resp.json()["choices"][0]["message"]["content"]
            improved = _extract_json_block(content)

            if not improved.get("scenes") or len(improved["scenes"]) != len(plan.get("scenes", [])):
                print("[multi_agent] El plan de Groq alteró el número de escenas; se conserva el original.")
                return plan

            for k in plan:
                if k.startswith("prompt_img_") and not improved.get(k):
                    improved[k] = plan[k]

            improved["slug"] = plan["slug"]
            print(f"[multi_agent] Guion optimizado por Groq ({model_id}). Nuevo título: '{improved.get('youtube_title', '')}'")
            return improved
        except Exception as exc:
            print(f"[multi_agent] Error en crítico Groq ({model_id}: {exc}); se continúa con el plan original.")
            return plan

    return plan


def _build_contact_sheet_b64(image_paths: dict[str, str]) -> str:
    """Crea una cuadrícula 5x2 etiquetada con todas las escenas para auditarlas en 1 sola llamada."""
    keys = sorted(image_paths.keys(), key=lambda k: int(re.sub(r"\D", "", k) or 0))
    thumb_w, thumb_h = 270, 480
    cols = 5
    rows = max(1, (len(keys) + cols - 1) // cols)

    sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), (10, 10, 10))
    draw = ImageDraw.Draw(sheet)

    for idx, key in enumerate(keys):
        path = image_paths[key]
        if not os.path.exists(path):
            continue
        with Image.open(path) as img:
            thumb = img.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        x0, y0 = c * thumb_w, r * thumb_h
        sheet.paste(thumb, (x0, y0))
        draw.rectangle([x0 + 6, y0 + 6, x0 + 78, y0 + 30], fill=(0, 0, 0))
        draw.text((x0 + 12, y0 + 12), key.upper(), fill=(0, 255, 255))

    buf = BytesIO()
    sheet.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def audit_and_fix_images(
    plan: dict,
    image_paths: dict[str, str],
    out_dir: str,
    min_score: int = 7,
) -> dict[str, str]:
    """
    IA #3 (Inspector Visual - Gemini Vision):
    Revisa la hoja de contactos de las 10 imágenes y regenera automáticamente
    aquellas que tengan texto inventado, fondo no negro o deformaciones graves.
    """
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key or not image_paths:
        return image_paths

    try:
        print(f"[multi_agent] IA #3 ({GEMINI_VISION_MODEL} Vision) inspeccionando calidad visual de las {len(image_paths)} imágenes...")
        grid_b64 = _build_contact_sheet_b64(image_paths)

        prompt = (
            "Eres un Director de Arte de VFX 3D. Analiza esta hoja de contactos con las escenas IMG1 a IMG10 "
            "de un vídeo de ingeniería mecánica en corte transversal.\n"
            "Evalúa cada imagen del 1 al 10 según:\n"
            "- Fondo negro puro limpio (penaliza mucho si tiene fondos blancos, grises o habitaciones).\n"
            "- Ausencia total de texto, letras o marcas de agua inventadas.\n"
            "- Coherencia mecánica y limpieza del render 3D.\n"
            "Devuelve SOLO un JSON con formato: "
            '{"scores": {"img1": 9, "img2": 6, ...}, "bad_reasons": {"img2": "tiene texto borroso"}}'
        )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_VISION_MODEL}:generateContent?key={gemini_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": grid_b64}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "response_mime_type": "application/json",
            },
        }

        resp = requests.post(url, json=payload, timeout=60)
        if resp.status_code != 200:
            print(f"[multi_agent] Gemini Vision HTTP {resp.status_code}; se omiten regeneraciones.")
            return image_paths

        raw_out = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        verdict = _extract_json_block(raw_out)
        scores: dict = verdict.get("scores") or {}
        reasons: dict = verdict.get("bad_reasons") or {}

        to_fix = [
            k.lower()
            for k, sc in scores.items()
            if isinstance(sc, (int, float)) and sc < min_score and k.lower() in image_paths
        ]

        if not to_fix:
            print(f"[multi_agent] Auditoría visual superada: todas las imágenes >= {min_score}/10.")
            return image_paths

        print(f"[multi_agent] Regenerando {len(to_fix)} imagen(es) defectuosa(s): {to_fix} | Motivos: {reasons}")
        cf_providers, _ = _build_providers()
        prompt_keys = sorted(
            [k for k in plan.keys() if k.startswith("prompt_img_")],
            key=lambda k: int(k.split("_")[-1]),
        )
        visual_anchor = _build_visual_anchor(plan, prompt_keys)
        base_seed = abs(hash(plan.get("slug", "asifunciona3d"))) % 100000

        for idx_fix, img_key in enumerate(to_fix):
            step = int(re.sub(r"\D", "", img_key))
            p_key = f"prompt_img_{step}"
            if p_key not in plan:
                continue

            styled_prompt = _enrich_prompt(plan[p_key], visual_anchor, step, len(prompt_keys))
            alt_seed = (base_seed + 7919 * (idx_fix + 1)) % 100000
            out_path = image_paths[img_key]
            new_bytes: Optional[bytes] = None

            if cf_providers:
                provider = cf_providers[(step + idx_fix) % len(cf_providers)]
                try:
                    print(f"[multi_agent] Regenerando {img_key} con {provider['name']} (seed={alt_seed})...")
                    new_bytes = _generate_with_flux2_curl(
                        styled_prompt,
                        account_id=provider["account_id"],
                        api_token=provider["api_token"],
                        seed=alt_seed,
                    )
                except Exception as exc:
                    print(f"[multi_agent] Falló regeneración CF en {img_key}: {exc}")

            if new_bytes is None:
                try:
                    new_bytes = _generate_with_pollinations(styled_prompt, seed=alt_seed)
                except Exception as exc:
                    print(f"[multi_agent] Falló respaldo Pollinations en {img_key}: {exc}")

            if new_bytes:
                _save_vertical_png(new_bytes, out_path)
                print(f"[multi_agent] {img_key} reemplazada con éxito tras auditoría visual.")

    except Exception as exc:
        print(f"[multi_agent] Error en inspector visual ({exc}); se usan las imágenes generadas.")

    return image_paths
