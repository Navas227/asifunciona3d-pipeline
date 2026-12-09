import json
import os
import time
from google import genai
from google.genai import errors
from pydantic import BaseModel


class SceneSchema(BaseModel):
    image: str
    title: str
    badge: str
    subtitle: str
    narration: str
    zoom_start: float
    zoom_end: float
    shake_amp: int = 0
    shake_dur: float = 0.0
    loop_crossfade: bool = False


class ShortPlanSchema(BaseModel):
    slug: str
    yt_title: str
    yt_description: str
    yt_tags: list[str]
    prompt_img_1: str
    prompt_img_2: str
    prompt_img_3: str
    scenes: list[SceneSchema]


def _generate_with_fallback(client: genai.Client, prompt: str, config: dict):
    models = ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
    last_error = None

    for model_name in models:
        for attempt in range(3):
            try:
                print(f"[topic_generator] Solicitando guion con {model_name} (intento {attempt + 1}/3)...")
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except (errors.ServerError, errors.APIError) as e:
                last_error = e
                # Si es 400 o 404 no tiene sentido reintentar 3 veces el mismo modelo; pasamos al siguiente
                if getattr(e, "code", None) in (400, 404):
                    print(f"[topic_generator] {model_name} descartado ({e}). Saltando al siguiente modelo...")
                    break
                wait_seconds = 5 * (attempt + 1)
                print(f"[topic_generator] {model_name} saturado ({e}). Reintentando en {wait_seconds}s...")
                time.sleep(wait_seconds)

    raise RuntimeError(f"No se pudo generar el plan tras probar todos los modelos: {last_error}")


def generate_daily_plan(history_file: str = "historial.json") -> dict:
    used_topics = []
    if os.path.exists(history_file):
        with open(history_file, "r", encoding="utf-8") as f:
            used_topics = json.load(f)

    # Forzamos v1beta para habilitar response_schema y response_mime_type="application/json"
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"api_version": "v1beta"},
    )
    prompt = f"""
    Eres el director creativo del canal de YouTube Shorts 'Así Funciona 3D'.
    Elige un objeto o mecanismo cotidiano que casi nadie sepa cómo funciona por dentro.
    NO repitas ninguno de estos temas ya publicados: {used_topics}.
    
    Diseña un Short de alta retención (34-38 segundos, 5 escenas) con gancho explosivo en los primeros 2 segundos.
    Las claves de 'image' en cada escena deben ser exactamente 'img1', 'img2' o 'img3'.
    Los 3 prompts de imagen deben describir cortes transversales 3D hiperrealistas estilo Octane Render sobre fondo negro puro (#000000), iluminación neón azul cian y naranja, verticales 9:16, sin texto, manteniendo exactamente el mismo objeto y ángulo de cámara en las tres fases.
    """

    response = _generate_with_fallback(
        client=client,
        prompt=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": ShortPlanSchema,
        },
    )
    plan = json.loads(response.text)

    used_topics.append(plan["slug"])
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(used_topics, f, indent=2, ensure_ascii=False)

    return plan
