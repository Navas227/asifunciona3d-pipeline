import json
import os
from google import genai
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


def generate_daily_plan(history_file: str = "historial.json") -> dict:
    used_topics = []
    if os.path.exists(history_file):
        with open(history_file, "r", encoding="utf-8") as f:
            used_topics = json.load(f)

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""
    Eres el director creativo del canal de YouTube Shorts 'Así Funciona 3D'.
    Elige un objeto o mecanismo cotidiano que casi nadie sepa cómo funciona por dentro.
    NO repitas ninguno de estos temas ya publicados: {used_topics}.
    
    Diseña un Short de alta retención (34-38 segundos, 5 escenas) con gancho explosivo en los primeros 2 segundos.
    Las claves de 'image' en cada escena deben ser exactamente 'img1', 'img2' o 'img3'.
    Los 3 prompts de imagen deben describir cortes transversales 3D hiperrealistas estilo Octane Render sobre fondo negro puro (#000000), iluminación neón azul cian y naranja, verticales 9:16, sin texto, manteniendo exactamente el mismo objeto y ángulo de cámara en las tres fases.
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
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