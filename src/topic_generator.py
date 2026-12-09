import json
import os
import time
from google import genai
from google.genai import errors
from pydantic import BaseModel


class SceneSchema(BaseModel):
    image: str
    title: str
    kicker: str
    badge: str
    pointer_label: str = ""
    focus_x: int = 540
    focus_y: int = 920
    accent: str = "cyan"
    narration: str
    zoom_start: float
    zoom_end: float
    shake_amp: int = 0
    shake_dur: float = 0.0
    particles: str = "none"
    loop_crossfade: bool = False


class ShortPlanSchema(BaseModel):
    slug: str
    yt_title: str
    yt_description: str
    yt_tags: list[str]
    prompt_img_1: str
    prompt_img_2: str
    prompt_img_3: str
    prompt_img_4: str
    prompt_img_5: str
    prompt_img_6: str
    prompt_img_7: str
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
                if getattr(e, "code", None) in (400, 404):
                    break
                time.sleep(5 * (attempt + 1))

    raise RuntimeError(f"No se pudo generar el plan tras probar todos los modelos: {last_error}")


def generate_daily_plan(history_file: str = "historial.json") -> dict:
    used_topics = []
    if os.path.exists(history_file):
        with open(history_file, "r", encoding="utf-8") as f:
            used_topics = json.load(f)

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"api_version": "v1beta"},
    )
    prompt = f"""
    Eres el director creativo del canal de YouTube Shorts 'Así Funciona 3D'.
    Elige un objeto icónico con un mecanismo interior visual y sorprendente (ej: un micrófono dinámico, un candado de combinación, un extintor, un reloj mecánico, una granada de fragmentación, un amortiguador hidráulico, una llave dinamométrica, una válvula antirretorno).
    NO repitas ninguno de estos temas: {used_topics}.

    REGLA DE RITMO ULTRA RÁPIDO (27-31 SEGUNDOS EN TOTAL, 7 ESCENAS):
    - Cada 'narration' DEBE tener entre 9 y 13 palabras exactas. Frases cortas, directas y con gancho.
    - Las escenas usan 'img1' a 'img7' en orden:
      1. 'img1' (accent='red', particles='swirl', shake_amp=8, shake_dur=0.35): Gancho chocante ("Si haces esto con X, pasa esto..."). Title en mayúsculas corto (máx 4 palabras). Kicker="" y badge="".
      2. 'img2' (accent='red', particles='none'): El fallo si no existiera el mecanismo. Title="1. EL FALLO OCULTO", kicker="FALLO CRÍTICO", badge="ATASCO INTERNO".
      3. 'img3' (accent='cyan', particles='swirl', shake_amp=5, shake_dur=0.25): La pieza principal que entra en juego. Title="2. LA PIEZA CLAVE", kicker="ACCIÓN MECÁNICA", badge=nombre de la pieza (2 palabras).
      4. 'img4' (accent='cyan', particles='sparks', shake_amp=7, shake_dur=0.30): Cómo interactúa por dentro. Title="3. EL MECANISMO", kicker="FÍSICA INTERNA", badge=efecto físico (2 palabras).
      5. 'img5' (accent='gold', particles='rise'): El detalle oculto de ingeniería, con 'pointer_label' de 2 palabras en mayúsculas. Title="EL SECRETO QUE NADIE VE", kicker="INGENIERÍA OCULTA", badge=nombre del secreto.
      6. 'img6' (accent='cyan', particles='rise', shake_amp=6, shake_dur=0.25): Resultado final limpio al 100%. Title="4. RESULTADO PERFECTO", kicker="SALIDA PURA", badge="EFICIENCIA x100".
      7. 'img7' (accent='gold', particles='swirl', loop_crossfade=True): Cierre en bucle infinito terminando en frase puente incompleta ("...un truco oculto de precisión que explica por qué") que enlace con la Escena 1. Title="ASÍ FUNCIONA 3D", kicker="ASÍ FUNCIONA 3D", badge="BUCLE PERFECTO".

    REGLAS PARA LOS 7 PROMPTS DE IMAGEN ('prompt_img_1' a 'prompt_img_7', EN INGLÉS, MÁXIMO 40 PALABRAS CADA UNO):
    - Describe el mismo objeto icónico centrado verticalmente, seccionado por la mitad en corte longitudinal 3D limpio sobre fondo negro puro, Octane Render, Cinema 4D, iluminación volumétrica cian y cobre naranja.
    - Mantén exactamente el mismo ángulo frontal 3/4 en los 7 prompts, variando solo qué pieza interna brilla en cian o naranja en cada fase.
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
