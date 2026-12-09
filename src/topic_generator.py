import json
import os
import time
from google import genai
from google.genai import errors
from pydantic import BaseModel


class SceneSchema(BaseModel):
    image: str
    badge: str
    callout_x: int
    callout_y: int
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

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"api_version": "v1beta"},
    )
    prompt = f"""
    Eres el director creativo y guionista del canal de YouTube Shorts 'Así Funciona 3D'.
    Elige un mecanismo extremo de ingeniería, aviación, automoción, espacio o maquinaria pesada (como el frenado hidráulico en portaaviones, propulsores de gas frío en coches, motores a reacción, transmisiones de tanques, submarinos, etc.).
    NO repitas ninguno de estos temas ya publicados: {used_topics}.

    ESTILO NARRATIVO OBLIGATORIO (Causa -> Problema -> Solución iterativa):
    - NO escribas como una enciclopedia ni sueltes listas de datos técnicos.
    - Cuenta una cadena lógica en 5 escenas (36-42 segundos en total) con lenguaje directo, visual y coloquial en español:
      * Escena 1 (Gancho): Plantea un reto físico extremo o contraintuitivo en los primeros 3 segundos ("Si intentas frenar X a esta velocidad ocurre Y...").
      * Escena 2 (Solución 1 / Mecanismo): Explica qué pieza entra en juego para resolverlo ("Para evitarlo se usa esta pieza...").
      * Escena 3 (Nuevo problema oculto): "Pero al hacer eso surge otro problema enorme..."
      * Escena 4 (Solución 2 / Física al límite): "Así que por dentro lleva este sistema que disipa o transforma la fuerza..."
      * Escena 5 (Cierre redondo): Remate visual corto que conecte con el inicio para hacer bucle infinito.

    ETIQUETAS VISUALES (BOCADILLOS MINIMALISTAS):
    - En cada escena, 'badge' debe ser una etiqueta técnica ultracorta de 1 a 3 palabras en mayúsculas (ej. "GANCHO DE COLA", "PISTONES HIDRÁULICOS", "VÁLVULA DE ESCAPE", "TANQUE COPV"). Si en la escena 1 no hace falta etiqueta, déjalo vacío "".
    - 'callout_x' (entre 280 y 800) y 'callout_y' (entre 650 y 1150) indican las coordenadas sobre un lienzo 1080x1920 donde se encuentra exactamente la pieza que señala el bocadillo.

    IMÁGENES 3D LIMPIAS (9:16):
    - Las claves de 'image' en cada escena deben ser exactamente 'img1', 'img2' o 'img3'.
    - 'prompt_img_1': Vista exterior 3/4 limpia y realista del vehículo o máquina en reposo sobre fondo negro puro (#000000), iluminación cinematográfica con sutiles reflejos cian y naranja, centrado en 9:16, sin texto ni marcas.
    - 'prompt_img_2': Exactamente el mismo objeto y ángulo de cámara que prompt_img_1, pero con corte transversal de rayos X semitransparente revelando su mecanismo interno iluminado en azul cian eléctrico (#00E5FF), sobre fondo negro puro (#000000), centrado en 9:16, sin texto.
    - 'prompt_img_3': Exactamente el mismo objeto, corte interno y ángulo de cámara, pero en plena acción extrema mostrando vectores de fuerza naranja (#FF6D00), vapor, chispas o chorros de presión trabajando al límite, sobre fondo negro puro (#000000), centrado en 9:16, sin texto.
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
