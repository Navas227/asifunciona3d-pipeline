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
    accent: str = "cyan"  # "cyan", "red", "gold"
    narration: str
    zoom_start: float
    zoom_end: float
    shake_amp: int = 0
    shake_dur: float = 0.0
    particles: str = "none"  # "none", "swirl", "rise", "sparks"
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
                print(f"[topic_generator] Solicitando guion de 7 escenas con {model_name} (intento {attempt + 1}/3)...")
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except (errors.ServerError, errors.APIError) as e:
                last_error = e
                if getattr(e, "code", None) in (400, 404):
                    print(f"[topic_generator] {model_name} descartado ({e}). Saltando al siguiente...")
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
    Eres el director creativo del canal de YouTube Shorts 'Así Funciona 3D'.
    Elige un objeto cotidiano o mecanismo de ingeniería fascinante que tenga un secreto oculto en su interior (ej: cómo funciona un extintor, un candado por dentro, una granada de fragmentación, una válvula antirretorno, un amortiguador hidráulico, una llave dinamométrica, etc.).
    NO repitas ninguno de estos temas ya publicados: {used_topics}.

    ESTRUCTURA VIRAL DE ALTA RETENCIÓN (7 ESCENAS, 26-32 SEGUNDOS TOTAL, RITMO RÁPIDO):
    Cada escena debe corresponder en orden a 'img1', 'img2', 'img3', 'img4', 'img5', 'img6', 'img7'.
    - Escena 1 ('img1', accent='red', particles='swirl'): GANCHO EXPLOSIVO de 3 segundos ("Si haces esto con X, pasa esto..."). Title en mayúsculas llamativo (ej: "NUNCA HAGAS ESTO CON UN..."). Kicker y badge vacíos "".
    - Escena 2 ('img2', accent='red', particles='none'): EL FALLO CRÍTICO (qué pasa cuando sale mal). Title: "1. EL FALLO OCULTO", kicker: "FALLO CRÍTICO", badge: ej "ATASCO INTERNO".
    - Escena 3 ('img3', accent='cyan', particles='swirl'): LA PIEZA CLAVE (el mecanismo que lo evita). Title: "2. LA PIEZA CLAVE", kicker: "ACCIÓN MECÁNICA", badge: nombre del mecanismo.
    - Escena 4 ('img4', accent='cyan', particles='swirl'): DETALLE EN ACCIÓN (cómo interactúa dentro). Title: "2. LA PIEZA CLAVE", kicker: "ACCIÓN MECÁNICA", badge: efecto físico.
    - Escena 5 ('img5', accent='gold', particles='rise'): EL SECRETO QUE NADIE VE (un detalle geométrico oculto en el diseño, con 'pointer_label' en mayúsculas apuntando a esa zona). Title: "EL SECRETO QUE NADIE VE", kicker: "INGENIERÍA OCULTA", badge: nombre del truco.
    - Escena 6 ('img6', accent='cyan', particles='rise'): EL DISPARO / RESULTADO PERFECTO (el flujo limpio funcionando al 100%). Title: "3. EL RESULTADO PERFECTO", kicker: "PRESIÓN DE SALIDA", badge: ej "EFICIENCIA x100".
    - Escena 7 ('img7', accent='gold', particles='swirl', loop_crossfade=True): CIERRE EN BUCLE INFINITO. La narración DEBE terminar con una frase puente incompleta que enlace gramaticalmente con el inicio de la Escena 1 (ej: "...un truco oculto de ingeniería que explica por qué" -> enlaza con "Si haces esto..."). Title: "ASÍ FUNCIONA 3D", kicker: "ASÍ FUNCIONA 3D", badge: "BUCLE PERFECTO".

    REGLAS PARA LOS 7 PROMPTS DE IMAGEN ('prompt_img_1' a 'prompt_img_7'):
    - Todos deben describir cortes transversales 3D hiperrealistas estilo Octane Render / cinema 4D, corte limpio por la mitad sobre fondo negro puro (#000000), iluminación volumétrica azul cian (#00E5FF) y naranja fuego (#FF6D00), formato vertical 9:16, sin texto ni letras.
    - Mantén exactamente el mismo objeto y ángulo de cámara en las 7 imágenes, cambiando únicamente el estado interno en cada fase:
      * prompt_img_1: Vista general del corte 3D con fluidos/energía cian y naranja en remolino.
      * prompt_img_2: Estado de fallo (sedimento oscuro bloqueando la válvula o pieza atascada, luz tenue fría).
      * prompt_img_3: Primer plano medio del mecanismo interno activándose con brillo cian.
      * prompt_img_4: Movimiento interno intenso mezclando fluido azul cian y naranja térmico.
      * prompt_img_5: Encuadre ligeramente más bajo mostrando la geometría oculta de la base/cúpula o conducto interno.
      * prompt_img_6: Parte superior/salida expulsando un chorro o flujo limpio a alta presión con partículas brillantes.
      * prompt_img_7: Vista completa equilibrada idéntica en encuadre a prompt_img_1 para cerrar el bucle visual.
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
