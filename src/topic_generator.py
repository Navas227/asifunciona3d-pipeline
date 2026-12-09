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
    Elige un objeto cotidiano o mecanismo de ingeniería fascinante que tenga un interior complejo y visual (ej: un micrófono dinámico, un extintor, un candado de seguridad, una válvula antirretorno, un amortiguador hidráulico, una llave dinamométrica, un inyector de combustible, etc.).
    NO repitas ninguno de estos temas ya publicados: {used_topics}.

    ESTRUCTURA VIRAL DE ALTA RETENCIÓN (7 ESCENAS, 26-32 SEGUNDOS TOTAL, RITMO RÁPIDO):
    Cada escena debe corresponder en orden a 'img1', 'img2', 'img3', 'img4', 'img5', 'img6', 'img7'.
    - Escena 1 ('img1', accent='red', particles='swirl'): GANCHO EXPLOSIVO de 3 segundos ("Si haces esto con X, pasa esto..."). Title en mayúsculas llamativo (ej: "NUNCA PIENSAS EN ESTO..."). Kicker y badge vacíos "".
    - Escena 2 ('img2', accent='red', particles='none'): EL PROBLEMA / FALLO CRÍTICO (qué ocurre si no existiera el mecanismo interno). Title: "1. EL PROBLEMA OCULTO", kicker: "FALLO CRÍTICO", badge: ej "BLOQUEO INTERNO".
    - Escena 3 ('img3', accent='cyan', particles='swirl'): LA PIEZA CLAVE (el componente principal que entra en acción). Title: "2. LA PIEZA CLAVE", kicker: "ACCIÓN MECÁNICA", badge: nombre del componente.
    - Escena 4 ('img4', accent='cyan', particles='sparks'): INTERACCIÓN FÍSICA (cómo trabaja por dentro). Title: "3. EL MECANISMO", kicker: "FÍSICA INTERNA", badge: fenómeno físico (ej. "INDUCCIÓN MAGNÉTICA").
    - Escena 5 ('img5', accent='gold', particles='rise'): EL SECRETO QUE NADIE VE (detalle geométrico o cámara oculta, con 'pointer_label' en mayúsculas apuntando a esa zona). Title: "EL SECRETO QUE NADIE VE", kicker: "INGENIERÍA OCULTA", badge: nombre del truco.
    - Escena 6 ('img6', accent='cyan', particles='rise'): EL RESULTADO PERFECTO (salida de energía, presión o señal limpia al 100%). Title: "4. EL RESULTADO PERFECTO", kicker: "SALIDA PURA", badge: ej "EFICIENCIA x100".
    - Escena 7 ('img7', accent='gold', particles='swirl', loop_crossfade=True): CIERRE EN BUCLE INFINITO. La narración DEBE terminar con una frase puente incompleta que enlace gramaticalmente con el inicio de la Escena 1 (ej: "...un sistema oculto de precisión que explica por qué" -> enlaza con "Si haces esto..."). Title: "ASÍ FUNCIONA 3D", kicker: "ASÍ FUNCIONA 3D", badge: "BUCLE PERFECTO".

    REGLAS ESTRICTAS PARA LOS 7 PROMPTS DE IMAGEN ('prompt_img_1' a 'prompt_img_7', EN INGLÉS):
    Deben seguir EXACTAMENTE esta plantilla visual y estética de referencia:
    "3D hyperrealistic longitudinal cross-section cutaway of [OBJETO Y PIEZAS INTERNAS], centered vertically, pure pitch black background #000000, glowing cyan energy/waves #00E5FF and copper/orange mechanical parts #FF6D00, Octane Render, Cinema 4D, volumetric rim lighting, vertical 9:16, no text, no letters, ultra sharp technical illustration."

    Mantén exactamente el mismo objeto, orientación vertical y ángulo de cámara en los 7 prompts, variando únicamente el foco y estado físico en cada fase:
    - prompt_img_1: Vista completa longitudinal del objeto seccionado por la mitad mostrando sus ondas/fluidos iniciales en azul cian (#00E5FF) y piezas internas metálicas y de cobre.
    - prompt_img_2: Misma sección longitudinal completa con iluminación fría tenue mostrando el punto de bloqueo o resistencia antes de activarse.
    - prompt_img_3: Misma sección longitudinal enfocando la pieza clave principal brillando en naranja cobre (#FF6D00) lista para moverse.
    - prompt_img_4: Misma sección longitudinal en plena acción con líneas de campo/presión azul cian (#00E5FF) y núcleo naranja activo (#FF6D00).
    - prompt_img_5: Misma sección longitudinal resaltando con luz dorada y cian una cámara oculta, resorte o válvula secundaria en la zona media/inferior.
    - prompt_img_6: Misma sección longitudinal mostrando pulsos eléctricos o flujo de presión brillante en cian y dorado viajando hacia la salida final.
    - prompt_img_7: Vista longitudinal completa equilibrada idéntica en encuadre y postura a prompt_img_1 para cerrar el bucle visual.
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
