from datetime import datetime, timezone
import json
import os
import re
import time
from typing import Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class SceneSpec(BaseModel):
    title: str = Field(description="Título técnico corto en español (2-3 palabras, ej: 'PERCUTOR DE ACERO', '30 MILISEGUNDOS')")
    kicker: str = Field(description="Etiqueta técnica superior (ej: 'FASE 01 · IMPACTO', 'PRESIÓN INTERNA')")
    badge: str = Field(description="Dato numérico o pieza clave (ej: '1.200 BARES', 'AGUJA INERCIAL')")
    pointer_label: str = Field(default="", description="Señalizador de pieza exacta en pantalla (ej: 'MUESCA DE DISPARO' o vacío)")
    focus_x: int = Field(default=540, description="Coordenada X sobre el mecanismo central (entre 420 y 660)")
    focus_y: int = Field(default=920, description="Coordenada Y sobre el mecanismo central (entre 720 y 1080)")
    accent: str = Field(default="cyan", description="Color de acento: 'cyan', 'red' o 'gold'")
    particles: str = Field(default="none", description="Partículas: 'none', 'rise', 'sparks' o 'swirl'")
    motion: str = Field(default="zoom_in", description="Movimiento de cámara: 'punch_in', 'zoom_in', 'zoom_out', 'pan_up' o 'shake_hit'")


class DailyVideoPlan(BaseModel):
    topic_name: str
    slug: str
    youtube_title: str
    youtube_description: str
    youtube_tags: list[str]
    hook_sentence: str
    loop_ending_sentence: str
    narration_sentences: list[str]
    prompt_img_1: str
    prompt_img_2: str
    prompt_img_3: str
    prompt_img_4: str
    prompt_img_5: str
    prompt_img_6: str
    prompt_img_7: str
    scenes: list[SceneSpec]


SYSTEM_PROMPT = """Eres el director creativo y guionista jefe del canal viral de ingeniería 'Así Funciona 3D' (estilo Zack D. Films / Animagraffs).
Tu misión es generar el plan completo para un YouTube Short de 28-32 segundos con máxima retención y dopamina visual.

REGLAS DE TEMÁTICA Y GANCHO (CRÍTICAS):
1. Elige EXCLUSIVAMENTE un dispositivo mecánico, electrónico o balístico compacto con engranajes, pistones, muelles, bobinas o válvulas metálicas (ej: cómo una bala sale del cañón, cómo un reloj mecánico late sin pilas, cómo una cerradura de tambor bloquea una llave falsa, cómo un motor a reacción comprime aire, cómo funciona un disco duro por dentro, cómo un encendedor Piezo crea una chispa de 800 voltios, cómo funciona una granada de fragmentación).
   PROHIBIDO elegir airbags, coches, ropa, neumáticos o tejidos oscuros.
2. La frase 1 (hook_sentence) debe enganchar en 2 segundos con un dato extremo, peligro físico o pregunta imposible de ignorar. PROHIBIDO empezar con "Si giras esto..." o frases aburridas.
3. Exactamente 7 frases en narration_sentences (10-14 palabras cada una), narradas en español neutro directo, ritmo rápido, explicando paso a paso qué ocurre por dentro. La frase 1 de narration_sentences debe coincidir con hook_sentence y la frase 7 debe terminar abierta para enlazar en bucle perfecto con la frase 1.

REGLAS PARA HUD Y ANIMACIONES (scenes, 7 elementos):
- PROHIBIDO usar títulos genéricos como "1. EL FALLO OCULTO", "2. LA PIEZA CLAVE", "3. EL MECANISMO" o "4. RESULTADO PERFECTO".
- Cada título, kicker y badge debe nombrar PIEZAS REALES o DATOS FÍSICOS CONCRETOS del objeto (ej: title="CÁPSULA DE GAS", kicker="DETONACIÓN · 0.03S", badge="300 KM/H").
- Pon `pointer_label` en 4 o 5 de las 7 escenas señalando la pieza protagonista de ese segundo, con `focus_x` entre 440 y 640 y `focus_y` entre 760 y 1040 (siempre dentro del objeto central, NUNCA en los bordes).
- Usa `motion="punch_in"` en la escena 1 (golpe de zoom inicial de dopamina) y `motion="shake_hit"` en las escenas de impacto, chispa o disparo (ej. escenas 3 y 6).
- Usa `particles="sparks"` cuando haya fricción, chispa o explosión, `particles="rise"` cuando suba presión/gas/calor, y `particles="swirl"` para flujo de aire o energía.

REGLAS PARA PROMPTS DE IMAGEN (prompt_img_1 a prompt_img_7, EN INGLÉS):
- Cada prompt debe tener 15-22 palabras máximo y describir EXCLUSIVAMENTE el objeto metálico/electrónico completo visto desde fuera con una sección longitudinal abierta dejando ver sus piezas internas iluminadas, centrado en vertical sobre fondo negro puro.
- PROHIBIDO incluir personas, cuerpos humanos, maniquíes, robots, coches enteros o fondos grises/paredes: siempre debe ser únicamente el dispositivo/mecanismo flotando en el centro sobre negro puro.
- Las 7 imágenes deben describir exactamente el MISMO objeto desde el mismo ángulo frontal/isométrico, cambiando solo el estado interno paso a paso (reposo -> disparo -> reacción -> flujo -> apertura -> estado final -> vista completa)."""


def _load_history(history_path: str) -> list[str]:
    if not os.path.exists(history_path):
        return []
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [str(x) for x in data]
    except (OSError, json.JSONDecodeError):
        pass
    return []


def _save_history(history_path: str, topics: list[str]) -> None:
    os.makedirs(os.path.dirname(history_path) or ".", exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(topics[-120:], f, indent=2, ensure_ascii=False)


def _slugify(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9\s-]", "", text.lower()).strip()
    return re.sub(r"[\s_-]+", "-", clean)[:60] or f"short-{int(time.time())}"


def _hydrate_scenes(plan_dict: dict) -> dict:
    """Ensure every scene in plan['scenes'] has image, narration, subtitle, duration, and loop_crossfade."""
    sentences = [s.strip() for s in (plan_dict.get("narration_sentences") or []) if str(s).strip()]
    hook = (plan_dict.get("hook_sentence") or "").strip()
    ending = (plan_dict.get("loop_ending_sentence") or "").strip()

    if len(sentences) < 7:
        if hook and (not sentences or sentences[0] != hook):
            sentences.insert(0, hook)
        while len(sentences) < 6:
            sentences.append(sentences[-1] if sentences else hook or "Observa el mecanismo interno en acción.")
        if ending:
            sentences.append(ending)
        else:
            sentences.append(sentences[-1])
    else:
        sentences = sentences[:7]
        if hook:
            sentences[0] = hook
        if ending:
            sentences[6] = ending

    plan_dict["narration_sentences"] = sentences

    raw_scenes = plan_dict.get("scenes") or []
    hydrated_scenes: list[dict] = []
    for idx in range(7):
        base_scene = dict(raw_scenes[idx]) if idx < len(raw_scenes) else {}
        narration = sentences[idx]
        est_duration = max(2.8, round(len(narration.split()) * 0.36, 2))

        base_scene["image"] = f"img{idx + 1}"
        base_scene["narration"] = narration
        base_scene["subtitle"] = narration
        base_scene.setdefault("duration", est_duration)
        base_scene["loop_crossfade"] = idx == 6
        if idx == 0 and not base_scene.get("motion"):
            base_scene["motion"] = "punch_in"
        hydrated_scenes.append(base_scene)

    plan_dict["scenes"] = hydrated_scenes
    return plan_dict


def generate_daily_plan(
    api_key: Optional[str] = None,
    history_file: str = "data/topics_history.json",
    history_path: Optional[str] = None,
    forced_topic: Optional[str] = None,
) -> dict:
    resolved_history = history_path or history_file
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        raise EnvironmentError("Falta GEMINI_API_KEY.")

    client = genai.Client(api_key=key)
    past_topics = _load_history(resolved_history)
    avoid_str = ", ".join(past_topics[-40:]) if past_topics else "ninguno todavía"

    user_prompt = (
        f"Fecha actual: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}.\n"
        f"Temas ya publicados (NO repetir): {avoid_str}.\n"
    )
    if forced_topic:
        user_prompt += f"Tema obligatorio para hoy: {forced_topic}.\n"
    else:
        user_prompt += "Inventa un tema nuevo de ingeniería extrema, balística, relojería, electrónica o mecánica compacta con enorme impacto visual.\n"

    models_to_try = ("gemini-2.5-flash", "gemini-3.8-flash", "gemini-2.5-flash-lite")
    last_err: Optional[Exception] = None

    for model_name in models_to_try:
        for attempt in range(3):
            try:
                print(f"[topic_generator] Solicitando guion de alto impacto con {model_name} (intento {attempt + 1}/3)...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=DailyVideoPlan,
                        temperature=0.85,
                    ),
                )
                plan_obj = DailyVideoPlan.model_validate_json(response.text)
                plan_dict = _hydrate_scenes(plan_obj.model_dump())
                plan_dict["slug"] = _slugify(plan_dict["slug"] or plan_dict["topic_name"])

                if not forced_topic:
                    past_topics.append(plan_dict["topic_name"])
                    _save_history(resolved_history, past_topics)

                return plan_dict
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                print(f"[topic_generator] Error en {model_name}: {exc}")
                if "404" in err_str or "NOT_FOUND" in err_str:
                    break
                time.sleep(8 * (attempt + 1))

    raise RuntimeError(f"No se pudo generar el plan con Gemini: {last_err}")
