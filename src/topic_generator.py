from datetime import datetime, timezone
import json
import os
import re
import time
from typing import Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.analytics_learner import format_insights_for_prompt


class SceneSpec(BaseModel):
    title: str = Field(description="Título técnico corto en español (2-3 palabras, ej: 'PERCUTOR DE ACERO', '35.000 CABALLOS')")
    kicker: str = Field(description="Etiqueta técnica superior (ej: 'FASE 01 · IMPACTO', 'PRESIÓN EXTREMA')")
    badge: str = Field(description="Dato numérico o pieza clave (ej: '4.200 BARES', 'VÁLVULA ROTATIVA')")
    pointer_label: str = Field(default="", description="Señalizador corto de 1-2 palabras sobre pieza exacta (ej: 'AGUJA INERCIAL' o vacío)")
    focus_x: int = Field(default=540, description="Coordenada X sobre el mecanismo central (entre 500 y 580)")
    focus_y: int = Field(default=900, description="Coordenada Y sobre el mecanismo central (entre 780 y 1020)")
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
    prompt_img_8: str
    prompt_img_9: str
    prompt_img_10: str
    scenes: list[SceneSpec]


SYSTEM_PROMPT = """Eres el director creativo y guionista jefe del canal viral de ingeniería 'Así Funciona 3D' (estilo Zack D. Films / Animagraffs).
Tu misión es generar el plan completo para un YouTube Short de 45 a 52 segundos con retención extrema y dopamina visual constante.

REGLAS DE TEMÁTICA Y ESTRUCTURA NARRATIVA (10 FRASES):
1. Elige EXCLUSIVAMENTE un objeto mecánico, hidráulico, aeronáutico, relojero o balístico compacto y simétrico con interior rico en engranajes, pistones, turbinas, bobinas o válvulas (ej: turbina de avión a reacción, motor rotativo Wankel, cierre de fusil de asalto, reloj mecánico tourbillon, turbocompresor de geometría variable, caja de cambios secuencial, cerradura antibumping, inyector piezoeléctrico diésel, granada de fragmentación, freno carbonocerámico de Fórmula 1).
   PROHIBIDO elegir objetos planos o simples como mecheros, cables sueltos, ropa, coches enteros o tejidos.
2. Exactamente 10 frases en narration_sentences (12 a 15 palabras cada una), escritas en español neutro directo y fonéticamente limpio (escribe unidades en palabras como 'newtons', 'bares', 'grados' o números claros para que la voz sintética los pronuncie perfecto):
   - Frase 1 (hook_sentence): Dato extremo o peligro físico en 2 segundos que obligue a quedarse.
   - Frases 2 y 3: El secreto o dato contraintuitivo que casi nadie sabe sobre cómo funciona por dentro.
   - Frases 4, 5, 6 y 7: Desglose paso a paso del mecanismo interno en cámara ultra lenta (compresión, ignición, engranaje, transferencia de fuerza).
   - Frase 8: El punto crítico donde todo fallaría si una pieza se desviara un milímetro.
   - Frase 9: Comparación brutal de escala o potencia con un objeto cotidiano.
   - Frase 10 (loop_ending_sentence): Cierre abierto que conecta gramaticalmente en bucle infinito con la Frase 1.

REGLAS PARA HUD Y ANIMACIONES (scenes, exactamente 10 elementos):
- Títulos de 2-3 palabras máximo que nombren PIEZAS REALES o MAGNITUDES FÍSICAS.
- Pon `pointer_label` corto (máximo 2 palabras) en 6 escenas con `focus_x` entre 500 y 580 y `focus_y` entre 780 y 1020.
- Usa `motion="punch_in"` en la escena 1 y `motion="shake_hit"` en los momentos de impacto, ignición o disparo (escenas 4, 7 y 9).
- Alterna `particles` entre `"sparks"` (fricción/chispa/explosión), `"rise"` (presión/calor/vapor) y `"swirl"` (flujo de aire/energía).

REGLAS PARA PROMPTS DE IMAGEN (prompt_img_1 a prompt_img_10, EN INGLÉS):
- Cada prompt debe tener SOLO 12 a 16 palabras describiendo el objeto mecánico grande en el centro exacto y el estado activo de sus piezas internas en esa fase.
- Las 10 imágenes deben mostrar exactamente el MISMO objeto en el centro, avanzando fase por fase."""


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
    """Ensure every scene in plan['scenes'] (10 scenes) has image, narration, subtitle, duration, and loop_crossfade."""
    target_count = 10
    sentences = [s.strip() for s in (plan_dict.get("narration_sentences") or []) if str(s).strip()]
    hook = (plan_dict.get("hook_sentence") or "").strip()
    ending = (plan_dict.get("loop_ending_sentence") or "").strip()

    if len(sentences) < target_count:
        if hook and (not sentences or sentences[0] != hook):
            sentences.insert(0, hook)
        while len(sentences) < target_count - 1:
            sentences.append(sentences[-1] if sentences else hook or "Observa el mecanismo interno en acción.")
        sentences.append(ending if ending else sentences[-1])
    else:
        sentences = sentences[:target_count]
        if hook:
            sentences[0] = hook
        if ending:
            sentences[target_count - 1] = ending

    plan_dict["narration_sentences"] = sentences

    raw_scenes = plan_dict.get("scenes") or []
    hydrated_scenes: list[dict] = []
    for idx in range(target_count):
        base_scene = dict(raw_scenes[idx]) if idx < len(raw_scenes) else {}
        narration = sentences[idx]
        est_duration = max(3.2, round(len(narration.split()) * 0.36, 2))

        base_scene["image"] = f"img{idx + 1}"
        base_scene["narration"] = narration
        base_scene["subtitle"] = narration
        base_scene.setdefault("duration", est_duration)
        base_scene["loop_crossfade"] = idx == (target_count - 1)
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

    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    past_topics = _load_history(resolved_history)
    avoid_str = ", ".join(past_topics[-40:]) if past_topics else "ninguno todavía"
    analytics_block = format_insights_for_prompt()

    task_line = (
        f"Tema obligatorio para hoy: {forced_topic}.\n"
        if forced_topic
        else "Inventa un tema nuevo de ingeniería extrema, balística, relojería, aeronáutica o mecánica compacta con enorme impacto visual.\n"
    )
    full_prompt = (
        f"{SYSTEM_PROMPT}\n"
        f"{analytics_block}\n"
        f"Fecha actual: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}.\n"
        f"Temas ya publicados (NO repetir): {avoid_str}.\n"
        f"{task_line}"
    )

    models_to_try = ("gemini-2.5-flash", "gemini-3.8-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro")
    last_err: Optional[Exception] = None

    for model_name in models_to_try:
        for attempt in range(3):
            try:
                print(f"[topic_generator] Solicitando guion de alto impacto con {model_name} (intento {attempt + 1}/3)...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=full_prompt,
                    config=types.GenerateContentConfig(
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
                time.sleep(6 * (attempt + 1))

    raise RuntimeError(f"No se pudo generar el plan con Gemini: {last_err}")
