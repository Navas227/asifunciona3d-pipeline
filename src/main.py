import argparse
import json
import os
import sys
from typing import Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.analytics_learner import record_published_short, refresh_analytics_insights
from src.image_generator import generate_all_images
from src.multi_agent_director import audit_and_fix_images, refine_plan_with_groq_critic
from src.topic_generator import generate_daily_plan
from src.video_composer import compose_short
from src.youtube_uploader import upload_short


def _has_youtube_credentials() -> bool:
    """Return True if all required YouTube OAuth2 environment variables are set."""
    required = ("YT_REFRESH_TOKEN", "YT_CLIENT_ID", "YT_CLIENT_SECRET")
    return all(bool(os.environ.get(var, "").strip()) for var in required)


def _extract_yt_metadata(plan: dict) -> tuple[str, str, list[str]]:
    """Support both youtube_* and yt_* field names safely."""
    title = (
        plan.get("youtube_title")
        or plan.get("yt_title")
        or plan.get("topic_name")
        or "Así Funciona 3D"
    ).strip()
    if "#shorts" not in title.lower():
        title = f"{title[:90].strip()} #Shorts"

    description = (
        plan.get("youtube_description")
        or plan.get("yt_description")
        or ""
    ).strip()
    if "#shorts" not in description.lower():
        description = f"{description}\n\n#Shorts #Ingenieria #3D #AsiFunciona".strip()

    raw_tags = plan.get("youtube_tags") or plan.get("yt_tags") or []
    tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    for extra in ("Shorts", "Asi Funciona 3D", "Ingenieria 3D"):
        if extra.lower() not in [t.lower() for t in tags]:
            tags.append(extra)

    return title[:100], description[:4900], tags[:25]


def _run_manual_mode(config_path: str, output_override: Optional[str] = None) -> str:
    """Render a Short from a local JSON configuration and local image assets."""
    abs_config = os.path.abspath(config_path)
    if not os.path.exists(abs_config):
        raise FileNotFoundError(f"No existe el archivo de configuración: {abs_config}")

    with open(abs_config, "r", encoding="utf-8") as f:
        plan = json.load(f)

    config_dir = os.path.dirname(abs_config)
    slug = plan.get("slug") or os.path.splitext(os.path.basename(abs_config))[0]
    output_path = output_override or plan.get("output") or os.path.join("output", f"{slug}.mp4")

    raw_images = plan.get("images")
    image_paths: Optional[dict[str, str]] = None
    if isinstance(raw_images, dict):
        image_paths = {
            k: (v if os.path.isabs(v) else os.path.join(config_dir, v))
            for k, v in raw_images.items()
        }

    print(f"[main] Modo manual: cargando '{abs_config}' -> '{output_path}'")
    result_path = compose_short(
        plan=plan,
        output_path=output_path,
        image_paths=image_paths,
        base_dir=config_dir,
    )
    print(f"[main] Video generado correctamente en: {result_path}")
    return result_path


def _run_auto_mode(
    history_file: str,
    output_override: Optional[str] = None,
    privacy: str = "public",
) -> str:
    """Run full autonomous multi-agent pipeline: analytics -> plan -> critic -> images -> vision QA -> render -> YouTube."""
    if _has_youtube_credentials():
        print("[main] Revisando rendimiento de Shorts anteriores en YouTube Analytics...")
        refresh_analytics_insights()

    print("[main] Modo autónomo: generando plan diario con IA #1 (Gemini)...")
    plan = generate_daily_plan(history_file=history_file)

    # IA #2: Crítico de retención y ritmo (Groq Llama 3.3 70B)
    plan = refine_plan_with_groq_critic(plan)
    slug = plan["slug"]

    work_dir = os.path.join("output", slug)
    images_dir = os.path.join(work_dir, "images")
    os.makedirs(work_dir, exist_ok=True)

    plan_path = os.path.join(work_dir, "plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
    print(f"[main] Plan auditado guardado en: {plan_path}")

    image_paths = generate_all_images(plan, out_dir=images_dir)

    # IA #3: Inspector Visual Multimodal (Gemini Vision) antes de renderizar
    image_paths = audit_and_fix_images(plan, image_paths=image_paths, out_dir=images_dir)

    output_path = output_override or os.path.join("output", f"{slug}.mp4")
    print(f"[main] Componiendo video en: {output_path}")
    compose_short(plan=plan, output_path=output_path, image_paths=image_paths)
    print(f"[main] Video renderizado: {output_path}")

    if _has_youtube_credentials():
        print("[main] Credenciales de YouTube detectadas. Subiendo Short...")
        title, description, tags = _extract_yt_metadata(plan)
        video_id = upload_short(
            video_path=output_path,
            title=title,
            description=description,
            tags=tags,
            privacy=privacy,
        )
        record_published_short(video_id=video_id, plan=plan, youtube_title=title)
    else:
        print(
            "[main] Variables YT_REFRESH_TOKEN / YT_CLIENT_ID / YT_CLIENT_SECRET no definidas; "
            "se omite la subida a YouTube."
        )

    return output_path


def _run_upload_existing(
    video_path: str,
    title: str,
    description: str,
    tags: list[str],
    privacy: str = "public",
) -> None:
    """Upload an already rendered MP4 file directly to YouTube."""
    if not _has_youtube_credentials():
        raise EnvironmentError(
            "Faltan YT_REFRESH_TOKEN, YT_CLIENT_ID o YT_CLIENT_SECRET en el entorno."
        )
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"No existe el vídeo: {video_path}")

    clean_title = title if "#shorts" in title.lower() else f"{title[:90].strip()} #Shorts"
    upload_short(
        video_path=video_path,
        title=clean_title[:100],
        description=description,
        tags=tags,
        privacy=privacy,
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline de renderizado y publicación para Así Funciona 3D Shorts."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--config",
        type=str,
        help="Ruta a un archivo JSON manual con guion e imágenes locales.",
    )
    mode_group.add_argument(
        "--auto",
        action="store_true",
        help="Modo autónomo: genera tema, imágenes, video MP4 y sube a YouTube si hay credenciales.",
    )
    mode_group.add_argument(
        "--upload-video",
        type=str,
        help="Ruta a un MP4 ya renderizado para subirlo directamente a YouTube.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Así Funciona por Dentro en 3D #Shorts",
        help="Título del vídeo (usado con --upload-video).",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="Ingeniería explicada por dentro en 3D paso a paso. #Shorts #Ingenieria #3D #AsiFunciona",
        help="Descripción del vídeo (usada con --upload-video).",
    )
    parser.add_argument(
        "--tags",
        type=str,
        default="Shorts,Asi Funciona 3D,Ingenieria 3D,Animacion 3D",
        help="Etiquetas separadas por comas (usadas con --upload-video).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Ruta de salida opcional para el archivo .mp4.",
    )
    parser.add_argument(
        "--history",
        type=str,
        default="historial.json",
        help="Archivo JSON de historial de temas publicados (usado en --auto).",
    )
    parser.add_argument(
        "--privacy",
        type=str,
        default="public",
        choices=("public", "unlisted", "private"),
        help="Visibilidad al subir a YouTube (por defecto: public).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    if args.config:
        _run_manual_mode(args.config, output_override=args.output)
    elif args.auto:
        _run_auto_mode(
            history_file=args.history,
            output_override=args.output,
            privacy=args.privacy,
        )
    elif args.upload_video:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        _run_upload_existing(
            video_path=args.upload_video,
            title=args.title,
            description=args.description,
            tags=tags,
            privacy=args.privacy,
        )


if __name__ == "__main__":
    main()
