from datetime import datetime, timedelta, timezone
import json
import os
from typing import Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]


def load_published_records(records_path: str = "data/published_shorts.json") -> list[dict]:
    if not os.path.exists(records_path):
        return []
    try:
        with open(records_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
    except (OSError, json.JSONDecodeError):
        pass
    return []


def record_published_short(
    video_id: str,
    plan: dict,
    youtube_title: str,
    records_path: str = "data/published_shorts.json",
) -> None:
    if not video_id:
        return
    records = load_published_records(records_path)
    records = [r for r in records if r.get("video_id") != video_id]
    records.append(
        {
            "video_id": video_id,
            "published_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "topic_name": plan.get("topic_name", ""),
            "slug": plan.get("slug", ""),
            "youtube_title": youtube_title,
            "hook_sentence": plan.get("hook_sentence", ""),
        }
    )
    os.makedirs(os.path.dirname(records_path) or ".", exist_ok=True)
    with open(records_path, "w", encoding="utf-8") as f:
        json.dump(records[-150:], f, indent=2, ensure_ascii=False)


def _get_analytics_service():
    refresh_token = os.environ.get("YT_REFRESH_TOKEN", "").strip()
    client_id = os.environ.get("YT_CLIENT_ID", "").strip()
    client_secret = os.environ.get("YT_CLIENT_SECRET", "").strip()
    if not (refresh_token and client_id and client_secret):
        return None

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=SCOPES,
    )
    creds.refresh(Request())
    return build("youtubeAnalytics", "v2", credentials=creds, cache_discovery=False)


def refresh_analytics_insights(
    records_path: str = "data/published_shorts.json",
    insights_path: str = "data/analytics_insights.json",
) -> Optional[dict]:
    """Fetch YouTube Analytics retention & swipe-away metrics for published Shorts."""
    records = load_published_records(records_path)
    if not records:
        return None

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=20)
    eligible: list[dict] = []
    for rec in records:
        pub_str = rec.get("published_at", "")
        try:
            pub_dt = datetime.strptime(pub_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if pub_dt <= cutoff:
                eligible.append(rec)
        except ValueError:
            eligible.append(rec)

    recent_records = eligible[-25:]
    if not recent_records:
        return None

    try:
        yt_analytics = _get_analytics_service()
        if yt_analytics is None:
            return None

        video_ids = ",".join(r["video_id"] for r in recent_records if r.get("video_id"))
        start_date = (now - timedelta(days=90)).strftime("%Y-%m-%d")
        end_date = now.strftime("%Y-%m-%d")

        response = (
            yt_analytics.reports()
            .query(
                ids="channel==MINE",
                startDate=start_date,
                endDate=end_date,
                metrics="views,engagedViews,averageViewPercentage,likes,shares",
                dimensions="video",
                filters=f"video=={video_ids}",
            )
            .execute()
        )
    except Exception as exc:
        print(f"[analytics_learner] Aviso: no se pudieron leer métricas de YouTube Analytics ({exc}).")
        return None

    rows = response.get("rows") or []
    if not rows:
        return None

    meta_by_id = {r["video_id"]: r for r in recent_records}
    analyzed: list[dict] = []

    for row in rows:
        vid = str(row[0])
        views = int(row[1] or 0)
        engaged_views = int(row[2] or 0)
        avg_pct = float(row[3] or 0.0)
        likes = int(row[4] or 0)
        shares = int(row[5] or 0)

        if views < 10:
            continue

        stayed_rate = round((engaged_views / views) * 100.0, 1) if views > 0 else 0.0
        # Puntuación compuesta: retención media + % que no desliza + interacción
        engagement_bonus = ((likes + shares * 2) / max(views, 1)) * 100.0
        score = round(avg_pct * 0.55 + stayed_rate * 0.40 + engagement_bonus * 0.5, 2)

        meta = meta_by_id.get(vid, {})
        analyzed.append(
            {
                "video_id": vid,
                "topic_name": meta.get("topic_name", vid),
                "youtube_title": meta.get("youtube_title", ""),
                "hook_sentence": meta.get("hook_sentence", ""),
                "views": views,
                "stayed_pct": stayed_rate,
                "avg_retention_pct": round(avg_pct, 1),
                "likes": likes,
                "shares": shares,
                "score": score,
            }
        )

    if not analyzed:
        return None

    analyzed.sort(key=lambda x: x["score"], reverse=True)
    top_winners = analyzed[:3]
    worst_performers = analyzed[-3:] if len(analyzed) >= 4 else []

    insights = {
        "updated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "analyzed_count": len(analyzed),
        "top_winners": top_winners,
        "worst_performers": worst_performers,
        "all_metrics": analyzed,
    }

    os.makedirs(os.path.dirname(insights_path) or ".", exist_ok=True)
    with open(insights_path, "w", encoding="utf-8") as f:
        json.dump(insights, f, indent=2, ensure_ascii=False)

    print(
        f"[analytics_learner] Analizados {len(analyzed)} Shorts. "
        f"Mejor retención: '{top_winners[0]['topic_name']}' ({top_winners[0]['avg_retention_pct']}% retención, "
        f"{top_winners[0]['stayed_pct']}% no deslizó)."
    )
    return insights


def format_insights_for_prompt(insights_path: str = "data/analytics_insights.json") -> str:
    if not os.path.exists(insights_path):
        return ""
    try:
        with open(insights_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return ""

    winners = data.get("top_winners") or []
    worst = data.get("worst_performers") or []
    if not winners:
        return ""

    lines = [
        "\nAPRENDIZAJE REAL DE AUDIENCIA DEL CANAL (YouTube Analytics — ÚSALO PARA MEJORAR RETENCIÓN):",
        "- VÍDEOS QUE MÁS ENGANCHARON (alta retención y bajo deslizamiento; imita su tipo de gancho, tensión física y nivel de curiosidad):",
    ]
    for w in winners:
        lines.append(
            f"  * Tema: '{w['topic_name']}' | No deslizaron: {w['stayed_pct']}% | Retención media: {w['avg_retention_pct']}% "
            f"| Gancho usado: \"{w['hook_sentence']}\""
        )

    if worst:
        lines.append(
            "- VÍDEOS CON PEOR RETENCIÓN O MÁS DESLIZAMIENTO (evita ganchos tibios o temáticas similares a estos):"
        )
        for b in worst:
            lines.append(
                f"  * Tema: '{b['topic_name']}' | No deslizaron: {b['stayed_pct']}% | Retención media: {b['avg_retention_pct']}% "
                f"| Gancho usado: \"{b['hook_sentence']}\""
            )

    lines.append(
        "- DIRECTRIZ DE MEJORA: Haz que la Frase 1 (hook_sentence) sea aún más directa, visual y urgente que los ganadores, "
        "y mantén micro-giros de tensión cada 2 frases para superar su retención media.\n"
    )
    return "\n".join(lines)
