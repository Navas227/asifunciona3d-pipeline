from datetime import datetime, timedelta, timezone
import json
import os
import re
from typing import Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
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


def _save_published_records(records: list[dict], records_path: str = "data/published_shorts.json") -> None:
    os.makedirs(os.path.dirname(records_path) or ".", exist_ok=True)
    with open(records_path, "w", encoding="utf-8") as f:
        json.dump(records[-150:], f, indent=2, ensure_ascii=False)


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
    _save_published_records(records, records_path)


def _build_credentials() -> Optional[Credentials]:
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
    return creds


def backfill_existing_channel_videos(
    creds: Credentials,
    records_path: str = "data/published_shorts.json",
    max_videos: int = 25,
) -> list[dict]:
    """Import already-uploaded videos from the user's YouTube channel into published_shorts.json."""
    records = load_published_records(records_path)
    known_ids = {r.get("video_id") for r in records if r.get("video_id")}

    try:
        youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
        ch_resp = youtube.channels().list(part="contentDetails", mine=True).execute()
        items = ch_resp.get("items") or []
        if not items:
            return records

        uploads_playlist_id = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
        pl_resp = (
            youtube.playlistItems()
            .list(part="snippet,contentDetails", playlistId=uploads_playlist_id, maxResults=max_videos)
            .execute()
        )

        added = 0
        for item in reversed(pl_resp.get("items") or []):
            vid = item.get("contentDetails", {}).get("videoId") or item.get("snippet", {}).get("resourceId", {}).get("videoId")
            if not vid or vid in known_ids:
                continue

            snippet = item.get("snippet") or {}
            title = (snippet.get("title") or "").strip()
            clean_topic = re.sub(r"#\w+", "", title).strip() or title
            desc = (snippet.get("description") or "").strip()
            first_line = next((line.strip() for line in desc.splitlines() if line.strip() and not line.strip().startswith("#")), "")
            pub_at = snippet.get("publishedAt") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            records.append(
                {
                    "video_id": vid,
                    "published_at": pub_at,
                    "topic_name": clean_topic,
                    "slug": "",
                    "youtube_title": title,
                    "hook_sentence": first_line or clean_topic,
                }
            )
            known_ids.add(vid)
            added += 1

        if added > 0:
            _save_published_records(records, records_path)
            print(f"[analytics_learner] Importados {added} vídeos previos del canal para analizar su rendimiento.")
    except Exception as exc:
        print(f"[analytics_learner] Aviso: no se pudieron importar vídeos previos del canal ({exc}).")

    return records


def refresh_analytics_insights(
    records_path: str = "data/published_shorts.json",
    insights_path: str = "data/analytics_insights.json",
) -> Optional[dict]:
    """Fetch YouTube Analytics retention & swipe-away metrics for existing and new Shorts."""
    creds = _build_credentials()
    if creds is None:
        return None

    records = backfill_existing_channel_videos(creds, records_path=records_path)
    if not records:
        return None

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=20)
    eligible: list[dict] = []
    for rec in records:
        pub_str = rec.get("published_at", "")
        try:
            pub_dt = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
            if pub_dt <= cutoff:
                eligible.append(rec)
        except ValueError:
            eligible.append(rec)

    recent_records = eligible[-25:]
    if not recent_records:
        return None

    try:
        yt_analytics = build("youtubeAnalytics", "v2", credentials=creds, cache_discovery=False)
        video_ids = ",".join(r["video_id"] for r in recent_records if r.get("video_id"))
        start_date = (now - timedelta(days=180)).strftime("%Y-%m-%d")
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
        f"[analytics_learner] Analizados {len(analyzed)} Shorts (incluyendo previos). "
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
            f"| Gancho/título: \"{w['hook_sentence']}\""
        )

    if worst:
        lines.append(
            "- VÍDEOS CON PEOR RETENCIÓN O MÁS DESLIZAMIENTO (evita ganchos tibios o temáticas similares a estos):"
        )
        for b in worst:
            lines.append(
                f"  * Tema: '{b['topic_name']}' | No deslizaron: {b['stayed_pct']}% | Retención media: {b['avg_retention_pct']}% "
                f"| Gancho/título: \"{b['hook_sentence']}\""
            )

    lines.append(
        "- DIRECTRIZ DE MEJORA: Haz que la Frase 1 (hook_sentence) sea aún más directa, visual y urgente que los ganadores, "
        "y mantén micro-giros de tensión cada 2 frases para superar su retención media.\n"
    )
    return "\n".join(lines)
