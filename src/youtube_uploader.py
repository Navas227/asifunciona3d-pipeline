import os
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload


def _sanitize_tags(tags: list[str]) -> list[str]:
    clean_tags: list[str] = []
    total_chars = 0
    for tag in tags:
        t = str(tag).replace("<", "").replace(">", "").strip()
        if not t or t.lower() in [existing.lower() for existing in clean_tags]:
            continue
        if total_chars + len(t) > 450:
            break
        clean_tags.append(t)
        total_chars += len(t)
    return clean_tags


def upload_short(
    video_path: str,
    title: str,
    description: str,
    tags: list[str],
    privacy: str = "public",
) -> str:
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"].strip(),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"].strip(),
        client_secret=os.environ["YT_CLIENT_SECRET"].strip(),
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    creds.refresh(Request())

    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

    body = {
        "snippet": {
            "title": title.strip()[:100],
            "description": description.strip()[:4900],
            "tags": _sanitize_tags(tags),
            "categoryId": "28",  # Science & Technology
            "defaultLanguage": "es",
            "defaultAudioLanguage": "es",
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }

    media = MediaFileUpload(video_path, chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    print(f"[youtube_uploader] Subiendo '{body['snippet']['title']}' ({privacy})...")
    response = None
    while response is None:
        _, response = request.next_chunk()

    video_id = response["id"]
    print(f"[youtube_uploader] Publicado en YouTube: https://youtube.com/shorts/{video_id}")
    return video_id
