import argparse
import os
import sys

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Obtiene YT_REFRESH_TOKEN mediante flujo OAuth2 local en navegador."
    )
    parser.add_argument(
        "--client-secrets",
        type=str,
        default="client_secrets.json",
        help="Ruta al JSON de credenciales OAuth2 descargado de Google Cloud (por defecto: client_secrets.json).",
    )
    parser.add_argument(
        "--client-id",
        type=str,
        default=os.environ.get("YT_CLIENT_ID", ""),
        help="Opcional: Client ID de OAuth2 (o variable de entorno YT_CLIENT_ID).",
    )
    parser.add_argument(
        "--client-secret",
        type=str,
        default=os.environ.get("YT_CLIENT_SECRET", ""),
        help="Opcional: Client Secret de OAuth2 (o variable de entorno YT_CLIENT_SECRET).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Puerto local para el servidor de redirección OAuth2 (0 = automático).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.client_id and args.client_secret:
        client_config = {
            "installed": {
                "client_id": args.client_id.strip(),
                "client_secret": args.client_secret.strip(),
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "redirect_uris": ["http://localhost"],
            }
        }
        flow = InstalledAppFlow.from_client_config(client_config, scopes=SCOPES)
    elif os.path.exists(args.client_secrets):
        flow = InstalledAppFlow.from_client_secrets_file(args.client_secrets, scopes=SCOPES)
    else:
        print(
            "Error: proporciona un archivo --client-secrets válido (ej. client_secrets.json) "
            "o define YT_CLIENT_ID y YT_CLIENT_SECRET.",
            file=sys.stderr,
        )
        sys.exit(1)

    creds = flow.run_local_server(
        port=args.port,
        access_type="offline",
        prompt="consent",
    )

    if not creds.refresh_token:
        print(
            "Aviso: Google no devolvió refresh_token. Revoca el acceso previo de la app en "
            "https://myaccount.google.com/permissions y vuelve a ejecutar el script.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("\n=== Credenciales listas para GitHub Secrets / entorno ===")
    print(f"YT_CLIENT_ID={creds.client_id}")
    print(f"YT_CLIENT_SECRET={creds.client_secret}")
    print(f"YT_REFRESH_TOKEN={creds.refresh_token}")


if __name__ == "__main__":
    main()
