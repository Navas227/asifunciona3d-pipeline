from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]

def main():
    client_id = input("Pega tu YT_CLIENT_ID: ").strip()
    client_secret = input("Pega tu YT_CLIENT_SECRET: ").strip()

    client_config = {
        "installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    }

    flow = InstalledAppFlow.from_client_config(client_config, SCOPES)
    creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")

    print("\n=== NUEVO YT_REFRESH_TOKEN ===")
    print(creds.refresh_token)
    print("==============================\n")
    print("Actualiza el secreto YT_REFRESH_TOKEN en GitHub con el valor de arriba.")

if __name__ == "__main__":
    main()
