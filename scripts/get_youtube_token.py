"""One-time interactive helper to generate YOUTUBE_REFRESH_TOKEN for headless uploads.

Usage:
    1. Fill YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET in `.env`
    2. Run: python scripts/get_youtube_token.py
    3. Sign in with your YouTube Google account in the browser and grant upload permission
    4. Copy the printed YOUTUBE_REFRESH_TOKEN into `.env` (and GitHub Actions Secrets)
"""

from __future__ import annotations

import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

# Allow running directly via `python scripts/get_youtube_token.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_settings

YOUTUBE_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def main() -> None:
    settings = load_settings()

    client_id = settings.youtube_client_id
    client_secret = settings.youtube_client_secret

    if not client_id or not client_secret:
        print(
            "[오류] `.env` 파일에 YOUTUBE_CLIENT_ID와 YOUTUBE_CLIENT_SECRET을 먼저 입력하세요.\n"
            f"경로: {PROJECT_ROOT / '.env'}",
            file=sys.stderr,
        )
        sys.exit(1)

    client_config = {
        "installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost"],
        }
    }

    print("브라우저가 열리면 YouTube 채널의 Google 계정으로 로그인하고 권한을 허용하세요...")
    flow = InstalledAppFlow.from_client_config(client_config, scopes=YOUTUBE_SCOPES)
    creds = flow.run_local_server(
        port=0,
        access_type="offline",
        prompt="consent",
    )

    if not creds.refresh_token:
        print(
            "[경고] refresh_token이 반환되지 않았습니다.\n"
            "Google 계정 보안 설정(타사 앱 액세스)에서 기존 앱 연결을 해제한 뒤 다시 실행하세요.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("\n" + "=" * 72)
    print("발급 완료! 아래 줄을 `.env` 파일에 그대로 붙여넣으세요:")
    print("=" * 72)
    print(f"YOUTUBE_REFRESH_TOKEN={creds.refresh_token}")
    print("=" * 72)


if __name__ == "__main__":
    main()
