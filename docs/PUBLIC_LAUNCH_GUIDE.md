# 공개(Public) 자동 업로드 전환 가이드

> GitHub Pages 배포 → Google Auth 브랜딩 등록 → OAuth 프로덕션 전환 → YouTube Data API v3 심사(Audit) 신청까지 한 번에 끝내는 체크리스트입니다.

---

## 1단계: GitHub 저장소 생성 & Push + GitHub Pages 켜기

1. GitHub에서 새 저장소를 만듭니다 (예: `kr-shorts-pipeline`).
   - **중요**: GitHub Pages를 무료로 공개하려면 저장소를 **Public** 으로 생성하는 것이 가장 간편합니다. (`.env` 와 `output/` 은 `.gitignore` 에 등록돼 있어 절대 올라가지 않습니다!)
2. 프로젝트 폴더에서 Git 초기화 후 Push 합니다:
   ```powershell
   git init
   git add .
   git status   # .env가 목록에 없는지 한 번만 확인!
   git commit -m "feat: initial Marshmallow Korea Quest YouTube Shorts pipeline"
   git branch -M main
   git remote add origin https://github.com/coupdetat1541/kr-shorts-pipeline.git
   git push -u origin main
   ```
3. GitHub 저장소 페이지 → **Settings → Pages**:
   - **Build and deployment → Source**: `Deploy from a branch`
   - **Branch**: `main` / 폴더: **`/docs`** 선택 → **Save**
4. 1~2분 뒤 상단에 주소가 뜹니다:
   - 홈페이지: `https://coupdetat1541.github.io/kr-shorts-pipeline/`
   - 개인정보처리방침: `https://coupdetat1541.github.io/kr-shorts-pipeline/privacy.html`
   - 이용약관: `https://coupdetat1541.github.io/kr-shorts-pipeline/terms.html`
   - 브라우저로 열어서 배너와 페이지가 정상 표시되는지 확인하세요.

---

## 2단계: GitHub Actions 자동 실행 Secrets 등록

1. GitHub 저장소 → **Settings → Secrets and variables → Actions → New repository secret** 에 아래 4개 등록:
   - `GEMINI_API_KEY`
   - `YOUTUBE_CLIENT_ID`
   - `YOUTUBE_CLIENT_SECRET`
   - `YOUTUBE_REFRESH_TOKEN`
2. 같은 화면의 **Variables** 탭에서 원할 때 변경 가능:
   - 처음 테스트 시: 기본값이 `private` (따로 안 넣어도 안전하게 비공개 업로드됨)
   - YouTube API 심사 통과 후 공개 발행할 때: `YOUTUBE_PRIVACY_STATUS` = `public` 추가!
3. **Actions → Daily YouTube Shorts Pipeline → Run workflow** 로 클라우드 자동 실행을 1회 테스트합니다.

---

## 3단계: Google Auth Platform 브랜딩(Branding) URL 등록

[Google Cloud Console → Google Auth Platform → Branding](https://console.cloud.google.com/auth/branding) 접속:

- **App name**: `Marshmallow Korea Quest` *(홈페이지 제목과 일치시키면 심사에 유리)*
- **Application home page**: `https://coupdetat1541.github.io/kr-shorts-pipeline/`
- **Application privacy policy link**: `https://coupdetat1541.github.io/kr-shorts-pipeline/privacy.html`
- **Application terms of service link**: `https://coupdetat1541.github.io/kr-shorts-pipeline/terms.html`
- **Authorized domains**: `coupdetat1541.github.io` 추가
- **Save** 클릭!

---

## 4단계: OAuth 대상(Audience) → 프로덕션(Production) 전환 (7일 토큰 만료 해제!)

1. [Google Cloud Console → Google Auth Platform → Audience](https://console.cloud.google.com/auth/audience) 접속
2. **Publishing status** 의 **`PUBLISH APP`** 클릭 → 확인!
   - 이제 **`YOUTUBE_REFRESH_TOKEN`이 7일마다 만료되지 않고 계속 유지**됩니다!
   - *(참고: 프로덕션 전환 직후 `python scripts\get_youtube_token.py`를 한 번만 다시 실행해 새 `YOUTUBE_REFRESH_TOKEN`으로 `.env`와 GitHub Secret을 갱신해 두시면 가장 확실합니다!)*

---

## 5단계: YouTube Data API v3 심사(Audit) 신청 — `public` 비공개 잠금 해제

> **왜 필요한가?** 2020년 7월 이후 생성된 Google Cloud 프로젝트는 YouTube API 심사(Audit)를 통과하기 전까지 API로 `public` 업로드를 요청해도 YouTube가 자동으로 `private`(비공개)로 잠급니다.

1. [YouTube API Services Audit & Quota Extension Form](https://support.google.com/youtube/contact/yt_api_form) 접속 (Google Cloud 프로젝트 소유 계정으로 로그인)
2. 아래 복붙용 영문 답변을 그대로 입력해 제출하면 됩니다:

- **Project Number / Project ID**: Google Cloud Console 대시보드(https://console.cloud.google.com/home/dashboard)에서 복사
- **App / Service URL**: `https://coupdetat1541.github.io/kr-shorts-pipeline/`
- **Privacy Policy URL**: `https://coupdetat1541.github.io/kr-shorts-pipeline/privacy.html`
- **Terms of Service URL**: `https://coupdetat1541.github.io/kr-shorts-pipeline/terms.html`
- **Which API scopes do you use?**: `https://www.googleapis.com/auth/youtube.upload`
- **Are you requesting a quota increase or only compliance audit for public uploads?**:
  - `Compliance audit only (to remove the unverified API private-upload restriction). Standard 10,000 daily quota is sufficient (1 video/day).`
- **Detailed description of your API client (복붙용)**:
  > This is a private, single-owner Python automation script operated exclusively by the YouTube channel owner (not a multi-user public service). Once per day via GitHub Actions, it produces one original 30-second vertical YouTube Short (9:16) introducing South Korean everyday culture and one Korean language phrase for Japanese viewers, and uploads it strictly to the channel owner's own YouTube channel using the `youtube.upload` scope only. It does not read, store, or share any third-party YouTube user data, comments, or analytics.
- **How is user data stored and protected? (복붙용)**:
  > Only the single channel owner's OAuth 2.0 refresh token is stored in GitHub Actions Encrypted Secrets. No external user accounts exist, no viewer data is collected, and access can be revoked anytime via Google Security Settings.
- **Demo Video / Screenshots**:
  - 심사팀이 데모 영상을 요청하는 경우, 화면 녹화(30초~1분)로 ① 로컬 터미널에서 `python main.py` 실행 → ② OAuth 동의 화면(또는 `youtube.upload` 스코프 표시) → ③ 본인 유튜브 채널에 쇼츠 영상이 정상 업로드되는 모습을 찍어 YouTube `미등록(Unlisted)` 링크로 첨부하면 빠르게 승인됩니다.

3. 승인 메일 수신 후:
   - GitHub 저장소 **Settings → Secrets and variables → Actions → Variables** 에 `YOUTUBE_PRIVACY_STATUS` = `public` 추가하면 **매일 오후 7시(KST/JST) 완전 자동 공개 발행** 시작!
