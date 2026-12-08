# KR Shorts Pipeline (韓国観察ショート動画 自動生成＆投稿パイプライン)

한국의 일상 문화·트렌드·공공 매너·생활 이슈를 관찰 보고서 톤의 일본어 YouTube Shorts(9:16, 약 30초)로 매일 1편 자동 생성·업로드하는 파이프라인입니다.

## 현재 구현 현황
- **Step 1**: 프로젝트 구조, `requirements.txt`, `.env.example`, `config.py` ✅
- **Step 2**: 한국 생활/문화 RSS 수집 + 중복 방지(`history_store.py`) + Gemini 구조화 JSON 대본 생성 & 일본 비교 표현 차단/재생성 검증(`script_generator.py`) ✅
- **Step 3**: TTS(`voice.mp3`, Gemini 3.8 TTS + 무료 `edge-tts` 옵션) & 9:16 낙서풍 배경 이미지(`bg.png`, Nano Banana 2.1) 생성 + 마시마로 투명 PNG 자동 추출 ✅
- **Step 4**: 자막 테ロップ + 볼륨(RMS) 기반 캐릭터 립싱크 + 마지막 1.5초 `Levelup.mp3` & `levelup_char.png` 합성 (`video_composer.py`) ✅
- **Step 5**: YouTube Data API v3 업로더 (`youtube_uploader.py`), `main.py` 통합 실행기, GitHub Actions `.github/workflows/daily_shorts.yml` ✅

## 빠른 시작 (전체 5단계 실행)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env
# .env에 GEMINI_API_KEY 및 (업로드 시) YouTube OAuth 값 입력
```

### 로컬 실행 명령
```powershell
# 1) 업로드 없이 1~4단계 풀코스 테스트 (약 30초 완성본 output/output.mp4 생성)
python main.py --dry-run

# 2) 샘플 주제로 1~4단계 빠른 테스트
python main.py --dry-run --sample

# 3) 실제 YouTube 업로드 포함 전체 5단계 실행 (기본값 private)
python main.py

# 4) 전체 단위/통합 테스트 실행
python -m pytest -v
```

## GitHub Actions 매일 자동 실행 설정
`.github/workflows/daily_shorts.yml`이 매일 **19:00 KST/JST (`0 10 * * *` UTC)**에 자동 실행되며, 수동 실행(`workflow_dispatch`)도 지원합니다.

GitHub 저장소 **Settings → Secrets and variables → Actions → Secrets**에 아래 4개 등록:
- `GEMINI_API_KEY`
- `YOUTUBE_CLIENT_ID`
- `YOUTUBE_CLIENT_SECRET`
- `YOUTUBE_REFRESH_TOKEN`

선택 **Variables** (미설정 시 기본값 사용):
- `YOUTUBE_PRIVACY_STATUS` (기본 `private`)
- `TTS_PROVIDER` (기본 `gemini`)
- `GEMINI_TTS_VOICE` (기본 `Alnilam`)
- `GEMINI_KR_TTS_VOICES` (기본 `Alnilam,Erinome`)

## 필수 에셋 배치 경로 (Step 3~4 대비)
- `assets/characters/char_closed.png`: 본문 나레이션 기본 캐릭터 (입 닫힘, 투명 PNG)
- `assets/characters/char_open.png`: 본문 나레이션 발화 캐릭터 (입 열림, 투명 PNG)
- `assets/characters/levelup_char.png`: 마지막 1.5초 엔딩 캐릭터 (`+1 LEVEL`, 투명 PNG)
- `assets/audio/Levelup.mp3`: 마지막 1.5초 고정 효과음
- `assets/fonts/NotoSansJP-Bold.ttf`: 일본어 테ロップ 폰트

## 추후 운영 전환 체크리스트 (Public 자동 공개 전 필수)
- [ ] GitHub Pages용 간단한 홈페이지 + 개인정보처리방침 정적 페이지 생성
- [ ] Google 인증 플랫폼 브랜딩 페이지(홈페이지·개인정보처리방침 URL) 입력
- [ ] OAuth 대상 상태를 `테스트(Testing)` → `프로덕션(Production)`으로 게시 (Refresh Token 7일 만료 해제)
- [ ] YouTube Data API v3 감사/검증(Verification) 신청 완료 후 `YOUTUBE_PRIVACY_STATUS=public` 전환

