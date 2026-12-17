# ViralForge

ViralForge generates one 1080×1920 science Short per run: Groq writes the script and metadata, Google Cloud Text-to-Speech narrates each scene, givemotion renders animated whiteboard/stickman motion, FFmpeg checks the result, and the YouTube Data API optionally uploads it.

Everything runs in GitHub Actions. There is no local processing step.

## Current test status

| Area | Status |
|---|---|
| Python syntax and unit tests | Implemented; run in the `Static checks` job on every push and pull request |
| Groq → TTS → render → validation pipeline | Implemented; **not yet proven end-to-end** because it needs API credentials |
| YouTube upload | Implemented; **not yet proven end-to-end** because it needs OAuth credentials |
| Daily unattended publishing | Disabled until `PUBLISH_ENABLED=true`; not yet tested |

Do not enable the schedule until a manual private upload has succeeded and you have watched the uploaded video.

## Setup

### 1. Groq

1. Create an API key at <https://console.groq.com/keys>.
2. Add it as the GitHub repository secret `GROQ_API_KEY`.

The default model is `openai/gpt-oss-120b`. Override it with the repository variable `VIDEO_MODEL` if needed.

### 2. Google Cloud Text-to-Speech

1. Create or select a Google Cloud project.
2. Link a billing account. Google requires billing even for the free monthly allowance.
3. Set a strict `$0` budget cap before the first run so free usage cannot turn into a charge.
4. Enable the Cloud Text-to-Speech API.
5. Create a service account and download its JSON key.
6. Add the entire JSON file content as the GitHub repository secret `GOOGLE_SERVICE_ACCOUNT_JSON`.

The default voice is `en-US-Neural2-D`. Override it with the repository variable `TTS_VOICE`.

### 3. YouTube OAuth

1. In the same or a separate Google Cloud project, enable the YouTube Data API v3.
2. Configure the OAuth consent screen with the scope `https://www.googleapis.com/auth/youtube.upload`.
3. Create an OAuth client of type **Desktop app**.
4. Use the OAuth 2.0 Playground with your own client ID and secret to authorize that scope and obtain a refresh token. Do not use the playground's shared client credentials; the refresh token must belong to your client.
5. Add these GitHub repository secrets:
   - `YOUTUBE_CLIENT_ID`
   - `YOUTUBE_CLIENT_SECRET`
   - `YOUTUBE_REFRESH_TOKEN`

Start with the OAuth app in **Testing**. Google's testing-mode refresh tokens can expire after about seven days. After the first private upload succeeds, publish the OAuth app to **Production** and complete verification if Google requests it, then obtain a fresh refresh token before enabling the schedule.

### 4. Repository variables

| Variable | Default | Purpose |
|---|---:|---|
| `DEFAULT_DURATION_SECONDS` | `55` | Target Short length in seconds |
| `VIDEO_MODEL` | `openai/gpt-oss-120b` | Groq model ID |
| `TTS_VOICE` | `en-US-Neural2-D` | Google TTS voice name |
| `UPLOAD_PRIVACY` | `private` | Privacy for scheduled uploads |
| `PUBLISH_ENABLED` | `false` | Set to `true` only after private upload verification |

The schedule runs daily at 06:00 UTC. A scheduled run uploads only when `PUBLISH_ENABLED=true`.

## Running it

1. Go to **Actions → ViralForge → Run workflow**.
2. Leave **Upload the verified video to YouTube** unchecked for the first dry run.
3. Download the `viralforge-*` artifact and watch `video.mp4`.
4. Run again with upload enabled and privacy set to `private`.
5. Watch the uploaded video on YouTube.
6. Publish the OAuth app if needed, refresh the token, set `PUBLISH_ENABLED=true`, and set `UPLOAD_PRIVACY=public`.

The workflow fails before upload if any gate fails: Groq JSON validation, scene-count validation, givemotion check, full FFmpeg decode, resolution/fps/codec/duration checks, or file-size checks.

## Layout

```text
.github/workflows/video.yml   # CI, schedule, upload gating, artifacts
src/viralforge.py             # Groq, TTS, timing, composition, validation
src/youtube_upload.py         # resumable YouTube upload
templates/whiteboard.html     # animated whiteboard composition
tests/test_pipeline.py        # offline contract tests
config.json                   # local defaults
```

Credentials are read only from environment variables populated by GitHub Secrets. Generated files are uploaded as workflow artifacts and are not committed.
