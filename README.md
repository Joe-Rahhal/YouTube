# ViralForge

ViralForge generates one 1080×1920 science Short per run: Groq writes the script and metadata, `edge-tts` narrates each scene, givemotion renders animated whiteboard/stickman motion, FFmpeg checks the result, and the YouTube Data API optionally uploads it.

Everything runs in GitHub Actions. There is no local processing step.

`edge-tts` uses Microsoft Edge's online TTS service through an unofficial Python package. It needs no API key, no Google Cloud project, no billing account, and no service account.

## Current test status

| Area | Status |
|---|---|
| Python syntax and unit tests | Implemented; run in the `Static checks` job on every push and pull request |
| Groq → edge-tts → render → validation pipeline | One dry run passed validation before the visual rewrite; the new animation has not been rendered in Actions yet |
| Visual system | Generated test composition with timed silent audio passes `npx givemotion check` with 0 errors and 0 warnings offline; this is not a full render proof |
| Blank-frame regression | Found and fixed a CSS override that collapsed scenes off-frame; offline snapshots now contain visible artwork at every sampled time |
| Header removal and clarity pass | Top `SCIENCE SHORT` strip removed; explanatory arrows, numbered steps, labelled callouts, and `givemotion check` still pass offline |
| TTS pronunciation control | Groq supplies a separate `tts_text` field for plain-English respellings; no live Edge TTS pronunciation test has been performed |
| YouTube upload | Implemented; **not yet proven end-to-end** because it needs OAuth credentials |
| Daily unattended publishing | Disabled until `PUBLISH_ENABLED=true`; not yet tested |

Do not enable the schedule until a new dry run has been watched, a manual private upload has succeeded, and you have watched the uploaded video.

## Visual system

Each scene is now a choreographed motion graphic, not a static slide:

- hand-drawn outlines and hatching that draw in sequence;
- moving stickmen with walking arms and legs;
- scene-specific motion for hook, process, cause, compare, diagram, and payoff beats;
- numbered process stations, direction arrows, cause-and-effect chain markers, labelled compare cards, and answer callouts;
- a slow camera route with motivated pans and small pushes;
- `push-left` transitions between scenes;
- word highlight marks tied to the narration's key phrase;
- ambient particles and a breathing halo so holds are never frozen;
- no `SCIENCE SHORT` or topic strip covering the top of the frame.

Groq supplies `visual_focus`, `visual_steps`, `visual_left`, and `visual_right`, so the drawing follows the script instead of using generic placeholders. Rendering uses `--motion-blur auto` to avoid strobing during transitions.

For pronunciation, Groq also supplies `tts_text`. It is the same narration with hard words respelled in plain English, such as `D N A`, `P H`, `H two O`, and `C O two`. `edge-tts` escapes its input before building SSML, so raw SSML cannot be passed through this field. The model prompt explicitly forbids SSML and phonetic notation.

The offline `givemotion check` uses a generated test composition with timed silent audio. It proves the composition is syntactically valid, timed, and choreographed. I also used `givemotion inspect` and offline snapshot pixel counts to catch a blank-frame regression where a CSS override collapsed the scenes off-frame. None of that proves the final MP4 looks good. Watch the next Actions artifact before any upload test.

## Setup

### 1. Groq

1. Create an API key at <https://console.groq.com/keys>.
2. Add it as the GitHub repository secret `GROQ_API_KEY`.

The default model is `openai/gpt-oss-120b`. Override it with the repository variable `VIDEO_MODEL` if needed.

### 2. Narration voice

No credentials or billing setup is needed. GitHub Actions installs `edge-tts==7.4.2` from `requirements.txt`.

The default voice is `en-US-GuyNeural`. Override it with the repository variable `TTS_VOICE` using an Edge voice name such as `en-US-JennyNeural` or `en-GB-RyanNeural`.

Because `edge-tts` is unofficial, Microsoft can change or block the endpoint. The TTS call is isolated in `synthesize_audio()` so it can be replaced later without rewriting the rest of the pipeline.

If you previously added `GOOGLE_SERVICE_ACCOUNT_JSON`, you can delete it. It is no longer used.

### 3. YouTube OAuth

1. Create or select a Google Cloud project. No billing account is needed for YouTube Data API v3.
2. Go to **APIs & Services → Library**, search **YouTube Data API v3**, and click **Enable**.
3. Go to **APIs & Services → OAuth consent screen**.
4. Choose **External**, then **Create**.
5. Fill in the app name and user support email.
6. Add this scope:

   ```text
   https://www.googleapis.com/auth/youtube.upload
   ```

7. While the app is in **Testing**, add your own YouTube Google account as a **Test user**.
8. Go to **APIs & Services → Credentials**.
9. Click **Create credentials → OAuth client ID**.
10. Application type: **Web application**.
11. Under **Authorized redirect URIs**, add:

    ```text
    https://developers.google.com/oauthplayground
    ```

12. Click **Create**.
13. Copy the **Client ID** → GitHub secret `YOUTUBE_CLIENT_ID`.
14. Copy the **Client secret** → GitHub secret `YOUTUBE_CLIENT_SECRET`.
15. Go to <https://developers.google.com/oauthplayground/>.
16. Click the gear / **OAuth 2.0 Configuration**.
17. Enable **Use your own OAuth credentials** and paste your client ID and secret. Do not use the playground's shared credentials.
18. Make sure **Access type** is **Offline**.
19. In Step 1, enter only this scope:

    ```text
    https://www.googleapis.com/auth/youtube.upload
    ```

20. Click **Authorize APIs**, sign in as the YouTube account that should own uploads, and approve access.
21. In Step 2, click **Exchange authorization code for tokens**.
22. Copy only the `refresh_token` value → GitHub secret `YOUTUBE_REFRESH_TOKEN`.

Start with the OAuth app in **Testing**. Testing-mode refresh tokens can expire after about seven days. After the first private upload succeeds, publish the app to **Production** and complete verification if Google requests it. Then generate a fresh refresh token before enabling the schedule.

### 4. Repository variables

| Variable | Default | Purpose |
|---|---:|---|
| `DEFAULT_DURATION_SECONDS` | `55` | Target Short length in seconds |
| `VIDEO_MODEL` | `openai/gpt-oss-120b` | Groq model ID |
| `TTS_VOICE` | `en-US-GuyNeural` | Edge TTS voice name |
| `UPLOAD_PRIVACY` | `private` | Privacy for scheduled uploads |
| `PUBLISH_ENABLED` | `false` | Set to `true` only after private upload verification |

The schedule runs daily at 06:00 UTC. A scheduled run uploads only when `PUBLISH_ENABLED=true`.

## Running it

1. Go to **Actions → ViralForge → Run workflow**.
2. Leave **Upload the verified video to YouTube** unchecked for the first dry run.
3. Download the `viralforge-*` artifact and watch `video.mp4`.
4. Check `build/validation.json` says `"ok": true`.
5. Look at `snapshots/sheet.png` for obvious visual problems.
6. Run again with upload enabled and privacy set to `private`.
7. Watch the uploaded video on YouTube.
8. Publish the OAuth app if needed, refresh the token, set `PUBLISH_ENABLED=true`, and set `UPLOAD_PRIVACY=public`.

The workflow fails before upload if any gate fails: Groq JSON validation, scene-count validation, missing/empty TTS audio, givemotion check, full FFmpeg decode, resolution/fps/codec/duration checks, or file-size checks.

The workflow sets `GIVEMOTION_NO_SANDBOX=1` because Ubuntu 24.04 GitHub runners block Chrome's normal Linux sandbox. The composition only runs on an ephemeral runner from code generated by this repository.

## Layout

```text
.github/workflows/video.yml   # CI, schedule, upload gating, artifacts
src/viralforge.py             # Groq, edge-tts, timing, composition, validation
src/youtube_upload.py         # resumable YouTube upload
templates/whiteboard.html     # animated whiteboard composition
tests/test_pipeline.py        # offline contract tests
config.json                   # local defaults
```

Credentials are read only from environment variables populated by GitHub Secrets. Generated files are uploaded as workflow artifacts and are not committed.
