#!/usr/bin/env python3
"""ViralForge: generate, render, verify and optionally upload a science Short."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

VISUAL_KINDS = {
    "hook",
    "walk",
    "cause",
    "compare",
    "diagram",
    "payoff",
}

CONFIG_TYPES = {
    "default_duration_seconds": int,
    "scene_padding_seconds": float,
    "duration_tolerance_seconds": float,
    "max_extra_seconds_per_scene": float,
    "min_scenes": int,
    "max_scenes": int,
    "width": int,
    "height": int,
    "fps": int,
}

ENV_OVERRIDES = {
    "default_duration_seconds": "DEFAULT_DURATION_SECONDS",
    "groq_model": "GROQ_MODEL",
    "tts_language_code": "TTS_LANGUAGE_CODE",
    "tts_voice": "TTS_VOICE",
}


class PipelineError(RuntimeError):
    """Raised when the pipeline cannot safely continue."""


def load_config(path: Path, duration_override: int | None = None) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)

    for key, env_name in ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            config[key] = CONFIG_TYPES.get(key, str)(value)

    if duration_override is not None:
        config["default_duration_seconds"] = duration_override

    config["privacy"] = os.environ.get("UPLOAD_PRIVACY", config.get("privacy", "private"))
    return config


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def run_command(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"$ {' '.join(command)}", flush=True)
    result = subprocess.run(command, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout[-4000:], flush=True)
    if result.stderr:
        print(result.stderr[-4000:], flush=True, file=sys.stderr)
    if check and result.returncode != 0:
        raise PipelineError(f"Command failed ({result.returncode}): {' '.join(command)}")
    return result


def clean_text(value: Any, field: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    text = " ".join(value.split()).strip()
    if not text:
        raise ValueError(f"{field} must not be empty")
    if len(text) > max_length:
        raise ValueError(f"{field} is {len(text)} characters; maximum is {max_length}")
    return text


def normalize_content(raw: Any, config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Groq response must be a JSON object")

    topic = clean_text(raw.get("topic"), "topic", 120)
    title = clean_text(raw.get("title"), "title", 100)
    description = clean_text(raw.get("description"), "description", 5000)

    raw_tags = raw.get("tags", [])
    if isinstance(raw_tags, str):
        raw_tags = [tag.strip() for tag in raw_tags.split(",")]
    if not isinstance(raw_tags, list):
        raise ValueError("tags must be a list or comma-separated string")
    tags: list[str] = []
    for tag in raw_tags:
        cleaned = clean_text(tag, "tag", 30).lstrip("#")
        if cleaned not in tags:
            tags.append(cleaned)
        if len(tags) == 12:
            break
    if not tags:
        raise ValueError("tags must contain at least one tag")

    raw_scenes = raw.get("scenes")
    if not isinstance(raw_scenes, list):
        raise ValueError("scenes must be a list")

    scenes: list[dict[str, Any]] = []
    for index, item in enumerate(raw_scenes, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"scene {index} must be an object")
        narration = clean_text(item.get("narration"), f"scene {index} narration", 400)
        label = clean_text(item.get("label"), f"scene {index} label", 40)
        kind = item.get("visual_kind", "diagram")
        if kind not in VISUAL_KINDS:
            raise ValueError(f"scene {index} visual_kind must be one of {sorted(VISUAL_KINDS)}")
        scenes.append(
            {
                "number": index,
                "narration": narration,
                "label": label,
                "visual_kind": kind,
            }
        )

    min_scenes = int(config["min_scenes"])
    max_scenes = int(config["max_scenes"])
    if not min_scenes <= len(scenes) <= max_scenes:
        raise ValueError(f"expected {min_scenes}-{max_scenes} scenes, got {len(scenes)}")

    return {
        "topic": topic,
        "title": title,
        "description": description,
        "tags": tags,
        "scenes": scenes,
    }


def call_groq(config: dict[str, Any], duration: int, repair_note: str | None = None) -> dict[str, Any]:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise PipelineError("GROQ_API_KEY is missing")

    import requests

    scene_target = max(int(config["min_scenes"]), min(int(config["max_scenes"]), round(duration / 10)))
    word_target = int(duration * 2.3)
    system = (
        "You write short science explainer scripts for YouTube Shorts. "
        "Return only one JSON object. No markdown, no prose outside JSON. "
        "The narration must be accurate, engaging, spoken-word English, and safe for a general audience. "
        "Do not mention subtitles, captions, or on-screen text instructions."
    )
    schema = {
        "topic": "short science topic, maximum 120 characters",
        "scenes": [
            {
                "narration": "one or two spoken sentences, maximum 400 characters",
                "label": "short on-screen phrase, maximum 40 characters",
                "visual_kind": "one of hook, walk, cause, compare, diagram, payoff",
            }
        ],
        "title": "YouTube title, maximum 100 characters",
        "description": "YouTube description, maximum 5000 characters",
        "tags": ["8 to 12 short tags"],
    }
    user = (
        f"Target duration: {duration} seconds. "
        f"Use exactly {scene_target} scenes. "
        f"Total narration should be about {word_target} words. "
        f"Each scene should last roughly {duration / scene_target:.1f} seconds. "
        "Use a different visual_kind where it helps the explanation. "
        "The final scene should be a payoff. "
        f"Required JSON shape: {json.dumps(schema)}\n"
        "Example visual_kind choices: hook for a question, walk for a journey or process, "
        "cause for one thing pushing another, compare for two ideas, diagram for connected ideas, "
        "payoff for the final takeaway."
    )
    if repair_note:
        user += f"\nFix this validation error and return the complete corrected JSON: {repair_note}"

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config["groq_model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.8,
        "max_tokens": 3000,
    }

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=60)
            if response.status_code in (429, 500, 502, 503, 504):
                retry_after = response.headers.get("retry-after")
                delay = float(retry_after) if retry_after else min(2**attempt, 8)
                print(f"Groq returned {response.status_code}; retrying in {delay:.1f}s", flush=True)
                time.sleep(delay)
                last_error = PipelineError(f"Groq HTTP {response.status_code}")
                continue
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]["content"]
            text = message.strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
            return json.loads(text)
        except Exception as exc:  # noqa: BLE001 - retried below
            last_error = exc
            if attempt < 2:
                time.sleep(min(2**attempt, 8))

    raise PipelineError(f"Groq request failed: {last_error}")


def generate_content(config: dict[str, Any], duration: int) -> dict[str, Any]:
    raw = call_groq(config, duration)
    try:
        return normalize_content(raw, config)
    except ValueError as first_error:
        print(f"Groq output failed validation: {first_error}; requesting one repair", flush=True)
        repaired = call_groq(config, duration, repair_note=str(first_error))
        return normalize_content(repaired, config)


def probe_audio_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise PipelineError(f"ffprobe failed for {path}: {result.stderr.strip()}")
    try:
        return float(result.stdout.strip())
    except ValueError as exc:
        raise PipelineError(f"Could not read duration for {path}") from exc


def synthesize_audio(content: dict[str, Any], config: dict[str, Any], build_dir: Path, duration: int) -> None:
    service_account_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    if not service_account_json:
        raise PipelineError("GOOGLE_SERVICE_ACCOUNT_JSON is missing")

    import requests
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account

    try:
        service_account_info = json.loads(service_account_json)
    except json.JSONDecodeError as exc:
        raise PipelineError("GOOGLE_SERVICE_ACCOUNT_JSON is not valid JSON") from exc

    credentials = service_account.Credentials.from_service_account_info(
        service_account_info,
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    session = AuthorizedSession(credentials)
    audio_dir = build_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    url = "https://texttospeech.googleapis.com/v1/text:synthesize"
    total_audio = 0.0
    for index, scene in enumerate(content["scenes"], start=1):
        ssml = f"<speak>{escape(scene['narration'])}</speak>"
        payload = {
            "input": {"ssml": ssml},
            "voice": {
                "languageCode": config["tts_language_code"],
                "name": config["tts_voice"],
            },
            "audioConfig": {
                "audioEncoding": "MP3",
                "speakingRate": 1.0,
                "pitch": 0,
            },
        }

        audio_bytes: bytes | None = None
        for attempt in range(3):
            try:
                response = session.post(url, json=payload, timeout=60)
                if response.status_code in (429, 500, 502, 503, 504):
                    delay = min(2**attempt, 8)
                    print(f"TTS returned {response.status_code}; retrying in {delay}s", flush=True)
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                audio_bytes = base64.b64decode(response.json()["audioContent"])
                break
            except Exception as exc:  # noqa: BLE001 - retried below
                if attempt == 2:
                    raise PipelineError(f"Google TTS failed for scene {index}: {exc}") from exc
                time.sleep(min(2**attempt, 8))

        if audio_bytes is None:
            raise PipelineError(f"Google TTS produced no audio for scene {index}")

        audio_path = audio_dir / f"scene_{index:02d}.mp3"
        audio_path.write_bytes(audio_bytes)
        audio_seconds = probe_audio_duration(audio_path)
        scene["audio_file"] = f"audio/{audio_path.name}"
        scene["audio_seconds"] = round(audio_seconds, 3)
        scene["duration"] = round(audio_seconds + float(config["scene_padding_seconds"]), 3)
        total_audio += audio_seconds
        print(f"Scene {index}: {audio_seconds:.2f}s audio -> {scene['duration']:.2f}s scene", flush=True)

    scene_count = len(content["scenes"])
    current_total = sum(scene["duration"] for scene in content["scenes"])
    tolerance = float(config["duration_tolerance_seconds"])
    if current_total > duration + tolerance:
        raise PipelineError(
            f"Narration is {current_total:.1f}s, above the {duration}s target "
            f"plus {tolerance}s tolerance"
        )

    remaining = duration - current_total
    extra_per_scene = remaining / scene_count
    max_extra = float(config["max_extra_seconds_per_scene"])
    if extra_per_scene > max_extra:
        raise PipelineError(
            f"Narration needs {extra_per_scene:.1f}s of extra hold per scene, "
            f"above the {max_extra}s safety limit"
        )
    for scene in content["scenes"]:
        scene["duration"] = round(scene["duration"] + extra_per_scene, 3)

    content["audio_total_seconds"] = round(total_audio, 3)
    content["video_duration_seconds"] = round(sum(s["duration"] for s in content["scenes"]), 3)


def _esc(value: str) -> str:
    return escape(value, {'"': "&quot;"})


def _stickman(arm_class: str = "arm-wave", extra: str = "") -> str:
    return f"""
    <g transform="translate(120 210) scale(1.25)">
      <g class="walker {extra}">
        <circle class="outline" cx="150" cy="95" r="46" data-sketch></circle>
        <path class="outline" d="M150 141 L150 295" data-sketch></path>
        <path class="outline {arm_class}" d="M150 170 L96 232" data-sketch></path>
        <path class="outline {arm_class}" d="M150 170 L204 232" data-sketch></path>
        <path class="outline" d="M150 295 L105 410 L74 470" data-sketch></path>
        <path class="outline" d="M150 295 L195 410 L226 470" data-sketch></path>
      </g>
    </g>
    """


def _visual_html(kind: str, label: str) -> str:
    sketch_attrs = 'data-sketch="1.4" data-sketch-boil="3" data-enter="draw 1.1 0.2"'
    safe_label = _esc(label)

    if kind == "hook":
        return f"""
        <svg viewBox="0 0 1000 900" {sketch_attrs}>
          <path class="warm grow-line" d="M130 780 C 360 760, 660 790, 880 770"></path>
          {_stickman("arm-point")}
          <text x="690" y="360" class="big-mark" text-anchor="middle">?</text>
          <text x="690" y="510" font-size="54" font-weight="700" text-anchor="middle">{safe_label}</text>
        </svg>
        """

    if kind == "walk":
        return f"""
        <svg viewBox="0 0 1000 900" {sketch_attrs}>
          <path class="outline" d="M90 740 C 330 724, 680 746, 930 732"></path>
          <path class="warm" d="M770 250 C 860 300, 890 430, 820 540 C 750 430, 680 300, 770 250"></path>
          <circle class="fill-blue pulser" cx="770" cy="390" r="92"></circle>
          <circle class="outline pulser" cx="770" cy="390" r="92"></circle>
          {_stickman("arm-wave")}
        </svg>
        """

    if kind == "cause":
        return f"""
        <svg viewBox="0 0 1000 900" {sketch_attrs}>
          <path class="outline" d="M80 730 C 340 720, 670 738, 930 726"></path>
          <g class="roller">
            <circle class="fill-orange" cx="180" cy="610" r="82"></circle>
            <circle class="warm" cx="180" cy="610" r="82"></circle>
          </g>
          <path class="accent grow-line" d="M285 600 C 460 560, 610 560, 760 600"></path>
          <path class="accent" d="M730 545 L780 600 L720 635"></path>
          {_stickman("arm-point")}
        </svg>
        """

    if kind == "compare":
        return f"""
        <svg viewBox="0 0 1000 900" {sketch_attrs}>
          <g class="drifter">
            <rect class="fill-blue" x="110" y="280" width="320" height="360" rx="26"></rect>
            <rect class="outline" x="110" y="280" width="320" height="360" rx="26"></rect>
            <text x="270" y="500" font-size="150" font-weight="700" text-anchor="middle">A</text>
          </g>
          <g class="drifter" style="animation-delay: -2s">
            <rect class="fill-orange" x="570" y="360" width="320" height="360" rx="26"></rect>
            <rect class="warm" x="570" y="360" width="320" height="360" rx="26"></rect>
            <text x="730" y="580" font-size="150" font-weight="700" text-anchor="middle">B</text>
          </g>
          {_stickman("arm-point")}
          <text x="500" y="180" font-size="54" font-weight="700" text-anchor="middle">{safe_label}</text>
        </svg>
        """

    if kind == "diagram":
        return f"""
        <svg viewBox="0 0 1000 900" {sketch_attrs}>
          <g class="pulser"><circle class="fill-blue" cx="180" cy="270" r="86"></circle><circle class="outline" cx="180" cy="270" r="86"></circle></g>
          <g class="pulser" style="animation-delay: -0.7s"><circle class="fill-orange" cx="820" cy="270" r="86"></circle><circle class="warm" cx="820" cy="270" r="86"></circle></g>
          <g class="pulser" style="animation-delay: -1.4s"><circle class="fill-blue" cx="500" cy="700" r="96"></circle><circle class="good" cx="500" cy="700" r="96"></circle></g>
          <path class="outline grow-line" d="M260 310 C 360 390, 410 500, 460 620"></path>
          <path class="warm grow-line" d="M740 310 C 640 390, 590 500, 540 620"></path>
          {_stickman("arm-point")}
        </svg>
        """

    return f"""
        <svg viewBox="0 0 1000 900" {sketch_attrs}>
          <path class="good check-pop" d="M300 470 L430 610 L720 280"></path>
          {_stickman("arm-wave", extra="drifter")}
          <text x="690" y="720" font-size="72" font-weight="700" text-anchor="middle">{safe_label}</text>
        </svg>
        """


def render_composition(
    content: dict[str, Any],
    config: dict[str, Any],
    build_dir: Path,
    template_path: Path,
) -> Path:
    cameras = ["push 1.05", "float", "push 1.08", "float", "push 1.05", "float"]
    sections: list[str] = []
    total = len(content["scenes"])

    for index, scene in enumerate(content["scenes"]):
        camera = cameras[index % len(cameras)]
        audio_src = scene["audio_file"].replace("\\", "/")
        sections.append(
            f"""
    <section class="scene" data-duration="{scene['duration']:.3f}" data-camera="{camera}">
      <div>
        <div class="kicker" data-enter="fade-up 0.5">SCIENCE SHORT · {index + 1}/{total}</div>
        <div class="topic">{_esc(content['topic'])}</div>
      </div>
      <div class="stage">{_visual_html(scene['visual_kind'], scene['label'])}</div>
      <p class="label" data-enter="write 0.7 0.8">{_esc(scene['label'])}</p>
      <audio src="{_esc(audio_src)}" data-volume="1"></audio>
    </section>
            """.strip()
        )

    html = template_path.read_text(encoding="utf-8")
    replacements = {
        "{{WIDTH}}": str(config["width"]),
        "{{HEIGHT}}": str(config["height"]),
        "{{FPS}}": str(config["fps"]),
        "{{TITLE}}": _esc(content["title"]),
        "{{SCENES}}": "\n".join(sections),
    }
    for placeholder, value in replacements.items():
        html = html.replace(placeholder, value)

    output = build_dir / "video.html"
    output.write_text(html, encoding="utf-8")
    return output


def parse_frame_rate(value: str) -> float:
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        return float(numerator) / float(denominator)
    return float(value)


def validate_video(video_path: Path, config: dict[str, Any], build_dir: Path) -> dict[str, Any]:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ],
        text=True,
        capture_output=True,
    )
    if probe.returncode != 0:
        raise PipelineError(f"ffprobe failed: {probe.stderr.strip()}")

    data = json.loads(probe.stdout)
    video_streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    audio_streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    video_stream = video_streams[0] if video_streams else {}
    duration = float(data.get("format", {}).get("duration") or video_stream.get("duration") or 0)
    size_mb = video_path.stat().st_size / (1024 * 1024)
    target = float(config["default_duration_seconds"])
    tolerance = float(config["duration_tolerance_seconds"])
    fps = parse_frame_rate(str(video_stream.get("r_frame_rate", "0/1")))

    failures: list[str] = []
    if not video_stream:
        failures.append("no video stream")
    else:
        if int(video_stream.get("width", 0)) != int(config["width"]):
            failures.append(f"width {video_stream.get('width')} != {config['width']}")
        if int(video_stream.get("height", 0)) != int(config["height"]):
            failures.append(f"height {video_stream.get('height')} != {config['height']}")
        if video_stream.get("codec_name") != "h264":
            failures.append(f"video codec {video_stream.get('codec_name')} != h264")
        if abs(fps - float(config["fps"])) > 0.2:
            failures.append(f"fps {fps:.2f} != {config['fps']}")
    if not audio_streams:
        failures.append("no audio stream")
    elif audio_streams[0].get("codec_name") != "aac":
        failures.append(f"audio codec {audio_streams[0].get('codec_name')} != aac")
    if abs(duration - target) > tolerance:
        failures.append(f"duration {duration:.2f}s outside {target}s ± {tolerance}s")
    if size_mb < 0.05:
        failures.append(f"file is only {size_mb:.3f} MB")
    if size_mb > 200:
        failures.append(f"file is {size_mb:.1f} MB, above the 200 MB safety limit")

    decode = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(video_path), "-f", "null", "-"],
        text=True,
        capture_output=True,
    )
    if decode.returncode != 0 or decode.stderr.strip():
        failures.append(f"full decode failed: {decode.stderr.strip()[:500]}")

    report = {
        "ok": not failures,
        "duration_seconds": round(duration, 3),
        "width": video_stream.get("width"),
        "height": video_stream.get("height"),
        "fps": round(fps, 3),
        "video_codec": video_stream.get("codec_name"),
        "audio_codec": audio_streams[0].get("codec_name") if audio_streams else None,
        "size_mb": round(size_mb, 3),
        "failures": failures,
    }
    write_json(build_dir / "validation.json", report)
    if failures:
        raise PipelineError("Video validation failed: " + "; ".join(failures))
    return report


def run_pipeline(args: argparse.Namespace) -> None:
    build_dir = Path(args.build_dir).resolve()
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)

    config = load_config(Path(args.config), args.duration)
    if args.privacy:
        config["privacy"] = args.privacy
    duration = int(config["default_duration_seconds"])
    template_path = Path(__file__).resolve().parent.parent / "templates" / "whiteboard.html"

    print(f"Generating a {duration}s science Short with {config['groq_model']}", flush=True)
    content = generate_content(config, duration)
    write_json(build_dir / "content.json", content)

    print("Synthesizing narration with Google Cloud TTS", flush=True)
    synthesize_audio(content, config, build_dir, duration)
    write_json(build_dir / "timed_content.json", content)

    print("Building givemotion composition", flush=True)
    composition = render_composition(content, config, build_dir, template_path)

    print("Checking composition", flush=True)
    check = run_command(["npx", "givemotion", "check", str(composition)], check=False)
    (build_dir / "givemotion_check.txt").write_text(
        (check.stdout or "") + "\n" + (check.stderr or ""), encoding="utf-8"
    )
    if check.returncode != 0:
        raise PipelineError("givemotion check failed; see build/givemotion_check.txt")

    print("Rendering with givemotion", flush=True)
    video_path = build_dir / "video.mp4"
    run_command(
        [
            "npx",
            "givemotion",
            "render",
            str(composition),
            "-o",
            str(video_path),
            "--quality",
            "standard",
            "--no-cache",
        ]
    )

    print("Verifying video before any upload", flush=True)
    report = validate_video(video_path, config, build_dir)

    snapshot = run_command(["npx", "givemotion", "snapshot", str(composition)], check=False)
    if snapshot.returncode == 0:
        print("Snapshot written to snapshots/sheet.png", flush=True)
    else:
        print("Snapshot generation was skipped after a non-fatal error", flush=True)

    if args.upload:
        from youtube_upload import upload_video

        print(f"Uploading as {config['privacy']}", flush=True)
        result = upload_video(
            video_path,
            {
                "title": content["title"],
                "description": content["description"],
                "tags": content["tags"],
                "categoryId": str(config["category_id"]),
            },
            str(config["privacy"]),
        )
        write_json(build_dir / "upload.json", result)
        print(f"Uploaded video ID: {result.get('id')}", flush=True)
    else:
        print("Dry run complete; no upload attempted", flush=True)

    print(
        f"Done: {video_path} ({report['duration_seconds']}s, "
        f"{report['width']}x{report['height']}, {report['size_mb']} MB)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Generate, render, verify and optionally upload")
    run_parser.add_argument("--config", default="config.json")
    run_parser.add_argument("--duration", type=int, default=None)
    run_parser.add_argument("--build-dir", default="build")
    run_parser.add_argument("--privacy", choices=["private", "unlisted", "public"], default=None)
    run_parser.add_argument("--upload", action="store_true", help="Actually upload to YouTube")
    run_parser.set_defaults(func=run_pipeline)

    args = parser.parse_args()
    try:
        args.func(args)
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
