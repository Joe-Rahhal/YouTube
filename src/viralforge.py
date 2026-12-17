#!/usr/bin/env python3
"""ViralForge: generate, render, verify and optionally upload a science Short."""

from __future__ import annotations

import argparse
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


def optional_text(value: Any, field: str, max_length: int, fallback: str) -> str:
    if value is None or value == "":
        return fallback
    return clean_text(value, field, max_length)


def normalize_visual_steps(value: Any, label: str, focus: str) -> list[str]:
    fallback = [label[:24], focus[:24], "result"]
    if value is None or value == "":
        return fallback
    if isinstance(value, str):
        raw = [part for part in re.split(r"[|;]", value) if part.strip()]
    elif isinstance(value, list):
        raw = value
    else:
        raise ValueError("visual_steps must be a list or a short list separated by |")
    steps = [clean_text(step, f"visual step {index}", 24) for index, step in enumerate(raw[:3], start=1)]
    while len(steps) < 3:
        steps.append(fallback[len(steps)])
    return steps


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
        tts_text = clean_text(
            item.get("tts_text", narration), f"scene {index} tts_text", 400
        )
        label = clean_text(item.get("label"), f"scene {index} label", 40)
        kind = item.get("visual_kind", "diagram")
        if kind not in VISUAL_KINDS:
            raise ValueError(f"scene {index} visual_kind must be one of {sorted(VISUAL_KINDS)}")
        focus = optional_text(item.get("visual_focus"), f"scene {index} visual_focus", 30, label[:30])
        left = optional_text(item.get("visual_left"), f"scene {index} visual_left", 24, "before")
        right = optional_text(item.get("visual_right"), f"scene {index} visual_right", 24, "after")
        steps = normalize_visual_steps(item.get("visual_steps"), label, focus)
        scenes.append(
            {
                "number": index,
                "narration": narration,
                "tts_text": tts_text,
                "label": label,
                "visual_kind": kind,
                "visual_focus": focus,
                "visual_steps": steps,
                "visual_left": left,
                "visual_right": right,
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
        "In tts_text, respell hard science words exactly how an English speaker would say them, for example 'DNA' as 'D N A', 'pH' as 'P H', 'H2O' as 'H two O', and 'CO2' as 'C O two'. "
        "Do not use SSML, IPA, brackets, or pronunciations in parentheses. "
        "Every scene must include concrete visual instructions that can be drawn as moving diagrams. "
        "Do not mention subtitles, captions, or on-screen text instructions."
    )
    schema = {
        "topic": "short science topic, maximum 120 characters",
        "scenes": [
            {
                "narration": "one or two spoken sentences, maximum 400 characters",
                "tts_text": "same sentence as narration, respelled only where English TTS would mispronounce a word; use plain English spelling, no SSML, no phonetic brackets, maximum 400 characters",
                "label": "short on-screen phrase, maximum 40 characters",
                "visual_kind": "one of hook, walk, cause, compare, diagram, payoff",
                "visual_focus": "one key word or short phrase from the narration to highlight, maximum 30 characters",
                "visual_steps": [
                    "for walk or diagram: exactly 3 short stage labels, maximum 24 characters each"
                ],
                "visual_left": "for compare: short label for the left side, maximum 24 characters",
                "visual_right": "for compare: short label for the right side, maximum 24 characters",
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
        "For walk and diagram scenes, visual_steps must be three short nouns or phrases that "
        "name what is drawn at each station. For compare scenes, visual_left and visual_right "
        "must name the two things being compared. For every scene, visual_focus must be the "
        "single word or phrase that carries the meaning. "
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
    voice = str(config.get("tts_voice", "")).strip()
    if not voice:
        raise PipelineError("tts_voice is missing")

    try:
        import edge_tts
    except ImportError as exc:
        raise PipelineError("edge-tts is not installed; check requirements.txt") from exc

    audio_dir = build_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    total_audio = 0.0
    for index, scene in enumerate(content["scenes"], start=1):
        audio_path = audio_dir / f"scene_{index:02d}.mp3"
        for attempt in range(3):
            try:
                communicate = edge_tts.Communicate(scene["tts_text"], voice)
                communicate.save_sync(str(audio_path))
                break
            except Exception as exc:  # noqa: BLE001 - retried below
                if attempt == 2:
                    raise PipelineError(f"Edge TTS failed for scene {index}: {exc}") from exc
                delay = min(2**attempt, 8)
                print(f"Edge TTS failed for scene {index}; retrying in {delay}s", flush=True)
                time.sleep(delay)

        if not audio_path.exists() or audio_path.stat().st_size == 0:
            raise PipelineError(f"Edge TTS produced no audio for scene {index}")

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


def _svg_text(element_id: str, text: str, x: int, y: int, size: int, css_class: str, extra: str = "") -> str:
    return (
        f'<text id="{element_id}" x="{x}" y="{y}" font-size="{size}" '
        f'text-anchor="middle" class="{css_class}" {extra}>{_esc(text)}</text>'
    )


def _particles(prefix: str) -> str:
    points = [
        (160, 300, 16, "var(--blue)"),
        (310, 520, 11, "var(--orange)"),
        (760, 280, 14, "var(--blue)"),
        (880, 620, 10, "var(--green)"),
        (220, 830, 13, "var(--orange)"),
        (590, 980, 12, "var(--blue)"),
        (830, 1080, 9, "var(--green)"),
        (470, 180, 8, "var(--orange)"),
    ]
    return "".join(
        f'<circle id="{prefix}-p{index}" class="particle" cx="{x}" cy="{y}" '
        f'r="{radius}" fill="{color}"></circle>'
        for index, (x, y, radius, color) in enumerate(points)
    )


def _person(prefix: str, x: int, y: int) -> str:
    return f"""
      <g transform="translate({x} {y})">
        <g id="{prefix}-person">
          <circle class="ink person-head" cx="0" cy="-120" r="38"></circle>
          <path class="ink person-line" d="M0 -82 L0 42"></path>
          <g transform="translate(0 -55)">
            <g id="{prefix}-arm">
              <path class="ink person-line" d="M0 0 L86 42"></path>
              <circle class="ink person-head" cx="86" cy="42" r="8"></circle>
            </g>
          </g>
          <g transform="translate(0 42)">
            <path class="ink person-line leg-a" d="M0 0 L-60 108"></path>
            <path class="ink person-line leg-b" d="M0 0 L64 108"></path>
          </g>
        </g>
      </g>
    """


def _hook_visual(prefix: str, scene: dict[str, Any]) -> str:
    focus = scene["visual_focus"]
    return f"""
      <svg class="board" viewBox="0 0 1000 1400" data-sketch="1.45" aria-hidden="true">
        {_particles(prefix)}
        <path id="{prefix}-ground" class="ink ground" d="M70 1220 C 300 1190, 700 1238, 930 1205"></path>
        <g transform="translate(500 610)">
          <g id="{prefix}-question-mark">
            {_svg_text(f"{prefix}-q", "?", 0, 0, 330, "question")}
          </g>
        </g>
        <g class="rays">
          <path id="{prefix}-ray0" class="warm" d="M330 360 L210 260"></path>
          <path id="{prefix}-ray1" class="warm" d="M500 300 L500 170"></path>
          <path id="{prefix}-ray2" class="warm" d="M670 360 L790 260"></path>
        </g>
        <g transform="translate(500 950)">
          <rect class="fill-blue callout-fill" x="-360" y="-96" width="720" height="192" rx="52" data-sketch-fill="cross"></rect>
          <rect id="{prefix}-focus-box" class="ink callout" x="-360" y="-96" width="720" height="192" rx="52"></rect>
          {_svg_text(f"{prefix}-focus", focus, 0, 38, 88, "focus")}
        </g>
        {_person(prefix, 250, 1130)}
      </svg>
    """


def _walk_visual(prefix: str, scene: dict[str, Any]) -> str:
    steps = scene["visual_steps"]
    stops = [(180, 1080), (500, 750), (820, 420)]
    markup = f"""
      <svg class="board" viewBox="0 0 1000 1400" data-sketch="1.45" aria-hidden="true">
        {_particles(prefix)}
        <path id="{prefix}-route" class="accent route" d="M180 1080 C 250 940, 380 920, 500 750 C 620 590, 720 560, 820 420"></path>
    """
    for index, (x, y) in enumerate(stops):
        label_x = min(max(x, 190), 810)
        label_y = y + (150 if index < 2 else -125)
        markup += f"""
        <g transform="translate({x} {y})">
          <circle class="fill-blue" cx="0" cy="0" r="86" data-sketch-fill="cross"></circle>
          <circle id="{prefix}-stop{index}" class="ink stop" cx="0" cy="0" r="86"></circle>
          {_svg_text(f"{prefix}-stepnum{index}", str(index + 1), 0, 24, 58, "step-num")}
        </g>
        {_svg_text(f"{prefix}-step{index}", steps[index], label_x, label_y, 58, "small")}
        """
    markup += f"""
        <g id="{prefix}-dot">
          <circle class="fill-orange" cx="0" cy="0" r="44" data-sketch-fill="solid"></circle>
          <circle class="warm" cx="0" cy="0" r="44"></circle>
        </g>
        <path id="{prefix}-arrival" class="good arrival" d="M770 360 L820 420 L890 340"></path>
      </svg>
    """
    return markup


def _cause_visual(prefix: str, scene: dict[str, Any]) -> str:
    positions = [(150, 1040), (350, 900), (550, 760), (750, 620)]
    markup = f"""
      <svg class="board" viewBox="0 0 1000 1400" data-sketch="1.45" aria-hidden="true">
        {_particles(prefix)}
        <path id="{prefix}-floor" class="ink ground" d="M70 1180 C 330 1160, 680 1190, 940 1165"></path>
        <path id="{prefix}-chain" class="accent chain" d="M150 980 C 260 900, 290 860, 350 840 C 470 780, 480 730, 550 700 C 650 650, 680 600, 750 560"></path>
        {_svg_text(f"{prefix}-cause-label", "CAUSE", 150, 1250, 56, "tag")}
        {_svg_text(f"{prefix}-effect-label", "EFFECT", 800, 500, 56, "tag")}
    """
    for index, (x, y) in enumerate(positions):
        color = "fill-orange" if index == 0 else "fill-blue"
        markup += f"""
        <g transform="translate({x} {y})">
          <g id="{prefix}-dom{index}" class="domino">
            <circle class="{color}" cx="0" cy="-55" r="54" data-sketch-fill="cross"></circle>
            <circle id="{prefix}-dom{index}-outline" class="ink" cx="0" cy="-55" r="54"></circle>
            <path class="ink" d="M0 -1 L0 95"></path>
          </g>
        </g>
        """
    markup += f"""
        <path id="{prefix}-push" class="warm push" d="M220 970 L300 930 M285 920 L305 932 L292 948"></path>
        <path id="{prefix}-wave" class="good wave" d="M790 570 C 860 520, 910 450, 940 360"></path>
        {_svg_text(f"{prefix}-focus", scene["visual_focus"], 500, 1330, 68, "focus")}
      </svg>
    """
    return markup


def _compare_visual(prefix: str, scene: dict[str, Any]) -> str:
    left = scene["visual_left"]
    right = scene["visual_right"]
    left_dots = "".join(
        f'<circle class="ink-dot" cx="{170 + (index % 2) * 140}" cy="{540 + (index // 2) * 150}" r="22"></circle>'
        for index in range(6)
    )
    right_dots = "".join(
        f'<circle class="ink-dot" cx="{580 + (index % 4) * 70}" cy="{560 + (index // 4) * 80}" r="14"></circle>'
        for index in range(16)
    )
    return f"""
      <svg class="board" viewBox="0 0 1000 1400" data-sketch="1.45" aria-hidden="true">
        {_particles(prefix)}
        <path id="{prefix}-divider" class="ink divider" d="M500 300 L500 1190"></path>
        <g id="{prefix}-left-card">
          <rect class="fill-blue card-fill" x="80" y="400" width="360" height="600" rx="36" data-sketch-fill="cross"></rect>
          <rect id="{prefix}-left-outline" class="ink card" x="80" y="400" width="360" height="600" rx="36"></rect>
          <g id="{prefix}-left-icon">{left_dots}</g>
          {_svg_text(f"{prefix}-left-label", left, 260, 1080, 58, "small")}
        </g>
        <g id="{prefix}-right-card">
          <rect class="fill-orange card-fill" x="560" y="480" width="360" height="600" rx="36" data-sketch-fill="cross"></rect>
          <rect id="{prefix}-right-outline" class="warm card" x="560" y="480" width="360" height="600" rx="36"></rect>
          <g id="{prefix}-right-icon">{right_dots}</g>
          {_svg_text(f"{prefix}-right-label", right, 740, 1160, 58, "small")}
        </g>
        <g transform="translate(500 350)">
          <g id="{prefix}-pointer">
            <path class="warm pointer" d="M-80 0 L80 0 M50 -28 L82 0 L50 28"></path>
          </g>
        </g>
        {_svg_text(f"{prefix}-focus", scene["visual_focus"], 500, 200, 68, "focus")}
      </svg>
    """


def _diagram_visual(prefix: str, scene: dict[str, Any]) -> str:
    steps = scene["visual_steps"]
    nodes = [(220, 420), (780, 420), (500, 1130)]
    links = [
        "M500 700 C 430 620, 320 520, 220 420",
        "M500 700 C 570 620, 680 520, 780 420",
        "M500 700 L500 1130",
    ]
    markup = f"""
      <svg class="board" viewBox="0 0 1000 1400" data-sketch="1.45" aria-hidden="true">
        {_particles(prefix)}
    """
    for index, link in enumerate(links):
        markup += f'<path id="{prefix}-link{index}" class="accent link" d="{link}"></path>'
        arrow_x, arrow_y, arrow_rot = [(270, 500, -58), (730, 500, 58), (500, 1030, 0)][index]
        markup += f"""
        <g transform="translate({arrow_x} {arrow_y}) rotate({arrow_rot})">
          <path id="{prefix}-arrow{index}" class="warm arrow-head" d="M-26 -20 L0 0 L-26 20"></path>
        </g>
        """
    markup += f"""
        <circle class="fill-blue center-fill" cx="500" cy="700" r="122" data-sketch-fill="cross"></circle>
        <circle id="{prefix}-center" class="ink center" cx="500" cy="700" r="122"></circle>
        {_svg_text(f"{prefix}-center-label", "WHY", 500, 730, 68, "focus")}
    """
    for index, (x, y) in enumerate(nodes):
        fill_class = "fill-orange" if index == 1 else "fill-blue"
        markup += f"""
        <g transform="translate({x} {y})">
          <circle class="{fill_class}" cx="0" cy="0" r="92" data-sketch-fill="cross"></circle>
          <circle id="{prefix}-node{index}" class="ink node" cx="0" cy="0" r="92"></circle>
        </g>
        {_svg_text(f"{prefix}-step{index}", steps[index], x, y - 135 if index < 2 else y + 150, 58, "small")}
        """
    markup += f"""
        <g id="{prefix}-spark0"><circle class="warm" cx="0" cy="0" r="24"></circle></g>
        <g id="{prefix}-spark1"><circle class="accent" cx="0" cy="0" r="24"></circle></g>
        <g id="{prefix}-spark2"><circle class="green-line" cx="0" cy="0" r="24"></circle></g>
      </svg>
    """
    return markup


def _payoff_visual(prefix: str, scene: dict[str, Any]) -> str:
    rays = "".join(
        f'<path id="{prefix}-burst{index}" class="burst" d="M{500 + dx} {700 + dy} L{500 + dx * 2} {700 + dy * 2}"></path>'
        for index, (dx, dy) in enumerate(
            [(-260, -180), (-190, 210), (0, -300), (190, 210), (260, -180), (-320, 30), (320, 30)]
        )
    )
    return f"""
      <svg class="board" viewBox="0 0 1000 1400" data-sketch="1.45" aria-hidden="true">
        {_particles(prefix)}
        <circle class="fill-blue result-fill" cx="500" cy="660" r="240" data-sketch-fill="cross"></circle>
        <circle id="{prefix}-result" class="ink result" cx="500" cy="660" r="240"></circle>
        <g class="burst-lines">{rays}</g>
        <path id="{prefix}-check" class="good check" d="M370 670 L470 780 L650 540"></path>
        <g transform="translate(500 1090)">
          <rect class="fill-orange answer-fill" x="-400" y="-100" width="800" height="200" rx="56" data-sketch-fill="cross"></rect>
          <rect id="{prefix}-answer-box" class="warm answer" x="-400" y="-100" width="800" height="200" rx="56"></rect>
          {_svg_text(f"{prefix}-focus", scene["visual_focus"], 0, 34, 80, "focus")}
        </g>
        {_person(prefix, 190, 1300)}
      </svg>
    """


def _particle_script(prefix: str) -> str:
    moves = [
        (70, -50, 3.2),
        (-60, 60, 3.8),
        (80, 70, 3.4),
        (-70, -55, 4.1),
        (55, -70, 3.6),
        (-50, 50, 4.0),
        (65, 45, 3.1),
        (-75, -40, 3.7),
    ]
    return "\n    ".join(
        f"gm.to('#{prefix}-p{index}', {{ x: {x}, y: {y}, duration: {duration}, "
        f"ease: 'sine.inOut', repeat: -1, yoyo: true, delay: T + {0.1 + index * 0.07:.2f} }});"
        for index, (x, y, duration) in enumerate(moves)
    )


def _visual_html(kind: str, scene: dict[str, Any], prefix: str) -> str:
    if kind == "hook":
        return _hook_visual(prefix, scene)
    if kind == "walk":
        return _walk_visual(prefix, scene)
    if kind == "cause":
        return _cause_visual(prefix, scene)
    if kind == "compare":
        return _compare_visual(prefix, scene)
    if kind == "diagram":
        return _diagram_visual(prefix, scene)
    return _payoff_visual(prefix, scene)


def _scene_script(index: int, scene: dict[str, Any]) -> str:
    prefix = f"s{index}"
    duration = float(scene["duration"])
    kind = scene["visual_kind"]

    if kind == "hook":
        body = f"""
    draw(tl, '#{prefix}-ground', T + 0.0, 0.7);
    write(tl, '#{prefix}-q', T + 0.15, 0.7);
    popIn(tl, '#{prefix}-question-mark', T + 0.85, 0.55);
    ['#{prefix}-ray0', '#{prefix}-ray1', '#{prefix}-ray2'].forEach((sel, i) => draw(tl, sel, T + 0.9 + i * 0.12, 0.45));
    tl.fromTo('#{prefix}-person', {{ x: -170, opacity: 0 }}, {{ x: 0, opacity: 1, duration: 1.2, ease: 'expo.out' }}, T + 0.6);
    tl.to('#{prefix}-arm', {{ rotate: 30, duration: 0.38, repeat: 3, yoyo: true, ease: 'sine.inOut' }}, T + 1.9);
    draw(tl, '#{prefix}-focus-box', T + 1.35, 0.8);
    write(tl, '#{prefix}-focus', T + 1.55, 0.6);
    tl.to('#{prefix}-question-mark', {{ y: -18, scale: 1.06, duration: d * 0.55, ease: 'sine.inOut' }}, T + 1.2);
"""
    elif kind == "walk":
        body = f"""
    draw(tl, '#{prefix}-route', T + 0.1, 1.25);
    [0, 1, 2].forEach(i => popIn(tl, `#{prefix}-stop${{i}}`, T + 0.5 + i * 0.85, 0.42));
    [0, 1, 2].forEach(i => write(tl, `#{prefix}-step${{i}}`, T + 0.85 + i * 0.85, 0.5));
    [0, 1, 2].forEach(i => write(tl, `#{prefix}-stepnum${{i}}`, T + 0.75 + i * 0.85, 0.35));
    tl.fromTo('#{prefix}-dot', {{ opacity: 0, scale: 0.4 }}, {{ opacity: 1, scale: 1, duration: 0.32, ease: 'back.out(2)' }}, T + 0.6);
    gm.path.travel('#{prefix}-dot', '#{prefix}-route', {{ stops: [[T + 0.7, 0], [T + d * 0.72, 1]], ease: 'in-out-cubic' }});
    draw(tl, '#{prefix}-arrival', T + d * 0.72, 0.5);
"""
    elif kind == "cause":
        body = f"""
    draw(tl, '#{prefix}-floor', T + 0.0, 0.7);
    [0, 1, 2, 3].forEach(i => draw(tl, `#{prefix}-dom${{i}}-outline`, T + 0.3 + i * 0.24, 0.45));
    write(tl, '#{prefix}-cause-label', T + 0.5, 0.4);
    [0, 1, 2, 3].forEach(i => tl.fromTo(`#{prefix}-dom${{i}}`, {{ rotate: 0, x: 0 }}, {{ rotate: 68, x: 58, duration: 0.46, ease: 'back.out(1.5)' }}, T + 1.2 + i * 0.4));
    draw(tl, '#{prefix}-push', T + 0.8, 0.5);
    draw(tl, '#{prefix}-chain', T + 1.1, 1.2);
    draw(tl, '#{prefix}-wave', T + 2.9, 0.7);
    write(tl, '#{prefix}-effect-label', T + 3.0, 0.4);
    write(tl, '#{prefix}-focus', T + 2.4, 0.6);
"""
    elif kind == "compare":
        body = f"""
    draw(tl, '#{prefix}-divider', T + 0.1, 0.6);
    tl.fromTo('#{prefix}-left-card', {{ x: -260, opacity: 0 }}, {{ x: 0, opacity: 1, duration: 0.8, ease: 'expo.out' }}, T + 0.2);
    tl.fromTo('#{prefix}-right-card', {{ x: 260, opacity: 0 }}, {{ x: 0, opacity: 1, duration: 0.8, ease: 'expo.out' }}, T + 0.28);
    draw(tl, '#{prefix}-left-outline', T + 0.75, 0.8);
    draw(tl, '#{prefix}-right-outline', T + 0.85, 0.8);
    popIn(tl, '#{prefix}-left-icon', T + 1.2, 0.5);
    popIn(tl, '#{prefix}-right-icon', T + 1.55, 0.5);
    write(tl, '#{prefix}-left-label', T + 1.25, 0.55);
    write(tl, '#{prefix}-right-label', T + 1.65, 0.55);
    tl.fromTo('#{prefix}-pointer', {{ x: -90, opacity: 0 }}, {{ x: 0, opacity: 1, duration: 0.6, ease: 'expo.out' }}, T + 2.1);
    tl.to('#{prefix}-pointer', {{ x: 90, duration: 1.0, ease: 'in-out-sine' }}, T + 2.8);
    write(tl, '#{prefix}-focus', T + 2.35, 0.6);
"""
    elif kind == "diagram":
        body = f"""
    [0, 1, 2].forEach(i => draw(tl, `#{prefix}-link${{i}}`, T + 0.35 + i * 0.35, 0.8));
    [0, 1, 2].forEach(i => popIn(tl, `#{prefix}-arrow${{i}}`, T + 0.9 + i * 0.35, 0.35));
    popIn(tl, '#{prefix}-center', T + 0.2, 0.6);
    write(tl, '#{prefix}-center-label', T + 0.5, 0.45);
    [0, 1, 2].forEach(i => popIn(tl, `#{prefix}-node${{i}}`, T + 1.0 + i * 0.6, 0.5));
    [0, 1, 2].forEach(i => write(tl, `#{prefix}-step${{i}}`, T + 1.35 + i * 0.6, 0.5));
    gm.path.travel('#{prefix}-spark0', '#{prefix}-link0', {{ stops: [[T + 1.3, 0], [T + d * 0.62, 1]], ease: 'in-out-cubic' }});
    gm.path.travel('#{prefix}-spark1', '#{prefix}-link1', {{ stops: [[T + 1.6, 0], [T + d * 0.66, 1]], ease: 'in-out-cubic' }});
    gm.path.travel('#{prefix}-spark2', '#{prefix}-link2', {{ stops: [[T + 1.9, 0], [T + d * 0.7, 1]], ease: 'in-out-cubic' }});
    tl.to('#{prefix}-center', {{ scale: 1.07, duration: 1.1, repeat: -1, yoyo: true, ease: 'sine.inOut' }}, T + 1.2);
"""
    else:
        body = f"""
    popIn(tl, '#{prefix}-result', T + 0.15, 0.7);
    draw(tl, '#{prefix}-check', T + 0.75, 0.8);
    [0, 1, 2, 3, 4, 5, 6].forEach(i => draw(tl, `#{prefix}-burst${{i}}`, T + 1.1 + i * 0.08, 0.35));
    tl.fromTo('#{prefix}-person', {{ x: -90, opacity: 0 }}, {{ x: 0, opacity: 1, duration: 0.9, ease: 'expo.out' }}, T + 1.0);
    tl.to('#{prefix}-arm', {{ rotate: -35, duration: 0.35, repeat: 3, yoyo: true, ease: 'sine.inOut' }}, T + 2.0);
    draw(tl, '#{prefix}-answer-box', T + 1.7, 0.8);
    write(tl, '#{prefix}-focus', T + 1.9, 0.65);
    tl.to('#{prefix}-result', {{ scale: 1.05, duration: d * 0.4, ease: 'sine.inOut' }}, T + 1.8);
"""

    return f"""
  (() => {{
    const T = 0.0;
    const d = {duration:.3f};
    const tl = gm.timeline('#{prefix}');
    gm.camera('#{prefix}', {{ safe: {{ top: 150, bottom: 330 }} }})
      .shot(T, {{ center: '#{prefix}', zoom: 1, duration: 0.4 }})
      .shot(T + d * 0.12, {{ center: '#{prefix}', zoom: 1.05, offset: [60, 40], duration: 2.4, ease: 'in-out-sine' }})
      .shot(T + d * 0.45, {{ center: '#{prefix}', zoom: 1.08, offset: [-30, -24], duration: 2.4, ease: 'in-out-sine' }})
      .shot(T + d * 0.72, {{ center: '#{prefix}', zoom: 1.06, offset: [22, 30], duration: 2.5, ease: 'in-out-sine' }});
    write(tl, '#{prefix}-caption', T + 0.8, 0.6);
    gm.to('#{prefix}-halo', {{ scale: 1.12, x: 28, y: -22, duration: 2.6, repeat: -1, yoyo: true, ease: 'sine.inOut', delay: T + 0.2 }});
{body}
    {_particle_script(prefix)}
  }})();
"""


def _highlighted_label(label: str, focus: str) -> str:
    position = label.lower().find(focus.lower())
    if position < 0:
        return (
            '<span data-sketch-mark="underline" data-sketch-mark-at="2.6" '
            'data-sketch-mark-duration="0.6">' + _esc(label) + "</span>"
        )
    end = position + len(focus)
    return (
        _esc(label[:position])
        + '<span data-sketch-mark="underline" data-sketch-mark-at="2.6" data-sketch-mark-duration="0.6">'
        + _esc(label[position:end])
        + "</span>"
        + _esc(label[end:])
    )


def render_composition(
    content: dict[str, Any],
    config: dict[str, Any],
    build_dir: Path,
    template_path: Path,
) -> Path:
    transition = 0.4
    sections: list[str] = []
    scripts: list[str] = []
    total = len(content["scenes"])

    for index, scene in enumerate(content["scenes"], start=1):
        prefix = f"s{index}"
        audio_src = scene["audio_file"].replace("\\", "/")
        audio_start = transition if index > 1 else 0.0
        clip_duration = float(scene["duration"]) + audio_start
        sections.append(
            f"""
    <section class="scene" id="{prefix}" data-duration="{clip_duration:.3f}">
      <div class="stage"><div class="hero-halo" id="{prefix}-halo"></div>{_visual_html(scene['visual_kind'], scene, prefix)}</div>
      <p class="caption" id="{prefix}-caption" data-check="safe-ok">{_highlighted_label(scene['label'], scene['visual_focus'])}</p>
      <audio src="{_esc(audio_src)}" data-start="{audio_start:.3f}" data-duration="{float(scene['duration']):.3f}" data-volume="1"></audio>
    </section>
            """.strip()
        )
        scripts.append(_scene_script(index, scene))

    html = template_path.read_text(encoding="utf-8")
    replacements = {
        "{{WIDTH}}": str(config["width"]),
        "{{HEIGHT}}": str(config["height"]),
        "{{FPS}}": str(config["fps"]),
        "{{TITLE}}": _esc(content["title"]),
        "{{SCENES}}": "\n".join(sections),
        "{{SCRIPTS}}": "\n".join(scripts),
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

    print(f"Synthesizing narration with edge-tts voice {config['tts_voice']}", flush=True)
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
            "--motion-blur",
            "auto",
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
