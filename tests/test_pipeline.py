from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import viralforge  # noqa: E402
import youtube_upload  # noqa: E402


VALID_CONTENT = {
    "topic": "Why ice floats",
    "title": "Why Ice Floats: The Weird Science",
    "description": "Ice floats because its crystal lattice is less dense than liquid water.",
    "tags": ["science", "physics", "ice", "shorts"],
    "scenes": [
        {
            "narration": "Water does something strange when it freezes.",
            "label": "Water freezes",
            "visual_kind": "hook",
        },
        {
            "narration": "Molecules slow down and lock into a crystal lattice.",
            "label": "Crystal lattice",
            "visual_kind": "diagram",
        },
        {
            "narration": "That lattice holds the molecules farther apart.",
            "label": "More space",
            "visual_kind": "compare",
        },
        {
            "narration": "So ice is less dense and floats on liquid water.",
            "label": "Ice floats",
            "visual_kind": "payoff",
        },
    ],
}


def timed_content() -> dict:
    content = viralforge.normalize_content(VALID_CONTENT, viralforge.load_config(ROOT / "config.json"))
    for index, scene in enumerate(content["scenes"], start=1):
        scene["audio_file"] = f"audio/scene_{index:02d}.mp3"
        scene["audio_seconds"] = 9.0
        scene["duration"] = 12.0
    return content


class ConfigTests(unittest.TestCase):
    def test_environment_overrides(self):
        with patch.dict(
            os.environ,
            {
                "DEFAULT_DURATION_SECONDS": "48",
                "GROQ_MODEL": "test-model",
                "TTS_VOICE": "test-voice",
                "UPLOAD_PRIVACY": "unlisted",
            },
        ):
            config = viralforge.load_config(ROOT / "config.json", duration_override=60)
        self.assertEqual(config["default_duration_seconds"], 60)
        self.assertEqual(config["groq_model"], "test-model")
        self.assertEqual(config["tts_voice"], "test-voice")
        self.assertEqual(config["privacy"], "unlisted")

    def test_duration_override_wins(self):
        config = viralforge.load_config(ROOT / "config.json", duration_override=42)
        self.assertEqual(config["default_duration_seconds"], 42)


class ContentTests(unittest.TestCase):
    def test_valid_content_is_normalized(self):
        content = viralforge.normalize_content(VALID_CONTENT, viralforge.load_config(ROOT / "config.json"))
        self.assertEqual(content["topic"], "Why ice floats")
        self.assertEqual(len(content["scenes"]), 4)
        self.assertEqual(content["scenes"][-1]["visual_kind"], "payoff")
        self.assertEqual(content["scenes"][0]["visual_focus"], "Water freezes")
        self.assertEqual(len(content["scenes"][1]["visual_steps"]), 3)

    def test_tts_text_defaults_to_narration(self):
        content = viralforge.normalize_content(
            VALID_CONTENT, viralforge.load_config(ROOT / "config.json")
        )
        for scene in content["scenes"]:
            self.assertEqual(scene["tts_text"], scene["narration"])

    def test_tts_text_can_respell_pronunciation(self):
        scenes = [dict(scene) for scene in VALID_CONTENT["scenes"]]
        scenes[0]["tts_text"] = "Why does D N A twist like a ladder?"
        content = viralforge.normalize_content(
            dict(VALID_CONTENT, scenes=scenes),
            viralforge.load_config(ROOT / "config.json"),
        )
        self.assertEqual(content["scenes"][0]["tts_text"], "Why does D N A twist like a ladder?")

    def test_explicit_visual_fields_are_kept(self):
        scenes = [dict(scene) for scene in VALID_CONTENT["scenes"]]
        scenes[2].update(
            {
                "visual_left": "gas",
                "visual_right": "solid",
                "visual_focus": "farther apart",
                "visual_steps": "cool|lock|space",
            }
        )
        content = viralforge.normalize_content(
            dict(VALID_CONTENT, scenes=scenes),
            viralforge.load_config(ROOT / "config.json"),
        )
        scene = content["scenes"][2]
        self.assertEqual(scene["visual_left"], "gas")
        self.assertEqual(scene["visual_right"], "solid")
        self.assertEqual(scene["visual_steps"], ["cool", "lock", "space"])
        self.assertEqual(scene["visual_focus"], "farther apart")

    def test_unknown_visual_kind_is_rejected(self):
        scenes = [dict(scene) for scene in VALID_CONTENT["scenes"]]
        scenes[0]["visual_kind"] = "slideshow"
        invalid = dict(VALID_CONTENT, scenes=scenes)
        with self.assertRaisesRegex(ValueError, "visual_kind"):
            viralforge.normalize_content(invalid, viralforge.load_config(ROOT / "config.json"))

    def test_wrong_scene_count_is_rejected(self):
        invalid = dict(VALID_CONTENT, scenes=VALID_CONTENT["scenes"][:2])
        with self.assertRaisesRegex(ValueError, "expected"):
            viralforge.normalize_content(invalid, viralforge.load_config(ROOT / "config.json"))

    def test_overlong_title_is_rejected(self):
        invalid = dict(VALID_CONTENT, title="x" * 101)
        with self.assertRaisesRegex(ValueError, "title"):
            viralforge.normalize_content(invalid, viralforge.load_config(ROOT / "config.json"))


class CompositionTests(unittest.TestCase):
    def test_scene_stays_full_frame(self):
        template = (ROOT / "templates" / "whiteboard.html").read_text(encoding="utf-8")
        self.assertIn("position: absolute;", template)
        self.assertIn("inset: 0;", template)
        self.assertNotIn("  .scene {\n    position: relative;", template)

    def test_composition_has_all_scenes_and_no_placeholders(self):
        with tempfile.TemporaryDirectory() as directory:
            build_dir = Path(directory)
            composition = viralforge.render_composition(
                timed_content(),
                viralforge.load_config(ROOT / "config.json"),
                build_dir,
                ROOT / "templates" / "whiteboard.html",
            )
            html = composition.read_text(encoding="utf-8")
        self.assertIn('data-width="1080"', html)
        self.assertIn('data-height="1920"', html)
        self.assertIn('data-fps="30"', html)
        self.assertIn('data-duration="12.000"', html)
        self.assertIn('data-duration="12.400"', html)
        self.assertIn('data-start="0.400"', html)
        self.assertIn('src="audio/scene_01.mp3"', html)
        self.assertIn("Why Ice Floats: The Weird Science", html)
        self.assertNotIn("SCIENCE SHORT", html)
        self.assertNotIn('class="kicker"', html)
        self.assertIn('id="s2-arrow0"', html)
        self.assertIn("gm.timeline('#s1')", html)
        self.assertIn("gm.camera('#s1'", html)
        self.assertIn('id="s1-halo"', html)
        self.assertIn('data-sketch="1.45"', html)
        self.assertIn("data-sketch-mark=\"underline\"", html)
        self.assertNotIn("{{", html)


class TtsTests(unittest.TestCase):
    def test_edge_tts_needs_no_google_credentials(self):
        calls: list[tuple[str, str]] = []

        class FakeCommunicate:
            def __init__(self, text: str, voice: str):
                calls.append((text, voice))

            def save_sync(self, path: str) -> None:
                Path(path).write_bytes(b"fake mp3")

        fake_module = types.ModuleType("edge_tts")
        fake_module.Communicate = FakeCommunicate
        config = viralforge.load_config(ROOT / "config.json")

        with tempfile.TemporaryDirectory() as directory:
            build_dir = Path(directory)
            content = viralforge.normalize_content(VALID_CONTENT, config)
            with patch.dict(sys.modules, {"edge_tts": fake_module}):
                with patch.dict(os.environ, {}, clear=True):
                    with patch.object(viralforge, "probe_audio_duration", return_value=12.5):
                        viralforge.synthesize_audio(content, config, build_dir, 55)

            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[0][1], "en-US-GuyNeural")
            self.assertTrue((build_dir / "audio" / "scene_01.mp3").exists())
            self.assertAlmostEqual(content["video_duration_seconds"], 55.0)


class UtilityTests(unittest.TestCase):
    def test_frame_rate_parsing(self):
        self.assertAlmostEqual(viralforge.parse_frame_rate("30/1"), 30.0)
        self.assertAlmostEqual(viralforge.parse_frame_rate("30000/1001"), 29.97, places=2)

    def test_resume_offset_parsing(self):
        class Response:
            headers = {"Range": "bytes=0-4095"}

        self.assertEqual(youtube_upload._range_offset(Response()), 4096)

    def test_invalid_privacy_is_rejected_before_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video.mp4"
            video.write_bytes(b"fake")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(youtube_upload.UploadError):
                    youtube_upload.upload_video(video, {"title": "test"}, "secret")


if __name__ == "__main__":
    unittest.main()
