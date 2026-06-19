from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import httpx

from video_text_extractor.config import ProcessingConfig
from video_text_extractor.llm import LLMJSONResponse
from video_text_extractor.llm_gemini import GeminiClient, GeminiResponse
from video_text_extractor.rlm import (
    _gemini_finalizer,
    _map_normalize,
    run_recursive_postprocessing,
)
from video_text_extractor.utils import VideoTextExtractorError


class _FakeGemini:
    def __init__(self, response: str) -> None:
        self.response = response

    def generate_content(self, prompt: str, max_output_tokens: int) -> GeminiResponse:
        return GeminiResponse(self.response, True)


class _CapturingGemini(_FakeGemini):
    def __init__(self, response: str) -> None:
        super().__init__(response)
        self.prompts: list[str] = []

    def generate_content(self, prompt: str, max_output_tokens: int) -> GeminiResponse:
        self.prompts.append(prompt)
        return super().generate_content(prompt, max_output_tokens)


class _FakeFarabi:
    def __init__(self, raw_response: str) -> None:
        self.raw_response = raw_response

    def complete_json(self, **_kwargs: object) -> LLMJSONResponse:
        return LLMJSONResponse(None, self.raw_response, self.raw_response)


class _QuotaGemini:
    def generate_content(self, prompt: str, max_output_tokens: int) -> GeminiResponse:
        raise VideoTextExtractorError("Gemini request failed: 429 Too Many Requests: quota")


class GeminiTests(unittest.TestCase):
    def test_disabled_does_not_require_key(self) -> None:
        ProcessingConfig(
            normalize_text=True,
            farabi_base_url="https://example.test",
            farabi_api_key="farabi",
            repair_backend="none",
        ).validate()

    def test_enabled_requires_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "Gemini API key is required"):
            ProcessingConfig(
                normalize_text=True,
                farabi_base_url="https://example.test",
                farabi_api_key="farabi",
                repair_backend="gemini",
                postprocess_mode="farabi-gemini",
            ).validate()

    def test_valid_json_repair(self) -> None:
        deterministic = {"status": "partial_llm_text", "warnings": []}
        with tempfile.TemporaryDirectory() as temporary:
            result = _gemini_finalizer(
                _FakeGemini('{"short_summary":"fixed"}'),
                expected_type="summary",
                stage="final_summary",
                chunk_number=0,
                video_id="v",
                evidence={},
                farabi_raw="Reasoning only",
                deterministic=deterministic,
                raw_dir=Path(temporary),
                max_output_tokens=2000,
            )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["llm_output_mode"], "gemini_finalizer")
        self.assertEqual(result["short_summary"], "fixed")

    def test_invalid_text_keeps_deterministic(self) -> None:
        deterministic = {"status": "partial_llm_text", "warnings": []}
        with tempfile.TemporaryDirectory() as temporary:
            result = _gemini_finalizer(
                _FakeGemini("not json"),
                expected_type="summary",
                stage="final_summary",
                chunk_number=0,
                video_id="v",
                evidence={},
                farabi_raw="Reasoning only",
                deterministic=deterministic,
                raw_dir=Path(temporary),
                max_output_tokens=2000,
            )
        self.assertIs(result, deterministic)
        self.assertIn("did not return valid JSON", result["warnings"][-1])

    def test_qwen_outputs_are_always_passed_as_drafts(self) -> None:
        chunk = {
            "video_id": "v",
            "chunk_id": 0,
            "start": 0.0,
            "end": 2.0,
            "timeline": [
                {"type": "audio", "start": 0.0, "end": 2.0, "text": "raw"}
            ],
        }
        gemini_json = (
            '{"chunk_id":0,"start":0,"end":2,"normalized_timeline":'
            '[{"type":"audio","start":0,"end":2,"raw_text":"raw",'
            '"normalized_text":"fixed"}],"warnings":[]}'
        )
        drafts = (
            '{"normalized_timeline":[]}',
            "Thinking Process: useful rough reasoning",
            "Useful corrected plain-text draft",
        )
        for draft in drafts:
            with self.subTest(draft=draft), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                gemini = _CapturingGemini(gemini_json)
                result = _map_normalize(
                    _FakeFarabi(draft),
                    [chunk],
                    root / "chunks",
                    "qwen",
                    1000,
                    4500,
                    root / "raw",
                    gemini,
                    2000,
                )[0]
                self.assertEqual(result["llm_output_mode"], "gemini_finalizer")
                prompt_payload = json.loads(gemini.prompts[0].split("\n\n")[-1])
                self.assertEqual(prompt_payload["qwen_draft"], draft)

    def test_quota_uses_deterministic_fallback(self) -> None:
        deterministic = {
            "status": "partial_llm_text",
            "llm_output_mode": "deterministic_fallback",
            "normalized_all_text": "safe raw text",
            "warnings": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            result = _gemini_finalizer(
                _QuotaGemini(),  # type: ignore[arg-type]
                expected_type="normalize",
                stage="normalize",
                chunk_number=0,
                video_id="v",
                evidence={"timeline": []},
                farabi_raw="Thinking Process: draft",
                deterministic=deterministic,
                raw_dir=Path(temporary),
                max_output_tokens=2000,
            )
        self.assertIs(result, deterministic)
        self.assertIn("quota exceeded", result["warnings"][-1].lower())

    def test_deterministic_mode_makes_no_llm_clients(self) -> None:
        merged = {
            "video_id": "v",
            "source_video": "video.mp4",
            "duration": 1.0,
            "audio_text": "Мошенники создали сайт.",
            "frame_text": "",
            "timeline": [
                {"type": "audio", "start": 0.0, "end": 1.0, "text": "Мошенники создали сайт."}
            ],
            "all_text": "Мошенники создали сайт.",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            merged_path = root / "merged" / "v.json"
            merged_path.parent.mkdir()
            with patch("video_text_extractor.rlm.FarabiChatClient") as farabi, patch(
                "video_text_extractor.rlm.GeminiClient"
            ) as gemini:
                run_recursive_postprocessing(
                    merged,  # type: ignore[arg-type]
                    merged_path,
                    root,
                    ProcessingConfig(
                        output_dir=root,
                        normalize_text=True,
                        summarize=True,
                        postprocess_mode="deterministic",
                    ),
                )
            farabi.assert_not_called()
            gemini.assert_not_called()

    def test_api_key_is_redacted(self) -> None:
        key = "gemini-secret"
        response = httpx.Response(
            500,
            text=f"server echoed {key}",
            request=httpx.Request("POST", "https://example.test"),
        )
        with patch("video_text_extractor.llm_gemini.httpx.post", return_value=response):
            with self.assertRaises(VideoTextExtractorError) as raised:
                GeminiClient(key).generate_content("test", 100)
        self.assertNotIn(key, str(raised.exception))
        self.assertIn("[REDACTED]", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
