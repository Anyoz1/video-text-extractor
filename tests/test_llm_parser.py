from __future__ import annotations

import unittest

from video_text_extractor.llm_parser import parse_llm_output
from video_text_extractor.deterministic import (
    build_deterministic_summary,
    correct_deterministic_asr,
    is_readable_ocr_text,
)


class LLMParserTests(unittest.TestCase):
    def test_valid_json(self) -> None:
        result = parse_llm_output(
            '{"normalized_all_text":"ok"}', "normalize", {}
        )
        self.assertEqual(result["llm_output_mode"], "json")
        self.assertEqual(result["status"], "ok")

    def test_markdown_json(self) -> None:
        result = parse_llm_output(
            '```json\n{"short_summary":"test"}\n```', "summary", {}
        )
        self.assertEqual(result["short_summary"], "test")
        self.assertEqual(result["llm_output_mode"], "json")

    def test_thinking_then_json(self) -> None:
        result = parse_llm_output(
            'Thinking Process: hidden reasoning\n{"short_summary":"safe"}',
            "summary",
            {},
        )
        self.assertEqual(result["short_summary"], "safe")

    def test_plain_text_summary_extracts_entities(self) -> None:
        result = parse_llm_output(
            "Позвоните +7 777 123 45 67, Kaspi, https://example.kz, @fraud_test, 5000 тенге, промокод SAFE10",
            "summary",
            {},
        )
        self.assertEqual(result["status"], "partial_llm_text")
        self.assertIn("Kaspi", result["entities"]["banks"])
        self.assertIn("SAFE10", result["entities"]["promo_codes"])
        self.assertTrue(result["entities"]["phones"])

    def test_garbage_chunk_normalize_is_tolerated(self) -> None:
        context = {
            "chunk_id": 2,
            "start": 10.0,
            "end": 20.0,
            "timeline": [
                {"type": "audio", "start": 10.0, "end": 20.0, "text": "raw"}
            ],
        }
        result = parse_llm_output("%%% not-json %%%", "chunk_normalize", context)
        self.assertEqual(result["status"], "partial_llm_text")
        self.assertEqual(result["normalized_all_text"], "%%% not-json %%%")
        self.assertEqual(result["normalized_timeline"][0]["normalized_text"], "raw")

    def test_reasoning_is_discarded_from_normalized_text(self) -> None:
        merged = {
            "audio_text": "Мошенники создали поддельный сайт.",
            "frame_text": "",
            "all_text": "Мошенники создали поддельный сайт.",
            "timeline": [],
        }
        result = parse_llm_output(
            "Analyze the Request: long private reasoning without JSON",
            "normalize",
            merged,
        )
        self.assertEqual(result["llm_output_mode"], "deterministic_fallback")
        self.assertNotIn("Analyze the Request", result["normalized_all_text"])

    def test_chunk_reasoning_applies_asr_corrections(self) -> None:
        result = parse_llm_output(
            "Reasoning: no JSON follows",
            "chunk_normalize",
            {
                "chunk_id": 0,
                "start": 0.0,
                "end": 2.0,
                "timeline": [
                    {
                        "type": "audio",
                        "start": 0.0,
                        "end": 2.0,
                        "text": "машинники на последнее время",
                    }
                ],
            },
        )
        self.assertEqual(
            result["normalized_timeline"][0]["normalized_text"],
            "мошенники в последнее время",
        )

    def test_ocr_readability(self) -> None:
        self.assertTrue(
            is_readable_ocr_text(
                "Мошенники создали поддельный домен для кражи персональных данных"
            )
        )
        self.assertFalse(is_readable_ocr_text("| ! ‘ “ % _ \\ | ! 11"))

    def test_deterministic_scam_summary(self) -> None:
        text = (
            "Мошенники создали поддельные сайты для просмотра сериала и платной "
            "подписки. Пользователь вводит номер телефона, реквизиты карты и CVV."
        )
        result = build_deterministic_summary(
            {
                "audio_text": text,
                "all_text": text,
                "timeline": [
                    {"type": "audio", "start": 0.0, "end": 5.0, "text": text}
                ],
            }
        )
        self.assertEqual(
            result["possible_scam_type"],
            "fake streaming subscription / phishing / card data theft",
        )
        self.assertTrue(result["risk_signals"])
        self.assertTrue(result["short_summary"].startswith("Видео предупреждает"))

    def test_common_asr_corrections(self) -> None:
        raw = (
            "машинники, банки рун, на последнее время, поплотной подписки, "
            "Збивая свои персональные данные, платьё, что почему-то не проходит, "
            "фамфсилках, кубыдков, флого пацанной кровь на свальти"
        )
        corrected = correct_deterministic_asr(raw)
        for expected in (
            "мошенники",
            "Банки.ру",
            "в последнее время",
            "платной подписки",
            "Вводя свои персональные данные",
            "платёж почему-то не проходит",
            "ссылках",
            "убытков",
            "«Слово пацана»",
        ):
            self.assertIn(expected, corrected)


if __name__ == "__main__":
    unittest.main()
