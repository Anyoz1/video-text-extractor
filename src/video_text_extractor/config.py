from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ProcessingConfig:
    output_dir: Path = Path("outputs")
    frame_interval: float = 2.0
    asr_model: str = "small"
    language: str | None = None
    asr_backend: str = "local"
    farabi_base_url: str | None = None
    farabi_api_key: str | None = None
    farabi_model: str = "openai/whisper-large-v3-turbo"
    ocr_languages: tuple[str, ...] = ("ru", "en")
    ocr_backend: str = "easyocr"
    tesseract_psm: int = 6
    ocr_preprocess: str = "none"
    dedupe_frames: bool = False
    frame_diff_threshold: float = 0.03
    group_ocr_text: bool = False
    ocr_text_similarity: float = 0.85
    device: str = "auto"
    keep_frames: bool = False
    skip_asr: bool = False
    skip_ocr: bool = False
    normalize_text: bool = False
    summarize: bool = False
    llm_backend: str = "farabi"
    llm_model: str = "Qwen/Qwen3.6-27B"
    llm_model_fast: str = "Qwen/Qwen3.5-4B"
    llm_max_tokens: int = 1000
    llm_context_limit: int = 8192
    llm_max_input_tokens: int = 4500
    llm_safety_margin: int = 700
    repair_backend: str = "none"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_max_output_tokens: int = 2000
    postprocess_mode: str = "deterministic"

    def validate(self) -> None:
        if self.frame_interval <= 0:
            raise ValueError("Frame interval must be greater than zero.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Device must be one of: auto, cpu, cuda.")
        if self.asr_backend not in {"local", "farabi"}:
            raise ValueError("ASR backend must be one of: local, farabi.")
        if self.ocr_backend not in {"easyocr", "tesseract"}:
            raise ValueError("OCR backend must be one of: easyocr, tesseract.")
        if self.ocr_preprocess not in {"none", "basic", "strong"}:
            raise ValueError("OCR preprocess mode must be one of: none, basic, strong.")
        if not self.ocr_languages:
            raise ValueError("At least one OCR language must be specified.")
        if not 0 <= self.frame_diff_threshold <= 1:
            raise ValueError("Frame diff threshold must be between 0 and 1.")
        if not 0 <= self.ocr_text_similarity <= 1:
            raise ValueError("OCR text similarity must be between 0 and 1.")
        if not 0 <= self.tesseract_psm <= 13:
            raise ValueError("Tesseract PSM must be between 0 and 13.")
        if self.llm_max_tokens <= 0:
            raise ValueError("LLM max tokens must be greater than zero.")
        if self.llm_context_limit <= 0 or self.llm_max_input_tokens <= 0:
            raise ValueError("LLM context and input limits must be greater than zero.")
        if self.llm_safety_margin < 0:
            raise ValueError("LLM safety margin cannot be negative.")
        if self.effective_max_input_tokens <= 0:
            raise ValueError("LLM token budget leaves no room for input.")
        if self.repair_backend not in {"none", "gemini"}:
            raise ValueError("Repair backend must be one of: none, gemini.")
        if self.postprocess_mode not in {"deterministic", "farabi-gemini", "gemini-only"}:
            raise ValueError(
                "Postprocess mode must be one of: deterministic, farabi-gemini, gemini-only."
            )
        if self.gemini_max_output_tokens <= 0:
            raise ValueError("Gemini max output tokens must be greater than zero.")
        needs_farabi = (
            (not self.skip_asr and self.asr_backend == "farabi")
            or (
                (self.normalize_text or self.summarize)
                and self.postprocess_mode == "farabi-gemini"
            )
        )
        if needs_farabi and not self.farabi_base_url:
            raise ValueError(
                "Farabi base URL is required. Use --farabi-base-url or AGENT_BASE_URL."
            )
        if needs_farabi and not self.farabi_api_key:
            raise ValueError(
                "Farabi API key is required. Use --farabi-api-key or AGENT_API_KEY."
            )
        if (self.normalize_text or self.summarize) and self.llm_backend != "farabi":
            raise ValueError("LLM post-processing currently supports only: farabi.")
        needs_gemini = (
            (self.normalize_text or self.summarize)
            and self.postprocess_mode in {"farabi-gemini", "gemini-only"}
        )
        if needs_gemini and not self.gemini_api_key:
            raise ValueError(
                "Gemini API key is required. Use --gemini-api-key or GEMINI_API_KEY."
            )

    @property
    def asr_language(self) -> str | None:
        if self.language is None or self.language.lower() == "auto":
            return None
        return self.language

    @property
    def effective_max_input_tokens(self) -> int:
        return min(
            self.llm_max_input_tokens,
            self.llm_context_limit - self.llm_max_tokens - self.llm_safety_margin,
        )

    def create_output_dirs(self) -> None:
        for name in ("audio", "frames", "transcripts", "ocr", "merged", "reports"):
            (self.output_dir / name).mkdir(parents=True, exist_ok=True)
