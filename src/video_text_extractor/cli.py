from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .asr import ASRRecognizer, SpeechRecognizer, save_asr_result
from .asr_farabi import FarabiSpeechRecognizer
from .audio import extract_audio
from .config import ProcessingConfig
from .frames import extract_frames
from .llm import FarabiChatClient
from .llm_gemini import GeminiClient
from .llm_parser import parse_llm_output
from .merge import merge_results, save_merged_result
from .ocr import (
    OCRRecognizer,
    TextRecognizer,
    add_temporal_ocr_data,
    save_ocr_result,
)
from .ocr_preprocess import (
    group_similar_frames,
    individual_frame_groups,
    preprocess_frames,
)
from .ocr_tesseract import TesseractTextRecognizer
from .schema import ASRResult, OCRResult
from .rlm import run_recursive_postprocessing
from .schema import MergedResult
from .utils import VideoTextExtractorError, read_json, remove_tree
from .video import discover_videos, ensure_ffmpeg, get_duration, validate_video


def _add_processing_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--frame-interval", type=float, default=2.0, metavar="SECONDS")
    parser.add_argument("--asr-model", default="small", help="faster-whisper model name")
    parser.add_argument(
        "--language", default="auto", help="Speech language, e.g. ru or auto"
    )
    parser.add_argument(
        "--asr-backend", choices=("local", "farabi"), default="local"
    )
    parser.add_argument("--farabi-base-url", default=None)
    parser.add_argument("--farabi-api-key", default=None)
    parser.add_argument(
        "--farabi-model", default="openai/whisper-large-v3-turbo"
    )
    parser.add_argument(
        "--ocr-backend", choices=("easyocr", "tesseract"), default="easyocr"
    )
    parser.add_argument("--ocr-lang", default="ru,en", help="Comma-separated OCR languages")
    parser.add_argument("--tesseract-psm", type=int, default=6)
    parser.add_argument(
        "--ocr-preprocess", choices=("none", "basic", "strong"), default="none"
    )
    parser.add_argument("--dedupe-frames", action="store_true")
    parser.add_argument(
        "--frame-diff-threshold",
        "--dedupe-threshold",
        dest="frame_diff_threshold",
        type=float,
        default=0.03,
        help="Normalized frame difference threshold (default: 0.03)",
    )
    parser.add_argument("--group-ocr-text", action="store_true")
    parser.add_argument("--ocr-text-similarity", type=float, default=0.85)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--keep-frames", action="store_true", help="Keep extracted JPEG frames")
    parser.add_argument("--skip-asr", action="store_true", help="Skip audio extraction and ASR")
    parser.add_argument("--skip-ocr", action="store_true", help="Skip frame OCR")
    parser.add_argument("--normalize-text", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--llm-backend", choices=("farabi",), default="farabi")
    parser.add_argument("--llm-model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--llm-model-fast", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--llm-max-tokens", type=int, default=1000)
    parser.add_argument("--llm-context-limit", type=int, default=8192)
    parser.add_argument("--llm-max-input-tokens", type=int, default=4500)
    parser.add_argument("--llm-safety-margin", type=int, default=700)
    parser.add_argument("--repair-backend", choices=("none", "gemini"), default="none")
    parser.add_argument("--gemini-api-key", default=None)
    parser.add_argument("--gemini-model", default=None)
    parser.add_argument("--gemini-max-output-tokens", type=int, default=2000)
    parser.add_argument(
        "--postprocess-mode",
        choices=("deterministic", "farabi-gemini", "gemini-only"),
        default=None,
    )


def _add_postprocess_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--normalize-text", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--farabi-base-url", default=None)
    parser.add_argument("--farabi-api-key", default=None)
    parser.add_argument("--llm-backend", choices=("farabi",), default="farabi")
    parser.add_argument("--llm-model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--llm-model-fast", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--llm-max-tokens", type=int, default=1000)
    parser.add_argument("--llm-context-limit", type=int, default=8192)
    parser.add_argument("--llm-max-input-tokens", type=int, default=4500)
    parser.add_argument("--llm-safety-margin", type=int, default=700)
    parser.add_argument("--repair-backend", choices=("none", "gemini"), default="none")
    parser.add_argument("--gemini-api-key", default=None)
    parser.add_argument("--gemini-model", default=None)
    parser.add_argument("--gemini-max-output-tokens", type=int, default=2000)
    parser.add_argument(
        "--postprocess-mode",
        choices=("deterministic", "farabi-gemini", "gemini-only"),
        default=None,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-text-extractor",
        description="Extract speech and on-screen text from video files.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    process = subparsers.add_parser("process", help="Process one video")
    process.add_argument("path", type=Path, help="Path to a video file")
    _add_processing_options(process)
    folder = subparsers.add_parser("process-folder", help="Recursively process a folder")
    folder.add_argument("path", type=Path, help="Folder containing videos")
    _add_processing_options(folder)
    postprocess = subparsers.add_parser(
        "postprocess", help="Normalize or summarize an existing merged JSON"
    )
    postprocess.add_argument("path", type=Path, help="Path to merged JSON")
    _add_postprocess_options(postprocess)
    check_farabi = subparsers.add_parser(
        "check-farabi", help="Check Farabi models and chat endpoints"
    )
    check_farabi.add_argument("--farabi-base-url", default=None)
    check_farabi.add_argument("--farabi-api-key", default=None)
    check_farabi.add_argument("--llm-model", default="Qwen/Qwen3.5-4B")
    check_farabi.add_argument("--llm-max-tokens", type=int, default=300)
    check_farabi.add_argument("--llm-context-limit", type=int, default=8192)
    check_farabi.add_argument("--llm-max-input-tokens", type=int, default=4500)
    check_farabi.add_argument("--llm-safety-margin", type=int, default=700)
    check_gemini = subparsers.add_parser(
        "check-gemini", help="Check the Gemini generateContent endpoint"
    )
    check_gemini.add_argument("--gemini-api-key", default=None)
    check_gemini.add_argument("--gemini-model", default=None)
    check_gemini.add_argument("--gemini-max-output-tokens", type=int, default=300)
    return parser


def _config_from_args(args: argparse.Namespace) -> ProcessingConfig:
    languages = tuple(lang.strip() for lang in args.ocr_lang.split(",") if lang.strip())
    gemini_key = args.gemini_api_key or os.getenv("GEMINI_API_KEY")
    postprocess_mode = args.postprocess_mode or (
        "deterministic"
        if args.command == "process-folder"
        else ("farabi-gemini" if gemini_key else "deterministic")
    )
    config = ProcessingConfig(
        output_dir=args.out,
        frame_interval=args.frame_interval,
        asr_model=args.asr_model,
        language=args.language,
        asr_backend=args.asr_backend,
        farabi_base_url=args.farabi_base_url or os.getenv("AGENT_BASE_URL"),
        farabi_api_key=args.farabi_api_key or os.getenv("AGENT_API_KEY"),
        farabi_model=args.farabi_model,
        ocr_languages=languages,
        ocr_backend=args.ocr_backend,
        tesseract_psm=args.tesseract_psm,
        ocr_preprocess=args.ocr_preprocess,
        dedupe_frames=args.dedupe_frames,
        frame_diff_threshold=args.frame_diff_threshold,
        group_ocr_text=args.group_ocr_text,
        ocr_text_similarity=args.ocr_text_similarity,
        device=args.device,
        keep_frames=args.keep_frames,
        skip_asr=args.skip_asr,
        skip_ocr=args.skip_ocr,
        normalize_text=args.normalize_text,
        summarize=args.summarize,
        llm_backend=args.llm_backend,
        llm_model=args.llm_model,
        llm_model_fast=args.llm_model_fast,
        llm_max_tokens=args.llm_max_tokens,
        llm_context_limit=args.llm_context_limit,
        llm_max_input_tokens=args.llm_max_input_tokens,
        llm_safety_margin=args.llm_safety_margin,
        gemini_api_key=gemini_key,
        gemini_model=args.gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_max_output_tokens=args.gemini_max_output_tokens,
        postprocess_mode=postprocess_mode,
        repair_backend=(
            "gemini"
            if postprocess_mode in {"farabi-gemini", "gemini-only"}
            else args.repair_backend
        ),
    )
    config.validate()
    return config


def create_asr_recognizer(config: ProcessingConfig) -> ASRRecognizer:
    if config.asr_backend == "local":
        return SpeechRecognizer(config.asr_model, config.device)
    if config.farabi_base_url is None or config.farabi_api_key is None:
        raise VideoTextExtractorError("Farabi credentials are not configured.")
    return FarabiSpeechRecognizer(
        config.farabi_base_url, config.farabi_api_key, config.farabi_model
    )


def create_ocr_recognizer(config: ProcessingConfig) -> OCRRecognizer:
    if config.ocr_backend == "easyocr":
        return TextRecognizer(config.ocr_languages, config.device)
    return TesseractTextRecognizer(config.ocr_languages, config.tesseract_psm)


def _load_optional_result(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    loaded = read_json(path)
    return loaded if isinstance(loaded, dict) else None


def run_llm_postprocessing(
    merged: MergedResult,
    merged_path: Path,
    asr_result: ASRResult | None,
    ocr_result: OCRResult | None,
    output_dir: Path,
    config: ProcessingConfig,
) -> None:
    del asr_result, ocr_result
    run_recursive_postprocessing(merged, merged_path, output_dir, config)


def process_video(
    video_path: Path,
    config: ProcessingConfig,
    speech_recognizer: ASRRecognizer | None = None,
    text_recognizer: OCRRecognizer | None = None,
) -> Path:
    video_path = validate_video(video_path)
    ensure_ffmpeg()
    config.create_output_dirs()
    video_id = video_path.stem
    duration = get_duration(video_path)
    asr_result: ASRResult | None = None
    ocr_result: OCRResult | None = None

    if not config.skip_asr:
        print("[1/5] Extracting audio...", flush=True)
        audio_path = config.output_dir / "audio" / f"{video_id}.wav"
        extract_audio(video_path, audio_path)
        print(f"Created: {audio_path}", flush=True)

        print("[2/5] Running ASR...", flush=True)
        recognizer = speech_recognizer or create_asr_recognizer(config)
        asr_result = recognizer.transcribe(
            audio_path, video_id, config.asr_language
        )
        asr_path = config.output_dir / "transcripts" / f"{video_id}.asr.json"
        save_asr_result(asr_path, asr_result)
        print(f"Created: {asr_path}", flush=True)
    else:
        print("[1/5] Extracting audio... skipped (--skip-asr)", flush=True)
        print("[2/5] Running ASR... skipped (--skip-asr)", flush=True)

    frame_dir = config.output_dir / "frames" / video_id
    if not config.skip_ocr or config.keep_frames:
        print("[3/5] Extracting frames...", flush=True)
        frame_paths = extract_frames(video_path, frame_dir, config.frame_interval)
        print(f"Created: {frame_dir}", flush=True)
        try:
            if not config.skip_ocr:
                print("[4/5] Running OCR...", flush=True)
                print(f"OCR frame candidates: {len(frame_paths)}", flush=True)
                if config.dedupe_frames:
                    frame_groups = group_similar_frames(
                        frame_paths, config.frame_diff_threshold
                    )
                else:
                    frame_groups = individual_frame_groups(frame_paths)
                skipped_count = len(frame_paths) - len(frame_groups)
                print(f"Skipped duplicate frames: {skipped_count}", flush=True)
                ocr_frame_paths = [group.representative for group in frame_groups]
                ocr_frame_paths = preprocess_frames(
                    ocr_frame_paths, config.ocr_preprocess
                )
                recognizer = text_recognizer or create_ocr_recognizer(config)
                ocr_result = recognizer.recognize(ocr_frame_paths, video_id)
                print(f"OCR actually processed: {len(ocr_frame_paths)}", flush=True)
                ocr_result = add_temporal_ocr_data(
                    ocr_result,
                    frame_groups,
                    config.group_ocr_text,
                    config.ocr_text_similarity,
                )
                print(
                    f"OCR text segments: {len(ocr_result['text_segments'])}",
                    flush=True,
                )
                ocr_path = config.output_dir / "ocr" / f"{video_id}.ocr.json"
                save_ocr_result(ocr_path, ocr_result)
                print(f"Created: {ocr_path}", flush=True)
            else:
                print("[4/5] Running OCR... skipped (--skip-ocr)", flush=True)
        finally:
            if not config.keep_frames:
                remove_tree(frame_dir)
                print(f"Removed temporary frames: {frame_dir}", flush=True)
    else:
        print("[3/5] Extracting frames... skipped (--skip-ocr)", flush=True)
        print("[4/5] Running OCR... skipped (--skip-ocr)", flush=True)

    print("[5/5] Merging results...", flush=True)
    merged = merge_results(video_id, video_path, duration, asr_result, ocr_result)
    merged_path = config.output_dir / "merged" / f"{video_id}.json"
    save_merged_result(merged_path, merged)
    print(f"Created: {merged_path}", flush=True)
    if config.normalize_text or config.summarize:
        run_llm_postprocessing(
            merged,
            merged_path,
            asr_result,
            ocr_result,
            config.output_dir,
            config,
        )
    return merged_path


def run_postprocess(args: argparse.Namespace) -> int:
    if not args.normalize_text and not args.summarize:
        raise VideoTextExtractorError(
            "postprocess requires --normalize-text and/or --summarize."
        )
    merged_path: Path = args.path
    loaded_merged = read_json(merged_path)
    if not isinstance(loaded_merged, dict):
        raise VideoTextExtractorError(f"Merged JSON must contain an object: {merged_path}")
    required = {"video_id", "source_video", "duration", "audio_text", "frame_text", "timeline", "all_text"}
    missing = sorted(required.difference(loaded_merged))
    if missing:
        raise VideoTextExtractorError(
            f"Merged JSON is missing required fields: {', '.join(missing)}"
        )

    output_dir = (
        merged_path.parent.parent
        if merged_path.parent.name == "merged"
        else merged_path.parent
    )
    video_id = str(loaded_merged["video_id"])
    asr_data = _load_optional_result(
        output_dir / "transcripts" / f"{video_id}.asr.json"
    )
    ocr_data = _load_optional_result(output_dir / "ocr" / f"{video_id}.ocr.json")
    gemini_key = args.gemini_api_key or os.getenv("GEMINI_API_KEY")
    postprocess_mode = args.postprocess_mode or (
        "farabi-gemini" if gemini_key else "deterministic"
    )
    config = ProcessingConfig(
        output_dir=output_dir,
        skip_asr=True,
        skip_ocr=True,
        normalize_text=args.normalize_text,
        summarize=args.summarize,
        farabi_base_url=args.farabi_base_url or os.getenv("AGENT_BASE_URL"),
        farabi_api_key=args.farabi_api_key or os.getenv("AGENT_API_KEY"),
        llm_backend=args.llm_backend,
        llm_model=args.llm_model,
        llm_model_fast=args.llm_model_fast,
        llm_max_tokens=args.llm_max_tokens,
        llm_context_limit=args.llm_context_limit,
        llm_max_input_tokens=args.llm_max_input_tokens,
        llm_safety_margin=args.llm_safety_margin,
        repair_backend=(
            "gemini"
            if postprocess_mode in {"farabi-gemini", "gemini-only"}
            else args.repair_backend
        ),
        gemini_api_key=gemini_key,
        gemini_model=args.gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_max_output_tokens=args.gemini_max_output_tokens,
        postprocess_mode=postprocess_mode,
    )
    config.validate()
    config.create_output_dirs()
    run_llm_postprocessing(
        loaded_merged,  # type: ignore[arg-type]
        merged_path,
        asr_data,  # type: ignore[arg-type]
        ocr_data,  # type: ignore[arg-type]
        output_dir,
        config,
    )
    return 0


def run_check_farabi(args: argparse.Namespace) -> int:
    base_url = args.farabi_base_url or os.getenv("AGENT_BASE_URL")
    api_key = args.farabi_api_key or os.getenv("AGENT_API_KEY")
    if not base_url or not api_key:
        raise VideoTextExtractorError(
            "Farabi configuration is missing. Set AGENT_BASE_URL and AGENT_API_KEY."
        )
    effective_input = min(
        args.llm_max_input_tokens,
        args.llm_context_limit - args.llm_max_tokens - args.llm_safety_margin,
    )
    if effective_input <= 0:
        raise VideoTextExtractorError("Farabi check has an invalid token budget.")
    client = FarabiChatClient(base_url, api_key)
    model_count = client.check_models()
    print(f"Farabi /models: OK ({model_count} models)", flush=True)
    response = client.complete_json(
        model=args.llm_model,
        system_prompt="Return only valid JSON without reasoning or markdown.",
        user_payload={"task": "Return {\"status\":\"ok\"}."},
        max_tokens=args.llm_max_tokens,
        max_input_tokens=effective_input,
    )
    if response.data is None:
        raise VideoTextExtractorError(
            "Farabi chat endpoint returned no valid JSON in the short check."
        )
    print("Farabi /chat/completions: OK", flush=True)
    return 0


def run_check_gemini(args: argparse.Namespace) -> int:
    api_key = args.gemini_api_key or os.getenv("GEMINI_API_KEY")
    model = args.gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if not api_key:
        raise VideoTextExtractorError(
            "Gemini API key is missing. Set GEMINI_API_KEY or use --gemini-api-key."
        )
    response = GeminiClient(api_key, model).generate_content(
        'Return only this JSON object: {"status":"ok"}',
        args.gemini_max_output_tokens,
    )
    parsed = parse_llm_output(response.raw_response, "summary", {})
    if parsed.get("llm_output_mode") != "json":
        raise VideoTextExtractorError("Gemini check returned no valid JSON.")
    print(f"Gemini generateContent: OK ({model})", flush=True)
    return 0


def run(args: argparse.Namespace) -> int:
    if args.command == "check-gemini":
        return run_check_gemini(args)
    if args.command == "check-farabi":
        return run_check_farabi(args)
    if args.command == "postprocess":
        return run_postprocess(args)
    config = _config_from_args(args)
    if args.command == "process":
        process_video(args.path, config)
        return 0

    videos = discover_videos(args.path)
    if not videos:
        raise VideoTextExtractorError(f"No supported videos found in: {args.path}")
    speech_recognizer = (
        None if config.skip_asr else create_asr_recognizer(config)
    )
    text_recognizer = (
        None if config.skip_ocr else create_ocr_recognizer(config)
    )
    from tqdm import tqdm

    failures: list[tuple[Path, str]] = []
    for video_path in tqdm(videos, desc="Videos", unit="video"):
        try:
            process_video(video_path, config, speech_recognizer, text_recognizer)
        except VideoTextExtractorError as exc:
            failures.append((video_path, str(exc)))
            tqdm.write(f"Failed: {video_path}: {exc}", file=sys.stderr)
    if failures:
        raise VideoTextExtractorError(
            f"Processing completed with {len(failures)} failure(s) out of {len(videos)}."
        )
    return 0


def main() -> None:
    load_dotenv()
    parser = build_parser()
    try:
        raise SystemExit(run(parser.parse_args()))
    except (VideoTextExtractorError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
