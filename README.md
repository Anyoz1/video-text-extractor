# video-text-extractor

CLI для извлечения речи и экранного текста из видео. Поддерживает локальный
`faster-whisper`, OpenAI-compatible Farabi ASR, EasyOCR и системный Tesseract.
Результат объединяется в JSON для анализа, RAG и подготовки anti-fraud datasets.

## Установка

Требуются Python 3.11+, [uv](https://docs.astral.sh/uv/) и системные `ffmpeg`
с `ffprobe`.

```bash
# Arch Linux
sudo pacman -S ffmpeg

# Ubuntu / Debian
sudo apt update && sudo apt install ffmpeg

# Windows PowerShell
winget install Gyan.FFmpeg

# macOS
brew install ffmpeg
```

Python-зависимости устанавливаются только из `pyproject.toml`:

```bash
uv sync
```

Для казахско-русского OCR установите Tesseract и language data:

```bash
# Arch Linux
sudo pacman -S tesseract tesseract-data-rus tesseract-data-eng tesseract-data-kaz

# Ubuntu / Debian
sudo apt install tesseract-ocr tesseract-ocr-rus tesseract-ocr-eng tesseract-ocr-kaz
```

Проверьте установку командой `tesseract --list-langs`. Для Windows и macOS
нужно отдельно убедиться, что файлы `kaz`, `rus`, `eng` находятся в `tessdata`.

## Farabi и `.env`

Скопируйте `.env.example` в `.env` и замените placeholder настоящим ключом:

```env
AGENT_BASE_URL=https://farabi-inference.kaznu.kz/v1
AGENT_API_KEY=put_your_farabi_key_here
GEMINI_API_KEY=put_your_gemini_key_here
GEMINI_MODEL=gemini-2.5-flash
```

`.env` игнорируется Git. Значения также можно передать через
`--farabi-base-url` и `--farabi-api-key`; API key CLI никогда не логирует.
Gemini finalizer использует `GEMINI_API_KEY` и необязательный `GEMINI_MODEL`.
Оба ключа скрываются из diagnostics и никогда не записываются в raw outputs.

## Язык и модели ASR

`--language auto` или отсутствие параметра передаёт `language=None` в
faster-whisper и не принуждает модель к одному языку. Для смешанной речи RU+KZ
используйте `--language auto`, а не `--language ru`.

Рекомендации по моделям:

- `tiny` — только быстрый тест;
- `small` — рекомендуемая локальная модель, но на CPU работает медленно;
- `medium`/`large` — качественнее и медленнее; практичны с GPU или сервером;
- `openai/whisper-large-v3-turbo` через Farabi — лучший вариант качества;
- `nur-dev/tynda-stt-4L` — проверить для RU+KZ;
- `Qwen/Qwen3-ASR-1.7B` — альтернативная ASR-модель для тестов.

## Примеры

Локальный быстрый тест:

```bash
uv run video-text-extractor process video.mp4 \
  --asr-model tiny \
  --language auto \
  --ocr-lang ru,en
```

Качественный ASR через Farabi:

```bash
uv run video-text-extractor process video.mp4 \
  --out outputs_final \
  --frame-interval 2 \
  --asr-backend local \
  --asr-model small \
  --language auto \
  --skip-ocr
```

Казахско-русский OCR через Tesseract:

```bash
uv run video-text-extractor process video.mp4 \
  --skip-asr \
  --ocr-backend tesseract \
  --ocr-lang kaz,rus,eng \
  --ocr-preprocess basic \
  --keep-frames
```

Рекомендуемый temporal OCR режим для видео с долго показываемым текстом:

```bash
uv run video-text-extractor process video.mp4 \
  --ocr-backend tesseract \
  --ocr-lang kaz,rus,eng \
  --ocr-preprocess basic \
  --dedupe-frames \
  --frame-diff-threshold 0.03 \
  --group-ocr-text \
  --ocr-text-similarity 0.85
```

При `--dedupe-frames` кадры дешёво сравниваются в grayscale-размере 64×64.
Кадр с нормализованной средней разницей ниже порога добавляется к текущей
temporal group без повторного OCR. `--group-ocr-text` затем объединяет соседние
OCR-результаты, similarity которых не ниже заданного значения. Без этих флагов
каждый извлечённый кадр распознаётся, как и раньше.

Качественный режим для одного видео:

```bash
uv run video-text-extractor process video.mp4 \
  --out outputs_final \
  --frame-interval 2 \
  --asr-backend local \
  --asr-model small \
  --language auto \
  --ocr-backend tesseract \
  --ocr-lang kaz,rus,eng \
  --ocr-preprocess basic \
  --dedupe-frames \
  --frame-diff-threshold 0.03 \
  --group-ocr-text \
  --ocr-text-similarity 0.85 \
  --normalize-text \
  --summarize \
  --postprocess-mode farabi-gemini \
  --llm-backend farabi \
  --llm-model Qwen/Qwen3.5-4B \
  --repair-backend gemini \
  --gemini-model gemini-2.5-flash \
  --llm-max-tokens 1000 \
  --llm-context-limit 8192 \
  --llm-max-input-tokens 4500 \
  --device cpu
```

Папка обрабатывается рекурсивно:

```bash
uv run video-text-extractor process-folder path/to/videos --language auto
```

Повторный LLM post-processing готового merged JSON без ASR/OCR:

```bash
uv run video-text-extractor postprocess outputs_ai_998143060_fast/merged/998143060.json \
  --normalize-text \
  --summarize \
  --llm-backend farabi \
  --llm-model Qwen/Qwen3.5-4B \
  --llm-model-fast Qwen/Qwen3.5-4B \
  --llm-max-tokens 1000 \
  --llm-context-limit 8192 \
  --llm-max-input-tokens 4500
```

Postprocess с Qwen draft и Gemini finalizer:

```bash
uv run video-text-extractor postprocess outputs_final_check_1043980681/merged/1043980681.json \
  --normalize-text \
  --summarize \
  --postprocess-mode farabi-gemini \
  --llm-backend farabi \
  --llm-model Qwen/Qwen3.5-4B \
  --repair-backend gemini \
  --gemini-model gemini-2.5-flash \
  --llm-max-tokens 1000 \
  --llm-context-limit 8192 \
  --llm-max-input-tokens 4500
```

Быстрый smoke test без OCR:

```bash
uv run video-text-extractor process video.mp4 \
  --out outputs_smoke \
  --asr-model tiny \
  --language auto \
  --skip-ocr
```

Команда использует только compact timeline из merged JSON и не запускает ASR,
OCR или ffmpeg. Результаты сохраняются рядом в `merged/` и `reports/`.

Режимы postprocess:

- `deterministic` — не вызывает внешние LLM; это default для `process-folder`;
- `farabi-gemini` — Qwen/Farabi создаёт свободный rough draft, затем Gemini
  всегда формирует финальный JSON;
- `gemini-only` — пропускает Farabi и отправляет compact evidence сразу Gemini.

Для одиночных `process` и `postprocess` при наличии `GEMINI_API_KEY` default —
`farabi-gemini`, иначе `deterministic`. При quota/ошибке Gemini сохраняется
deterministic fallback; Qwen reasoning остаётся только в `outputs/llm_raw/`.

Проверка Farabi без обработки видео:

```bash
uv run video-text-extractor check-farabi \
  --llm-model Qwen/Qwen3.5-4B \
  --llm-max-tokens 300
```

Проверка Gemini:

```bash
uv run video-text-extractor check-gemini --gemini-model gemini-2.5-flash
```

Основные дополнительные параметры:

- `--asr-backend local|farabi` — ASR backend, по умолчанию `local`;
- `--ocr-backend easyocr|tesseract` — OCR backend, по умолчанию `easyocr`;
- `--tesseract-psm 6` — page segmentation mode;
- `--ocr-preprocess none|basic|strong` — подготовка изображения;
- `--dedupe-frames --frame-diff-threshold 0.03` — пропуск похожих кадров;
- `--group-ocr-text --ocr-text-similarity 0.85` — группировка похожего текста;
- `--keep-frames` — сохранить исходные и обработанные кадры;
- `--normalize-text` — безопасная RU+KZ нормализация через Farabi LLM;
- `--summarize` — evidence-based fraud report через Farabi;
- `--llm-model-fast Qwen/Qwen3.5-4B` — модель промежуточных chunk summaries;
- `--llm-max-tokens 1000` — лимит ответа Farabi chat completion;
- `--llm-context-limit 8192` — context window модели;
- `--llm-max-input-tokens 4500` — верхняя граница input prompt;
- `--llm-safety-margin 700` — резерв context window;
- `--postprocess-mode deterministic|farabi-gemini|gemini-only` — стратегия LLM;
- `--repair-backend none|gemini` — optional JSON repair/finalizer;
- `--gemini-model gemini-2.5-flash` — Gemini REST model;
- `--gemini-max-output-tokens 2000` — лимит Gemini response;
- `--skip-asr`, `--skip-ocr` — отключить части pipeline.

EasyOCR проверяет языки своей установленной версии. Если `kk`/`kaz` не
поддерживается, используйте Tesseract: `--ocr-backend tesseract --ocr-lang
kaz,rus,eng`. Для Tesseract псевдонимы `kk,kz,kaz`, `ru,rus`, `en,eng`
преобразуются в `kaz+rus+eng`.

## Результаты

```text
outputs/audio/<video>.wav
outputs/frames/<video>/frame_000001_0.00.jpg
outputs/frames/<video>/processed/frame_000001_0.00.jpg
outputs/transcripts/<video>.asr.json
outputs/ocr/<video>.ocr.json
outputs/merged/<video>.json
outputs/merged/<video>.normalized.json
outputs/merged/<video>.chunks/chunk_000.input.json
outputs/merged/<video>.chunks/chunk_000.normalized.json
outputs/reports/<video>.summary.json
outputs/reports/<video>.chunks/chunk_000.summary.json
outputs/llm_raw/<video>/normalize_chunk_000.txt
outputs/llm_raw/<video>/summary_chunk_000.txt
```

RLM post-processing сначала строит compact timeline без `full_text`, frame list,
`source_frames`, `source_video` и повторов. Timeline режется по token budget и
прогнозируемому размеру normalized output. Каждый chunk нормализуется и
суммируется отдельно; chunk summaries рекурсивно уменьшаются до тех пор, пока
final request не помещается в бюджет.

Effective input вычисляется как `min(llm_max_input_tokens, llm_context_limit -
llm_max_tokens - llm_safety_margin)`. Оценка — `max(1, len(text) // 3)`, и запрос
не отправляется при превышении. При серверной context-length ошибке input budget
уменьшается, `max_tokens` ограничивается 700, chunks перестраиваются автоматически.

Ответ очищается от `<think>...</think>`/`Thinking Process:`, затем извлекается
первый валидный JSON. Если JSON отсутствует, raw text сохраняется без изменений,
а очищенный ответ модели становится полезным fallback-текстом со статусом
`partial_llm_text`. Normalize сохраняет его в `normalized_all_text`, summary —
в `short_summary`/`detailed_summary`. Оригинальный ответ модели сохраняется в
`llm_raw` для отладки; API key туда не попадает.

Даже без JSON entities извлекаются локально регулярными выражениями: телефоны,
URL, Telegram usernames, суммы, банки Kaspi/Halyk/Forte/Jusan/Freedom/Bereke/
Home Credit/ЦентрКредит/БЦК и promo codes. Второй LLM-запрос для «починки JSON»
по умолчанию не выполняется. Статусы: `ok`, `partial_llm_text`, `failed_llm`.

Если ответ содержит Thinking Process/Reasoning без JSON, reasoning никогда не
попадает в normalized или summary. Используется deterministic fallback:
`audio_text` остаётся основным источником, а OCR проходит readability-фильтр по
доле букв/символов и полезным fraud-паттернам. В логах выводятся количества
readable/skipped OCR snippets. Исходный reasoning остаётся только в `llm_raw`.

Deterministic fallback также исправляет ограниченный список известных ASR-ошибок
без изменения raw transcript. Для fake-streaming/phishing/card-data схемы
short summary строится фиксированным безопасным шаблоном, а evidence timeline —
по фактам о доменах, сериале, подписке, цене, карте и персональных данных.

Farabi chat request содержит только `model`, `messages`, `temperature` и
`max_tokens`. При HTTP 4xx/5xx status и response body записываются в warning,
но API key редактируется. Ошибка normalize или summarize не прерывает весь
pipeline: создаётся JSON со `status: "failed_llm"`; normalized сохраняет raw
`all_text`, а summary получает пустой `short_summary`.

Summary сначала обрабатывает chunks моделью `--llm-model-fast`, затем основная
`--llm-model` рекурсивно собирает финальный отчёт только из chunk summaries.

Существующие ASR, OCR и merged JSON-поля сохранены. OCR JSON дополнительно
содержит `text_segments` с `start`, `end`, средней `confidence` и
`source_frames`. Пропущенные кадры остаются в `frames` с `skipped: true` и
`duplicate_of`, но без продублированного текста. Merge использует
`text_segments`, а для старых OCR-файлов без этого поля — прежние `frames`.
Пример merged JSON:

```json
{
  "video_id": "example",
  "source_video": "samples/example.mp4",
  "duration": 123.45,
  "audio_text": "Қош келдіңіз. Добро пожаловать.",
  "frame_text": "Маңызды хабарландыру",
  "timeline": [
    {"type": "audio", "start": 0.0, "end": 3.4, "text": "Қош келдіңіз."},
    {"type": "ocr", "timestamp": 12.0, "text": "Маңызды хабарландыру"}
  ],
  "all_text": "Қош келдіңіз. Добро пожаловать.\nМаңызды хабарландыру"
}
```

Normalized JSON содержит `video_id`, `source_video`, `normalized_audio_text`,
`normalized_frame_text`, `normalized_all_text`, `corrections` и `warnings`.
Summary JSON содержит краткое и подробное резюме, языки, возможный тип схемы,
claims, entities, risk signals и evidence timeline. При слабых данных модель
обязана вернуть `insufficient evidence`. Обоим этапам запрещено переводить,
придумывать факты или удалять телефоны, ссылки, usernames, суммы, банки и fraud
indicators.
