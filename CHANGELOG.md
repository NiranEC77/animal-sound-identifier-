# Changelog

## 2026-08-17

- **package** — added `animal-sound-identifier` CLI (`animal-id`) and Python API `identify_file()` wrapping MIT AST AudioSet (`MIT/ast-finetuned-audioset-10-10-0.4593`); CUDA auto-detect for DGX.
- **labels** — mapped AudioSet animal events onto canonical names (dog, cat, cow, …); generic parents report `unknown animal`.
- **audio** — ffmpeg decode to 16 kHz mono with soundfile fallback; 10 s overlapping windows on long clips.
- **ui** — remote FastAPI page on `0.0.0.0:8080` (`animal-id --serve`); upload, mic, optional `--token`; Gradio removed.
- **serve** — `scripts/serve.sh` creates `.venv` (PEP 668 / DGX Spark) and runs the UI; reuses system CUDA torch when present.
- **docs** — README clone path is `~/code/animal-sound-identifier` (no `/path/to` placeholder).
- **tests** — pytest for label map, score aggregation, chunking, CLI JSON; fake classifier, no weight download.
