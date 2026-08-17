# Changelog

## 2026-08-17

- **package** — added `animal-id` CLI and Python API `identify_file()` wrapping MIT AST AudioSet (`MIT/ast-finetuned-audioset-10-10-0.4593`); CUDA auto-detect for DGX.
- **labels** — mapped AudioSet animal events onto canonical names (Dog, Cat, Cow, …); generic parents report `Animal (unspecified)`.
- **audio** — soundfile / stdlib WAV load with ffmpeg fallback; resample to 16 kHz mono; 10 s overlapping windows on long clips.
- **classifier** — sigmoid multi-label scores, max-pooled across time windows.
- **ui** — optional Gradio upload page via `animal-id --serve`.
- **tests** — pytest for label map, score aggregation, wav loading, windowing, CLI; fake classifier, no weight download.
