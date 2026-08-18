"""CLI: animal-id clip.wav   or   animal-id --serve"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from animal_id.identify import DEFAULT_THRESHOLD, DEFAULT_TOP_K, format_identification
from animal_id.labels import known_animals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="animal-id",
        description="Identify which animal made a sound in an audio file.",
    )
    parser.add_argument("audio", nargs="?", help="Path to a wav/mp3/flac/ogg/m4a file")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_K, help="How many animals to show")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Minimum score (0-1) to call an animal a detection",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument(
        "--device",
        default=None,
        help="cuda, cpu, or cuda:0. Default: cuda if available, else cpu",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Hugging Face model id (default: MIT AudioSet AST)",
    )
    parser.add_argument(
        "--serve",
        "--ui",
        action="store_true",
        dest="serve",
        help="Serve a small web UI (reachable from another machine)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind address for --serve (default 0.0.0.0, all interfaces)",
    )
    parser.add_argument("--port", type=int, default=8765, help="Port for --serve (default 8765; 8080 is often Open WebUI)")
    parser.add_argument(
        "--token",
        default=None,
        help="Optional shared secret for the remote UI (or set ANIMAL_ID_TOKEN)",
    )
    parser.add_argument(
        "--list-animals",
        action="store_true",
        help="Print the animals this build can name and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_animals:
        for name in known_animals():
            print(name)
        return 0

    if args.serve:
        from animal_id.app import launch

        launch(
            host=args.host,
            port=args.port,
            device=args.device,
            model_id=args.model,
            token=args.token,
            threshold=args.threshold,
            top_k=args.top,
        )
        return 0

    if not args.audio:
        parser.print_help()
        print("\nExample:  animal-id recording.wav", file=sys.stderr)
        return 2

    path = Path(args.audio)
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 2

    from animal_id.pipeline import identify_file

    result = identify_file(
        path,
        top_k=args.top,
        threshold=args.threshold,
        model_id=args.model,
        device=args.device,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_identification(result))
    return 0 if result.animal else 1


if __name__ == "__main__":
    raise SystemExit(main())
