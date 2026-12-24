"""Interactive and argument-driven command-line interface for SynGen."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from syngen_workflows import generate_dataset, list_export_formats

_BACKENDS = ("lightweight", "blenderproc", "cycles", "moderngl", "mitsuba", "eevee")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="syngen",
        description="Generate synthetic datasets with SynGen.",
    )
    parser.add_argument("--args", dest="args_mode", action="store_true",
                        help="Force non-interactive argument mode; requires --config or a command.")
    parser.add_argument("--config", help="Legacy form: run the configured generation pipeline.")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[],
        help="Config override in key=value form; may be repeated.",
    )
    commands = parser.add_subparsers(dest="command")

    generate = commands.add_parser("generate", help="Generate a dataset from a pipeline config.")
    generate.add_argument("--config", required=True, help="Path to the master pipeline YAML.")
    generate.add_argument("--images", type=int, help="Override runtime.num_images.")
    generate.add_argument("--backend", choices=_BACKENDS, help="Override runtime.backend.")
    generate.add_argument("--output", help="Override output_dir.")
    generate.add_argument("--seed", type=int, help="Override runtime.seed.")
    generate.add_argument(
        "--formats", nargs="+", choices=("coco", "yolo", "instance_masks"),
        help="Generation outputs to write (defaults to the config settings).",
    )

    commands.add_parser("formats", help="List built-in modular SDK export formats.")
    return parser


def _print_generation_result(result) -> None:
    print(json.dumps({"output_dir": result.output_dir, "summary": result.summary}, indent=2, default=str))


def _interactive() -> int:
    while True:
        print("\nSynGen\n  1. Generate dataset\n  2. List export formats\n  3. Exit")
        choice = input("Select an action: ").strip()
        if choice == "1":
            config_path = input("Pipeline config path: ").strip()
            if not config_path:
                print("A config path is required.")
                continue
            images_raw = input("Image count override [keep config value]: ").strip()
            backend = input("Backend override [keep config value]: ").strip() or None
            output = input("Output directory override [keep config value]: ").strip() or None
            formats_raw = input("Formats: coco yolo instance_masks [keep config value]: ").strip()
            formats = formats_raw.split() if formats_raw else None
            try:
                result = generate_dataset(
                    config_path,
                    num_images=int(images_raw) if images_raw else None,
                    backend=backend,
                    output_dir=output,
                    formats=formats,
                )
                _print_generation_result(result)
            except Exception as exc:
                print("Generation failed: {}".format(exc), file=sys.stderr)
        elif choice == "2":
            print("\n".join(list_export_formats()))
        elif choice == "3":
            return 0
        else:
            print("Choose 1, 2 or 3.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        result = generate_dataset(
            args.config,
            num_images=args.images,
            backend=args.backend,
            output_dir=args.output,
            seed=args.seed,
            formats=args.formats,
            overrides=args.overrides,
        )
        _print_generation_result(result)
        return 0

    if args.command == "formats":
        print("\n".join(list_export_formats()))
        return 0

    # Preserve the original `syngen --config ... --set ...` invocation.
    if args.config:
        _print_generation_result(generate_dataset(args.config, overrides=args.overrides))
        return 0

    if args.args_mode:
        parser.error("--args requires --config or a command such as 'generate'.")
    if argv is None and not sys.stdin.isatty():
        parser.print_help()
        return 2
    return _interactive()


if __name__ == "__main__":
    raise SystemExit(main())
