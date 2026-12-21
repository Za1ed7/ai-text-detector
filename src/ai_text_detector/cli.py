"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .predictor import TextPredictor
from .training import train_model


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-text-detector",
        description="Educational human-written vs AI-generated text classifier.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Train and evaluate the Multinomial Naive Bayes model.")
    train.add_argument("--data", required=True, help="CSV containing text and generated columns.")
    train.add_argument("--model", default="models/ai_text_detector.joblib", help="Output model path.")
    train.add_argument("--test-size", type=float, default=0.30)
    train.add_argument("--random-state", type=int, default=42)

    predict = commands.add_parser("predict", help="Classify text from a command-line argument or file.")
    predict.add_argument("--model", default="models/ai_text_detector.joblib")
    predict.add_argument("--text", help="Text to classify.")
    predict.add_argument("--file", help="Path to a .txt or .docx file.")

    gui = commands.add_parser("gui", help="Launch the desktop interface.")
    gui.add_argument("--model", default="models/ai_text_detector.joblib")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            metrics = train_model(
                args.data,
                args.model,
                test_size=args.test_size,
                random_state=args.random_state,
            )
            print(json.dumps(metrics, indent=2))
            print(f"\nModel saved to: {Path(args.model).resolve()}")
            print(f"Metrics saved to: {Path(args.model).resolve()}.metrics.json")
            return 0

        if args.command == "predict":
            if bool(args.text) == bool(args.file):
                parser.error("Provide exactly one of --text or --file.")
            if args.file:
                from .file_io import read_text_file
                text = read_text_file(args.file)
            else:
                text = args.text
            result = TextPredictor(args.model).predict(text)
            payload = {
                "model_output": result.label_name,
                "human_probability": result.human_probability,
                "ai_probability": result.ai_probability,
                "warning": result.warning,
            }
            print(json.dumps(payload, indent=2))
            return 0

        if args.command == "gui":
            from .gui import run_gui
            run_gui(args.model)
            return 0

    except (FileNotFoundError, ValueError, RuntimeError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0
