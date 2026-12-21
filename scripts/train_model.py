"""Convenience entry point; install the package in editable mode first."""

import sys
from ai_text_detector.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
