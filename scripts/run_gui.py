"""Launch the English desktop interface."""

import sys
from ai_text_detector.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["gui", *sys.argv[1:]]))
