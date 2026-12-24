"""Launch the local Windows UI without an editable package install."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from thai_subtitle_reader.app import main

main()
