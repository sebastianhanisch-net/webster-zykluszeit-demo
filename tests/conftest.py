"""Gemeinsame Einrichtung: das Demo-Verzeichnis kommt in den Suchpfad (Tests importieren die Module direkt)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
