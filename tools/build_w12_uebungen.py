"""Baut die Offline-Übungen zu Woche 12 (Übungen und Lösungen).

Daten zuerst erzeugen: python tools/generate_w12_data.py
Dann: python tools/build_w12_uebungen.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbau import baue_paar  # noqa: E402
from w12_inhalt import HILFE, I, SETUP  # noqa: E402

ORDNER = Path(__file__).resolve().parents[1] / "04_W12_RAG_Eval" / "Uebungen_offline"
baue_paar(I, SETUP, ORDNER, "W12_Uebungen.ipynb", "W12_Loesungen.ipynb", hilfscode=HILFE)
