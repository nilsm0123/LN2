"""Baut die Offline-Übungen zu Woche 11 (Übungen und Lösungen).

Daten zuerst erzeugen: python tools/generate_w11_data.py
Dann: python tools/build_w11_uebungen.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbau import baue_paar  # noqa: E402
from w11_inhalt import HILFE, I, SETUP  # noqa: E402

ORDNER = Path(__file__).resolve().parents[1] / "03_W11_LLM_RAG" / "Uebungen_offline"
baue_paar(I, SETUP, ORDNER,
          "W11_Uebungen.ipynb", "W11_Loesungen.ipynb", hilfscode=HILFE)
